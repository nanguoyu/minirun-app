import Foundation
import MLX
import MLXBridge

/// Which reference's arithmetic the router follows (design section 13).
///
/// Both compute the design's router (section 3.6): softmax over every
/// expert, the top `k`, renormalised. Selection and weights are the same
/// functions of the logits in either order, because softmax is monotone and
/// the softmax of the selected logits is the renormalised selected
/// probabilities. Where they differ is rounding, and each artifact's gate is
/// its own reference's ids (ADR 0026 decision 7), so the order is data:
public enum Qwen4RouterArithmetic: String, Sendable, Equatable, Codable, CaseIterable {
    /// mlx-vlm's `Qwen3_5MoeSparseMoeBlock` (A's reference,
    /// `qwen3_5_moe/language.py:35-52` at `d3effe6d`): logits in the
    /// activation dtype, `softmax(precise=True)` over every expert, which
    /// returns the activation dtype, the top `k` of those probabilities, and
    /// the renormalisation in that dtype.
    case softmaxThenTopK = "softmax-then-top-k"
    /// mlx-lm's `SparseMoeBlock` (B's reference, `qwen4_exp/layers.py:487-508`
    /// at `3c5fda5c`): float32 logits, the top `k` of the logits, a float32
    /// softmax over the `k` selected logits, and the weighted sum in float32
    /// cast back to the activation dtype.
    case topKThenSoftmax = "top-k-then-softmax"
}

/// The router of design section 3.6, with the selection on the host.
///
/// `torch.topk` and MLX's `argpartition` have no tie rule, so a tie at the
/// `k`-th place is decided by their partial sort and not by the values. This
/// router takes the `k` largest scores in descending order, ties to the lower
/// expert id (ADR 0021 decision 4), and reports the gap between the `k`-th and
/// the first rejected score in steps of the compared dtype, so a near-tie can
/// be named rather than discovered.
public enum Qwen4Router {

    public struct Selection {
        /// `[T][k]` expert ids, in descending score order, ties to the lower id.
        public let ids: [[Int]]
        /// `[T, k]` int32, the same ids on the device.
        public let indices: MLXArray
        /// `[T, k]` routing weights, aligned with ``ids``, summing to one per
        /// token: the activation dtype for ``Qwen4RouterArithmetic/softmaxThenTopK``,
        /// float32 for ``Qwen4RouterArithmetic/topKThenSoftmax``.
        public let weights: MLXArray
        /// What selected: probabilities or logits, `[T, experts]`.
        public let scores: MLXArray
        /// Steps of ``scores``' dtype between the `k`-th and `(k + 1)`-th
        /// score; 0 is an exact tie. bfloat16 steps for bfloat16 scores,
        /// float32 steps otherwise.
        public let boundaryGapSteps: [Int]
    }

    /// - Parameters:
    ///   - hidden: `[T, D]`, the MoE input.
    ///   - routerWeight: `[experts, D]`, `mlp.gate.weight`, BF16 and not
    ///     quantised in both artifacts.
    public static func select(
        hidden: MLXArray,
        routerWeight: MLXArray,
        topK: Int,
        arithmetic: Qwen4RouterArithmetic,
        stream: StreamOrDevice = .default
    ) throws -> Selection {
        guard hidden.ndim == 2, routerWeight.ndim == 2, routerWeight.shape[1] == hidden.shape[1]
        else {
            throw Qwen4Error.operatorInput(
                "router: hidden \(hidden.shape) and weight \(routerWeight.shape) do not agree")
        }
        let experts = routerWeight.shape[0]
        guard topK > 0, topK <= experts else {
            throw Qwen4Error.operatorInput("router: top \(topK) of \(experts) experts")
        }
        let scores = Self.scores(
            hidden: hidden, routerWeight: routerWeight, arithmetic: arithmetic, stream: stream)
        let host = scores.asType(.float32, stream: stream).asArray(Float.self)
        return finish(
            scores: scores, host: host, tokens: hidden.shape[0], experts: experts, topK: topK,
            arithmetic: arithmetic, stream: stream)
    }

    /// ``select(hidden:routerWeight:topK:arithmetic:stream:)`` of each row
    /// of `rows` (each `[1, D]`) alone, as a decode step selects for its
    /// token, with every row's scores brought to the host in one
    /// evaluation: an MTP verify pass's rows, which an unquantised product
    /// of several rows would compute with another kernel.
    public static func selectEach(
        _ rows: [MLXArray],
        routerWeight: MLXArray,
        topK: Int,
        arithmetic: Qwen4RouterArithmetic,
        stream: StreamOrDevice = .default
    ) throws -> [Selection] {
        let experts = routerWeight.shape[0]
        guard topK > 0, topK <= experts else {
            throw Qwen4Error.operatorInput("router: top \(topK) of \(experts) experts")
        }
        for row in rows {
            guard row.ndim == 2, row.shape[0] == 1, row.shape[1] == routerWeight.shape[1] else {
                throw Qwen4Error.operatorInput(
                    "router: row \(row.shape) and weight \(routerWeight.shape) do not agree")
            }
        }
        let scores = rows.map {
            Self.scores(hidden: $0, routerWeight: routerWeight, arithmetic: arithmetic, stream: stream)
        }
        let wide = scores.map { $0.asType(.float32, stream: stream) }
        eval(wide)
        return zip(scores, wide).map { score, host in
            finish(
                scores: score, host: host.asArray(Float.self), tokens: 1, experts: experts,
                topK: topK, arithmetic: arithmetic, stream: stream)
        }
    }

    static func scores(
        hidden: MLXArray, routerWeight: MLXArray, arithmetic: Qwen4RouterArithmetic,
        stream: StreamOrDevice
    ) -> MLXArray {
        switch arithmetic {
        case .softmaxThenTopK:
            let logits = matmul(hidden, routerWeight.transposed(1, 0, stream: stream), stream: stream)
            return softmax(logits, axis: -1, precise: true, stream: stream)
        case .topKThenSoftmax:
            return matmul(
                hidden.asType(.float32, stream: stream),
                routerWeight.transposed(1, 0, stream: stream), stream: stream)
        }
    }

    /// The selection from the scores and their host copy.
    static func finish(
        scores: MLXArray, host: [Float], tokens: Int, experts: Int, topK: Int,
        arithmetic: Qwen4RouterArithmetic, stream: StreamOrDevice
    ) -> Selection {
        let bfloat = scores.dtype == .bfloat16
        var ids = [[Int]]()
        var gaps = [Int]()
        ids.reserveCapacity(tokens)
        let keep = Swift.min(topK + 1, experts)
        var bestIDs = [Int](repeating: 0, count: keep)
        var bestVals = [Float](repeating: -.infinity, count: keep)
        for token in 0..<tokens {
            let base = token * experts
            var filled = 0
            for index in 0..<experts {
                let value = host[base + index]
                if filled == keep {
                    let lastVal = bestVals[keep - 1]
                    if value < lastVal || (value == lastVal && index > bestIDs[keep - 1]) {
                        continue
                    }
                }
                var pos = filled < keep ? filled : keep - 1
                if filled < keep { filled += 1 }
                while pos > 0 {
                    let prevVal = bestVals[pos - 1]
                    let prevID = bestIDs[pos - 1]
                    if value > prevVal || (value == prevVal && index < prevID) {
                        bestVals[pos] = prevVal
                        bestIDs[pos] = prevID
                        pos -= 1
                    } else {
                        break
                    }
                }
                bestVals[pos] = value
                bestIDs[pos] = index
            }
            ids.append(Array(bestIDs[0..<topK]))
            if topK < experts {
                gaps.append(steps(bestVals[topK - 1], bestVals[topK], bfloat16: bfloat))
            } else {
                gaps.append(Int.max)
            }
        }
        let indices = MLXArray(ids.flatMap { $0.map(Int32.init) }, [tokens, topK])
        let chosen = takeAlong(scores, indices, axis: -1, stream: stream)
        let weights: MLXArray
        switch arithmetic {
        case .softmaxThenTopK:
            weights = chosen / chosen.sum(axis: -1, keepDims: true, stream: stream)
        case .topKThenSoftmax:
            weights = softmax(chosen, axis: -1, stream: stream)
        }
        return Selection(
            ids: ids, indices: indices, weights: weights, scores: scores, boundaryGapSteps: gaps)
    }

    /// Representable steps between two values of the compared dtype.
    static func steps(_ a: Float, _ b: Float, bfloat16: Bool) -> Int {
        func ordered(_ value: Float) -> Int {
            let bits = value.bitPattern
            let magnitude = Int(bits & 0x7fff_ffff) >> (bfloat16 ? 16 : 0)
            return bits & 0x8000_0000 != 0 ? -magnitude : magnitude
        }
        return abs(ordered(a) - ordered(b))
    }
}

/// The routed experts and the gated shared expert of design section 3.6.
///
/// ```text
/// routed = sum over slots of w[slot] * down_e( silu(gate_e(x)) * up_e(x) )
/// shared = sigmoid(shared_expert_gate(x)) * down_s( silu(gate_s(x)) * up_s(x) )
/// y      = routed + shared
/// ```
///
/// The routed products go through ``affineGatherMM`` with the stacks' own
/// widths: 4-bit gate, up and down for A, a 5-bit down for B.
public enum Qwen4MoE {

    /// Routed expert projections, stacked `[experts, out, in]`. In the runner
    /// these are slots of an expert pool, and ``routed(_:experts:indices:weights:stream:)``
    /// takes slot indices.
    public struct ExpertStacks {
        public let gate: AffineWeights
        public let up: AffineWeights
        public let down: AffineWeights

        public var experts: Int { gate.experts ?? 0 }
        public var hidden: Int { gate.inFeatures }
        public var intermediate: Int { gate.outFeatures }

        public init(gate: AffineWeights, up: AffineWeights, down: AffineWeights) throws {
            guard let experts = gate.experts, up.experts == experts, down.experts == experts else {
                throw Qwen4Error.operatorInput("routed experts must be three stacks of one count")
            }
            guard up.inFeatures == gate.inFeatures, up.outFeatures == gate.outFeatures,
                down.inFeatures == gate.outFeatures, down.outFeatures == gate.inFeatures
            else {
                throw Qwen4Error.operatorInput(
                    "routed experts: gate \(gate.outFeatures)x\(gate.inFeatures), up "
                        + "\(up.outFeatures)x\(up.inFeatures), down \(down.outFeatures)x\(down.inFeatures)")
            }
            self.gate = gate
            self.up = up
            self.down = down
        }
    }

    /// The shared expert and its scalar gate `[1, D]`.
    public struct SharedExpert {
        public let gate: AffineWeights
        public let up: AffineWeights
        public let down: AffineWeights
        public let expertGate: AffineWeights
        /// Optional row-concatenated `[gate | up]` sharing memory with `gate`
        /// and `up` so one `affineMM` computes both.
        public let mergedGateUp: AffineWeights?

        public init(
            gate: AffineWeights, up: AffineWeights, down: AffineWeights, expertGate: AffineWeights,
            mergedGateUp: AffineWeights? = nil
        ) throws {
            guard gate.experts == nil, up.experts == nil, down.experts == nil,
                expertGate.experts == nil, up.inFeatures == gate.inFeatures,
                up.outFeatures == gate.outFeatures, down.inFeatures == gate.outFeatures,
                down.outFeatures == gate.inFeatures, expertGate.outFeatures == 1,
                expertGate.inFeatures == gate.inFeatures
            else {
                throw Qwen4Error.operatorInput("shared expert shapes do not agree")
            }
            if let merged = mergedGateUp {
                guard merged.experts == nil, merged.inFeatures == gate.inFeatures,
                    merged.outFeatures == gate.outFeatures + up.outFeatures
                else {
                    throw Qwen4Error.operatorInput("merged shared gate/up shapes do not agree")
                }
            }
            self.gate = gate
            self.up = up
            self.down = down
            self.expertGate = expertGate
            self.mergedGateUp = mergedGateUp
        }
    }

    /// `[T, k, D]`: each slot's expert output before weighting.
    public static func expertOutputs(
        _ x: MLXArray, experts: ExpertStacks, indices: MLXArray,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard x.ndim == 2, x.shape[1] == experts.hidden, indices.ndim == 2,
            indices.shape[0] == x.shape[0]
        else {
            throw Qwen4Error.operatorInput(
                "routed experts: x \(x.shape), indices \(indices.shape), hidden \(experts.hidden)")
        }
        let tokens = x.shape[0]
        let slots = indices.shape[1]
        let gate = affineGatherMM(x, experts.gate, rhsIndices: indices, stream: stream)
        let up = affineGatherMM(x, experts.up, rhsIndices: indices, stream: stream)
        let activated = (qwen4SiLU(gate, stream: stream) * up)
            .reshaped([tokens * slots, experts.intermediate], stream: stream)
        return affineGatherMM(
            activated, experts.down,
            rhsIndices: indices.reshaped([tokens * slots, 1], stream: stream), stream: stream
        ).reshaped([tokens, slots, experts.hidden], stream: stream)
    }

    /// `sum over slots of weights[slot] * expert output`, `[T, D]` in `x`'s dtype.
    public static func routed(
        _ x: MLXArray, experts: ExpertStacks, indices: MLXArray, weights: MLXArray,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard weights.shape == indices.shape else {
            throw Qwen4Error.operatorInput(
                "routing weights \(weights.shape) do not match indices \(indices.shape)")
        }
        let outputs = try expertOutputs(x, experts: experts, indices: indices, stream: stream)
        return (outputs * expandedDimensions(weights, axis: -1, stream: stream))
            .sum(axis: 1, stream: stream).asType(x.dtype, stream: stream)
    }

    /// `sigmoid(shared_expert_gate(x)) * down(silu(gate(x)) * up(x))`, `[T, D]`.
    public static func shared(
        _ x: MLXArray, expert: SharedExpert, stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard x.ndim == 2, x.shape[1] == expert.gate.inFeatures else {
            throw Qwen4Error.operatorInput("shared expert: x \(x.shape)")
        }
        let gate: MLXArray
        let up: MLXArray
        if let merged = expert.mergedGateUp {
            let gu = affineMM(x, merged, stream: stream)
            let width = expert.gate.outFeatures
            gate = gu[0..., 0..<width]
            up = gu[0..., width...]
        } else {
            gate = affineMM(x, expert.gate, stream: stream)
            up = affineMM(x, expert.up, stream: stream)
        }
        let hidden = qwen4SiLU(gate, stream: stream) * up
        let output = affineMM(hidden, expert.down, stream: stream)
        return sigmoid(affineMM(x, expert.expertGate, stream: stream), stream: stream) * output
    }

    /// The whole block: route, apply the selected experts, add the shared
    /// expert. With a resident stack of every expert, `indices` are the ids.
    public static func forward(
        _ x: MLXArray,
        routerWeight: MLXArray,
        topK: Int,
        arithmetic: Qwen4RouterArithmetic,
        experts: ExpertStacks,
        sharedExpert: SharedExpert,
        stream: StreamOrDevice = .default
    ) throws -> (output: MLXArray, selection: Qwen4Router.Selection) {
        let selection = try Qwen4Router.select(
            hidden: x, routerWeight: routerWeight, topK: topK, arithmetic: arithmetic,
            stream: stream)
        let routedOutput = try Self.routed(
            x, experts: experts, indices: selection.indices, weights: selection.weights,
            stream: stream)
        let sharedOutput = try Self.shared(x, expert: sharedExpert, stream: stream)
        return (routedOutput + sharedOutput, selection)
    }
}

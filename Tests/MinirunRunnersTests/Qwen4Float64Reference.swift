import Foundation
import MLX
import MLXBridge

@testable import ModelAdapters

/// One decoder layer's stages in float64 on the CPU, written apart from
/// MLX's operators and from the native kernels, for the native check
/// (`docs/measurement-discipline.md`, "A bug or rounding", checks 1 and 2).
///
/// Every weight is dequantised exactly: the packed integers through MLX's
/// dequantisation with a unit scale and a zero bias (integers below 256,
/// exact in float32), then `q * scale + bias` in float64 from the BF16
/// scales and biases. Every product, sum, norm, sigmoid, softmax and
/// recurrence is float64, and none of the activation roundings the rule
/// carries (to BF16 between steps) is made: the reference is the rule's
/// arithmetic without rounding. RoPE takes the rule's own angles (float32
/// inverse frequencies times the position, `Qwen4SparseAttentionRotary`),
/// their cosine and sine widened.
///
/// MLX's quantised matrix product has no float64 kernel on any device, so
/// the matrices are made dense, one at a time, and dropped after use.
enum Qwen4Float64Reference {
    static func f64(_ a: MLXArray) -> MLXArray { a.asType(.float64) }

    /// A float64 vector (MLX's `[Double]` initialiser narrows to float32).
    static func vector(_ values: [Double]) -> MLXArray {
        values.withUnsafeBufferPointer { MLXArray($0, [values.count]) }
    }

    /// `[out, in]` (or the leading axes of a stack) in float64, exactly.
    static func dense(packed: MLXArray, scales: MLXArray, biases: MLXArray, groupSize: Int, bits: Int)
        -> MLXArray
    {
        let q = dequantized(
            packed, scales: MLXArray.ones(scales.shape, dtype: .float32),
            biases: MLXArray.zeros(biases.shape, dtype: .float32), groupSize: groupSize, bits: bits,
            dtype: .float32)
        let lead = Array(q.shape.dropLast())
        let width = q.shape[q.ndim - 1]
        let grouped = q.asType(.float64).reshaped(lead + [width / groupSize, groupSize])
        let w = grouped * expandedDimensions(f64(scales), axis: -1) + expandedDimensions(f64(biases), axis: -1)
        return w.reshaped(lead + [width])
    }

    static func dense(_ w: AffineWeights) -> MLXArray {
        dense(packed: w.packed, scales: w.scales, biases: w.biases, groupSize: w.groupSize, bits: w.bits)
    }

    /// `x @ W^T`, `x` `[T, in]` float64.
    static func mm(_ x: MLXArray, _ w: AffineWeights) -> MLXArray {
        let y = matmul(x, dense(w).transposed(1, 0))
        eval(y)
        return y
    }

    /// Expert `slot` of a stack, `x @ W[slot]^T`.
    static func mm(_ x: MLXArray, _ w: AffineWeights, slot: Int) -> MLXArray {
        let y = matmul(
            x,
            dense(
                packed: w.packed[slot], scales: w.scales[slot], biases: w.biases[slot], groupSize: w.groupSize,
                bits: w.bits
            ).transposed(1, 0))
        eval(y)
        return y
    }

    static func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

    /// RMSNorm over groups of `groupSize` (the whole last axis by default).
    static func rmsNorm(_ x: MLXArray, weight: MLXArray, offsetOne: Bool, groupSize: Int? = nil, eps: Float)
        -> MLXArray
    {
        let shape = x.shape
        let width = shape[shape.count - 1]
        let group = groupSize ?? width
        let y = x.reshaped(Array(shape.dropLast()) + [width / group, group])
        let normed = y * rsqrt(mean(y * y, axis: -1, keepDims: true) + MLXArray(float64: Double(eps)))
        let w = f64(weight).reshaped([width / group, group])
        return (normed * (offsetOne ? w + MLXArray(float64: 1) : w)).reshaped(shape)
    }

    // MARK: - Mixer and update

    /// The hyper-connection mixer of `x` `[1, S*D]`: the branch input
    /// `[1, D]` and the inject weights `[1, S]`.
    static func mix(_ x: MLXArray, weights: Qwen4GatedResidual.Weights, offsetOne: Bool, eps: Float)
        -> (mixed: MLXArray, inject: MLXArray)
    {
        let s = weights.streams
        let streams = MLXArray(float64: Double(s))
        let normed = rmsNorm(x, weight: weights.normWeight, offsetOne: offsetOne, groupSize: weights.hidden, eps: eps)
        let projected = mm(normed, weights.down)
        let low = weights.down.outFeatures == weights.lowRank ? projected : projected[0..., 0..<weights.lowRank]
        let mix = sigmoid(mm(silu(low / streams), weights.up)).reshaped([1, s, weights.hidden])
        let mixed = mean(mix * normed.reshaped([1, s, weights.hidden]), axis: 1)
        let logits: MLXArray
        switch weights.inject {
        case .separate(let matrix): logits = mm(normed, matrix)
        case .mergedIntoDown: logits = projected[0..., weights.lowRank...]
        case .none: logits = MLXArray.zeros([1, s], dtype: .float64)
        }
        let inject = sigmoid(logits / streams) * MLXArray(float64: 2)
        eval(mixed, inject)
        return (mixed, inject)
    }

    /// `H[s] + inject[s] * branch`.
    static func update(residual: MLXArray, branch: MLXArray, inject: MLXArray) -> MLXArray {
        let s = inject.shape[1]
        let out = residual + (expandedDimensions(branch, axis: 1) * expandedDimensions(inject, axis: 2))
            .reshaped([1, s * branch.shape[1]])
        eval(out)
        return out
    }

    // MARK: - Gated DeltaNet

    struct GatedDeltaNetStep {
        /// `[1, hidden]`, the branch.
        let output: MLXArray
        /// `[K-1, C]` and `[Hv, Dk, Dv]`.
        let convInputs: MLXArray
        let recurrent: MLXArray
    }

    /// One position from `conv` `[K-1, C]` and `recurrent` `[Hv, Dk, Dv]`,
    /// both float64.
    static func gatedDeltaNet(
        _ x: MLXArray, weights w: Qwen4GatedDeltaNet.Weights, geometry g: Qwen4GatedDeltaNet.Geometry,
        conv: MLXArray, recurrent: MLXArray
    ) -> GatedDeltaNetStep {
        let c = g.convChannels
        let v = g.valueDim
        let h = g.valueHeads
        let qkv: MLXArray
        let z: MLXArray
        let b: MLXArray
        let a: MLXArray
        if let merged = w.mergedInputProjection {
            let all = mm(x, merged)
            qkv = all[0..., 0..<c]
            z = all[0..., c..<(c + v)]
            b = all[0..., (c + v)..<(c + v + h)]
            a = all[0..., (c + v + h)...]
        } else {
            qkv = mm(x, w.inProjQKV)
            z = mm(x, w.inProjZ)
            b = mm(x, w.inProjB)
            a = mm(x, w.inProjA)
        }
        // Tap j multiplies window row j; the window is the K-1 cached rows
        // and the new one.
        let window = concatenated([conv, qkv], axis: 0)
        let taps = f64(w.conv.reshaped([c, g.convKernel]))
        var taken = window[0..<1] * taps[0..., 0]
        for tap in 1..<g.convKernel {
            taken = taken + window[tap..<(tap + 1)] * taps[0..., tap]
        }
        let convolved = silu(taken).reshaped([c])
        let q = convolved[0..<g.keyDim].reshaped([g.keyHeads, g.keyHeadDim])
        let k = convolved[g.keyDim..<(2 * g.keyDim)].reshaped([g.keyHeads, g.keyHeadDim])
        let values = convolved[(2 * g.keyDim)...].reshaped([h, g.valueHeadDim])
        let factor = g.valueHeadsPerKeyHead
        let rq = factor > 1 ? repeated(q, count: factor, axis: 0) : q
        let rk = factor > 1 ? repeated(k, count: factor, axis: 0) : k
        let l2 = MLXArray(float64: Double(Qwen4GatedDeltaNet.l2Epsilon))
        let queries = rq * rsqrt(sum(rq * rq, axis: -1, keepDims: true) + l2) / MLXArray(float64: Double(g.keyHeadDim).squareRoot())
        let keys = rk * rsqrt(sum(rk * rk, axis: -1, keepDims: true) + l2)
        let beta = sigmoid(b.reshaped([h]))
        let biased = a.reshaped([h]) + f64(w.dtBias)
        let softplus = maximum(biased, MLXArray(float64: 0)) + log1p(exp(-abs(biased)))
        let decay = exp(-exp(f64(w.aLog)) * softplus)
        let decayed = recurrent * decay.reshaped([h, 1, 1])
        let memory = matmul(expandedDimensions(keys, axis: 1), decayed).squeezed(axis: 1)
        let delta = (values - memory) * expandedDimensions(beta, axis: -1)
        let updated = decayed + expandedDimensions(keys, axis: -1) * expandedDimensions(delta, axis: 1)
        let core = matmul(expandedDimensions(queries, axis: 1), updated).squeezed(axis: 1)  // [Hv, Dv]
        let normalised = core * rsqrt(mean(core * core, axis: -1, keepDims: true) + MLXArray(float64: Double(g.eps)))
        let gated = f64(w.normWeight) * normalised * sigmoid(z.reshaped([h, g.valueHeadDim]))
        let output = mm(gated.reshaped([1, v]), w.outProj)
        let kept = window[1..<g.convKernel]
        eval(output, kept, updated)
        return GatedDeltaNetStep(output: output, convInputs: kept, recurrent: updated)
    }

    // MARK: - Sparse attention

    struct SparseAttentionStep {
        let output: MLXArray
        /// `[kv_heads, head_dim]` each; `[indexer_head_dim]`.
        let key: MLXArray
        let value: MLXArray
        let rawKey: MLXArray
    }

    /// The dense attention of a position below the first selecting one,
    /// over `earlierKeys` and `earlierValues` `[position, kv, d]` float64 and
    /// the position's own key and value.
    static func sparseAttention(
        _ x: MLXArray, position: Int, earlierKeys: MLXArray?, earlierValues: MLXArray?,
        weights w: Qwen4SparseAttentionWeights, geometry g: Qwen4SparseAttentionGeometry
    ) -> SparseAttentionStep {
        let d = g.headDimension
        let kv = g.keyValueHeads
        let qgRaw: MLXArray
        let kRaw: MLXArray
        let vRaw: MLXArray
        let index: MLXArray
        if let merged = w.mergedInputProjection {
            let all = mm(x, merged)
            let qgDim = g.heads * 2 * d
            let kvDim = kv * d
            qgRaw = all[0..., 0..<qgDim]
            kRaw = all[0..., qgDim..<(qgDim + kvDim)]
            vRaw = all[0..., (qgDim + kvDim)..<(qgDim + 2 * kvDim)]
            index = all[0..., (qgDim + 2 * kvDim)...]
        } else {
            qgRaw = mm(x, w.queryAndGate)
            kRaw = mm(x, w.key)
            vRaw = mm(x, w.value)
            index = mm(x, w.indexerProjection)
        }
        let offsetOne = g.normConvention == .offsetOne
        let table = Qwen4SparseAttentionRotary(geometry: g).table([position])
        let half = g.rotaryDimension / 2
        let cosines = vector(table.cosines.map(Double.init))
        let sines = vector(table.sines.map(Double.init))
        func rope(_ y: MLXArray) -> MLXArray {
            let first = y[.ellipsis, 0..<half]
            let second = y[.ellipsis, half..<g.rotaryDimension]
            var parts = [first * cosines - second * sines, second * cosines + first * sines]
            if y.shape[y.ndim - 1] > g.rotaryDimension { parts.append(y[.ellipsis, g.rotaryDimension...]) }
            return concatenated(parts, axis: -1)
        }
        let qg = qgRaw.reshaped([g.heads, 2 * d])
        let queries = rope(rmsNorm(qg[0..., 0..<d], weight: w.queryNorm, offsetOne: offsetOne, eps: g.normEpsilon))
        let gate = qg[0..., d...].reshaped([1, g.heads * d])
        let key = rope(rmsNorm(kRaw.reshaped([kv, d]), weight: w.keyNorm, offsetOne: offsetOne, eps: g.normEpsilon))
        let value = vRaw.reshaped([kv, d])
        let rawKey = index[0..., (g.indexerHeads * g.indexerHeadDimension)...].reshaped([g.indexerHeadDimension])
        let keys = earlierKeys.map { concatenated([$0, expandedDimensions(key, axis: 0)], axis: 0) }
            ?? expandedDimensions(key, axis: 0)
        let values = earlierValues.map { concatenated([$0, expandedDimensions(value, axis: 0)], axis: 0) }
            ?? expandedDimensions(value, axis: 0)
        let perKV = g.heads / kv
        let q = queries.reshaped([kv, perKV, d])
        let scores = matmul(q, keys.transposed(1, 2, 0)) * MLXArray(float64: Double(g.softmaxScale))
        let probabilities = softmax(scores, axis: -1, precise: true)
        let o = matmul(probabilities, values.transposed(1, 0, 2)).reshaped([1, g.heads * d])
        let output = mm(o * sigmoid(gate), w.output)
        eval(output, key, value, rawKey)
        return SparseAttentionStep(output: output, key: key, value: value, rawKey: rawKey)
    }

    // MARK: - Router and experts

    struct Routing {
        /// Every expert's logit, float64.
        let logits: [Double]
        /// The top `k` by descending logit, ties to the lower id, and their
        /// renormalised softmax weights.
        let ids: [Int]
        let weights: [Double]
    }

    static func route(_ x: MLXArray, router: MLXArray, topK: Int) -> Routing {
        let l = matmul(x, f64(router).transposed(1, 0)).reshaped([-1])
        let logits = l.asArray(Double.self)
        let top = logits.max() ?? 0
        let exps = logits.map { Foundation.exp($0 - top) }
        let total = exps.reduce(0, +)
        let order = logits.indices.sorted { logits[$0] > logits[$1] || (logits[$0] == logits[$1] && $0 < $1) }
        let ids = Array(order.prefix(topK))
        let chosen = ids.map { exps[$0] / total }
        let sum = chosen.reduce(0, +)
        return Routing(logits: logits, ids: ids, weights: chosen.map { $0 / sum })
    }

    /// The MLP half: the routed experts at `slots` of `stacks` (in the
    /// routing's order) and the shared expert, then the update.
    static func mlpHalf(
        mixed x: MLXArray, residual: MLXArray, inject: MLXArray, routing: Routing,
        stacks: Qwen4MoE.ExpertStacks, slots: [Int], shared: Qwen4MoE.SharedExpert
    ) -> MLXArray {
        var routed = MLXArray.zeros([1, x.shape[1]], dtype: .float64)
        for (slot, weight) in zip(slots, routing.weights) {
            let act = silu(mm(x, stacks.gate, slot: slot)) * mm(x, stacks.up, slot: slot)
            routed = routed + MLXArray(float64: weight) * mm(act, stacks.down, slot: slot)
            eval(routed)
        }
        let gate: MLXArray
        let up: MLXArray
        if let merged = shared.mergedGateUp {
            let gu = mm(x, merged)
            let width = shared.gate.outFeatures
            gate = gu[0..., 0..<width]
            up = gu[0..., width...]
        } else {
            gate = mm(x, shared.gate)
            up = mm(x, shared.up)
        }
        let sharedOut = sigmoid(mm(x, shared.expertGate)) * mm(silu(gate) * up, shared.down)
        return update(residual: residual, branch: routed + sharedOut, inject: inject)
    }
}

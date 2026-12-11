import Foundation
import MLX
import MLXBridge

extension Qwen4GatedDeltaNet {

    /// The result of a pass.
    public struct Output {
        /// `[T, hidden]` in the activation dtype.
        public let output: MLXArray
        /// The state after the last position.
        public let state: State
        /// The state after each position, oldest first, when the pass kept
        /// them (always for ``Qwen4GatedDeltaNet/verify(_:weights:geometry:state:)``);
        /// otherwise empty. `positionStates.last` is `state`.
        public let positionStates: [State]
    }

    /// The l2 norm's epsilon: `l2norm(x, dim=-1, eps=1e-6)` at both call
    /// sites (modeling lines 416-417), not the configuration's
    /// `rms_norm_eps`, although the two are equal here.
    public static let l2Epsilon: Float = 1e-6

    /// Positions the sequential rule runs between evaluations in a pass of
    /// more than this many: the outputs and the state so far are evaluated,
    /// so at most this many positions' state-sized intermediates (the
    /// decayed state, the update's outer product and the updated state,
    /// `valueHeads x keyHeadDim x valueHeadDim x 4` B each, 2 MiB at the
    /// released geometry) are alive at once. Without it every position's
    /// updated state stayed alive until the pass's output was evaluated: an
    /// output row is a product with that position's state, and the runner
    /// evaluates the final state first. That held `T x 2 MiB` a layer, 6.3 GB
    /// for a prompt of 3,018 tokens. Evaluation changes no value.
    public static let evaluationChunk = 16

    // MARK: - Entry points

    /// Prefill: `T` positions, each projection one product over all rows.
    ///
    /// - Parameters:
    ///   - x: `[T, hidden]`, the branch input (the gated residual's mixed
    ///     stream), float32, BF16 or float16. Its dtype is the activation dtype.
    ///   - state: where the sequence stands; `nil` is the zero state.
    ///   - keepPositionStates: also return the state after every position.
    ///     Costs ``MemoryTerms/keptBytes`` per position until released.
    public static func prefill(
        _ x: MLXArray, weights: Weights, geometry: Geometry, state: State? = nil,
        keepPositionStates: Bool = false
    ) throws -> Output {
        try forward(
            x, weights: weights, geometry: geometry, state: state,
            keptPositionStates: keepPositionStates ? x.shape.first ?? 0 : 0)
    }

    /// Prefill that keeps the state after each of its last `count` positions
    /// only, oldest first: what a runner with a rollback window of `count`
    /// needs, at `count` states rather than `T`. The arithmetic is the same
    /// pass as ``prefill(_:weights:geometry:state:keepPositionStates:)``.
    public static func prefill(
        _ x: MLXArray, weights: Weights, geometry: Geometry, state: State? = nil,
        keepingLastPositionStates count: Int
    ) throws -> Output {
        guard count >= 0 else {
            throw Qwen4GatedDeltaNetError.input("cannot keep \(count) position states")
        }
        return try forward(
            x, weights: weights, geometry: geometry, state: state, keptPositionStates: count)
    }

    /// One position. `x` is `[1, hidden]` or `[hidden]`; the output is
    /// `[1, hidden]`.
    public static func decode(
        _ x: MLXArray, weights: Weights, geometry: Geometry, state: State
    ) throws -> (output: MLXArray, state: State) {
        let row = x.ndim == 1 ? x.reshaped([1, x.shape[0]]) : x
        guard row.ndim == 2, row.shape[0] == 1 else {
            throw Qwen4GatedDeltaNetError.input(
                "decode takes one position, [1, hidden] or [hidden]; got \(x.shape)")
        }
        let result = try forward(
            row, weights: weights, geometry: geometry, state: state, keptPositionStates: 0)
        return (result.output, result.state)
    }

    /// The pass an MTP verification submits: `K` positions continuing from
    /// `state`, each computed exactly as ``decode(_:weights:geometry:state:)``
    /// computes it, row by row, so every output and every state is bit for
    /// bit the one a decode loop over the same rows gives (design section
    /// 7.3). Returns the state after each position; rolling back after `a`
    /// accepted drafts is taking `positionStates[a]`.
    public static func verify(
        _ x: MLXArray, weights: Weights, geometry: Geometry, state: State
    ) throws -> Output {
        guard x.ndim == 2, x.shape[0] >= 1 else {
            throw Qwen4GatedDeltaNetError.input(
                "verify takes [K, hidden] with K at least 1; got \(x.shape)")
        }
        var current = state
        var outputs: [MLXArray] = []
        var states: [State] = []
        outputs.reserveCapacity(x.shape[0])
        states.reserveCapacity(x.shape[0])
        for position in 0..<x.shape[0] {
            let step = try decode(
                x[position..<(position + 1)], weights: weights, geometry: geometry,
                state: current)
            outputs.append(step.output)
            states.append(step.state)
            current = step.state
        }
        return Output(
            output: concatenated(outputs, axis: 0), state: current, positionStates: states)
    }

    // MARK: - The pass

    /// - Parameter evaluationChunk: positions between evaluations; a test
    ///   passes `Int.max` to see the rule left lazy.
    static func forward(
        _ x: MLXArray, weights: Weights, geometry g: Geometry, state: State?,
        keptPositionStates: Int, evaluationChunk: Int = Qwen4GatedDeltaNet.evaluationChunk
    ) throws -> Output {
        try g.validate()
        guard x.ndim == 2, x.shape[0] >= 1, x.shape[1] == g.hidden else {
            throw Qwen4GatedDeltaNetError.input(
                "x must be [T, \(g.hidden)] with T at least 1; got \(x.shape)")
        }
        let dtype = x.dtype
        guard isFloatingPoint(dtype) else {
            throw Qwen4GatedDeltaNetError.input("x must be floating point, got \(dtype)")
        }
        let start = state ?? State.zero(geometry: g, dtype: dtype)
        try start.validate(geometry: g, dtype: dtype)
        let tokens = x.shape[0]
        // The states of positions `firstKept ..< tokens` are returned.
        let firstKept = tokens - Swift.min(tokens, keptPositionStates)

        // Projections, modeling lines 526-533, in the activation dtype.
        let qkv: MLXArray
        let z: MLXArray
        let b: MLXArray
        let a: MLXArray
        if let merged = weights.mergedInputProjection {
            let all = affineMM(x, merged).asType(dtype)
            let c = g.convChannels
            let v = g.valueDim
            let h = g.valueHeads
            qkv = all[0..., 0..<c]
            z = all[0..., c..<(c + v)]
            b = all[0..., (c + v)..<(c + v + h)]
            a = all[0..., (c + v + h)...]
        } else {
            qkv = affineMM(x, weights.inProjQKV).asType(dtype)
            z = affineMM(x, weights.inProjZ).asType(dtype)
            b = affineMM(x, weights.inProjB).asType(dtype)
            a = affineMM(x, weights.inProjA).asType(dtype)
        }

        // Convolution over the cached inputs and the new rows.
        let window = concatenated([start.convInputs, qkv], axis: 0)
        let convolved = convolution(window, weight: weights.conv, tokens: tokens, dtype: dtype)

        // Heads, lines 545-557, widened to float32 as the rule does (410-413).
        let queries: MLXArray
        let keys: MLXArray
        let v: MLXArray
        if let prepared = Qwen4MetalKernels.gdnPrepareQKV(
            convolved: convolved, eps: l2Epsilon, keyHeads: g.keyHeads,
            valueHeads: g.valueHeads, keyHeadDim: g.keyHeadDim, valueHeadDim: g.valueHeadDim)
        {
            queries = prepared.queries
            keys = prepared.keys
            v = prepared.values
        } else {
            let wide = convolved.asType(.float32)
            let q = wide[0..., 0..<g.keyDim].reshaped([tokens, g.keyHeads, g.keyHeadDim])
            let k = wide[0..., g.keyDim..<(2 * g.keyDim)]
                .reshaped([tokens, g.keyHeads, g.keyHeadDim])
            v = wide[0..., (2 * g.keyDim)...].reshaped([tokens, g.valueHeads, g.valueHeadDim])
            (queries, keys) = normalisedQueriesAndKeys(q: q, k: k, geometry: g)
        }

        let beta: MLXArray
        let decay: MLXArray
        if let fusedGates = Qwen4MetalKernels.gdnGates(
            b: b, a: a, aLog: weights.aLog, dtBias: weights.dtBias, dtype: dtype,
            expDecay: true)
        {
            beta = fusedGates.beta
            decay = fusedGates.decayOrLogDecay
        } else {
            let pair = gates(b: b, a: a, weights: weights, dtype: dtype)
            beta = pair.beta
            decay = exp(pair.logDecay)
        }

        // The sequential rule, lines 432-443. On Metal GPU, run the fused
        // register-resident recurrence over the unkept prefix (or whole pass)
        // in one dispatch so state[Hv, Dk, Dv] is loaded and stored once.
        var recurrent = start.recurrent
        var recurrentStates: [MLXArray] = []
        let coreFloat32: MLXArray
        if firstKept == tokens,
            let fused = Qwen4MetalKernels.gdnRecurrence(
                state: recurrent, queries: queries, keys: keys, values: v,
                decay: decay, beta: beta)
        {
            recurrent = fused.state
            coreFloat32 = fused.outputs
        } else if firstKept > 0 && firstKept < tokens,
            let prefix = Qwen4MetalKernels.gdnRecurrence(
                state: recurrent, queries: queries[0..<firstKept], keys: keys[0..<firstKept],
                values: v[0..<firstKept], decay: decay[0..<firstKept], beta: beta[0..<firstKept])
        {
            recurrent = prefix.state
            var tailOutputs: [MLXArray] = [prefix.outputs]
            tailOutputs.reserveCapacity(1 + tokens - firstKept)
            recurrentStates.reserveCapacity(tokens - firstKept)
            for position in firstKept..<tokens {
                let step = deltaRuleStep(
                    state: recurrent, query: queries[position], key: keys[position],
                    value: v[position], decay: decay[position], beta: beta[position])
                recurrent = step.state
                recurrentStates.append(recurrent)
                tailOutputs.append(expandedDimensions(step.output, axis: 0))
            }
            coreFloat32 = concatenated(tailOutputs, axis: 0)
        } else {
            var outputs: [MLXArray] = []
            outputs.reserveCapacity(tokens)
            var evaluatedThrough = 0
            for position in 0..<tokens {
                let step = deltaRuleStep(
                    state: recurrent, query: queries[position], key: keys[position],
                    value: v[position], decay: decay[position], beta: beta[position])
                recurrent = step.state
                outputs.append(step.output)
                if position >= firstKept { recurrentStates.append(recurrent) }
                if tokens > evaluationChunk, (position + 1).isMultiple(of: evaluationChunk) {
                    eval([recurrent] + outputs[evaluatedThrough...])
                    evaluatedThrough = position + 1
                }
            }
            coreFloat32 = stacked(outputs, axis: 0)
        }

        // Line 448: the rule's output in the activation dtype, fused directly
        // into the gated RMSNorm when on Metal GPU.
        let gateZ = z.reshaped([tokens, g.valueHeads, g.valueHeadDim])
        let normed: MLXArray
        if let fusedNorm = Qwen4MetalKernels.gdnGatedRMSNorm(
            x: coreFloat32, gate: gateZ, weight: weights.normWeight, eps: g.eps, dtype: dtype)
        {
            normed = fusedNorm
        } else {
            normed = gatedNorm(
                coreFloat32.asType(dtype), gate: gateZ,
                weight: weights.normWeight, eps: g.eps, dtype: dtype)
        }
        let output = affineMM(normed.reshaped([tokens, g.valueDim]), weights.outProj)

        let kept = g.convKernel - 1
        let finalState = State(
            convInputs: contiguous(window[tokens..<(tokens + kept)]),
            recurrent: recurrent, positions: start.positions + tokens)
        var positionStates: [State] = []
        positionStates.reserveCapacity(tokens - firstKept)
        for position in firstKept..<tokens {
            positionStates.append(
                State(
                    convInputs: contiguous(window[(position + 1)..<(position + 1 + kept)]),
                    recurrent: recurrentStates[position - firstKept],
                    positions: start.positions + position + 1))
        }
        return Output(output: output, state: finalState, positionStates: positionStates)
    }

    // MARK: - Pieces

    /// `causal_conv1d_fn` / `causal_conv1d_update` (lines 135-177), then
    /// SiLU: `out[t, c] = sum_j w[c, j] * in[t - (K-1) + j, c]` over a
    /// window whose first `K - 1` rows are the cached inputs.
    ///
    /// The sum is float32 in ascending tap order, the same expression at any
    /// `T`, so a prefill row and a decode step add the same four products in
    /// the same order. Transformers computes the convolution in the weight's
    /// dtype and applies SiLU to that result (line 146 or 168, then 150-152);
    /// here the float32 sum is rounded to the activation dtype first, then
    /// SiLU, then rounded again, which is the same at float32.
    static func convolution(
        _ window: MLXArray, weight: MLXArray, tokens: Int, dtype: DType
    ) -> MLXArray {
        if let fused = Qwen4MetalKernels.gdnCausalConvSiLU(
            window: window, weight: weight, tokens: tokens, dtype: dtype)
        {
            return fused
        }
        return convolutionReference(window, weight: weight, tokens: tokens, dtype: dtype)
    }

    static func convolutionReference(
        _ window: MLXArray, weight: MLXArray, tokens: Int, dtype: DType
    ) -> MLXArray {
        let kernel = weight.shape[1]
        let wide = window.asType(.float32)
        let taps = weight.asType(.float32)
        var sum = wide[0..<tokens] * taps[0..., 0]
        for tap in 1..<kernel {
            sum = sum + wide[tap..<(tap + tokens)] * taps[0..., tap]
        }
        let rounded = sum.asType(dtype).asType(.float32)
        return (rounded * sigmoid(rounded)).asType(dtype)
    }

    /// `beta = b.sigmoid()` in the activation dtype, then float32; and
    /// `g = -A_log.float().exp() * softplus(a.float() + dt_bias)`, lines
    /// 559-561. Returns `[T, valueHeads]` each, float32.
    ///
    /// mlx-lm and mlx-vlm add `a + dt_bias` and take the softplus in the
    /// activation dtype (`compute_g`, mlx-lm `layers/recurrent.py` 27-28);
    /// this follows transformers, which widens first.
    static func gates(
        b: MLXArray, a: MLXArray, weights: Weights, dtype: DType
    ) -> (beta: MLXArray, logDecay: MLXArray) {
        if let fused = Qwen4MetalKernels.gdnGates(
            b: b, a: a, aLog: weights.aLog, dtBias: weights.dtBias, dtype: dtype,
            expDecay: false)
        {
            return (fused.beta, fused.decayOrLogDecay)
        }
        return gatesReference(b: b, a: a, weights: weights, dtype: dtype)
    }

    static func gatesReference(
        b: MLXArray, a: MLXArray, weights: Weights, dtype: DType
    ) -> (beta: MLXArray, logDecay: MLXArray) {
        let beta = sigmoid(b.asType(.float32)).asType(dtype).asType(.float32)
        let biased = a.asType(.float32) + weights.dtBias.asType(.float32)
        let logDecay = -exp(weights.aLog.asType(.float32)) * K3Activation.softplus(biased)
        return (beta, logDecay)
    }

    /// `repeat_interleave` onto the value heads (lines 404-407), l2 norm
    /// with the epsilon inside the root (236-239, 415-417), and the query
    /// divided by `sqrt(Dk)` after it (420). Float32 throughout.
    static func normalisedQueriesAndKeys(
        q: MLXArray, k: MLXArray, geometry g: Geometry
    ) -> (MLXArray, MLXArray) {
        if let fused = Qwen4MetalKernels.gdnNormaliseQK(
            q: q, k: k, eps: l2Epsilon, valueHeads: g.valueHeads)
        {
            return fused
        }
        return normalisedQueriesAndKeysReference(q: q, k: k, geometry: g)
    }

    static func normalisedQueriesAndKeysReference(
        q: MLXArray, k: MLXArray, geometry g: Geometry
    ) -> (MLXArray, MLXArray) {
        let factor = g.valueHeadsPerKeyHead
        let repeatedQ = factor > 1 ? repeated(q, count: factor, axis: 1) : q
        let repeatedK = factor > 1 ? repeated(k, count: factor, axis: 1) : k
        let queries = K3Norm.l2(repeatedQ, eps: l2Epsilon)
            / MLXArray(Float(g.keyHeadDim).squareRoot())
        let keys = K3Norm.l2(repeatedK, eps: l2Epsilon)
        return (queries, keys)
    }

    /// One position of the gated delta rule for every value head.
    ///
    /// ```text
    /// S = S * exp(g_t)
    /// memory = k_t S                      [Hv, Dv]
    /// S = S + k_t (x) ((v_t - memory) * beta_t)
    /// o_t = q_t S                         (the state after the update)
    /// ```
    ///
    /// The two contractions over the key axis are batched matrix products
    /// (`[Hv, 1, Dk] x [Hv, Dk, Dv]`), so they allocate a row, not a second
    /// state-sized product as an elementwise multiply and sum would.
    ///
    /// - Parameters:
    ///   - state: `[Hv, Dk, Dv]` float32.
    ///   - query, key: `[Hv, Dk]`; value: `[Hv, Dv]`; decay, beta: `[Hv]`.
    static func deltaRuleStep(
        state: MLXArray, query: MLXArray, key: MLXArray, value: MLXArray, decay: MLXArray,
        beta: MLXArray
    ) -> (state: MLXArray, output: MLXArray) {
        if let fused = Qwen4MetalKernels.gdnRecurrence(
            state: state,
            queries: expandedDimensions(query, axis: 0),
            keys: expandedDimensions(key, axis: 0),
            values: expandedDimensions(value, axis: 0),
            decay: expandedDimensions(decay, axis: 0),
            beta: expandedDimensions(beta, axis: 0))
        {
            return (fused.state, fused.outputs.squeezed(axis: 0))
        }
        return deltaRuleStepReference(
            state: state, query: query, key: key, value: value, decay: decay, beta: beta)
    }

    static func deltaRuleStepReference(
        state: MLXArray, query: MLXArray, key: MLXArray, value: MLXArray, decay: MLXArray,
        beta: MLXArray
    ) -> (state: MLXArray, output: MLXArray) {
        let decayed = state * decay.reshaped([-1, 1, 1])
        let keyRow = expandedDimensions(key, axis: 1)  // [Hv, 1, Dk]
        let memory = matmul(keyRow, decayed).squeezed(axis: 1)  // [Hv, Dv]
        let delta = (value - memory) * expandedDimensions(beta, axis: -1)
        let updated =
            decayed + expandedDimensions(key, axis: -1) * expandedDimensions(delta, axis: 1)
        let output = matmul(expandedDimensions(query, axis: 1), updated).squeezed(axis: 1)
        return (updated, output)
    }

    /// `Qwen4MoeTextRMSNormGated` with the sigmoid gate (lines 111-120):
    /// normalise in float32, round to the activation dtype, multiply by the
    /// weight in that dtype, multiply by the float32 sigmoid of the gate, and
    /// round once more.
    ///
    /// - Parameters:
    ///   - x: `[T, Hv, Dv]` in the activation dtype.
    ///   - gate: `z`, `[T, Hv, Dv]`.
    static func gatedNorm(
        _ x: MLXArray, gate: MLXArray, weight: MLXArray, eps: Float, dtype: DType
    ) -> MLXArray {
        if let fused = Qwen4MetalKernels.gdnGatedRMSNorm(
            x: x, gate: gate, weight: weight, eps: eps, dtype: dtype)
        {
            return fused
        }
        return gatedNormReference(x, gate: gate, weight: weight, eps: eps, dtype: dtype)
    }

    static func gatedNormReference(
        _ x: MLXArray, gate: MLXArray, weight: MLXArray, eps: Float, dtype: DType
    ) -> MLXArray {
        let wide = x.asType(.float32)
        let normalised = wide * rsqrt(mean(wide * wide, axis: -1, keepDims: true) + eps)
        let scaled = weight.asType(dtype) * normalised.asType(dtype)
        return (scaled.asType(.float32) * sigmoid(gate.asType(.float32))).asType(dtype)
    }
}

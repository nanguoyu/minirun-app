import Foundation
import MLX
import MLXBridge

extension Qwen4GatedDeltaNet {

    /// What the rule needs to step one row again: the row's projected
    /// convolution input and the rule's inputs after the convolution, the
    /// gates and the norms (`docs/design/qwen4-mtp.md` section 4).
    public struct RowInputs {
        /// `[1, convDim]`, the row's `in_proj_qkv` output in the activation
        /// dtype: what the convolution state keeps.
        let qkv: MLXArray
        /// `[Hv, Dk]` float32.
        let query: MLXArray
        let key: MLXArray
        /// `[Hv, Dv]` float32.
        let value: MLXArray
        /// `[Hv]` float32.
        let decay: MLXArray
        let beta: MLXArray

        /// Bytes the five rule inputs and the row's convolution input hold.
        var bytes: Int {
            [qkv, query, key, value, decay, beta].reduce(0) { $0 + $1.nbytes }
        }
    }

    /// `K` positions of an MTP verify pass, with each row's rule inputs kept
    /// for ``replay(before:rows:keeping:geometry:)``.
    ///
    /// The arithmetic is ``forward(_:weights:geometry:state:keptPositionStates:evaluationChunk:)``'s
    /// for `K` rows, which is a decode step's for every row: the projections
    /// of `K` rows run MLX's vector kernel (`qmv`) row by row for `K` below
    /// its batch limit (6 or more on every Apple GPU), the convolution and
    /// the gates are elementwise, the norms reduce each row alone, and the
    /// rule steps one position after the other on the same inputs. A test
    /// holds every row bit for bit to the decode loop's
    /// (`Qwen4VerifyPassTests`).
    static func verifyRows(
        _ x: MLXArray, weights: Weights, geometry g: Geometry, state: State?
    ) throws -> (output: MLXArray, state: State, rows: [RowInputs]) {
        try g.validate()
        guard x.ndim == 2, x.shape[0] >= 1, x.shape[1] == g.hidden else {
            throw Qwen4GatedDeltaNetError.input(
                "a verify pass takes [K, \(g.hidden)] with K at least 1; got \(x.shape)")
        }
        let dtype = x.dtype
        let start = state ?? State.zero(geometry: g, dtype: dtype)
        try start.validate(geometry: g, dtype: dtype)
        let tokens = x.shape[0]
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
        let window = concatenated([start.convInputs, qkv], axis: 0)
        let convolved = convolution(window, weight: weights.conv, tokens: tokens, dtype: dtype)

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

        var rows: [RowInputs] = []
        rows.reserveCapacity(tokens)
        for position in 0..<tokens {
            rows.append(
                RowInputs(
                    qkv: qkv[position..<(position + 1)], query: queries[position],
                    key: keys[position], value: v[position], decay: decay[position],
                    beta: beta[position]))
        }

        let recurrent: MLXArray
        let coreFloat32: MLXArray
        if let fused = Qwen4MetalKernels.gdnRecurrence(
            state: start.recurrent, queries: queries, keys: keys, values: v,
            decay: decay, beta: beta)
        {
            recurrent = fused.state
            coreFloat32 = fused.outputs
        } else {
            var current = start.recurrent
            var outputs: [MLXArray] = []
            outputs.reserveCapacity(tokens)
            for row in rows {
                let step = deltaRuleStep(
                    state: current, query: row.query, key: row.key, value: row.value,
                    decay: row.decay, beta: row.beta)
                current = step.state
                outputs.append(step.output)
            }
            recurrent = current
            coreFloat32 = stacked(outputs, axis: 0)
        }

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
        return (output, finalState, rows)
    }

    /// The state after the first `count` rows of a verify pass that started
    /// from `before`: the same rule steps on the same inputs in the same
    /// order, so the state that pass computed after that row, bit for bit,
    /// without the pass having kept it. The convolution state is the window
    /// ending at that row, as a decode step keeps it.
    static func replay(
        before: State, rows: [RowInputs], keeping count: Int, geometry g: Geometry
    ) -> State {
        precondition(count >= 1 && count <= rows.count)
        let slice = Array(rows[0..<count])
        let recurrent: MLXArray
        let replayQueries = count == 1
            ? expandedDimensions(slice[0].query, axis: 0)
            : stacked(slice.map(\.query), axis: 0)
        let replayKeys = count == 1
            ? expandedDimensions(slice[0].key, axis: 0)
            : stacked(slice.map(\.key), axis: 0)
        let replayValues = count == 1
            ? expandedDimensions(slice[0].value, axis: 0)
            : stacked(slice.map(\.value), axis: 0)
        let replayDecay = count == 1
            ? expandedDimensions(slice[0].decay, axis: 0)
            : stacked(slice.map(\.decay), axis: 0)
        let replayBeta = count == 1
            ? expandedDimensions(slice[0].beta, axis: 0)
            : stacked(slice.map(\.beta), axis: 0)
        if let fused = Qwen4MetalKernels.gdnRecurrence(
            state: before.recurrent, queries: replayQueries, keys: replayKeys,
            values: replayValues, decay: replayDecay, beta: replayBeta)
        {
            recurrent = fused.state
        } else {
            var current = before.recurrent
            for row in slice {
                current = deltaRuleStep(
                    state: current, query: row.query, key: row.key, value: row.value,
                    decay: row.decay, beta: row.beta
                ).state
            }
            recurrent = current
        }
        let kept = g.convKernel - 1
        let window = concatenated([before.convInputs] + slice.map(\.qkv), axis: 0)
        return State(
            convInputs: contiguous(window[count..<(count + kept)]), recurrent: recurrent,
            positions: before.positions + count)
    }
}

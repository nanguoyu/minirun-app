import Foundation
import MLX
import MLXBridge

/// Whether the activation is rounded the way the reference's `linear()` rounds
/// it before a quantized GEMM.
///
/// This is not a tuning knob; it is a statement about which of two arithmetics
/// is being computed, and the two differ by percent, not by ulps.
///
/// `inference/model.py`'s `linear()` quantizes the *left* operand of every FP4
/// and FP8 GEMM to E4M3 in blocks of 32 with a power-of-two scale before
/// multiplying — `act_quant(x, fp8_block_size=32, scale_fmt="ue8m0")`. E4M3
/// carries three mantissa bits, so each element is rounded to about 6%, and a
/// dot product of random-sign terms keeps that relative error rather than
/// averaging it away: the fixture measures the whole MoE output moving by 5% to
/// 10% between the two settings. So a port that skips the rounding is not
/// "slightly more accurate", it is computing a different function, and any
/// digest gate has to say which one it took.
public enum DeepSeekV41ExpertActivation: Sendable, Equatable {
    /// What the reference does: E4M3 round trip in blocks of 32 on every GEMM's
    /// left operand.
    case referenceFP8
    /// No activation rounding. The dequantized weights, multiplied in float32.
    /// The arithmetic V4's expert path computes, kept so Phase 3 can hold the
    /// two against one reference digest and say which the checkpoint wants.
    case exact

    /// `act_quant`'s block size, and also the weights' scale-block width.
    public static let blockSize = 32

    func applied(
        _ input: MLXArray, diagnostics: DeepSeekV4Diagnostics,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        switch self {
        case .exact:
            return input
        case .referenceFP8:
            // The accounting is *not* handed down to the reference, and that is
            // the point: `quantizeDequantize` would charge its host round trip
            // to `activationScaleSyncSeconds`, a pass-level term, while this
            // call is inside `expertPhaseSeconds`. The same seconds under two
            // names is what `isAccountingBalanced` refuses. So the round trip —
            // including the sync it blocks on — is bracketed here instead.
            return try measuringPhase(
                phaseAccounting,
                excludingGPUBoundaryFrom: phaseAccounting?
                    .recordExpertActivationRound(nanoseconds:)
            ) {
                try DeepSeekV41FP8Linear.quantizeDequantizeActivation(
                    input, stream: stream, diagnostics: diagnostics)
            }
        }
    }
}

/// DeepSeek V4.1's routed-expert arithmetic, from `Expert.forward`.
///
/// ```python
/// gate = self.w1(x).float()
/// up   = self.w3(x).float()
/// if self.swiglu_limit > 0:
///     up   = torch.clamp(up, min=-limit, max=limit)   # both sides
///     gate = torch.clamp(gate, max=limit)             # from above only
/// x = F.silu(gate) * up
/// if weights is not None: x = weights * x             # routing weight, before w2
/// return self.w2(x.to(dtype))                         # input dtype, then w2
/// ```
///
/// Three things it is easy to get wrong, all of which produce finite numbers of
/// the right shape:
///
/// - the clamps are **not symmetric**. The gate branch is clamped from above
///   only, because `silu` is bounded below anyway and training only ever needed
///   the top. A port that clamped both would differ exactly where the fixture
///   says the clamp bites, which is 15% of gate elements and 31% of up ones.
/// - the routing weight is applied **between the SwiGLU and `w2`**, not after
///   `w2`. The two agree because `w2` is linear — until the operand of `w2` is
///   rounded, at which point the weight decides which values survive E4M3.
/// - `x.to(dtype)` casts back to the *input's* dtype before `w2`. On a bf16
///   decode that is a real rounding; this port carries it explicitly rather
///   than staying in float32 by accident.
///
/// The whole is the same shape as ``DeepSeekV4RoutedExperts/forward(_:layer:expertIDs:routingWeights:swiGLULimit:backend:)``
/// with the expert stack now coming from half-tiles.
public enum DeepSeekV41RoutedExperts {

    /// `out[t, :] = sum_j weights[t, j] * expert(ids[t][j])(x[t, :])`.
    ///
    /// A one-token pass (decode) stacks that token's own routed set, which is
    /// also how `MoE.forward` is written. A multi-token pass walks the block's
    /// experts instead, as ``DeepSeekV41ExpertSchedule`` describes, unless the
    /// caller asks for the token-major loop.
    public static func forward(
        _ input: MLXArray,
        expertIDs: [[Int]],
        routingWeights: MLXArray,
        swiGLULimit: Float,
        source: DeepSeekV41RoutedExpertSource,
        activation: DeepSeekV41ExpertActivation = .referenceFP8,
        boundsLiveOperands: Bool = false,
        schedule: DeepSeekV41ExpertSchedule = .expertMajor,
        diagnostics: DeepSeekV4Diagnostics = .validating,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        let perExpert = try perExpertOutputs(
            input, expertIDs: expertIDs, routingWeights: routingWeights,
            swiGLULimit: swiGLULimit, source: source, activation: activation,
            boundsLiveOperands: boundsLiveOperands, schedule: schedule,
            diagnostics: diagnostics, phaseAccounting: phaseAccounting, stream: stream)
        // `MoE.forward` accumulates into a float32 zero tensor; summing the
        // slots is the same arithmetic with the same dtype and one fewer
        // temporary.
        return sum(perExpert, axis: 1, stream: stream)
    }

    /// Every routed expert's weighted contribution, `[tokens, slots, dim]`.
    ///
    /// Exposed because a slot's own output is what a disagreement is localised
    /// to, and because the fixture states them one by one.
    public static func perExpertOutputs(
        _ input: MLXArray,
        expertIDs: [[Int]],
        routingWeights: MLXArray,
        swiGLULimit: Float,
        source: DeepSeekV41RoutedExpertSource,
        activation: DeepSeekV41ExpertActivation = .referenceFP8,
        /// Evaluate each token's contribution before building the next one's
        /// operands.
        ///
        /// Off, this loop's operands are all alive at once. `stack` materializes
        /// three arrays a token — `expertsPerToken` half-tiles each — and the
        /// lazy graph that consumes them is not evaluated until the *next*
        /// block's router calls `MLX.eval`, so an N-token prefill holds
        /// `3 x N x expertsPerToken` half-tiles of one block simultaneously. At
        /// the published geometry that is 112,803,840 B a token: 1.24 GB over
        /// the eleven-token arm phase 3 measured its floor on, and 57.8 GB at
        /// the 512-token product prompt limit the same floor claims to cover.
        ///
        /// On, the peak is one token's three operands whatever the prompt
        /// length. It costs one GPU synchronisation a token but the last and
        /// changes no arithmetic: `eval` forces the computation the
        /// concatenation would force anyway, in the same order. The last
        /// token's products are submitted with `asyncEval` instead, since
        /// nothing in this call is built after them; so a one-token decode
        /// waits nowhere in this loop.
        ///
        /// Token-major only. The expert-major walk always evaluates one run
        /// before it builds the next run's operands, because without that its
        /// live set would be every expert the block touched.
        boundsLiveOperands: Bool = false,
        /// How a multi-token pass walks the block. A one-token pass is
        /// token-major whatever this says.
        schedule: DeepSeekV41ExpertSchedule = .expertMajor,
        diagnostics: DeepSeekV4Diagnostics = .validating,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        try perExpertOutputs(
            input, expertIDs: expertIDs, routingWeights: routingWeights,
            swiGLULimit: swiGLULimit, source: source, activation: activation,
            preRoundedInput: nil, boundsLiveOperands: boundsLiveOperands,
            schedule: schedule, diagnostics: diagnostics,
            phaseAccounting: phaseAccounting, stream: stream)
    }

    static func perExpertOutputs(
        _ input: MLXArray,
        expertIDs: [[Int]],
        routingWeights: MLXArray,
        swiGLULimit: Float,
        source: DeepSeekV41RoutedExpertSource,
        activation: DeepSeekV41ExpertActivation,
        preRoundedInput: MLXArray?,
        boundsLiveOperands: Bool,
        schedule: DeepSeekV41ExpertSchedule,
        diagnostics: DeepSeekV4Diagnostics,
        phaseAccounting: DeepSeekV4PhaseAccounting?,
        stream: StreamOrDevice
    ) throws -> MLXArray {
        guard input.ndim == 2, input.shape[0] > 0, input.shape[1] > 0 else {
            throw DeepSeekV41Error.experts(
                "routed experts: input must be a non-empty [tokens, dim] matrix, got "
                    + "\(input.shape)")
        }
        let tokens = input.shape[0]
        guard expertIDs.count == tokens, let slots = expertIDs.first?.count, slots > 0,
            expertIDs.allSatisfy({ $0.count == slots })
        else {
            throw DeepSeekV41Error.experts(
                "routed experts: expert ids must be a rectangular row per input token")
        }
        guard routingWeights.shape == [tokens, slots] else {
            throw DeepSeekV41Error.experts(
                "routed experts: routing weights must be [\(tokens), \(slots)], got "
                    + "\(routingWeights.shape)")
        }
        guard swiGLULimit.isFinite, swiGLULimit >= 0 else {
            throw DeepSeekV41Error.experts(
                "routed experts: SwiGLU limit must be finite and nonnegative")
        }

        let dtype = input.dtype
        let weights = routingWeights.asType(.float32)
        if tokens > 1, schedule == .expertMajor {
            return try expertMajorOutputs(
                input, expertIDs: expertIDs, weights: weights, slots: slots,
                swiGLULimit: swiGLULimit, source: source, activation: activation,
                preRoundedInput: preRoundedInput, diagnostics: diagnostics,
                phaseAccounting: phaseAccounting, stream: stream)
        }
        var perToken = [MLXArray]()
        perToken.reserveCapacity(tokens)

        for token in 0..<tokens {
            try measuringExpertExpression(phaseAccounting) {
            let ids = expertIDs[token]
            // Every byte the three projections need is known here, before the
            // first of them is asked for: `w1`, `w3` and `w2` gather the same
            // experts, so a read-ahead has its whole list at this point.
            try source.prefetch(ids)

            let rounded: MLXArray
            if let preRoundedInput {
                rounded = tokens == 1 ? preRoundedInput : preRoundedInput[token..<(token + 1), 0...]
            } else {
                let row = tokens == 1 ? input : input[token..<(token + 1), 0...]
                rounded = try activation.applied(
                    row, diagnostics: diagnostics, phaseAccounting: phaseAccounting, stream: stream)
            }
            // Position `j` of each operand is slot `j` of the routed set. The
            // operand turns it into the stack row or slab slot that holds it.
            let positions = (0..<slots).map { Int32($0) }

            let gateOperand = try source.gatherOperand(ids, projection: .gate)
            let upOperand = try source.gatherOperand(ids, projection: .up)
            let gateRaw = try gateOperand.gather(
                rounded, positions: positions, shape: [1, slots], stream: stream)
            let upRaw = try upOperand.gather(
                rounded, positions: positions, shape: [1, slots], stream: stream)
            let intermediate = gateOperand.outFeatures
            guard gateRaw.shape == [1, slots, intermediate], upRaw.shape == gateRaw.shape else {
                throw DeepSeekV41Error.experts(
                    "routed experts: w1/w3 gather must be [1, \(slots), \(intermediate)], "
                        + "got \(gateRaw.shape) and \(upRaw.shape)")
            }
            let downInput: MLXArray
            if let fused = DeepSeekV41MetalKernels.moeSwiGLUFP8Quant32(
                gate: gateRaw.reshaped([slots, intermediate]),
                up: upRaw.reshaped([slots, intermediate]),
                routingWeights: weights[token],
                swiGLULimit: swiGLULimit,
                outputDType: dtype,
                quantizeFP8: activation == .referenceFP8,
                stream: stream)
            {
                if diagnostics.validateFiniteness, activation == .referenceFP8 {
                    guard isFinite(fused.asType(.float32)).all().item(Bool.self) else {
                        throw DeepSeekV4Error.attention(
                            "FP8 activation input contains a non-finite value")
                    }
                }
                downInput = fused
            } else {
                var gate = gateRaw.asType(.float32)
                var up = upRaw.asType(.float32)
                if swiGLULimit > 0 {
                    let upper = MLXArray(swiGLULimit)
                    gate = minimum(gate, upper, stream: stream)
                    up = minimum(maximum(up, MLXArray(-swiGLULimit), stream: stream), upper,
                                 stream: stream)
                }
                let hidden = K3Activation.silu(gate) * up
                    * expandedDimensions(
                        weights[token..<(token + 1), 0...], axis: -1)

                // `x.to(dtype)` before `w2`, then the same activation rounding the
                // reference applies to every quantized GEMM's left operand.
                downInput = try activation.applied(
                    hidden.asType(dtype).reshaped([slots, intermediate]),
                    diagnostics: diagnostics, phaseAccounting: phaseAccounting, stream: stream)
            }
            if tokens == 1 {
                // Submit w1/w3 + SwiGLU + activation rounding before waiting on
                // `.down` tile reads so GPU compute overlaps with disk wait.
                MLX.asyncEval(downInput)
            }
            let downOperand = try source.gatherOperand(ids, projection: .down)
            let down = try downOperand.gather(
                downInput, positions: positions, shape: [slots, 1], stream: stream)
            guard down.shape == [slots, 1, input.shape[1]] else {
                throw DeepSeekV41Error.experts(
                    "routed experts: w2 gather must be [\(slots), 1, \(input.shape[1])], "
                        + "got \(down.shape)")
            }
            perToken.append(
                down.reshaped([1, slots, input.shape[1]]).asType(.float32))
            if boundsLiveOperands, let last = perToken.last {
                if token + 1 < tokens {
                    waitingForExpertGather(phaseAccounting) { MLX.eval(last) }
                } else {
                    // The last token has no next token whose operands this
                    // bound must precede, so waiting here buys nothing the
                    // bound promises: the products are submitted, which still
                    // closes the graph at this token, and the decode thread
                    // goes on to the shared expert and the next block while
                    // the GPU computes them. Its operands are freed when the
                    // GPU finishes, and at the latest by the next block's
                    // router, whose blocking `eval` depends on this output; a
                    // block builds its own operands only after that router.
                    // So the live set is still one token's operands, and the
                    // same graph runs in the same order: the bits do not move
                    // (`DeepSeekV41ModelTests`, bounded against unbounded).
                    // At decode this is every bounded wait: one a block.
                    submittingToGPU(phaseAccounting, .expertGather) {
                        MLX.asyncEval(last)
                    }
                }
            }
            }
        }
        return perToken.count == 1 ? perToken[0] : concatenated(perToken, axis: 0, stream: stream)
    }

    // MARK: - Expert-major

    /// The most (token, slot) rows one product takes.
    ///
    /// A run's rows are every (token, slot) that routed to one of its experts,
    /// which for a hot expert in a long prompt is most of the prompt. Cutting
    /// them into products of at most this many rows keeps a run's
    /// intermediates — `[rows, intermediate]` float32 twice and `[rows, dim]`
    /// once — a constant rather than a share of the prompt. It changes no
    /// arithmetic: every row is its own vector product, as the expert-major
    /// walk below explains.
    static let expertMajorRowsPerProduct = 256

    /// `perExpertOutputs` for a multi-token pass, one run of experts at a time.
    ///
    /// The source orders the block's union into runs of at most `slots`
    /// experts. For each run it stacks the three projections once, starts the
    /// next run's reads, multiplies every row that routed to the run's experts,
    /// and evaluates before it builds the next run's operands. The results are
    /// then put back in `[tokens, slots, dim]` order, so the caller sums slots
    /// exactly as it does for the token-major loop.
    ///
    /// The arithmetic of each row is the token-major loop's, operation for
    /// operation: the same activation rounding (row-wise, so rounding the whole
    /// input once gives every row the bits rounding it alone would), the same
    /// `mxfp4GatherMM` with one activation row per gather index, the same
    /// clamps and routing weight, the same cast and rounding before `w2`.
    /// `sortedIndices` stays off for that reason: on mlx-swift 0.31.4 a sorted
    /// gather of sixteen or more rows takes a batched kernel with its own
    /// accumulation order, while an unsorted one runs each row through the
    /// vector kernel the token-major loop uses.
    private static func expertMajorOutputs(
        _ input: MLXArray,
        expertIDs: [[Int]],
        weights: MLXArray,
        slots: Int,
        swiGLULimit: Float,
        source: DeepSeekV41RoutedExpertSource,
        activation: DeepSeekV41ExpertActivation,
        preRoundedInput: MLXArray?,
        diagnostics: DeepSeekV4Diagnostics,
        phaseAccounting: DeepSeekV4PhaseAccounting?,
        stream: StreamOrDevice
    ) throws -> MLXArray {
        let tokens = input.shape[0]
        let dimension = input.shape[1]
        let dtype = input.dtype

        // Every (token, slot) an expert serves, as the flat row `token * slots +
        // slot` of the `[tokens, slots, dim]` table, in token order.
        var rowsOfExpert = [Int: [Int]]()
        for token in 0..<tokens {
            for slot in 0..<slots {
                rowsOfExpert[expertIDs[token][slot], default: []].append(token * slots + slot)
            }
        }
        let runs = try source.expertMajorRuns(routedSets: expertIDs, width: slots)
        let scheduled = runs.flatMap { $0 }
        guard runs.allSatisfy({ !$0.isEmpty && $0.count <= slots }),
            scheduled.count == rowsOfExpert.count,
            Set(scheduled) == Set(rowsOfExpert.keys)
        else {
            throw DeepSeekV41Error.experts(
                "routed experts: the source's expert-major runs do not name every routed "
                    + "expert exactly once in runs of at most \(slots)")
        }

        let rounded: MLXArray
        if let preRoundedInput {
            rounded = preRoundedInput
        } else {
            rounded = try measuringExpertExpression(phaseAccounting) {
                try activation.applied(
                    input, diagnostics: diagnostics, phaseAccounting: phaseAccounting, stream: stream)
            }
        }
        let flatWeights = weights.reshaped([tokens * slots])

        var pieces = [MLXArray]()
        var producedRows = [Int]()
        producedRows.reserveCapacity(tokens * slots)
        if let first = runs.first { try source.prefetch(first) }

        for (index, run) in runs.enumerated() {
            try measuringExpertExpression(phaseAccounting) {
                let gateOperand = try source.gatherOperandForRun(run, projection: .gate)
                let upOperand = try source.gatherOperandForRun(run, projection: .up)
                let downOperand = try source.gatherOperandForRun(run, projection: .down)
                // Every byte this run needs has been copied out of the pool, or
                // for a slab is leased in it, so the next run's reads can
                // proceed while this one computes. A copying pool never holds
                // two runs' tiles that are both still wanted; a slab cannot
                // reclaim this run's slots until its operands are released and
                // its products evaluated, so the next run's reads take only the
                // slots left over.
                if index + 1 < runs.count { try source.prefetch(runs[index + 1]) }
                let intermediate = gateOperand.outFeatures

                var flatRows = [Int]()
                var localExperts = [Int32]()
                for (position, expert) in run.enumerated() {
                    for row in rowsOfExpert[expert] ?? [] {
                        flatRows.append(row)
                        localExperts.append(Int32(position))
                    }
                }

                for start in stride(
                    from: 0, to: flatRows.count, by: expertMajorRowsPerProduct)
                {
                    let end = min(start + expertMajorRowsPerProduct, flatRows.count)
                    let count = end - start
                    let chunk = flatRows[start..<end]
                    let positions = Array(localExperts[start..<end])
                    let rows = take(
                        rounded, MLXArray(chunk.map { Int32($0 / slots) }), axis: 0,
                        stream: stream)

                    let gateRaw = try gateOperand.gather(
                        rows, positions: positions, shape: [count, 1], stream: stream)
                    let upRaw = try upOperand.gather(
                        rows, positions: positions, shape: [count, 1], stream: stream)
                    guard gateRaw.shape == [count, 1, intermediate], upRaw.shape == gateRaw.shape else {
                        throw DeepSeekV41Error.experts(
                            "routed experts: w1/w3 gather must be [\(count), 1, "
                                + "\(intermediate)], got \(gateRaw.shape) and \(upRaw.shape)")
                    }
                    let routingFlat = take(
                        flatWeights, MLXArray(chunk.map { Int32($0) }), axis: 0,
                        stream: stream)
                    let downInput: MLXArray
                    if let fused = DeepSeekV41MetalKernels.moeSwiGLUFP8Quant32(
                        gate: gateRaw.reshaped([count, intermediate]),
                        up: upRaw.reshaped([count, intermediate]),
                        routingWeights: routingFlat,
                        swiGLULimit: swiGLULimit,
                        outputDType: dtype,
                        quantizeFP8: activation == .referenceFP8,
                        stream: stream)
                    {
                        if diagnostics.validateFiniteness, activation == .referenceFP8 {
                            guard isFinite(fused.asType(.float32)).all().item(Bool.self) else {
                                throw DeepSeekV4Error.attention(
                                    "FP8 activation input contains a non-finite value")
                            }
                        }
                        downInput = fused
                    } else {
                        var gate = gateRaw.asType(.float32)
                        var up = upRaw.asType(.float32)
                        if swiGLULimit > 0 {
                            let upper = MLXArray(swiGLULimit)
                            gate = minimum(gate, upper, stream: stream)
                            up = minimum(
                                maximum(up, MLXArray(-swiGLULimit), stream: stream), upper,
                                stream: stream)
                        }
                        let routing = routingFlat.reshaped([count, 1, 1])
                        let hidden = K3Activation.silu(gate) * up * routing

                        downInput = try activation.applied(
                            hidden.asType(dtype).reshaped([count, intermediate]),
                            diagnostics: diagnostics, phaseAccounting: phaseAccounting, stream: stream)
                    }
                    let down = try downOperand.gather(
                        downInput, positions: positions, shape: [count, 1], stream: stream)
                    guard down.shape == [count, 1, dimension] else {
                        throw DeepSeekV41Error.experts(
                            "routed experts: w2 gather must be [\(count), 1, \(dimension)], "
                                + "got \(down.shape)")
                    }
                    let piece = down.reshaped([count, dimension]).asType(.float32)
                    waitingForExpertGather(phaseAccounting) { MLX.eval(piece) }
                    pieces.append(piece)
                    producedRows.append(contentsOf: chunk)
                }
            }
        }
        source.didFinishExpertMajorPass(routedSets: expertIDs)

        // Back into `[tokens, slots, dim]`: row `r` of the table is the produced
        // row whose flat index is `r`. A gather copies; nothing is summed here.
        var placement = [Int32](repeating: 0, count: tokens * slots)
        for (position, row) in producedRows.enumerated() { placement[row] = Int32(position) }
        let produced = concatenated(pieces, axis: 0, stream: stream)
        // Evaluated before the pieces are let go, so the table and its pieces
        // are never both alive alongside the reordered copy.
        waitingForExpertGather(phaseAccounting) { MLX.eval(produced) }
        pieces.removeAll()
        return take(produced, MLXArray(placement), axis: 0, stream: stream)
            .reshaped([tokens, slots, dimension])
    }
}

/// How a multi-token pass walks one block's routed experts.
///
/// A V4.1 prefill of N tokens names up to `6N` (token, slot) pairs over 384
/// experts, so most experts serve several tokens. Token-major reads each
/// token's six experts for that token alone, so a later token re-reads tiles an
/// earlier one already read: a 759-id first turn read 2.92 TB, 5.6 times the
/// 517 GB container (`docs/experiments/2026-11-10-v41-mac-ceilings.md`,
/// Arm 2).
///
/// Expert-major reads each expert of the block's union once, in file order,
/// and computes every (token, slot) that routed to it from that one read. The
/// read volume of a block becomes at most its union, which no prompt length
/// can exceed, and the live operands are one run's three stacks of at most
/// `expertsPerToken` experts: the same bytes one token's stacks are.
///
/// A one-token pass is the same either way and always takes the token-major
/// path, so decode keeps its operands and its cost.
public enum DeepSeekV41ExpertSchedule: String, Sendable, Equatable, CaseIterable {
    /// Read each expert once, in file order; evaluate every row it serves.
    case expertMajor
    /// Each token stacks its own routed set. Every multi-token pass before
    /// 2026-12-03 ran this; kept so the two can be compared.
    case tokenMajor
}

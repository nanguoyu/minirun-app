import Foundation

/// What one pass of `T` tokens allocates beside the weights and the state, at
/// worst, in bytes: the sum of every array each part of a layer allocates,
/// as if none were freed or reused before the part ends (design section
/// 6.3). An upper bound by construction, the same at any MLX schedule.
///
/// A pass runs one layer at a time, and the model evaluates the streams at
/// the end of each of a layer's parts (the PLE, the attention half, the
/// feed-forward half), so the parts never overlap: the bound is the streams
/// that carry between layers, plus the largest part. The Gated DeltaNet
/// rule evaluates every ``Qwen4GatedDeltaNet/evaluationChunk`` positions
/// and the QSA prefill one block of scores at a time, so neither holds
/// position-sized state for the whole pass.
///
/// What it leaves to other terms: the QSA cache and its append (the plan's
/// cache terms), the expert pool and one run's gather operands, MLX's buffer
/// cache, and allocations no operator makes (the plan's stated allowance).
public struct Qwen4PassTransient: Codable, Equatable, Sendable {
    public let tokens: Int
    public let context: Int
    /// The streams between layers, `T x S x D`.
    public let streamBytes: UInt64
    /// The embedding rows and the streams made from them.
    public let embeddingBytes: UInt64
    /// One gated residual's mixer.
    public let mixerBytes: UInt64
    /// One gated residual's update: the injected branch and the new streams.
    public let updateBytes: UInt64
    /// The Gated DeltaNet branch, with one evaluation chunk of states.
    public let gatedDeltaNetBytes: UInt64
    /// The QSA branch: projections, then the larger of the indexer's operands
    /// and the attention's (with four copies of one score block).
    public let sparseAttentionBytes: UInt64
    /// The router, the routed experts, their weighting and the shared expert.
    public let feedForwardBytes: UInt64
    public let pleBytes: UInt64
    /// The largest one array the pass allocates, at worst: what must fit in
    /// one Metal buffer (`MTLDevice.maxBufferLength`), or MLX refuses the
    /// allocation. The larger of the widest array a token adds a row to (the
    /// routed outputs weighted in float32, `k x D x 4` a token), one Gated
    /// DeltaNet state, one QSA K/V tile in float32, one indexer group-key
    /// chunk or score tile, and one block of attention scores.
    public let largestArrayBytes: UInt64

    public var gatedDeltaNetHalfBytes: UInt64 { mixerBytes + gatedDeltaNetBytes + updateBytes }
    public var sparseAttentionHalfBytes: UInt64 { mixerBytes + sparseAttentionBytes + updateBytes }
    public var feedForwardHalfBytes: UInt64 { mixerBytes + feedForwardBytes + updateBytes }

    /// The streams and the largest part (the final mixer is one mixer).
    public var totalBytes: UInt64 {
        streamBytes
            + [
                embeddingBytes, pleBytes, gatedDeltaNetHalfBytes, sparseAttentionHalfBytes,
                feedForwardHalfBytes, mixerBytes,
            ].max()!
    }

    /// - Parameters:
    ///   - tokens: the pass length `T`.
    ///   - context: positions held once the pass ends, `N`.
    ///   - expertsResident: every routed expert pinned, so the experts run
    ///     as one gather over the pass; otherwise expert-major runs.
    public init(
        config: Qwen4Config, tokens: Int, context: Int, activationBytes e: Int,
        expertsResident: Bool,
        attentionScoreBytes: Int = Qwen4SparseAttention.defaultAttentionScoreBytes,
        kvQuantMode: Qwen4KVQuantMode = .bf16
    ) {
        let f = 4
        let t = tokens
        let n = Swift.max(context, tokens)
        let d = config.hiddenSize
        let s = config.hyperConnectionCount
        let w = s * d
        let r = config.hyperConnectionLowRank
        self.tokens = tokens
        self.context = n

        // A mixer (Qwen4GatedResidual.mix), offset-one norm: the float32
        // cast, its square, the normalised rows and their weighting, the cast
        // back; the low-rank product and its activation; the mix, its
        // sigmoid and its product with the rows; the mean over the streams;
        // the inject logits.
        let mixer = t * (4 * w * f + w * e + (r + s) * e + 3 * r * e + 3 * w * e + d * f + 4 * s * e)
        // The update: the injected branch and the new streams.
        let update = t * 2 * w * e

        // Gated DeltaNet (Qwen4GatedDeltaNet.forward).
        let kd = config.linearKeyHeadCount * config.linearKeyHeadDimension
        let hv = config.linearValueHeadCount
        let vd = hv * config.linearValueHeadDimension
        let c = 2 * kd + vd
        let k = config.linearConvolutionKernel
        let state = hv * config.linearKeyHeadDimension * config.linearValueHeadDimension * f
        let gatedDeltaNet =
            t
            * (2 * c * e + 2 * vd * e + 4 * hv * e  // projections and their casts
                + c * e + c * f  // the window, widened
                + (2 * k + 2) * c * f + 2 * c * e  // taps, sums, rounding, SiLU
                + c * f + (2 * kd + vd) * f  // widened again, the heads
                + 10 * hv * f  // beta and the decay
                + 9 * hv * config.linearKeyHeadDimension * f  // repeated, l2-normalised q, k
                + 2 * vd * f + vd * e  // the outputs, stacked, cast
                + 7 * vd * f + 3 * vd * e  // the gated norm
                + 2 * d * e)  // the output projection
            + (k - 1) * c * (e + f)
            + 3 * Qwen4GatedDeltaNet.evaluationChunk * state  // a chunk's states

        // QSA (Qwen4SparseAttention.prefill), at the released layout.
        let heads = config.attentionHeadCount
        let hd = heads * config.attentionHeadDimension
        let kvd = config.keyValueHeadCount * config.attentionHeadDimension
        let ih = config.indexerHeadCount
        let di = config.indexerHeadDimension
        let projections =
            t
            * (2 * hd * e  // query and gate
                + 8 * hd * f + 2 * hd * e  // q_norm and RoPE
                + hd * e  // the gate's rows
                + kvd * e + 8 * kvd * f + 2 * kvd * e  // keys, k_norm, RoPE
                + kvd * e  // values
                + (ih + 1) * di * e + ih * di * e)  // the indexer's projection
        var operands = 0
        var attention = 0
        var largestContextArray = 0
        if let geometry = try? Qwen4SparseAttentionGeometry(
            hiddenSize: d, heads: heads, keyValueHeads: config.keyValueHeadCount,
            headDimension: config.attentionHeadDimension, rotaryDimension: config.rotaryDimension,
            ropeTheta: config.ropeTheta, indexerHeads: ih, indexerHeadDimension: di,
            indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
            normEpsilon: config.rmsNormEpsilon, normConvention: .offsetOne,
            tieRule: .lowerGroupIndex)
        {
            let p = Qwen4SparseAttention.prefillPricing(
                geometry: geometry, length: n, tokens: t,
                attentionScoreBytes: attentionScoreBytes)
            // The indexer's device operands plus the host copy of one score
            // tile and the running top-(groupBudget + 1) heaps for one query
            // super-tile.
            let indexerHost =
                p.selecting == 0
                ? 0
                : p.scorePairs * f + p.superCount * (geometry.groupBudget + 1) * 8
            let indexer =
                Qwen4SparseAttention.prefillOperandBytes(
                    geometry: geometry, length: n, tokens: t, elementBytes: e,
                    attentionScoreBytes: attentionScoreBytes, quantMode: kvQuantMode)
                + indexerHost
            // One K/V tile joined and in float32 (dense prefix or sparse union
            // gather), the float32 queries, one block of scores four times over
            // (scaled, masked, normalised) and its mask, every block's output,
            // joined and cast, the gate and the output projection.
            let kvBytes: Int
            if kvQuantMode == .bf16 {
                kvBytes =
                    p.selecting == 0
                    ? 2 * n * kvd * (e + f)
                    : 2 * p.kvTile * (kvd * (2 * e + f) + f)
            } else {
                kvBytes =
                    p.selecting == 0
                    ? 2 * n * Qwen4KVQuantization.unpackPerPositionBytes(
                        geometry: geometry, mode: kvQuantMode, gathered: false)
                    : 2 * p.kvTile * (Qwen4KVQuantization.unpackPerPositionBytes(
                        geometry: geometry, mode: kvQuantMode, gathered: true) + f)
            }
            attention =
                kvBytes + t * hd * f
                + 4 * attentionScoreBytes + attentionScoreBytes / 8
                + 2 * t * hd * f + 3 * t * hd * e + t * d * e
            operands = Swift.max(indexer, attention)
            // One array each: a K/V tile in float32; one chunk of group keys
            // in float32; one indexer dot-product tile `[qBlock x h_i, gChunk]`;
            // one block's attention scores `[kv, block x heads / kv, kvTile]`.
            let rowScoreBytes = heads * p.kvTile * f
            let scoreBlockCap = Swift.max(attentionScoreBytes, rowScoreBytes)
            let scoreBlockArray: Int
            if rowScoreBytes == 0 {
                scoreBlockArray = 0
            } else if t >= scoreBlockCap / rowScoreBytes + 1 {
                scoreBlockArray = scoreBlockCap
            } else {
                scoreBlockArray = Swift.min(t * rowScoreBytes, scoreBlockCap)
            }
            largestContextArray = [
                p.kvTile * kvd * f,
                p.groupChunk * di * f,
                p.scorePairs * ih * f,
                scoreBlockArray,
            ].max()!
        }
        let sparseAttention = projections + operands

        // The router: the widened rows, the scores, their float32 copy and
        // the host's, the chosen weights.
        let experts = config.routedExpertCount
        let topK = config.expertsPerToken
        let intermediate = config.expertIntermediateSize
        let router = t * (d * f + 3 * experts * f + 4 * topK * f)
        let routed: Int
        if expertsResident {
            // One gather over the pass: gate, up, SiLU and product, down.
            routed = t * (5 * topK * intermediate * e + topK * d * e)
        } else {
            // Expert-major: every product's rows, the table they form and its
            // reordering, plus one product of at most 256 rows in flight.
            let rows = 256
            routed = t * 3 * topK * d * e + rows * (2 * d * e + 4 * intermediate * e)
        }
        // The weighting (float32 at worst), its sum and cast; the shared expert.
        let weighting = t * (topK * d * f + d * f + d * e)
        let shared = t * (5 * config.sharedExpertIntermediateSize * e + 3 * d * e + 4 * e)
        let feedForward = router + routed + weighting + shared + t * d * e

        // PLE (Qwen4PLE.output): the rows, both projections and three norms,
        // the gate's products, the convolution window and output, SiLU, sum.
        let p = config.pleEmbedDimension
        let window = (config.pleConvolutionKernel - 1) * config.ngramSize
        let ple =
            config.pleLayerIDs.isEmpty
            ? 0
            : t * (p * f + p * e + w * e + 3 * (4 * w * f + w * e) + d * e + 3 * w * e + w * f
                + 4 * w * e) + window * w * e

        streamBytes = UInt64(t * w * e)
        embeddingBytes = UInt64(t * (d * f + d * e + w * e))
        mixerBytes = UInt64(mixer)
        updateBytes = UInt64(update)
        gatedDeltaNetBytes = UInt64(gatedDeltaNet)
        sparseAttentionBytes = UInt64(sparseAttention)
        feedForwardBytes = UInt64(feedForward)
        pleBytes = UInt64(ple)

        // The widest row a token adds to any one array: the routed outputs
        // weighted in float32 `[T, k, D]`, which is wider than a float32 row
        // of the streams, the convolution's widened window, the float32
        // queries, the router's scores, PLE's float32 projection and the
        // expert-major table.
        let widestRow = [topK * d * f, w * f, c * f, hd * f, experts * f, p * f, topK * d * e].max()!
        largestArrayBytes = UInt64(
            [t * widestRow, state, largestContextArray].max()!)
    }
}

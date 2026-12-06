import Foundation
import ModelAdapters

/// DeepSeek V4's transient memory that grows with the request, past the
/// request the 1.8 GB envelope was measured at.
///
/// ``DeepSeekV4ProductMemoryBudget/transientExecutionBytes`` is a measured
/// envelope: the 512-token prompt and 64-token reply arm of
/// `docs/experiments/2026-08-13-v4-two-gigabyte-floor.md`. A request inside
/// that one (prompt at most 512 ids, at most 575 positions) needs nothing
/// more, so this term is zero there and every plan inside it is unchanged.
///
/// Past it, every transient the code allocates in proportion to the prompt or
/// to the positions is priced here from the verified configuration (ADR 0015:
/// transient width is a stated term), as its growth over the measured request.
/// The survey of what grows is the code, not a measurement:
///
/// * **Prefill, linear in the prompt.** The prefill is one pass over every
///   prompt id (`DeepSeekV4ModelExecution.generationPrefill`); its activations
///   are `[N, ...]` arrays: the hyper-connection residual, its prepare and
///   combine products, queries and attention outputs, index queries, the
///   routed gather's accumulators and the host routing tables. They are
///   summed here, not maximised, although most of them are live one at a time.
/// * **Prefill, quadratic in the prompt.** On a ratio-4 layer the lightning
///   indexer forms a `[N, indexHeads, N / 4]` float32 score tensor three times
///   over (the einsum, its rectification and its weighting), two of them live
///   at once, reduces it to `[N, N / 4]`, and copies that to the host
///   (`DeepSeekV4LightningIndexer.scores` and `select`). The index tables on
///   the host are `N x keys` integers on both compressed layer kinds.
/// * **Prefill attention products: recorded, not admitted against.** Sparse
///   attention is expressed per prompt token as two `[heads, rows, headDim]`
///   float32 broadcast products (`DeepSeekV4SparseAttention.expressingBatched`)
///   and evaluated together. How many tokens' products MLX keeps alive at once
///   depends on its evaluation order and command-buffer batching, which
///   neither this code nor the geometry states, and no arm has measured it past
///   512 ids. ``unmeasuredPrefillAttentionBoundBytes(config:promptTokenCount:)``
///   states its upper bound (every prompt token's products live at once on the
///   widest layer kind) and the plan records it, but admission does not use
///   it: an unmeasured worst case is not a reason to refuse. The run's
///   layer-boundary budget check is what stops a real overrun. The arm that
///   settles the term is listed in ADR 0015.
/// * **Decode, in the positions.** One token's attention rows grow with the
///   positions on the ratio-128 layers (`P / 128` compressed keys, all
///   attended) and, up to `index_topk`, on the ratio-4 layers; the compressed
///   key concatenation and the indexer scores grow with `P / 4`.
/// * **Decode, on the host, per reply token.** The engine keeps the token id,
///   the pass seconds, one phase-metrics record and one pinned-bytes reading
///   for every pass.
///
/// Every multiplication is overflow-checked; a request whose terms cannot be
/// represented is refused, never wrapped.
public enum DeepSeekV4LengthTransient {
    /// The prompt the transient envelope was measured at.
    public static let measuredPromptTokens = 512
    /// The reply the transient envelope was measured at.
    public static let measuredNewTokens = 64
    /// Positions the measured request addressed: 512 + 64 - 1.
    public static let measuredPositions = measuredPromptTokens + measuredNewTokens - 1

    /// Host bytes the run engine keeps per pass: token id, pass seconds,
    /// pinned-bytes reading and one ``DeepSeekV4PhaseMetrics`` record, which
    /// is a few hundred bytes of scalars (its evaluation census is diagnostic
    /// and off in a product run). Stated as 2 KiB, above their sum; a test
    /// holds it above `MemoryLayout` of the record.
    public static let hostBytesPerReplyToken: UInt64 = 2_048

    /// The whole term for one request: prefill growth plus decode growth.
    public static func bytes(
        config: DeepSeekV4Config, promptTokenCount: Int, maximumNewTokens: Int
    ) throws -> UInt64 {
        guard promptTokenCount > 0, maximumNewTokens > 0 else {
            throw DeepSeekV4Error.configuration(
                "the length transient needs a prompt and a reply of at least one token")
        }
        let prefill = try prefillBytes(config: config, promptTokenCount: promptTokenCount)
        let decode = try decodeBytes(
            config: config, promptTokenCount: promptTokenCount,
            maximumNewTokens: maximumNewTokens)
        return try add([prefill, decode])
    }

    /// Prefill growth past the measured prompt; zero up to 512 ids. The linear
    /// arrays and, on the widest layer kind, the indexer scores, host tables
    /// and index arrays, each as its growth over the 512-id arm the envelope
    /// already covers.
    public static func prefillBytes(
        config: DeepSeekV4Config, promptTokenCount n: Int
    ) throws -> UInt64 {
        guard n > measuredPromptTokens else { return 0 }
        let extra = try multiply([linearBytesPerPromptToken(config), n - measuredPromptTokens])
        var widestLayer: UInt64 = 0
        for ratio in try layerRatios(config) {
            let now = try prefillLayerBytes(config: config, ratio: ratio, promptTokens: n)
            let measured = try prefillLayerBytes(
                config: config, ratio: ratio, promptTokens: measuredPromptTokens)
            widestLayer = max(widestLayer, now - min(now, measured))
        }
        return try add([extra, widestLayer])
    }

    /// The upper bound on the prefill's per-token attention products past the
    /// measured prompt: every prompt token's two `[heads, rows, headDim]`
    /// float32 products live at once, on the widest layer kind,
    /// `max over kinds of (sum over tokens of rows) x 2 x heads x headDim x 4`.
    /// Unmeasured; recorded in the plan, never admitted against. Zero up to
    /// 512 ids.
    public static func unmeasuredPrefillAttentionBoundBytes(
        config: DeepSeekV4Config, promptTokenCount n: Int
    ) throws -> UInt64 {
        guard n > measuredPromptTokens else { return 0 }
        let perRow = try multiply([
            2, config.numberOfAttentionHeads, config.attentionHeadDimension, 4,
        ])
        var widest: UInt64 = 0
        for ratio in try layerRatios(config) {
            let rows = try attentionRowSum(config: config, ratio: ratio, tokens: n)
            let bytes = rows.multipliedReportingOverflow(by: perRow)
            guard !bytes.overflow else {
                throw DeepSeekV4Error.configuration(
                    "the prefill attention bound exceeds UInt64.max")
            }
            widest = max(widest, bytes.partialValue)
        }
        return widest
    }

    static func layerRatios(_ config: DeepSeekV4Config) throws -> Set<Int> {
        Set(try (0..<config.numberOfLayers).map { try config.compressionRatio(layer: $0) })
    }

    /// Decode growth past the measured positions and reply; zero inside them.
    public static func decodeBytes(
        config: DeepSeekV4Config, promptTokenCount: Int, maximumNewTokens: Int
    ) throws -> UInt64 {
        let positions = promptTokenCount.addingReportingOverflow(maximumNewTokens - 1)
        guard !positions.overflow else {
            throw DeepSeekV4Error.configuration("the request's positions overflow Int")
        }
        var widestLayer: UInt64 = 0
        if positions.partialValue > measuredPositions {
            for ratio in try layerRatios(config) {
                let now = try decodeLayerBytes(
                    config: config, ratio: ratio, positions: positions.partialValue)
                let measured = try decodeLayerBytes(
                    config: config, ratio: ratio, positions: measuredPositions)
                widestLayer = max(widestLayer, now - min(now, measured))
            }
        }
        var host: UInt64 = 0
        if maximumNewTokens > measuredNewTokens {
            host = try multiply([
                Int(clamping: hostBytesPerReplyToken), maximumNewTokens - measuredNewTokens,
            ])
        }
        return try add([widestLayer, host])
    }

    /// Bytes per prompt id of every `[N, ...]` prefill array, summed.
    public static func linearBytesPerPromptToken(_ config: DeepSeekV4Config) throws -> Int {
        let hidden = config.hiddenSize
        let hc = config.hyperConnectionMultiplicity
        let heads = config.numberOfAttentionHeads
        let headDim = config.attentionHeadDimension
        let indexHeads = config.indexHeadCount
        let indexDim = config.indexHeadDimension
        let routed = config.expertsPerToken
        let experts = config.routedExpertCount
        let intermediate = config.expertIntermediateSize
        let terms: [[Int]] = [
            [hc, hidden, 4],  // residual carried between layers
            [hidden, 6],  // embedding rows: BF16 read plus float32
            [hc, hc, hidden, 4],  // hyper-connection combine product
            [hc, hidden, 4],  // hyper-connection prepare product
            [3, heads, headDim, 4],  // queries, normalised and rotated copies
            [4, heads, headDim, 4],  // attention outputs, stack, inverse rotary, FP8 input
            [headDim, 4],  // window rows of the key/value concatenation
            [3, indexHeads, indexDim, 4],  // index queries and their FP4 copies
            [3, routed, hidden, 4],  // routed down-projection accumulators
            [4, routed, intermediate, 4],  // routed gate, up, weighted, flattened
            [routed, 8],  // gather owner table
            [routed, experts, 5],  // per-tile Int32 rows and Bool masks, every expert
            [2, experts, 4],  // host routing scores and ranking
            [2, routed, 8],  // host expert ids and flattened ids
            [hc + 2, hidden, 4],  // final hidden: collapse, collapsed, normalised
            [10, config.ropeHeadDimension, 4],  // rotary tables, five calls a layer
            [3, max(1, config.sharedExpertCount), intermediate, 4],  // shared expert
            [2, 2 * headDim + 2 * indexDim, 4],  // compressor values and scores
            [headDim + indexDim, 4],  // compressed sources beside their cache copy
        ]
        var total: UInt64 = 0
        for factors in terms {
            total = try add([total, multiply(factors)])
        }
        guard let result = Int(exactly: total) else {
            throw DeepSeekV4Error.configuration("the per-token prefill transient overflows Int")
        }
        return result
    }

    /// One layer's priced prefill terms that are not linear in the prompt, at
    /// its compression ratio: the index arrays the graph holds and the host
    /// and indexer terms below. The attention products are not here; see
    /// ``unmeasuredPrefillAttentionBoundBytes(config:promptTokenCount:)``.
    static func prefillLayerBytes(
        config: DeepSeekV4Config, ratio: Int, promptTokens n: Int
    ) throws -> UInt64 {
        let window = config.slidingWindow
        let headDim = config.attentionHeadDimension
        // The per-token index arrays the graph holds: one Int32 per row.
        let rows = try attentionRowSum(config: config, ratio: ratio, tokens: n)
        let indexArrays = rows.multipliedReportingOverflow(by: 4)
        guard !indexArrays.overflow else {
            throw DeepSeekV4Error.configuration("the prefill index arrays overflow UInt64")
        }
        var terms: [UInt64] = [indexArrays.partialValue]
        switch ratio {
        case 0:
            // Window and zipped host tables.
            terms.append(try multiply([2, n, min(n, window), 8]))
        case 4:
            let keys = n / 4
            // Per-head scores: an element-wise step holds its input and its
            // output, so two of the three `[N, heads, N / 4]` tensors are live.
            terms.append(try multiply([2, n, config.indexHeadCount, keys, 4]))
            terms.append(try multiply([2, n, keys, 4]))  // summed scores and the host copy
            terms.append(try multiply([keys, 8]))  // one row's sort order
            terms.append(
                try multiply([2, n, min(n, window) + min(config.indexTopK, keys), 8]))
            terms.append(try multiply([keys, headDim, 4]))  // compressed keys in the concatenation
        default:
            let keys = n / ratio
            terms.append(try multiply([2, n, min(n, window) + keys, 8]))  // host tables
            terms.append(try multiply([keys, headDim, 4]))
        }
        return try add(terms)
    }

    /// One decode token's terms at its compression ratio and position count.
    static func decodeLayerBytes(
        config: DeepSeekV4Config, ratio: Int, positions p: Int
    ) throws -> UInt64 {
        let heads = config.numberOfAttentionHeads
        let headDim = config.attentionHeadDimension
        let rows = try attentionRows(config: config, ratio: ratio, position: p)
        var terms: [UInt64] = [
            try multiply([2, heads, rows, headDim, 4]),  // the two attention products
            try multiply([2, rows, headDim, 4]),  // the gathered rows and their float copy
        ]
        if ratio > 0 {
            let keys = p / ratio
            terms.append(try multiply([min(p, config.slidingWindow) + keys, headDim, 4]))
            if ratio == 4 {
                terms.append(try multiply([2, config.indexHeadCount, keys, 4]))
                terms.append(try multiply([3, keys, 8]))  // host copy and sort order
            }
        }
        return try add(terms)
    }

    /// Key/value rows one token at `position` (1-based count of positions it
    /// sees) attends to on a layer of this ratio.
    static func attentionRows(config: DeepSeekV4Config, ratio: Int, position: Int) throws -> Int {
        let window = min(position, config.slidingWindow)
        switch ratio {
        case 0: return window
        case 4: return window + min(config.indexTopK, position / 4)
        default:
            guard ratio > 0 else {
                throw DeepSeekV4Error.configuration("compression ratio \(ratio) is negative")
            }
            return window + position / ratio
        }
    }

    /// The sum of ``attentionRows(config:ratio:position:)`` over positions
    /// 1 through `tokens`, in closed form.
    static func attentionRowSum(config: DeepSeekV4Config, ratio: Int, tokens n: Int) throws
        -> UInt64
    {
        let window = UInt64(max(0, config.slidingWindow))
        let count = UInt64(max(0, n))
        // Sum of min(k, w), k = 1...n.
        let windowSum: UInt64 = count <= window
            ? count * (count + 1) / 2
            : window * (window + 1) / 2 + (count - window) * window
        switch ratio {
        case 0:
            return windowSum
        case 4:
            let cap = UInt64(max(0, config.indexTopK))
            guard cap > 0 else { return windowSum }
            // floor(k / 4) reaches the cap at k = 4 * cap.
            let uncappedEnd = min(count, 4 * cap - 1)
            let capped = count > uncappedEnd ? (count - uncappedEnd) * cap : 0
            return try add([windowSum, floorSum(uncappedEnd, ratio: 4), capped])
        default:
            return try add([windowSum, floorSum(count, ratio: UInt64(ratio))])
        }
    }

    /// Sum of floor(k / r) for k = 1...n.
    static func floorSum(_ n: UInt64, ratio r: UInt64) throws -> UInt64 {
        guard r > 0 else { return 0 }
        let q = n / r
        let rem = n % r
        guard q > 0 else { return 0 }
        let full = q.multipliedReportingOverflow(by: q - 1)
        guard !full.overflow else {
            throw DeepSeekV4Error.configuration("the attention row sum overflows UInt64")
        }
        let first = (full.partialValue / 2).multipliedReportingOverflow(by: r)
        let last = q.multipliedReportingOverflow(by: rem + 1)
        guard !first.overflow, !last.overflow else {
            throw DeepSeekV4Error.configuration("the attention row sum overflows UInt64")
        }
        return try add([first.partialValue, last.partialValue])
    }

    static func multiply(_ factors: [Int]) throws -> UInt64 {
        var product: UInt64 = 1
        for factor in factors {
            guard let value = UInt64(exactly: factor) else {
                throw DeepSeekV4Error.configuration(
                    "a length-transient dimension is negative or unrepresentable")
            }
            let next = product.multipliedReportingOverflow(by: value)
            guard !next.overflow else {
                throw DeepSeekV4Error.configuration("the length transient exceeds UInt64.max")
            }
            product = next.partialValue
        }
        return product
    }

    static func add(_ values: [UInt64]) throws -> UInt64 {
        var total: UInt64 = 0
        for value in values {
            let next = total.addingReportingOverflow(value)
            guard !next.overflow else {
                throw DeepSeekV4Error.configuration("the length transient exceeds UInt64.max")
            }
            total = next.partialValue
        }
        return total
    }
}

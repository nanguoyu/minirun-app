import Foundation

/// What one V4.1 pass of `T` tokens holds beside the weights, the state and
/// the terms the memory plan prices on their own, at its widest moment, in
/// bytes: the streams that carry from block to block, the largest of a
/// block's parts, and the host tables the pass keeps.
///
/// The shape is `Qwen4PassTransient`'s. A multi-token pass evaluates the
/// residual stream after Engram and after each half of a block
/// (``DeepSeekV41DenseBlock/threading(stream:preMix:hyper:hyperGeometry:attention:moe:engram:phaseAccounting:diagnostics:profile:)``),
/// so a part's arrays are not the next part's inputs, and the bound is the
/// streams plus the two largest parts (``deviceBytes`` says why two). Each part is the sum of every array it makes that grows with
/// the pass or the context, as if none were freed before the part ends, with
/// two exceptions the code bounds itself and this states as constants: sparse
/// attention walks one token at a time and the expert-major schedule one
/// product of at most 256 rows at a time.
///
/// What it leaves to other terms of the plan: the weights a block reads (the
/// streamed block, its dequantized matrices and the output head's window, in
/// the measured envelope), the routed gather's operands (one run, priced on
/// its own or inside the envelope), the expert pool, the retained state and
/// the block an append replaces, and MLX's buffer cache.
///
/// Measured against MLX's peak at a small synthetic geometry in
/// `DeepSeekV41PrefillPassTests`; at the published geometry it gives the
/// table in `docs/experiments/2026-12-05-v41-prefill-passes.md`.
public struct DeepSeekV41PassTransient: Codable, Equatable, Sendable {
    /// The pass length `T`.
    public let tokens: Int
    /// Positions held once the pass ends, `N`.
    public let context: Int
    /// The widest compressed-key count any selecting block scores, `N /
    /// ratio` at the smallest positive ratio.
    public let keys: Int

    /// The residual stream and its mix, carried from block to block.
    public let streamBytes: UInt64
    /// The token ids' embedding rows and the four streams made from them.
    public let embeddingBytes: UInt64
    /// One `hc_mixes` and the contraction and norm that make a sublayer's
    /// input.
    public let mixBytes: UInt64
    /// One `hc_post`: the branch widened, the residual mixed through `comb`
    /// (`[T, hc, hc, dim]` float32) and the new stream.
    public let expandBytes: UInt64
    /// Attention's projections: the queries, the window entries, the
    /// compressor's rows and the indexer's queries and head weights.
    public let attentionProjectionBytes: UInt64
    /// The indexer's scores over every compressed key: `[T, heads, keys]`
    /// float32 and bfloat16 intermediates and the `[T, keys]` sum.
    public let indexScoreBytes: UInt64
    /// Sparse attention and the grouped output: the key table, every token's
    /// output (the list and the stacked copy), one token's tiles, and the
    /// output projection's operands.
    public let sparseAttentionBytes: UInt64
    /// The MoE: the router, the rounded input, the expert-major contribution
    /// table three times over (the pieces, their join and the reordered
    /// copy), one product of at most 256 rows, the slot sum, the shared
    /// expert and the combined output. Not the gather operands.
    public let feedForwardBytes: UInt64
    /// Engram on its blocks: the rows, their projection, the gate and the
    /// new stream. Zero for a configuration without Engram.
    public let engramBytes: UInt64
    /// The final collapse and norm, of the last row only: the head reads
    /// one row and the model collapses only that one.
    public let headBytes: UInt64
    /// What the host holds for the pass: the index score rows (the pulled
    /// copy, the rows, the masked copy, the previous block's rows still
    /// published, the candidate mask), the Top-K lists, the Engram addresses
    /// and rows, and the routing and expert-major tables.
    public let hostBytes: UInt64

    /// Attention's widest moment: its projections and the larger of the
    /// indexer's scores and sparse attention, which run one after the other.
    public var attentionBytes: UInt64 {
        attentionProjectionBytes + Swift.max(indexScoreBytes, sparseAttentionBytes)
    }

    /// The device part: the streams and the two largest parts.
    ///
    /// Two, not one, because a part's buffers go back to MLX's allocator when
    /// the GPU's completion handler for the command buffer that used them
    /// runs, which can be after the next part has allocated its own: measured
    /// inside a real pass at the synthetic geometry, each block began with
    /// about one block's worth of the block before still allocated (96 KB a
    /// token at 256 tokens), while every part measured on its own stayed
    /// inside its term. The parts run in order, so at most two neighbours
    /// overlap, and the two largest bound any two.
    public var deviceBytes: UInt64 {
        let parts = [
            embeddingBytes, mixBytes, expandBytes, attentionBytes, feedForwardBytes,
            engramBytes, headBytes,
        ].sorted(by: >)
        return streamBytes + parts[0] + parts[1]
    }

    public var totalBytes: UInt64 { deviceBytes + hostBytes }

    /// Rows one expert-major product takes at most
    /// (`DeepSeekV41RoutedExperts.expertMajorRowsPerProduct`).
    static let expertMajorRows = 256
    /// Slots one sparse-attention tile takes (`DeepSeekV41SparseAttention.tileWidth`).
    static let attentionTileWidth = 64

    /// - Parameters:
    ///   - tokens: the pass length `T`.
    ///   - context: positions held once the pass ends, `N` (at least `T`).
    ///   - laterPosition: the pass starts after position 0, so its key table
    ///     carries the window ring before its own rows. A first pass carries
    ///     its rows alone; true is the larger of the two.
    public init(config: DeepSeekV41Config, tokens: Int, context: Int, laterPosition: Bool = true) {
        let f: UInt64 = 4
        let e: UInt64 = 2
        let t = UInt64(Swift.max(0, tokens))
        let n = UInt64(Swift.max(context, tokens))
        let d = UInt64(config.hiddenSize)
        let hc = UInt64(config.hyperConnectionMultiplicity)
        let w = hc * d
        let heads = UInt64(config.numberOfAttentionHeads)
        let hd = UInt64(config.attentionHeadDimension)
        let qr = UInt64(config.queryLowRank)
        let groupsRank = UInt64(config.outputGroups * config.outputLowRank)
        let ih = UInt64(config.indexHeadCount)
        let id = UInt64(config.indexHeadDimension)
        let window = UInt64(config.slidingWindow)
        let topK = UInt64(config.indexTopK)
        let intermediate = UInt64(config.expertIntermediateSize)
        let iterations = UInt64(config.hyperConnectionSinkhornIterations)
        var experts: UInt64 = 1
        var routed: UInt64 = 1
        var smallestRatio = 0
        for block in 0..<config.numberOfLayers {
            experts = Swift.max(experts, UInt64((try? config.expertsPerToken(block: block)) ?? 1))
            routed = Swift.max(
                routed, UInt64((try? config.routedExpertCount(block: block)) ?? 1))
            if let ratio = try? config.compressionRatio(block: block), ratio > 0 {
                smallestRatio = smallestRatio == 0 ? ratio : Swift.min(smallestRatio, ratio)
            }
        }
        let k = smallestRatio > 0 ? n / UInt64(smallestRatio) : 0
        self.tokens = tokens
        self.context = Int(n)
        self.keys = Int(k)

        // An activation's FP8 or FP4 round trip: three float32 copies of it
        // (the magnitudes, the scaled values, the rounded values) and the
        // result in bfloat16.
        func roundTrip(_ elements: UInt64) -> UInt64 { elements * (3 * f + e) }

        streamBytes = t * (w * e + hc * f)
        embeddingBytes = t * (d * e + w * e + hc * f)

        // hc_mixes: the flattened stream in float32 and its square, the
        // projection and its scaling, the Sinkhorn iterations' [hc, hc]
        // tables; the contraction's float32 stream, product and sum; the norm.
        let sinkhorn = (2 * iterations + 4) * hc * (hc + 2) * f
        mixBytes = t * (2 * w * f + 2 * (hc + 2) * hc * f + sinkhorn + 2 * w * f + d * f + d * e
            + 3 * d * f + d * e)

        // hc_post: post x branch, the branch in float32, the residual in
        // float32, comb x residual [hc, hc, dim], its sum, the add, the cast.
        expandBytes = t * (w * f + d * f + w * f + hc * w * f + w * f + w * f + w * e)

        // The query path (wq_a, q_norm, wq_b, the rotary tail written back),
        // the window entries (wkv, kv_norm, rotary, FP8), the compressor's
        // float32 rows, and the indexer's queries and head weights.
        let queries =
            roundTrip(d) + qr * (f + e) + qr * (3 * f + e)
            + roundTrip(qr) + heads * hd * (f + e) + heads * hd * (2 * f + 2 * e)
        let windowEntries = roundTrip(d) + hd * (f + e) + hd * (3 * f + e) + roundTrip(hd)
        let compressor = d * f + 4 * hd * f + hd * e
        let indexQueries = roundTrip(qr) + ih * id * (2 * f + 2 * e) + roundTrip(ih * id)
            + d * f + ih * (2 * f + 2 * e)
        attentionProjectionBytes = t * (queries + windowEntries + compressor + indexQueries)

        // [T, heads, keys]: the einsum in float32 and bfloat16, the rectified,
        // the weighted product in float32, bfloat16 and float32 again; the
        // [T, keys] sum and its rounding; the packed index keys joined across
        // blocks (`index_head_dim / 2 + index_head_dim / 32` B/key, `68 B/key`
        // for 128) and widened once to float32.
        let packedIndexKeyRowBytes: UInt64 =
            id > 0 && id % UInt64(DeepSeekV41PackedKV.indexKeyBlockSize) == 0
            ? UInt64(DeepSeekV41PackedKV.indexKeyRowBytes(indexHeadDimension: Int(id)))
            : (id / 2 + (id + UInt64(DeepSeekV41PackedKV.indexKeyBlockSize) - 1)
                / UInt64(DeepSeekV41PackedKV.indexKeyBlockSize))
        indexScoreBytes =
            t * k * (ih * (f + e + f + f + e + f) + f + e)
            + k * (packedIndexKeyRowBytes + id * f)

        // The key table: a first pass's rows and every compressed row; a
        // later pass's ring, rows and every compressed row at most. Every
        // token's query widened, its output in the list and in the stacked
        // copy, the bfloat16 cast and the inverse rotary; one token's tiles
        // (the key tile widened, two [heads, 64, head_dim] products, the
        // scores); the grouped output's round trip, its einsum and wo_b.
        let table = ((laterPosition ? window : 0) + t + k) * hd * e
        let tiles = (window + topK + UInt64(Self.attentionTileWidth) - 1)
            / UInt64(Self.attentionTileWidth)
        let tile = UInt64(Self.attentionTileWidth)
            * (hd * f + 2 * heads * hd * f + 4 * heads * f) + 4 * heads * hd * f
        let perToken =
            heads * hd * (f + f + f + e + 2 * f + e) + roundTrip(heads * hd)
            + groupsRank * (f + e) + roundTrip(groupsRank) + d * (f + e)
        sparseAttentionBytes = table + t * perToken + tiles * tile

        // The router (the input widened, the scores and their transforms),
        // the rounded input, the contribution table as pieces, joined and
        // reordered, the slot sum, the shared expert (gate and up and their
        // activation, the round trip before w2, the output) and the output;
        // one product of at most 256 rows.
        let router = d * f + 4 * routed * f + 4 * experts * f
        let table3 = 3 * experts * d * f
        let shared =
            roundTrip(d) + 6 * intermediate * f + roundTrip(intermediate) + d * f
        let product =
            UInt64(Self.expertMajorRows)
            * (d * e + 8 * intermediate * f + roundTrip(intermediate) + 2 * d * f)
        feedForwardBytes =
            t * (d * e + router + roundTrip(d) + table3 + d * f + shared + d * (f + e))
            + product

        // Engram: the rows' codes widened and rounded, wkv's round trip and
        // output, the stream and the key in float32, the gate's products,
        // value x gate, the add and the cast.
        if config.engramLayerIDs.isEmpty {
            engramBytes = 0
        } else {
            let columns = UInt64(
                config.engramHeadCount * Swift.max(0, config.engramMaximumNGramSize - 1))
            let rows = columns * UInt64(config.engramHeadDimension)
            let projection = (hc + 1) * d
            engramBytes =
                t * (rows * (1 + f + e) + roundTrip(rows) + projection * (f + e)
                    + 6 * w * f + d * f + w * e + 4 * hc * f)
        }

        headBytes = 2 * w * f + d * (f + e) + 3 * d * f + d * e

        // The host: per (token, key) the pulled scores, the rows, a masked
        // copy, the rows the previous selecting block published and the
        // candidate mask; each row's array header; the Top-K lists; one row's
        // selection scratch; the Engram addresses for every Engram block and
        // one block's rows; the routing ids and weights and the expert-major
        // tables.
        let engramColumns = UInt64(
            config.engramHeadCount * Swift.max(0, config.engramMaximumNGramSize - 1))
        let engramHost =
            config.engramLayerIDs.isEmpty
            ? 0
            : t * (UInt64(config.engramLayerIDs.count) * engramColumns * 8
                + engramColumns * UInt64(config.engramHeadDimension) * (1 + 1))
        hostBytes =
            t * k * (4 + 4 + 4 + 4 + 1)
            + t * 3 * 64
            + t * topK * 8 * 2
            + k * 12
            + engramHost
            + t * experts * (8 + 4 + 8 + 8 + 4 + 4)
    }
}

import Foundation
import MLX
import MLXBridge

/// Qwen Sparse Attention: one of Qwen4's ten attention layers, or the MTP
/// layer (design section 3.5).
///
/// ## What a position attends
///
/// The query at position `p` sees `G(p) = (p + 1) / c` complete groups of `c`
/// keys. While `G(p)` is at most the group budget (`indexer_budget / c`, 512
/// for the released model), every complete group would be selected, so the
/// query attends `0 ... p` densely and the indexer is not evaluated: no
/// index query is normalised or rotated and nothing is scored. Past it, the
/// indexer scores every complete group, `sum_h relu(q_h . K_g) / sqrt(d_i)`
/// in float32, takes the budget's worth by ``Qwen4SparseAttentionTieRule``,
/// and the query attends those groups' positions and its own unfinished group
/// `c * G(p) ... p`. The released model's first selecting position is 2,051.
///
/// The indexer's key half is computed at every position regardless: a group
/// key is needed once the context grows past the budget, and it is a function
/// of the group's own positions only.
///
/// ## Three entry points
///
/// - ``prefill(hidden:geometry:weights:cache:attentionScoreBytes:)``: `T`
///   positions with `T`-row projections and the attention in query blocks.
///   Its rows equal one-position decoding within float32 reassociation, not
///   bit for bit, because MLX's matrix kernels for `T` rows and for one row
///   reduce in different orders.
/// - ``decode(hidden:geometry:weights:cache:)``: one position.
/// - ``verify(hidden:geometry:weights:cache:)``: `K` consecutive positions in
///   one call, each computed with exactly the arithmetic of a one-position
///   decode (design section 7.3): every projection is the one-row kernel on
///   that position's row, every group key is formed from its own `c` rows as
///   decode forms it, and the scores and the attention of position `j` read
///   the same operands, in the same shapes, as a decode at that position. The
///   weights are shared; nothing else is. Its rows are bit-identical to `K`
///   decode calls.
///
/// ## Arithmetic, and whose
///
/// Projections are MLX affine matmuls in the activation dtype. Norms and RoPE
/// are float32 and cast back (mlx-vlm's `_qwen4_rms_norm` and its Metal RoPE
/// kernel). The group key is the float32 mean of the raw keys cast to the
/// activation dtype, then `k_layernorm`, then RoPE at the group's first
/// position (`modeling_qwen4_moe.py` 1343-1348). Scores, softmax and the
/// weighted sum of values are float32, as mlx-vlm's QSA kernel accumulates
/// (`qsa_kernel.py`); transformers' eager path rounds the probabilities to the
/// activation dtype before the value product (1391), which mlx-vlm and mlx-lm
/// do not. The output is `o * sigmoid(gate)` in the activation dtype, then
/// `o_proj`.
public enum Qwen4SparseAttention {
    /// What one position did.
    public struct Row: Sendable, Equatable {
        public let position: Int
        /// The selected groups, ascending; `nil` where the position attends
        /// densely and the indexer was not evaluated.
        public let selectedGroups: [Int]?
        /// The last selected score above the first unselected one, in float32
        /// units in the last place; 0 is a tie the rule decided.
        public let boundaryGapULPs: Int?
    }

    public struct Result {
        /// `[positions, hidden]`, in the hidden states' dtype.
        public let output: MLXArray
        public let rows: [Row]
        /// Positions whose indexer query was scored against the group keys.
        public var scoredRows: Int { rows.filter { $0.selectedGroups != nil }.count }
    }

    /// The default bound on one block's attention scores in a prefill,
    /// `heads * block * keys * 4` bytes: a stated transient term.
    public static let defaultAttentionScoreBytes = 64 << 20

    /// Maximum compressed group keys joined and widened into float32 at once
    /// during prefill indexer scoring (32 blocks of 512 groups at the released
    /// geometry: 12.6 MB of BF16 + float32 group keys).
    public static let defaultIndexerGroupChunk = 16_384

    /// Bound on one indexer score tile's dot-product matrix
    /// `[qBlock, indexer_heads, groupChunk]` in float32 bytes.
    public static let defaultIndexerScoreBytes = 16 << 20

    /// Maximum selecting queries whose top-K selection state is held on the
    /// host in one outer indexer pass.
    public static let defaultIndexerQuerySuperBlock = 2_048

    /// Maximum unique key/value positions gathered into one sparse attention
    /// tile for a pass of `tokens` ending at `length`: one row's budget when
    /// `tokens <= 1`, twice that for multi-row union packing (4,102 positions
    /// at the released geometry), never more than `length`.
    public static func sparseKVTilePositions(
        geometry g: Qwen4SparseAttentionGeometry, length: Int, tokens: Int
    ) -> Int {
        let maxAttended = g.firstSelectingPosition
        let limit = tokens <= 1 ? maxAttended : 2 * maxAttended
        return Swift.min(length, limit)
    }

    struct PrefillPricing {
        let selecting: Int
        let superCount: Int
        let groupChunk: Int
        let scorePairs: Int
        let kvTile: Int
    }

    static func prefillPricing(
        geometry g: Qwen4SparseAttentionGeometry, length: Int, tokens: Int,
        attentionScoreBytes: Int = defaultAttentionScoreBytes
    ) -> PrefillPricing {
        let clampedTokens = Swift.max(0, Swift.min(tokens, length))
        let selecting = Swift.max(
            0, length - Swift.max(length - clampedTokens, g.firstSelectingPosition))
        let groups = length / g.compressRatio
        let superCount = Swift.min(selecting, defaultIndexerQuerySuperBlock)
        let groupChunk = selecting == 0 ? 0 : Swift.min(groups, defaultIndexerGroupChunk)
        let f32 = 4
        let indexerBudget = Swift.min(Swift.max(1, attentionScoreBytes), defaultIndexerScoreBytes)
        let maxPairs = Swift.max(groupChunk, indexerBudget / Swift.max(1, g.indexerHeads * f32))
        let scorePairs: Int
        if selecting == 0 || groupChunk == 0 {
            scorePairs = 0
        } else if superCount >= maxPairs / groupChunk + 1 {
            scorePairs = maxPairs
        } else {
            scorePairs = Swift.min(superCount * groupChunk, maxPairs)
        }
        let kvTile =
            selecting == 0
            ? length
            : sparseKVTilePositions(geometry: g, length: length, tokens: clampedTokens)
        return PrefillPricing(
            selecting: selecting, superCount: superCount, groupChunk: groupChunk,
            scorePairs: scorePairs, kvTile: kvTile)
    }

    /// The float32 operands a prefill of `tokens` positions that ends at
    /// `length` holds at once beside the cache, at worst, in bytes, for a
    /// cache of `elementBytes` per element; the attention score blocks and the
    /// pass's own projections are not in it (design section 4.1).
    ///
    /// The pass holds two bounded sets in turn, and this is the larger,
    /// counting every array each makes as alive at once:
    ///
    /// - the indexer's, when any position selects: one super-tile of float32
    ///   index queries `S_tile x h_i x d_i x 4`, one chunk of group keys
    ///   joined and widened `G_chunk x d_i x (e + 4)`, and one score tile's
    ///   dot products, rectified copy, head sum and scaled scores
    ///   `pairs x 4 x (2 h_i + 2)` where `pairs` is bounded by
    ///   ``defaultIndexerScoreBytes``;
    /// - the attention's: when no position selects, the dense prefix
    ///   `2 x length x kv x d x (e + 4)`; past ``Qwen4SparseAttentionGeometry/firstSelectingPosition``,
    ///   one union-gathered sparse K/V tile of at most ``sparseKVTilePositions(geometry:length:tokens:)``
    ///   positions `2 x tile x (kv x d x (2e + 4) + 4)` (gathered pieces,
    ///   joined copy, float32 cast and gather indices).
    ///
    /// Both terms are `O(1)` in `length` once the context passes the tile
    /// bounds (58.7 MB at the released geometry in BF16 for any context up to
    /// 1M positions), and monotonically non-decreasing in `length` and `tokens`.
    public static func prefillOperandBytes(
        geometry g: Qwen4SparseAttentionGeometry, length: Int, tokens: Int,
        elementBytes e: Int = 2,
        attentionScoreBytes: Int = defaultAttentionScoreBytes,
        quantMode: Qwen4KVQuantMode = .bf16
    ) -> Int {
        let p = prefillPricing(
            geometry: g, length: length, tokens: tokens,
            attentionScoreBytes: attentionScoreBytes)
        let f32 = 4
        let indexer =
            p.selecting == 0
            ? 0
            : p.superCount * g.indexerHeads * g.indexerHeadDimension * f32
                + p.groupChunk * g.indexerHeadDimension * (e + f32)
                + p.scorePairs * f32 * (2 * g.indexerHeads + 2)
        let attention: Int
        if quantMode == .bf16 {
            if p.selecting == 0 {
                attention = 2 * length * g.keyValueHeads * g.headDimension * (e + f32)
            } else {
                attention = 2 * p.kvTile * (g.keyValueHeads * g.headDimension * (2 * e + f32) + f32)
            }
        } else {
            if p.selecting == 0 {
                attention = 2 * length * Qwen4KVQuantization.unpackPerPositionBytes(
                    geometry: g, mode: quantMode, gathered: false)
            } else {
                attention = 2 * p.kvTile * (Qwen4KVQuantization.unpackPerPositionBytes(
                    geometry: g, mode: quantMode, gathered: true) + f32)
            }
        }
        return Swift.max(indexer, attention)
    }

    // MARK: - Entry points

    /// Positions `cache.length ..< cache.length + T` from `hidden` `[T, hidden]`.
    public static func prefill(
        hidden: MLXArray,
        geometry: Qwen4SparseAttentionGeometry,
        weights: Qwen4SparseAttentionWeights,
        cache: inout Qwen4SparseAttentionCache,
        attentionScoreBytes: Int = defaultAttentionScoreBytes
    ) throws -> Result {
        try validate(hidden, geometry, weights, cache)
        guard attentionScoreBytes > 0 else {
            throw Qwen4SparseAttentionError.configuration(
                "attention score bound \(attentionScoreBytes) is not positive")
        }
        let g = geometry
        let c = g.compressRatio
        let n = hidden.shape[0]
        let start = cache.length
        let positions = Array(start..<(start + n))
        let rotary = Qwen4SparseAttentionRotary(geometry: g)
        let projected = project(hidden, positions: positions, g, weights, rotary)

        // Group keys of every group these positions complete, then the cache
        // takes the positions: the reads below are of the blocks it holds.
        let firstNewGroup = start / c
        let endGroups = (start + n) / c
        var completed: MLXArray?
        if endGroups > firstNewGroup {
            let open = cache.rawIndexKeys(from: firstNewGroup * c)
            let raw = open.map { concatenated([$0, projected.rawKeys], axis: 0) }
                ?? projected.rawKeys
            completed = groupKeyRows(
                raw[0..<((endGroups - firstNewGroup) * c)], firstGroup: firstNewGroup, g,
                weights, rotary)
        }
        cache.commit(
            keys: projected.keys, values: projected.values, groupKeys: completed,
            rawIndexKeys: projected.rawKeys)

        // Positions are strictly increasing, so dense rows (`position < firstSelectingPosition`)
        // form a contiguous prefix `0 ..< denseCount` and selecting rows form `denseCount ..< n`.
        let denseCount = Swift.max(0, Swift.min(n, g.firstSelectingPosition - start))
        var rows = positions.map { Row(position: $0, selectedGroups: nil, boundaryGapULPs: nil) }

        // Chunked indexer scoring for selecting positions only, bounding
        // group-key chunks, score tiles and host selection state to O(1).
        if denseCount < n, endGroups > 0 {
            let indexerScoreBudget = Swift.min(attentionScoreBytes, Self.defaultIndexerScoreBytes)
            for superStart in stride(
                from: denseCount, to: n, by: Self.defaultIndexerQuerySuperBlock)
            {
                let superEnd = Swift.min(n, superStart + Self.defaultIndexerQuerySuperBlock)
                let superCount = superEnd - superStart
                let superPositions = Array(positions[superStart..<superEnd])
                let candidateCounts = superPositions.map { g.completeGroups(through: $0) }
                let maxCandidates = candidateCounts[superCount - 1]
                var accumulators = (0..<superCount).map { _ in
                    Qwen4SparseAttentionSelection.TopKAccumulator(
                        budget: g.groupBudget, rule: g.tieRule)
                }
                autoreleasepool {
                    let superQuery = indexQuery(
                        projected.indexQueries[superStart..<superEnd],
                        positions: superPositions, g, weights, rotary)
                    eval(superQuery)
                    for groupStart in stride(
                        from: 0, to: maxCandidates, by: Self.defaultIndexerGroupChunk)
                    {
                        autoreleasepool {
                            let groupEnd = Swift.min(
                                maxCandidates, groupStart + Self.defaultIndexerGroupChunk)
                            let chunkLen = groupEnd - groupStart
                            let chunkGroupKeys = cache.float32GroupKeys(groupStart..<groupEnd)
                            eval(chunkGroupKeys)
                            let qBlock = Swift.max(
                                1,
                                Swift.min(
                                    superCount,
                                    indexerScoreBudget
                                        / Swift.max(1, chunkLen * g.indexerHeads * 4)))
                            for qStart in stride(from: 0, to: superCount, by: qBlock) {
                                let qEnd = Swift.min(superCount, qStart + qBlock)
                                if candidateCounts[qEnd - 1] <= groupStart { continue }
                                autoreleasepool {
                                    let qSlice =
                                        (qStart == 0 && qEnd == superCount)
                                        ? superQuery : superQuery[qStart..<qEnd]
                                    let scores = scoreMatrix(
                                        qSlice, groupKeys: chunkGroupKeys, g)
                                    eval(scores)
                                    let flat = scores.asArray(Float.self)
                                    flat.withUnsafeBufferPointer { buffer in
                                        for local in 0..<(qEnd - qStart) {
                                            let row = qStart + local
                                            let visible =
                                                Swift.min(groupEnd, candidateCounts[row])
                                                - groupStart
                                            if visible > 0 {
                                                accumulators[row].offer(
                                                    scores: buffer, offset: local * chunkLen,
                                                    groupOffset: groupStart, count: visible)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for r in 0..<superCount {
                    rows[superStart + r] = accumulators[r].finish(position: superPositions[r])
                }
            }
        }

        // Attention: dense prefix over 0 ..< (maxDense + 1), then selecting
        // rows packed into union-gathered sparse K/V tiles bounded by
        // `sparseKVTilePositions`.
        let length = start + n
        let perKV = g.heads / g.keyValueHeads
        let queries = projected.queries.asType(.float32)
        var outputs = [MLXArray]()

        if denseCount > 0 {
            autoreleasepool {
                let denseLength = start + denseCount
                let keysT = cache.float32Keys(0..<denseLength).transposed(1, 2, 0)  // [kv, d, L_d]
                let valuesT = cache.float32Values(0..<denseLength).transposed(1, 0, 2)  // [kv, L_d, d]
                let block = Swift.max(
                    1,
                    Swift.min(
                        denseCount,
                        attentionScoreBytes / Swift.max(1, g.heads * denseLength * 4)))
                for first in stride(from: 0, to: denseCount, by: block) {
                    let last = Swift.min(denseCount, first + block)
                    let count = last - first
                    var mask = [Bool](repeating: false, count: count * denseLength)
                    for r in 0..<count {
                        let row = rows[first + r]
                        for position in 0...row.position {
                            mask[r * denseLength + position] = true
                        }
                    }
                    let q = queries[first..<last]
                        .reshaped([count, g.keyValueHeads, perKV, g.headDimension])
                        .transposed(1, 0, 2, 3)
                        .reshaped([g.keyValueHeads, count * perKV, g.headDimension])
                    let scores = (matmul(q, keysT) * g.softmaxScale)
                        .reshaped([g.keyValueHeads, count, perKV, denseLength])
                    let visible = MLXArray(mask, [1, count, 1, denseLength])
                    let probabilities = softmax(
                        which(visible, scores, MLXArray(-Float.infinity)), axis: -1, precise: true)
                    let o = matmul(
                        probabilities.reshaped([g.keyValueHeads, count * perKV, denseLength]),
                        valuesT
                    )
                    .reshaped([g.keyValueHeads, count, perKV, g.headDimension])
                    .transposed(1, 0, 2, 3)
                    .reshaped([count, g.heads * g.headDimension])
                    // One block's scores at a time: left lazy, MLX would schedule
                    // several blocks side by side and hold their scores together.
                    eval(o)
                    outputs.append(o)
                }
            }
        }

        if denseCount < n {
            let kvTileLimit = Self.sparseKVTilePositions(geometry: g, length: length, tokens: n)
            var unionPositions = [Int]()
            var mergedScratch = [Int]()
            unionPositions.reserveCapacity(kvTileLimit)
            mergedScratch.reserveCapacity(kvTileLimit)
            var pendingAttended: [Int]?
            var tileStart = denseCount
            while tileStart < n {
                let firstAttended: [Int]
                if let cached = pendingAttended {
                    firstAttended = cached
                    pendingAttended = nil
                } else {
                    let row = rows[tileStart]
                    firstAttended = Qwen4SparseAttentionSelection.attendedPositions(
                        position: row.position, selectedGroups: row.selectedGroups!,
                        compressRatio: c)
                }
                unionPositions.removeAll(keepingCapacity: true)
                unionPositions.append(contentsOf: firstAttended)
                var tileAttended = [firstAttended]
                var tileEnd = tileStart + 1
                while tileEnd < n {
                    let row = rows[tileEnd]
                    let nextAttended = Qwen4SparseAttentionSelection.attendedPositions(
                        position: row.position, selectedGroups: row.selectedGroups!,
                        compressRatio: c)
                    let added = Self.countAdded(to: unionPositions, from: nextAttended)
                    let nextUnionCount = unionPositions.count + added
                    let nextTileCount = tileEnd - tileStart + 1
                    let maxRowsForUnion = Swift.max(
                        1, attentionScoreBytes / Swift.max(1, g.heads * nextUnionCount * 4))
                    guard nextUnionCount <= kvTileLimit, nextTileCount <= maxRowsForUnion else {
                        pendingAttended = nextAttended
                        break
                    }
                    if added > 0 {
                        Self.mergeSorted(unionPositions, nextAttended, into: &mergedScratch)
                        swap(&unionPositions, &mergedScratch)
                    }
                    tileAttended.append(nextAttended)
                    tileEnd += 1
                }
                autoreleasepool {
                    let count = tileEnd - tileStart
                    let unionCount = unionPositions.count
                    var mask = [Bool](repeating: false, count: count * unionCount)
                    for r in 0..<count {
                        var uIdx = 0
                        let base = r * unionCount
                        for pos in tileAttended[r] {
                            while unionPositions[uIdx] < pos { uIdx += 1 }
                            mask[base + uIdx] = true
                        }
                    }
                    let keysT = cache.float32Keys(at: unionPositions).transposed(1, 2, 0)
                    let valuesT = cache.float32Values(at: unionPositions).transposed(1, 0, 2)
                    let q = queries[tileStart..<tileEnd]
                        .reshaped([count, g.keyValueHeads, perKV, g.headDimension])
                        .transposed(1, 0, 2, 3)
                        .reshaped([g.keyValueHeads, count * perKV, g.headDimension])
                    let scores = (matmul(q, keysT) * g.softmaxScale)
                        .reshaped([g.keyValueHeads, count, perKV, unionCount])
                    let visible = MLXArray(mask, [1, count, 1, unionCount])
                    let probabilities = softmax(
                        which(visible, scores, MLXArray(-Float.infinity)), axis: -1, precise: true)
                    let o = matmul(
                        probabilities.reshaped([g.keyValueHeads, count * perKV, unionCount]),
                        valuesT
                    )
                    .reshaped([g.keyValueHeads, count, perKV, g.headDimension])
                    .transposed(1, 0, 2, 3)
                    .reshaped([count, g.heads * g.headDimension])
                    eval(o)
                    outputs.append(o)
                }
                tileStart = tileEnd
            }
        }

        let attention =
            (outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)).asType(hidden.dtype)
        let output = affineMM(attention * sigmoid(projected.gate), weights.output)
        return Result(output: output, rows: rows)
    }

    private static func countAdded(to lhs: [Int], from rhs: [Int]) -> Int {
        var i = 0
        var j = 0
        var added = 0
        while i < lhs.count && j < rhs.count {
            let a = lhs[i]
            let b = rhs[j]
            if a < b {
                i += 1
            } else if a == b {
                i += 1
                j += 1
            } else {
                added += 1
                j += 1
            }
        }
        added += rhs.count - j
        return added
    }

    private static func mergeSorted(_ lhs: [Int], _ rhs: [Int], into out: inout [Int]) {
        out.removeAll(keepingCapacity: true)
        var i = 0
        var j = 0
        while i < lhs.count && j < rhs.count {
            let a = lhs[i]
            let b = rhs[j]
            if a < b {
                out.append(a)
                i += 1
            } else if a == b {
                out.append(a)
                i += 1
                j += 1
            } else {
                out.append(b)
                j += 1
            }
        }
        if i < lhs.count { out.append(contentsOf: lhs[i...]) }
        if j < rhs.count { out.append(contentsOf: rhs[j...]) }
    }

    /// One position, `hidden` `[1, hidden]`.
    public static func decode(
        hidden: MLXArray,
        geometry: Qwen4SparseAttentionGeometry,
        weights: Qwen4SparseAttentionWeights,
        cache: inout Qwen4SparseAttentionCache
    ) throws -> Result {
        guard hidden.ndim == 2, hidden.shape[0] == 1 else {
            throw Qwen4SparseAttentionError.configuration(
                "decode takes exactly one token, got \(hidden.shape)")
        }
        return try rowInvariant(hidden, geometry, weights, &cache)
    }

    /// `K` consecutive positions, `hidden` `[K, hidden]`, each bit-identical
    /// to a one-position decode. On a rejected tail, the caller truncates the
    /// cache to the last accepted position (``Qwen4SparseAttentionCache/truncate(to:)``).
    public static func verify(
        hidden: MLXArray,
        geometry: Qwen4SparseAttentionGeometry,
        weights: Qwen4SparseAttentionWeights,
        cache: inout Qwen4SparseAttentionCache
    ) throws -> Result {
        try rowInvariant(hidden, geometry, weights, &cache)
    }

    // MARK: - The one-row path

    /// Largest batch width MLX's quantized matmul still runs with the one-row
    /// vector kernel (`qmv`), so a batched projection of `1 ... qmvRowLimit`
    /// rows is bit-identical to `n` one-row decode projections.
    private static let qmvRowLimit = 5

    private static func rowInvariant(
        _ hidden: MLXArray,
        _ g: Qwen4SparseAttentionGeometry,
        _ weights: Qwen4SparseAttentionWeights,
        _ cache: inout Qwen4SparseAttentionCache
    ) throws -> Result {
        try validate(hidden, g, weights, cache)
        let c = g.compressRatio
        let n = hidden.shape[0]
        let start = cache.length
        let rotary = Qwen4SparseAttentionRotary(geometry: g)

        // Phase 1: project in chunks of at most `qmvRowLimit` (so every row
        // runs MLX's vector kernel identically to decode), then form any
        // completed group keys in position order and commit to the cache.
        var allQueries = [MLXArray]()
        var allGates = [MLXArray]()
        var allKeys = [MLXArray]()
        var allValues = [MLXArray]()
        var allIndexQueries = [MLXArray]()
        var allRawKeys = [MLXArray]()
        var first = 0
        while first < n {
            let count = Swift.min(Self.qmvRowLimit, n - first)
            let chunkPositions = Array((start + first)..<(start + first + count))
            let xChunk = (first == 0 && count == n) ? hidden : hidden[first..<(first + count)]
            let p = project(xChunk, positions: chunkPositions, g, weights, rotary)
            allQueries.append(p.queries)
            allGates.append(p.gate)
            allKeys.append(p.keys)
            allValues.append(p.values)
            allIndexQueries.append(p.indexQueries)
            allRawKeys.append(p.rawKeys)
            first += count
        }
        let queries = allQueries.count == 1 ? allQueries[0] : concatenated(allQueries, axis: 0)
        let gates = allGates.count == 1 ? allGates[0] : concatenated(allGates, axis: 0)
        let keys = allKeys.count == 1 ? allKeys[0] : concatenated(allKeys, axis: 0)
        let values = allValues.count == 1 ? allValues[0] : concatenated(allValues, axis: 0)
        let indexQueries =
            allIndexQueries.count == 1
            ? allIndexQueries[0] : concatenated(allIndexQueries, axis: 0)
        let rawKeys = allRawKeys.count == 1 ? allRawKeys[0] : concatenated(allRawKeys, axis: 0)

        var newGroupKeys = [MLXArray]()
        var open = cache.rawIndexKeys(from: start / c * c)
        for j in 0..<n {
            let position = start + j
            open = Qwen4SparseAttentionCache.joined(open, rawKeys[j..<(j + 1)])
            if (position + 1).isMultiple(of: c) {
                newGroupKeys.append(
                    groupKeyRows(open!, firstGroup: (position + 1) / c - 1, g, weights, rotary))
                open = nil
            }
        }
        cache.commit(
            keys: keys,
            values: values,
            groupKeys: newGroupKeys.isEmpty ? nil : concatenated(newGroupKeys, axis: 0),
            rawIndexKeys: rawKeys)

        let selecting = (0..<n).filter { g.selects(at: start + $0) }
        var rows = (0..<n).map {
            Row(position: start + $0, selectedGroups: nil, boundaryGapULPs: nil)
        }
        if !selecting.isEmpty {
            for superStart in stride(
                from: 0, to: selecting.count, by: Self.defaultIndexerQuerySuperBlock)
            {
                let superEnd = Swift.min(
                    selecting.count, superStart + Self.defaultIndexerQuerySuperBlock)
                let superIndices = Array(selecting[superStart..<superEnd])
                let superCount = superIndices.count
                let superPositions = superIndices.map { start + $0 }
                let candidateCounts = superPositions.map { g.completeGroups(through: $0) }
                let maxCandidates = candidateCounts[superCount - 1]
                var accumulators = (0..<superCount).map { _ in
                    Qwen4SparseAttentionSelection.TopKAccumulator(
                        budget: g.groupBudget, rule: g.tieRule)
                }
                autoreleasepool {
                    // One-row `indexQuery` per selecting position so every row
                    // runs the exact same shapes and kernels as one-token decode.
                    let rowQueries = (0..<superCount).map { r in
                        let j = superIndices[r]
                        return indexQuery(
                            indexQueries[j..<(j + 1)], positions: [superPositions[r]],
                            g, weights, rotary)
                    }
                    eval(rowQueries)
                    for groupStart in stride(
                        from: 0, to: maxCandidates, by: Self.defaultIndexerGroupChunk)
                    {
                        autoreleasepool {
                            let groupEnd = Swift.min(
                                maxCandidates, groupStart + Self.defaultIndexerGroupChunk)
                            let chunkLen = groupEnd - groupStart
                            let chunkGroupKeys = cache.float32GroupKeys(groupStart..<groupEnd)
                            eval(chunkGroupKeys)
                            let qBlock = Swift.max(
                                1,
                                Swift.min(
                                    superCount,
                                    Self.defaultIndexerScoreBytes
                                        / Swift.max(1, chunkLen * g.indexerHeads * 4)))
                            for qStart in stride(from: 0, to: superCount, by: qBlock) {
                                let qEnd = Swift.min(superCount, qStart + qBlock)
                                if candidateCounts[qEnd - 1] <= groupStart { continue }
                                autoreleasepool {
                                    var pending = [(row: Int, visible: Int, scores: MLXArray)]()
                                    pending.reserveCapacity(qEnd - qStart)
                                    for r in qStart..<qEnd {
                                        let visible =
                                            Swift.min(groupEnd, candidateCounts[r]) - groupStart
                                        guard visible > 0 else { continue }
                                        let rowKeys =
                                            visible == chunkLen
                                            ? chunkGroupKeys : chunkGroupKeys[0..<visible]
                                        pending.append((
                                            r, visible,
                                            scoreMatrix(rowQueries[r], groupKeys: rowKeys, g)
                                        ))
                                    }
                                    guard !pending.isEmpty else { return }
                                    eval(pending.map(\.scores))
                                    for (r, visible, scores) in pending {
                                        let flat = scores.asArray(Float.self)
                                        flat.withUnsafeBufferPointer { buffer in
                                            accumulators[r].offer(
                                                scores: buffer, offset: 0, groupOffset: groupStart,
                                                count: visible)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for r in 0..<superCount {
                    rows[superIndices[r]] = accumulators[r].finish(position: superPositions[r])
                }
            }
        }

        // Phase 2: attention over each position's own prefix or selection,
        // hoisting the float32 KV widening once when multiple rows attend
        // densely, then gating and projecting `o_proj` in `qmvRowLimit` chunks.
        let perKV = g.heads / g.keyValueHeads
        let denseRows = rows.filter { $0.selectedGroups == nil }
        let useFastSDPA =
            Qwen4MetalKernels.usesMetal(.default)
            && (g.headDimension == 64 || g.headDimension == 96
                || g.headDimension == 128 || g.headDimension == 256)
            && perKV <= 32

        var attentionOutputs = [MLXArray]()
        attentionOutputs.reserveCapacity(n)
        if useFastSDPA {
            let sharedDenseKeys: MLXArray?
            let sharedDenseValues: MLXArray?
            if denseRows.count > 1, let maxDense = denseRows.map(\.position).max() {
                sharedDenseKeys = expandedDimensions(
                    cache.float32Keys(0..<(maxDense + 1)).transposed(1, 0, 2), axis: 0)
                sharedDenseValues = expandedDimensions(
                    cache.float32Values(0..<(maxDense + 1)).transposed(1, 0, 2), axis: 0)
            } else {
                sharedDenseKeys = nil
                sharedDenseValues = nil
            }
            for j in 0..<n {
                let position = start + j
                let k: MLXArray
                let v: MLXArray
                if let selected = rows[j].selectedGroups {
                    let attended = Qwen4SparseAttentionSelection.attendedPositions(
                        position: position, selectedGroups: selected, compressRatio: c)
                    k = expandedDimensions(
                        cache.float32Keys(at: attended).transposed(1, 0, 2), axis: 0)
                    v = expandedDimensions(
                        cache.float32Values(at: attended).transposed(1, 0, 2), axis: 0)
                } else if let sharedDenseKeys, let sharedDenseValues {
                    k = sharedDenseKeys[0..., 0..., 0..<(position + 1), 0...]
                    v = sharedDenseValues[0..., 0..., 0..<(position + 1), 0...]
                } else {
                    k = expandedDimensions(
                        cache.float32Keys(0..<(position + 1)).transposed(1, 0, 2), axis: 0)
                    v = expandedDimensions(
                        cache.float32Values(0..<(position + 1)).transposed(1, 0, 2), axis: 0)
                }
                let q = queries[j..<(j + 1)].asType(.float32)
                    .reshaped([1, g.heads, 1, g.headDimension])
                let o = MLXFast.scaledDotProductAttention(
                    queries: q, keys: k, values: v, scale: g.softmaxScale, mask: .none
                ).reshaped([1, g.heads * g.headDimension]).asType(hidden.dtype)
                attentionOutputs.append(o)
            }
        } else {
            let sharedDenseKeysT: MLXArray?
            let sharedDenseValuesT: MLXArray?
            if denseRows.count > 1, let maxDense = denseRows.map(\.position).max() {
                sharedDenseKeysT = cache.float32Keys(0..<(maxDense + 1)).transposed(1, 2, 0)
                sharedDenseValuesT = cache.float32Values(0..<(maxDense + 1)).transposed(1, 0, 2)
            } else {
                sharedDenseKeysT = nil
                sharedDenseValuesT = nil
            }
            for j in 0..<n {
                let position = start + j
                let keysT: MLXArray
                let valuesT: MLXArray
                if let selected = rows[j].selectedGroups {
                    let attended = Qwen4SparseAttentionSelection.attendedPositions(
                        position: position, selectedGroups: selected, compressRatio: c)
                    keysT = cache.float32Keys(at: attended).transposed(1, 2, 0)
                    valuesT = cache.float32Values(at: attended).transposed(1, 0, 2)
                } else if let sharedDenseKeysT, let sharedDenseValuesT {
                    keysT = sharedDenseKeysT[0..., 0..., 0..<(position + 1)]
                    valuesT = sharedDenseValuesT[0..., 0..<(position + 1), 0...]
                } else {
                    keysT = cache.float32Keys(0..<(position + 1)).transposed(1, 2, 0)
                    valuesT = cache.float32Values(0..<(position + 1)).transposed(1, 0, 2)
                }
                let q = queries[j..<(j + 1)].asType(.float32)
                    .reshaped([g.keyValueHeads, perKV, g.headDimension])
                let scores = matmul(q, keysT) * g.softmaxScale
                let probabilities = softmax(scores, axis: -1, precise: true)
                let o = matmul(probabilities, valuesT)
                    .reshaped([1, g.heads * g.headDimension])
                    .asType(hidden.dtype)
                attentionOutputs.append(o)
            }
        }
        let attention =
            attentionOutputs.count == 1
            ? attentionOutputs[0] : concatenated(attentionOutputs, axis: 0)
        let gated = attention * sigmoid(gates)
        let output: MLXArray
        if n <= Self.qmvRowLimit {
            output = affineMM(gated, weights.output)
        } else {
            var chunks = [MLXArray]()
            var outFirst = 0
            while outFirst < n {
                let count = Swift.min(Self.qmvRowLimit, n - outFirst)
                chunks.append(affineMM(gated[outFirst..<(outFirst + count)], weights.output))
                outFirst += count
            }
            output = concatenated(chunks, axis: 0)
        }
        return Result(output: output, rows: rows)
    }

    // MARK: - Pieces

    /// The projections of `x` `[n, hidden]` at `positions`.
    struct Projected {
        /// `[n, heads, head_dim]`, after `q_norm` and RoPE.
        let queries: MLXArray
        /// `[n, heads * head_dim]`.
        let gate: MLXArray
        /// `[n, kv_heads, head_dim]`, after `k_norm` and RoPE.
        let keys: MLXArray
        /// `[n, kv_heads, head_dim]`.
        let values: MLXArray
        /// `[n, indexer_heads, indexer_head_dim]`, before `q_layernorm`.
        let indexQueries: MLXArray
        /// `[n, indexer_head_dim]`.
        let rawKeys: MLXArray
    }

    static func project(
        _ x: MLXArray, positions: [Int], _ g: Qwen4SparseAttentionGeometry,
        _ w: Qwen4SparseAttentionWeights, _ rotary: Qwen4SparseAttentionRotary
    ) -> Projected {
        let n = x.shape[0]
        let d = g.headDimension
        let qgRaw: MLXArray
        let kRaw: MLXArray
        let vRaw: MLXArray
        let index: MLXArray
        if let merged = w.mergedInputProjection {
            let all = affineMM(x, merged)
            let qgDim = g.heads * 2 * d
            let kvDim = g.keyValueHeads * d
            qgRaw = all[0..., 0..<qgDim]
            kRaw = all[0..., qgDim..<(qgDim + kvDim)]
            vRaw = all[0..., (qgDim + kvDim)..<(qgDim + 2 * kvDim)]
            index = all[0..., (qgDim + 2 * kvDim)...]
        } else {
            qgRaw = affineMM(x, w.queryAndGate)
            kRaw = affineMM(x, w.key)
            vRaw = affineMM(x, w.value)
            index = affineMM(x, w.indexerProjection)
        }
        let (cosines, sines) = rotary.trigArrays(positions, extraMiddleDims: 1)
        let qg = qgRaw.reshaped([n, g.heads, 2 * d])
        let queries = rotary.apply(
            Qwen4SparseAttentionNorm.apply(qg[0..., 0..., 0..<d], weight: w.queryNorm, geometry: g),
            cosines: cosines, sines: sines)
        let gate = qg[0..., 0..., d...].reshaped([n, g.heads * d])
        let keys = rotary.apply(
            Qwen4SparseAttentionNorm.apply(
                kRaw.reshaped([n, g.keyValueHeads, d]), weight: w.keyNorm,
                geometry: g),
            cosines: cosines, sines: sines)
        let values = vRaw.reshaped([n, g.keyValueHeads, d])
        let split = g.indexerHeads * g.indexerHeadDimension
        return Projected(
            queries: queries, gate: gate, keys: keys, values: values,
            indexQueries: index[0..., 0..<split]
                .reshaped([n, g.indexerHeads, g.indexerHeadDimension]),
            rawKeys: index[0..., split...])
    }

    /// Group keys of `raw` `[m * c, indexer_head_dim]`, the rows of groups
    /// `firstGroup ..< firstGroup + m`.
    static func groupKeyRows(
        _ raw: MLXArray, firstGroup: Int, _ g: Qwen4SparseAttentionGeometry,
        _ w: Qwen4SparseAttentionWeights, _ rotary: Qwen4SparseAttentionRotary
    ) -> MLXArray {
        let c = g.compressRatio
        let m = raw.shape[0] / c
        let means = raw.reshaped([m, c, g.indexerHeadDimension]).asType(.float32)
            .mean(axis: 1).asType(raw.dtype)
        return rotary.apply(
            Qwen4SparseAttentionNorm.apply(means, weight: w.indexerKeyNorm, geometry: g),
            positions: (firstGroup..<(firstGroup + m)).map { $0 * c })
    }

    /// `q_layernorm`, then RoPE, in float32: `[n, indexer_heads, indexer_head_dim]`.
    static func indexQuery(
        _ raw: MLXArray, positions: [Int], _ g: Qwen4SparseAttentionGeometry,
        _ w: Qwen4SparseAttentionWeights, _ rotary: Qwen4SparseAttentionRotary
    ) -> MLXArray {
        rotary.apply(
            Qwen4SparseAttentionNorm.apply(raw, weight: w.indexerQueryNorm, geometry: g),
            positions: positions
        ).asType(.float32)
    }

    /// `sum_h relu(q_h . K_g) / sqrt(d_i)` in float32: `[n, groups]`.
    static func scoreMatrix(
        _ query: MLXArray, groupKeys: MLXArray, _ g: Qwen4SparseAttentionGeometry
    ) -> MLXArray {
        let n = query.shape[0]
        let groups = groupKeys.shape[0]
        let dots = matmul(
            query.reshaped([n * g.indexerHeads, g.indexerHeadDimension]),
            groupKeys.asType(.float32).transposed(1, 0)
        ).reshaped([n, g.indexerHeads, groups])
        return maximum(dots, MLXArray(Float(0))).sum(axis: 1)
            / Float(Double(g.indexerHeadDimension).squareRoot())
    }

    static func selection(
        _ scores: [Float], position: Int, _ g: Qwen4SparseAttentionGeometry
    ) -> Row {
        let selected = Qwen4SparseAttentionSelection.select(
            scores: scores, budget: g.groupBudget, rule: g.tieRule)
        return Row(
            position: position, selectedGroups: selected,
            boundaryGapULPs: Qwen4SparseAttentionSelection.boundaryGap(
                scores: scores, selected: selected))
    }

    private static func validate(
        _ hidden: MLXArray, _ g: Qwen4SparseAttentionGeometry,
        _ weights: Qwen4SparseAttentionWeights, _ cache: Qwen4SparseAttentionCache
    ) throws {
        guard hidden.ndim == 2, hidden.shape[0] > 0, hidden.shape[1] == g.hiddenSize,
            hidden.dtype.isFloatingPoint
        else {
            throw Qwen4SparseAttentionError.configuration(
                "hidden states must be [tokens, \(g.hiddenSize)] floating point; got "
                    + "\(hidden.shape) \(hidden.dtype)")
        }
        guard cache.geometry == g else {
            throw Qwen4SparseAttentionError.configuration(
                "the cache was made for a different geometry")
        }
        try weights.validate(for: g)
    }
}

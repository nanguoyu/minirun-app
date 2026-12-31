import Foundation
import MLX
import MLXBridge

/// A Qwen Sparse Attention geometry, weight set or call that cannot be run as
/// stated. The message names the shapes or positions involved.
public enum Qwen4SparseAttentionError: Error, CustomStringConvertible, Equatable {
    case configuration(String)

    public var description: String {
        switch self {
        case .configuration(let detail): return "Qwen4 sparse attention: \(detail)"
        }
    }
}

/// How the stored weight of an offset-one RMSNorm is to be read.
///
/// Artifact A stores `w` and the norm scales by `1 + w`; artifact B stores the
/// folded `1 + w` (design section 1.2). A manifest field, not a branch on an
/// artifact's name (ADR 0026 decision 1).
public enum Qwen4SparseAttentionNormConvention: String, Sendable, Equatable {
    case offsetOne = "offset_one"
    case folded
}

/// Which of two equal scores wins the last place of the indexer's budget.
///
/// The publisher's references disagree, so this is a property of the
/// reference an artifact is gated against, not of the model:
///
/// - ``lowerGroupIndex``: mlx-lm `QSAIndexer` (`mlx_lm/models/qwen4_exp/layers.py`
///   291 at `3c5fda5`, artifact B's reference) takes
///   `argpartition(-scores, k - 1)[..., :k]`. MLX's argpartition orders by
///   value and then by index (the CPU comparator is `v1 < v2 || (v1 == v2 &&
///   a < b)`; Metal and CUDA run a stable merge sort), so the lower index
///   comes first among equal scores. transformers' deterministic path, a
///   stable descending sort (`modeling_qwen4_moe.py` 1108), agrees.
/// - ``higherGroupIndex``: mlx-vlm `Qwen4ExpQSAIndexer`
///   (`mlx_vlm/models/qwen4_exp/language.py` 1026 at `d3effe6`, artifact A's
///   reference) takes `argpartition(scores, kth=-k)[..., -k:]`, the end of the
///   same ascending order, so the higher index wins.
///
/// transformers' default `scores.topk(k)` leaves the order unspecified.
///
/// Ties are not a corner case. A group's score is a sum of rectified dot
/// products, so every group whose dot products are all negative scores exactly
/// zero; when fewer groups than the budget score above zero, the last places
/// are filled from a tie of zeros and this rule alone decides which.
public enum Qwen4SparseAttentionTieRule: String, Sendable, Equatable {
    case lowerGroupIndex = "lower"
    case higherGroupIndex = "higher"
}

/// One QSA layer's dimensions and constants (design section 3.5).
///
/// Plain parameters, so that the operator compiles without the model's
/// configuration type; the runner fills them from the configuration and the
/// manifest. ``published(normConvention:tieRule:)`` gives the released model's.
public struct Qwen4SparseAttentionGeometry: Sendable, Equatable {
    public let hiddenSize: Int
    public let heads: Int
    public let keyValueHeads: Int
    public let headDimension: Int
    /// `int(head_dim * partial_rotary_factor)`: the leading channels RoPE
    /// rotates, in both the attention heads and the indexer heads.
    public let rotaryDimension: Int
    public let ropeTheta: Double
    public let indexerHeads: Int
    public let indexerHeadDimension: Int
    /// `indexer_budget`, in tokens.
    public let indexerBudget: Int
    /// `indexer_compress_ratio`: positions a group, groups aligned to 0.
    public let compressRatio: Int
    public let normEpsilon: Float
    public let normConvention: Qwen4SparseAttentionNormConvention
    public let tieRule: Qwen4SparseAttentionTieRule

    public init(
        hiddenSize: Int,
        heads: Int,
        keyValueHeads: Int,
        headDimension: Int,
        rotaryDimension: Int,
        ropeTheta: Double,
        indexerHeads: Int,
        indexerHeadDimension: Int,
        indexerBudget: Int,
        compressRatio: Int,
        normEpsilon: Float,
        normConvention: Qwen4SparseAttentionNormConvention,
        tieRule: Qwen4SparseAttentionTieRule
    ) throws {
        guard hiddenSize > 0, heads > 0, keyValueHeads > 0, headDimension > 0,
            heads.isMultiple(of: keyValueHeads)
        else {
            throw Qwen4SparseAttentionError.configuration(
                "hidden \(hiddenSize), \(heads) heads over \(keyValueHeads) key-value heads of "
                    + "\(headDimension) do not describe grouped attention")
        }
        guard rotaryDimension > 0, rotaryDimension.isMultiple(of: 2),
            rotaryDimension <= headDimension, rotaryDimension <= indexerHeadDimension
        else {
            throw Qwen4SparseAttentionError.configuration(
                "rotary dimension \(rotaryDimension) must be even, positive and no wider than "
                    + "the head (\(headDimension)) or the indexer head (\(indexerHeadDimension))")
        }
        guard ropeTheta.isFinite, ropeTheta > 1 else {
            throw Qwen4SparseAttentionError.configuration("rope theta \(ropeTheta) is not > 1")
        }
        guard indexerHeads > 0, indexerHeadDimension > 0, compressRatio > 0,
            indexerBudget >= compressRatio, indexerBudget.isMultiple(of: compressRatio)
        else {
            throw Qwen4SparseAttentionError.configuration(
                "indexer of \(indexerHeads) heads of \(indexerHeadDimension), budget "
                    + "\(indexerBudget) and compress ratio \(compressRatio): the budget must be a "
                    + "positive multiple of the ratio")
        }
        guard normEpsilon.isFinite, normEpsilon > 0 else {
            throw Qwen4SparseAttentionError.configuration("norm epsilon \(normEpsilon)")
        }
        self.hiddenSize = hiddenSize
        self.heads = heads
        self.keyValueHeads = keyValueHeads
        self.headDimension = headDimension
        self.rotaryDimension = rotaryDimension
        self.ropeTheta = ropeTheta
        self.indexerHeads = indexerHeads
        self.indexerHeadDimension = indexerHeadDimension
        self.indexerBudget = indexerBudget
        self.compressRatio = compressRatio
        self.normEpsilon = normEpsilon
        self.normConvention = normConvention
        self.tieRule = tieRule
    }

    /// `Qwen/Qwen4-35B-A3B` at `849378c8`, `config.json`: hidden 2,048, 16
    /// heads over 2 key-value heads of 256, partial rotary factor 0.25 (64
    /// channels), theta 10,000,000, an indexer of 4 query heads and 1 key head
    /// of 128, budget 2,048 tokens in groups of 4, epsilon 1e-6.
    public static func published(
        normConvention: Qwen4SparseAttentionNormConvention,
        tieRule: Qwen4SparseAttentionTieRule
    ) -> Qwen4SparseAttentionGeometry {
        // The constants above always validate.
        try! Qwen4SparseAttentionGeometry(
            hiddenSize: 2048, heads: 16, keyValueHeads: 2, headDimension: 256,
            rotaryDimension: 64, ropeTheta: 10_000_000, indexerHeads: 4,
            indexerHeadDimension: 128, indexerBudget: 2048, compressRatio: 4,
            normEpsilon: 1e-6, normConvention: normConvention, tieRule: tieRule)
    }

    /// `indexer_budget // indexer_compress_ratio`: groups a query selects.
    public var groupBudget: Int { indexerBudget / compressRatio }

    /// `head_dim ** -0.5`.
    public var softmaxScale: Float { Float(1 / Double(headDimension).squareRoot()) }

    /// Complete groups visible to the query at `position`: `(p + 1) // c`
    /// (`select_compression_indices`, `modeling_qwen4_moe.py` 1217-1222).
    public func completeGroups(through position: Int) -> Int { (position + 1) / compressRatio }

    /// Whether the query at `position` is scored and selects. Below or at the
    /// budget every complete group would be selected, so attention is dense
    /// causal attention and the indexer is not evaluated.
    public func selects(at position: Int) -> Bool {
        completeGroups(through: position) > groupBudget
    }

    /// The first position that selects: `(budget / c + 1) * c - 1`, which is
    /// 2,051 for the published constants (positions 2,048 to 2,050 still see
    /// 512 complete groups).
    public var firstSelectingPosition: Int { (groupBudget + 1) * compressRatio - 1 }
}

/// One QSA layer's tensors. Every projection is an MLX affine tensor with its
/// own bit width and group size (design section 1.1: 8-bit g64 in both
/// artifacts, but the operator reads them from the tensor).
public struct Qwen4SparseAttentionWeights {
    /// `q_proj`: `[heads * head_dim * 2, hidden]`. Each head's 512 outputs are
    /// its query and then its output gate (`modeling_qwen4_moe.py` 1439-1442).
    public let queryAndGate: AffineWeights
    /// `k_proj`: `[kv_heads * head_dim, hidden]`.
    public let key: AffineWeights
    /// `v_proj`: `[kv_heads * head_dim, hidden]`.
    public let value: AffineWeights
    /// `o_proj`: `[hidden, heads * head_dim]`.
    public let output: AffineWeights
    /// `q_norm`, `k_norm`: `[head_dim]`, in the geometry's norm convention.
    public let queryNorm: MLXArray
    public let keyNorm: MLXArray
    /// `indexer.index_qk_proj`: `[(indexer_heads + 1) * indexer_head_dim, hidden]`,
    /// the query heads first and the one key head last.
    public let indexerProjection: AffineWeights
    /// `indexer.q_layernorm`, `indexer.k_layernorm`: `[indexer_head_dim]`.
    public let indexerQueryNorm: MLXArray
    public let indexerKeyNorm: MLXArray
    /// Optional row-concatenated `[q_proj | k_proj | v_proj | index_qk_proj]`
    /// sharing the same underlying memory as the four slices above.
    public let mergedInputProjection: AffineWeights?

    public init(
        queryAndGate: AffineWeights,
        key: AffineWeights,
        value: AffineWeights,
        output: AffineWeights,
        queryNorm: MLXArray,
        keyNorm: MLXArray,
        indexerProjection: AffineWeights,
        indexerQueryNorm: MLXArray,
        indexerKeyNorm: MLXArray,
        mergedInputProjection: AffineWeights? = nil
    ) {
        self.queryAndGate = queryAndGate
        self.key = key
        self.value = value
        self.output = output
        self.queryNorm = queryNorm
        self.keyNorm = keyNorm
        self.indexerProjection = indexerProjection
        self.indexerQueryNorm = indexerQueryNorm
        self.indexerKeyNorm = indexerKeyNorm
        self.mergedInputProjection = mergedInputProjection
    }

    /// Refuses a weight set whose shapes do not match `geometry`.
    public func validate(for geometry: Qwen4SparseAttentionGeometry) throws {
        let g = geometry
        func check(_ name: String, _ w: AffineWeights, out: Int, in inFeatures: Int) throws {
            guard w.experts == nil, w.outFeatures == out, w.inFeatures == inFeatures else {
                throw Qwen4SparseAttentionError.configuration(
                    "\(name) is [\(w.outFeatures), \(w.inFeatures)]"
                        + (w.experts.map { " in a stack of \($0)" } ?? "")
                        + "; the geometry needs [\(out), \(inFeatures)]")
            }
        }
        try check("q_proj", queryAndGate, out: g.heads * g.headDimension * 2, in: g.hiddenSize)
        try check("k_proj", key, out: g.keyValueHeads * g.headDimension, in: g.hiddenSize)
        try check("v_proj", value, out: g.keyValueHeads * g.headDimension, in: g.hiddenSize)
        try check("o_proj", output, out: g.hiddenSize, in: g.heads * g.headDimension)
        try check(
            "index_qk_proj", indexerProjection,
            out: (g.indexerHeads + 1) * g.indexerHeadDimension, in: g.hiddenSize)
        if let merged = mergedInputProjection {
            let totalOut =
                g.heads * g.headDimension * 2
                + 2 * g.keyValueHeads * g.headDimension
                + (g.indexerHeads + 1) * g.indexerHeadDimension
            try check("merged_qkv_index_proj", merged, out: totalOut, in: g.hiddenSize)
        }
        for (name, vector, width) in [
            ("q_norm", queryNorm, g.headDimension), ("k_norm", keyNorm, g.headDimension),
            ("q_layernorm", indexerQueryNorm, g.indexerHeadDimension),
            ("k_layernorm", indexerKeyNorm, g.indexerHeadDimension),
        ] {
            guard vector.shape == [width], vector.dtype.isFloatingPoint else {
                throw Qwen4SparseAttentionError.configuration(
                    "\(name) is \(vector.shape) \(vector.dtype); the geometry needs [\(width)]")
            }
        }
    }
}

/// `Qwen4MoeTextRMSNorm` (`modeling_qwen4_moe.py` 76-96, mlx-vlm
/// `language.py` 742-769): in float32, `x * rsqrt(mean(x^2) + eps)` times
/// `1 + w` (offset one) or the stored weight (folded), cast back to `x`'s dtype.
enum Qwen4SparseAttentionNorm {
    static func apply(
        _ x: MLXArray, weight: MLXArray, geometry: Qwen4SparseAttentionGeometry
    ) -> MLXArray {
        let mode: Qwen4MetalKernels.RMSNormMode =
            geometry.normConvention == .offsetOne ? .offsetOne : .foldedFloat32
        if let fused = Qwen4MetalKernels.groupedRMSNorm(
            x, weight: weight, groupSize: nil, eps: geometry.normEpsilon, mode: mode)
        {
            return fused
        }
        return applyReference(x, weight: weight, geometry: geometry)
    }

    static func applyReference(
        _ x: MLXArray, weight: MLXArray, geometry: Qwen4SparseAttentionGeometry
    ) -> MLXArray {
        let y = x.asType(.float32)
        let scaled = y * rsqrt(mean(y * y, axis: -1, keepDims: true) + geometry.normEpsilon)
        let w = weight.asType(.float32)
        let scale: MLXArray
        switch geometry.normConvention {
        case .offsetOne: scale = w + Float(1)
        case .folded: scale = w
        }
        return (scaled * scale).asType(x.dtype)
    }
}

/// Partial rotary embedding, half split (`rotate_half`, `modeling_qwen4_moe.py`
/// 1247-1289): channel `i < r / 2` pairs with `i + r / 2`, and channels from
/// `r` on pass through.
///
/// The frequencies are `1 / theta^(2i / r)` rounded to float32, and the angle
/// is the float32 product `Float(p) * inv_freq`, which is where both the
/// transformers table (`position_ids.float() * inv_freq`, 1084) and mlx-vlm's
/// Metal kernel round it. The cosine and sine are taken in float64 from that
/// float32 angle and rounded once, as V4.1's table does. The rotation is
/// computed in float32 and cast back, as mlx-vlm's kernel does; transformers
/// first casts the cosines to the activation dtype (1090), which differs at
/// BF16 by the rounding of the cosine and is the one place the two
/// references themselves disagree here.
public struct Qwen4SparseAttentionRotary: Sendable, Equatable {
    public let dimension: Int
    public let inverseFrequencies: [Float]

    public init(dimension: Int, theta: Double) {
        self.dimension = dimension
        self.inverseFrequencies = (0..<(dimension / 2)).map { pair in
            let exponent = Double(Float(2 * pair) / Float(dimension))
            return 1 / Float(Foundation.pow(theta, exponent))
        }
    }

    public init(geometry: Qwen4SparseAttentionGeometry) {
        self.init(dimension: geometry.rotaryDimension, theta: geometry.ropeTheta)
    }

    /// `[positions.count, dimension / 2]` cosines and sines.
    func table(_ positions: [Int]) -> (cosines: [Float], sines: [Float]) {
        var cosines = [Float]()
        var sines = [Float]()
        cosines.reserveCapacity(positions.count * inverseFrequencies.count)
        sines.reserveCapacity(positions.count * inverseFrequencies.count)
        for position in positions {
            for frequency in inverseFrequencies {
                let angle = Float(position) * frequency
                cosines.append(Float(Foundation.cos(Double(angle))))
                sines.append(Float(Foundation.sin(Double(angle))))
            }
        }
        return (cosines, sines)
    }

    /// Writes `[cos(p0), sin(p0), cos(p1), sin(p1)]` directly into `destination`
    /// (`4 * (dimension / 2)` floats) with zero heap allocations, matching
    /// ``table(_:)`` bit-for-bit.
    func writePair(position0: Int, position1: Int, into destination: UnsafeMutablePointer<Float>) {
        let half = inverseFrequencies.count
        let p0 = Float(position0)
        let p1 = Float(position1)
        for i in 0..<half {
            let frequency = inverseFrequencies[i]
            let a0 = p0 * frequency
            destination[i] = Float(Foundation.cos(Double(a0)))
            destination[half + i] = Float(Foundation.sin(Double(a0)))
            let a1 = p1 * frequency
            destination[2 * half + i] = Float(Foundation.cos(Double(a1)))
            destination[3 * half + i] = Float(Foundation.sin(Double(a1)))
        }
    }

    /// Precomputed `[positions.count, 1, dimension / 2]` cosines and sines for
    /// sharing across `[n, heads, width]` tensors at the same positions.
    func trigArrays(_ positions: [Int], extraMiddleDims: Int = 1) -> (cosines: MLXArray, sines: MLXArray) {
        let half = dimension / 2
        let (c, s) = table(positions)
        var shape = [positions.count]
        shape.append(contentsOf: repeatElement(1, count: extraMiddleDims))
        shape.append(half)
        return (MLXArray(c, shape), MLXArray(s, shape))
    }

    /// Rotates `x`, `[n, width]` or `[n, heads, width]` with precomputed
    /// cosines and sines broadcastable to `x`'s leading dimensions.
    func apply(_ x: MLXArray, cosines: MLXArray, sines: MLXArray) -> MLXArray {
        if let fused = Qwen4MetalKernels.qsaPartialRoPE(
            x, cosines: cosines, sines: sines, dimension: dimension)
        {
            return fused
        }
        return applyReference(x, cosines: cosines, sines: sines)
    }

    func applyReference(_ x: MLXArray, cosines: MLXArray, sines: MLXArray) -> MLXArray {
        let half = dimension / 2
        let width = x.shape[x.ndim - 1]
        let y = x.asType(.float32)
        let first = y[.ellipsis, 0..<half]
        let second = y[.ellipsis, half..<dimension]
        var parts = [first * cosines - second * sines, second * cosines + first * sines]
        if width > dimension { parts.append(y[.ellipsis, dimension...]) }
        return concatenated(parts, axis: -1).asType(x.dtype)
    }

    /// Rotates `x`, `[n, width]` or `[n, heads, width]` with one position per
    /// leading row, on its first ``dimension`` channels.
    func apply(_ x: MLXArray, positions: [Int]) -> MLXArray {
        precondition(x.shape[0] == positions.count && x.ndim >= 2)
        let (cosines, sines) = trigArrays(positions, extraMiddleDims: x.ndim - 2)
        return apply(x, cosines: cosines, sines: sines)
    }
}

/// The indexer's choice of groups for one query, on the host.
///
/// The score matrix is pulled once per call and the choice is made here,
/// as V4.1's indexer does, so that the tie rule is a stated comparison rather
/// than a property of a device kernel.
public enum Qwen4SparseAttentionSelection {
    /// The `budget` highest of `scores` (one per candidate group, `0 ..< n`),
    /// ties broken by `rule`, as a set sorted ascending.
    public static func select(
        scores: [Float], budget: Int, rule: Qwen4SparseAttentionTieRule
    ) -> [Int] {
        guard budget < scores.count else { return Array(scores.indices) }
        let ordered = scores.indices.sorted { left, right in
            let a = scores[left]
            let b = scores[right]
            if a == b || (a.isNaN && b.isNaN) {
                return rule == .lowerGroupIndex ? left < right : left > right
            }
            // Scores are sums of rectified products of finite values, so NaN
            // cannot arise; the predicate is still total.
            if a.isNaN { return false }
            if b.isNaN { return true }
            return a > b
        }
        return ordered.prefix(budget).sorted()
    }

    /// How far the last selected score is above the first unselected one, in
    /// float32 units in the last place. Zero is a tie the rule decided.
    public static func boundaryGap(scores: [Float], selected: [Int]) -> Int? {
        guard selected.count < scores.count, !selected.isEmpty else { return nil }
        let chosen = Set(selected)
        let lowestSelected = selected.map { scores[$0] }.min()!
        let highestOther = scores.indices.lazy.filter { !chosen.contains($0) }
            .map { scores[$0] }.max()!
        return ulpDistance(lowestSelected, highestOther)
    }

    /// Distance in float32 ULPs between two float values.
    static func ulpDistance(_ a: Float, _ b: Float) -> Int {
        abs(ordered(a) - ordered(b))
    }

    /// One candidate group's float32 score and group index (8 bytes).
    struct ScoredGroup {
        var score: Float
        var group: Int32
    }

    /// Maintains the `budget + 1` highest-scoring candidate groups for one query
    /// across streamed score chunks, using the exact total order of
    /// ``select(scores:budget:rule:)``.
    struct TopKAccumulator {
        let budget: Int
        let rule: Qwen4SparseAttentionTieRule
        /// Capacity `budget + 1`. Once full, arranged as a min-heap under
        /// `isBetter` so `heap[0]` is the worst retained candidate.
        private var heap: [ScoredGroup]

        init(budget: Int, rule: Qwen4SparseAttentionTieRule) {
            self.budget = budget
            self.rule = rule
            self.heap = []
            self.heap.reserveCapacity(budget + 1)
        }

        @inline(__always)
        static func isBetter(
            _ leftScore: Float, _ leftGroup: Int32,
            _ rightScore: Float, _ rightGroup: Int32,
            rule: Qwen4SparseAttentionTieRule
        ) -> Bool {
            if leftScore == rightScore || (leftScore.isNaN && rightScore.isNaN) {
                return rule == .lowerGroupIndex ? leftGroup < rightGroup : leftGroup > rightGroup
            }
            if leftScore.isNaN { return false }
            if rightScore.isNaN { return true }
            return leftScore > rightScore
        }

        @inline(__always)
        private func isWorse(_ a: ScoredGroup, _ b: ScoredGroup) -> Bool {
            Self.isBetter(b.score, b.group, a.score, a.group, rule: rule)
        }

        mutating func offer(
            scores: UnsafeBufferPointer<Float>, offset: Int, groupOffset: Int, count: Int
        ) {
            guard count > 0 else { return }
            precondition(groupOffset + count - 1 <= Int(Int32.max))
            let limit = budget + 1
            var i = 0
            if heap.count < limit {
                let take = Swift.min(count, limit - heap.count)
                while i < take {
                    heap.append(
                        ScoredGroup(score: scores[offset + i], group: Int32(groupOffset + i)))
                    i += 1
                }
                if heap.count == limit {
                    var start = limit / 2 - 1
                    while start >= 0 {
                        siftDown(start)
                        start -= 1
                    }
                }
            }
            guard heap.count == limit else { return }
            while i < count {
                let score = scores[offset + i]
                let group = Int32(groupOffset + i)
                let root = heap[0]
                if Self.isBetter(score, group, root.score, root.group, rule: rule) {
                    heap[0] = ScoredGroup(score: score, group: group)
                    siftDown(0)
                }
                i += 1
            }
        }

        private mutating func siftDown(_ index: Int) {
            let count = heap.count
            var parent = index
            while true {
                let left = 2 * parent + 1
                if left >= count { break }
                var smallest = left
                let right = left + 1
                if right < count && isWorse(heap[right], heap[left]) {
                    smallest = right
                }
                if !isWorse(heap[smallest], heap[parent]) { break }
                heap.swapAt(parent, smallest)
                parent = smallest
            }
        }

        func finish(position: Int) -> Qwen4SparseAttention.Row {
            let ordered = heap.sorted {
                Self.isBetter($0.score, $0.group, $1.score, $1.group, rule: rule)
            }
            let selectedCount = Swift.min(budget, ordered.count)
            let selected = ordered[0..<selectedCount].map { Int($0.group) }.sorted()
            let gap: Int?
            if ordered.count > budget && budget > 0 {
                gap = Qwen4SparseAttentionSelection.ulpDistance(
                    ordered[budget - 1].score, ordered[budget].score)
            } else {
                gap = nil
            }
            return Qwen4SparseAttention.Row(
                position: position, selectedGroups: selected, boundaryGapULPs: gap)
        }
    }

    /// The key positions a query attends: the selected groups' positions and
    /// then its own unfinished group, `c * G(p) ... p`
    /// (`modeling_qwen4_moe.py` 1227-1237), ascending.
    public static func attendedPositions(
        position: Int, selectedGroups: [Int], compressRatio: Int
    ) -> [Int] {
        var positions = [Int]()
        positions.reserveCapacity(selectedGroups.count * compressRatio + compressRatio)
        for group in selectedGroups {
            for offset in 0..<compressRatio { positions.append(group * compressRatio + offset) }
        }
        let tailStart = (position + 1) / compressRatio * compressRatio
        if tailStart <= position { positions.append(contentsOf: tailStart...position) }
        return positions
    }

    private static func ordered(_ value: Float) -> Int {
        let pattern = value.bitPattern
        let magnitude = Int(pattern & 0x7fff_ffff)
        return pattern & 0x8000_0000 != 0 ? -magnitude : magnitude
    }
}

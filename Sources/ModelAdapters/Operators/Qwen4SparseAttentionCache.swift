import Foundation
import MLX

/// One QSA layer's state between passes: the attention keys and values, the
/// indexer's group keys, and the raw indexer keys a rollback needs.
///
/// ## What is held, per position
///
/// | term | shape | published, BF16 |
/// | --- | --- | ---: |
/// | keys, after `k_norm` and RoPE | `[length, 2, 256]` | 1,024 B |
/// | values | `[length, 2, 256]` | 1,024 B |
/// | group keys, after mean, `k_layernorm` and RoPE at the group start | `[length / 4, 128]` | 64 B (256 B a group) |
///
/// That is 2,112 B a position a layer: 21,120 B over the ten QSA layers and
/// 23,232 B with the MTP layer, design section 6's figures. The raw indexer
/// keys are not kept for every position (mlx-vlm's `QSAKVCache` keeps all of
/// them, and mlx-lm's cache a block key in every row): only those of the
/// positions a truncation within ``rollbackWindow`` can reopen, which is a
/// constant term of at most `(rollbackWindow + c - 1) * 128 * 2` bytes.
///
/// ## Truncation
///
/// ``truncate(to:)`` returns the cache to the state it had at a shorter
/// length, bit for bit: keys, values and the group keys of the groups still
/// complete are prefixes of what is held, and the raw keys of the group that
/// becomes unfinished again are in the window. That serves session state
/// (ADR 0023) and the rejected positions of an MTP verify pass (design
/// section 4). A truncation deeper than the window would need raw keys the
/// cache dropped, and is refused rather than approximated.
///
/// ## Storage: fixed blocks
///
/// Keys, values and group keys are each held as full blocks of
/// ``blockPositions`` positions (``blockPositions`` / `c` group rows) and one
/// shorter tail. A full block is never written again; an append rebuilds the
/// tail and adds blocks. So an append copies at most `blockPositions - 1` held
/// positions however long the cache is, never the whole layer, and a copy of
/// the cache (a snapshot of ``Qwen4ModelState``) shares every block. What an
/// append holds beyond the cache before and after it is
/// ``appendTransientBytes(geometry:positions:rollbackWindow:blockPositions:elementBytes:)``
/// whoever else holds the cache's arrays: it does not rely on MLX writing a
/// buffer in place (design section 4).
///
/// A decode step gathers its attended rows from the blocks they fall in; a
/// prefill joins the blocks once, for the float32 keys and values its
/// attention takes, a copy it frees when the pass's attention is done (the
/// first cache made the same copy and kept it as the new cache).
/// ``keys``, ``values`` and ``groupKeys`` stay whole arrays for a caller that
/// wants one, and join the blocks to give it.
public struct Qwen4SparseAttentionCache {
    /// Positions a block holds by default: the released indexer budget, so a
    /// decode step that still attends densely reads at most two blocks.
    public static let defaultBlockPositions = 2_048

    public let geometry: Qwen4SparseAttentionGeometry
    /// Positions behind the end that a truncation may always reach.
    public let rollbackWindow: Int
    /// Positions a full block holds: a multiple of the compress ratio.
    public let blockPositions: Int
    /// Storage quantization mode for K and V cache blocks (`.bf16` default).
    public let quantMode: Qwen4KVQuantMode

    /// Positions held: `0 ..< length`.
    public private(set) var length: Int = 0
    private var keyRows: Qwen4BlockRows
    private var valueRows: Qwen4BlockRows
    private var groupKeyRows: Qwen4BlockRows
    /// Raw indexer keys of positions `rawIndexKeyStart ..< length`.
    public private(set) var rawIndexKeys: MLXArray?
    /// A multiple of the compress ratio, never past the open group's start.
    public private(set) var rawIndexKeyStart: Int = 0

    public init(
        geometry: Qwen4SparseAttentionGeometry, rollbackWindow: Int,
        blockPositions: Int = defaultBlockPositions,
        quantMode: Qwen4KVQuantMode = .bf16
    ) throws {
        guard rollbackWindow >= 0 else {
            throw Qwen4SparseAttentionError.configuration(
                "rollback window \(rollbackWindow) is negative")
        }
        guard blockPositions > 0, blockPositions.isMultiple(of: geometry.compressRatio) else {
            throw Qwen4SparseAttentionError.configuration(
                "a block of \(blockPositions) positions is not a positive multiple of the "
                    + "compress ratio \(geometry.compressRatio)")
        }
        try quantMode.validate(headDimension: geometry.headDimension)
        self.geometry = geometry
        self.rollbackWindow = rollbackWindow
        self.blockPositions = blockPositions
        self.quantMode = quantMode
        keyRows = Qwen4BlockRows(blockRows: blockPositions)
        valueRows = Qwen4BlockRows(blockRows: blockPositions)
        groupKeyRows = Qwen4BlockRows(blockRows: blockPositions / geometry.compressRatio)
    }

    /// Reconstruct a cache from pre-chunked blocks and raw indexer keys.
    /// Every invariant maintained by ``commit(keys:values:groupKeys:rawIndexKeys:)``
    /// is checked before returning.
    static func restored(
        geometry: Qwen4SparseAttentionGeometry,
        rollbackWindow: Int,
        blockPositions: Int = defaultBlockPositions,
        quantMode: Qwen4KVQuantMode = .bf16,
        length: Int,
        keyBlocks: [MLXArray],
        valueBlocks: [MLXArray],
        groupKeyBlocks: [MLXArray],
        rawIndexKeyStart: Int,
        rawIndexKeys: MLXArray?
    ) throws -> Qwen4SparseAttentionCache {
        var cache = try Qwen4SparseAttentionCache(
            geometry: geometry, rollbackWindow: rollbackWindow, blockPositions: blockPositions,
            quantMode: quantMode)
        guard length >= 0 else {
            throw Qwen4SparseAttentionError.configuration("restored cache length \(length) is negative")
        }
        let c = geometry.compressRatio
        let openGroupStart = length / c * c
        guard rawIndexKeyStart >= 0, rawIndexKeyStart <= openGroupStart,
            rawIndexKeyStart.isMultiple(of: c)
        else {
            throw Qwen4SparseAttentionError.configuration(
                "rawIndexKeyStart \(rawIndexKeyStart) is invalid for length \(length) and "
                    + "compress ratio \(c)")
        }
        let expectedRawRows = length - rawIndexKeyStart
        if expectedRawRows > 0 {
            guard let raw = rawIndexKeys,
                raw.shape == [expectedRawRows, geometry.indexerHeadDimension]
            else {
                throw Qwen4SparseAttentionError.configuration(
                    "restored rawIndexKeys do not match [\(expectedRawRows), "
                        + "\(geometry.indexerHeadDimension)]")
            }
            cache.rawIndexKeys = raw
        } else {
            guard rawIndexKeys == nil else {
                throw Qwen4SparseAttentionError.configuration(
                    "restored rawIndexKeys present when rawIndexKeyStart == length (\(length))")
            }
            cache.rawIndexKeys = nil
        }
        if quantMode != .bf16 {
            let packedWidth = quantMode.packedHeadBytes(headDimension: geometry.headDimension)
            for (kind, blocks) in [("key", keyBlocks), ("value", valueBlocks)] {
                for (index, block) in blocks.enumerated() {
                    guard block.dtype == .uint8, block.ndim == 3,
                        block.shape[1] == geometry.keyValueHeads,
                        block.shape[2] == packedWidth
                    else {
                        throw Qwen4SparseAttentionError.configuration(
                            "restored \(quantMode.rawValue) \(kind) block \(index) has \(block.dtype) "
                                + "\(block.shape), expected uint8 [rows, \(geometry.keyValueHeads), \(packedWidth)]")
                    }
                }
            }
        }
        cache.keyRows = try Qwen4BlockRows(
            blockRows: blockPositions, chunks: keyBlocks, expectedCount: length)
        cache.valueRows = try Qwen4BlockRows(
            blockRows: blockPositions, chunks: valueBlocks, expectedCount: length)
        cache.groupKeyRows = try Qwen4BlockRows(
            blockRows: blockPositions / c, chunks: groupKeyBlocks, expectedCount: length / c)
        cache.length = length
        cache.rawIndexKeyStart = rawIndexKeyStart
        return cache
    }

    /// Complete groups held.
    public var completeGroups: Int { length / geometry.compressRatio }

    /// `[length, kv_heads, head_dim]`, after `k_norm` and RoPE, joined from the
    /// blocks (a copy when there is more than one, or dequantized to float32
    /// when `quantMode != .bf16`); `nil` when empty.
    public var keys: MLXArray? {
        guard length > 0 else { return nil }
        return quantMode == .bf16 ? keyRows.whole : float32Keys(0..<length)
    }
    /// `[length, kv_heads, head_dim]`, joined as ``keys`` is.
    public var values: MLXArray? {
        guard length > 0 else { return nil }
        return quantMode == .bf16 ? valueRows.whole : float32Values(0..<length)
    }
    /// `[length / c, indexer_head_dim]`, one row per complete group, joined as
    /// ``keys`` is.
    public var groupKeys: MLXArray? { groupKeyRows.whole }

    /// Bytes of keys and values a position adds, and of group key a group adds,
    /// at `elementBytes` per element (2 for BF16) under `quantMode`.
    public static func bytes(
        geometry g: Qwen4SparseAttentionGeometry, elementBytes: Int,
        quantMode: Qwen4KVQuantMode = .bf16
    ) -> (perPosition: Int, perGroup: Int, rawWindowPerPosition: Int) {
        let kvPerPosition: Int
        switch quantMode {
        case .bf16:
            kvPerPosition = 2 * g.keyValueHeads * g.headDimension * elementBytes
        case .q8, .q4:
            kvPerPosition = 2 * g.keyValueHeads
                * quantMode.packedHeadBytes(headDimension: g.headDimension)
        }
        return (
            kvPerPosition,
            g.indexerHeadDimension * elementBytes,
            g.indexerHeadDimension * elementBytes
        )
    }

    /// What a cache of `length` positions holds at `elementBytes` per element,
    /// raw window included at its largest.
    public static func bytes(
        geometry g: Qwen4SparseAttentionGeometry, length: Int, rollbackWindow: Int,
        elementBytes: Int, quantMode: Qwen4KVQuantMode = .bf16
    ) -> Int {
        let unit = bytes(geometry: g, elementBytes: elementBytes, quantMode: quantMode)
        let window = Swift.min(length, rollbackWindow + g.compressRatio - 1)
        return length * unit.perPosition + length / g.compressRatio * unit.perGroup
            + window * unit.rawWindowPerPosition
    }

    /// The most an append of `positions` positions holds beyond the cache as
    /// it was before and as it is after, at `elementBytes` per element.
    ///
    /// The old tails (at most `blockPositions - 1` positions of keys and
    /// values, `blockPositions / c - 1` group keys and the raw window of
    /// `rollbackWindow + c - 1` positions) are alive while their replacements
    /// are built, and the pass's new rows (`positions` of each, and the groups
    /// they complete, at most `ceil(positions / c)`) while they are copied into
    /// blocks. For quantized KV modes, also prices the MLX packing scratch for
    /// `positions` new K and V rows. The length of the cache does not appear.
    public static func appendTransientBytes(
        geometry g: Qwen4SparseAttentionGeometry, positions: Int, rollbackWindow: Int,
        blockPositions: Int = defaultBlockPositions, elementBytes: Int,
        quantMode: Qwen4KVQuantMode = .bf16
    ) -> Int {
        let unit = bytes(geometry: g, elementBytes: elementBytes, quantMode: quantMode)
        let c = g.compressRatio
        let groups = (positions + c - 1) / c
        let base = (blockPositions - 1 + positions) * unit.perPosition
            + (blockPositions / c - 1 + groups) * unit.perGroup
            + (rollbackWindow + c - 1 + positions) * unit.rawWindowPerPosition
        guard quantMode != .bf16 else { return base }
        return base + 2 * Qwen4KVQuantization.packScratchBytes(
            geometry: g, positions: positions, mode: quantMode)
    }

    /// Every array held, for a caller that evaluates the cache between passes
    /// so that its graph does not grow.
    public var arrays: [MLXArray] {
        keyRows.arrays + valueRows.arrays + groupKeyRows.arrays
            + [rawIndexKeys].compactMap { $0 }
    }

    /// The bytes the arrays describe.
    public var residentBytes: Int { arrays.reduce(0) { $0 + $1.nbytes } }

    /// The earliest length ``truncate(to:)`` accepts.
    public var earliestTruncation: Int {
        length == 0 ? 0 : rawIndexKeyStart
    }

    /// Return to the state at `position` (`0 ... length`).
    public mutating func truncate(to position: Int) throws {
        guard position >= 0, position <= length else {
            throw Qwen4SparseAttentionError.configuration(
                "cannot truncate a cache of \(length) positions to \(position)")
        }
        guard position != length else { return }
        let c = geometry.compressRatio
        let reopened = position / c * c
        guard reopened >= rawIndexKeyStart else {
            throw Qwen4SparseAttentionError.configuration(
                "truncating to \(position) reopens the group at \(reopened), but raw indexer "
                    + "keys are held only from \(rawIndexKeyStart) (rollback window "
                    + "\(rollbackWindow))")
        }
        keyRows.truncate(to: position)
        valueRows.truncate(to: position)
        groupKeyRows.truncate(to: position / c)
        if position == 0 {
            rawIndexKeys = nil
            rawIndexKeyStart = 0
        } else {
            let raw = position - rawIndexKeyStart
            rawIndexKeys = raw == 0 ? nil : contiguous(rawIndexKeys![0..<raw])
        }
        length = position
    }

    /// Take the state after `n` more positions: `keys` and `values` are the new
    /// positions' `[n, kv_heads, head_dim]`, `groupKeys` the rows of the groups
    /// they complete (`nil` when none), and `rawIndexKeys` their raw keys
    /// `[n, indexer_head_dim]`.
    mutating func commit(
        keys newKeys: MLXArray, values newValues: MLXArray, groupKeys newGroupKeys: MLXArray?,
        rawIndexKeys newRaw: MLXArray
    ) {
        let n = newRaw.dim(0)
        let c = geometry.compressRatio
        precondition(newKeys.dim(0) == n && newValues.dim(0) == n)
        precondition((newGroupKeys?.dim(0) ?? 0) == (length + n) / c - length / c)
        if quantMode == .bf16 {
            keyRows.append(newKeys)
            valueRows.append(newValues)
        } else {
            keyRows.append(Qwen4KVQuantization.pack(newKeys, mode: quantMode))
            valueRows.append(Qwen4KVQuantization.pack(newValues, mode: quantMode))
        }
        if let newGroupKeys { groupKeyRows.append(newGroupKeys) }
        var raw: MLXArray? = Self.joined(rawIndexKeys, newRaw)
        length += n
        let start = Swift.max(rawIndexKeyStart, Swift.max(0, length - rollbackWindow) / c * c)
        if start > rawIndexKeyStart {
            raw = start == length ? nil : raw![(start - rawIndexKeyStart)...]
            rawIndexKeyStart = start
        }
        // Its own buffer, never a view that keeps a pass's projection alive.
        rawIndexKeys = raw.map { contiguous($0) }
    }

    /// Commits already-quantized packed `.uint8` K and V rows (`[n, kv_heads, packedHeadBytes]`)
    /// produced directly by the native Metal `q4n_qsa_prep_q` kernel.
    mutating func commitPacked(
        packedKeys: MLXArray, packedValues: MLXArray, groupKeys newGroupKeys: MLXArray?,
        rawIndexKeys newRaw: MLXArray
    ) {
        precondition(quantMode != .bf16, "commitPacked is only for quantized KV modes")
        let n = newRaw.dim(0)
        let c = geometry.compressRatio
        let packedWidth = quantMode.packedHeadBytes(headDimension: geometry.headDimension)
        precondition(
            packedKeys.dtype == .uint8 && packedValues.dtype == .uint8
                && packedKeys.shape == [n, geometry.keyValueHeads, packedWidth]
                && packedValues.shape == [n, geometry.keyValueHeads, packedWidth])
        precondition((newGroupKeys?.dim(0) ?? 0) == (length + n) / c - length / c)
        keyRows.append(packedKeys)
        valueRows.append(packedValues)
        if let newGroupKeys { groupKeyRows.append(newGroupKeys) }
        var raw: MLXArray? = Self.joined(rawIndexKeys, newRaw)
        length += n
        let start = Swift.max(rawIndexKeyStart, Swift.max(0, length - rollbackWindow) / c * c)
        if start > rawIndexKeyStart {
            raw = start == length ? nil : raw![(start - rawIndexKeyStart)...]
            rawIndexKeyStart = start
        }
        rawIndexKeys = raw.map { contiguous($0) }
    }

    /// Raw indexer keys of positions `from ..< length`, which must be held.
    func rawIndexKeys(from position: Int) -> MLXArray? {
        precondition(position >= rawIndexKeyStart && position <= length)
        guard position < length, let rawIndexKeys else { return nil }
        return rawIndexKeys[(position - rawIndexKeyStart)...]
    }

    // MARK: - Reads for the passes

    /// Keys of positions `range`, `[count, kv_heads, head_dim]` in float32.
    func float32Keys(_ range: Range<Int>) -> MLXArray {
        let pieces = keyRows.pieces(range)
        if quantMode == .bf16 {
            return Qwen4BlockRows.float32(pieces)
        }
        let joined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        return Qwen4KVQuantization.unpackToFloat32(
            joined, headDimension: geometry.headDimension, mode: quantMode)
    }

    /// Values of positions `range`, in float32.
    func float32Values(_ range: Range<Int>) -> MLXArray {
        let pieces = valueRows.pieces(range)
        if quantMode == .bf16 {
            return Qwen4BlockRows.float32(pieces)
        }
        let joined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        return Qwen4KVQuantization.unpackToFloat32(
            joined, headDimension: geometry.headDimension, mode: quantMode)
    }

    /// Keys of `positions`, in that order, in float32.
    func float32Keys(at positions: [Int]) -> MLXArray {
        let pieces = keyRows.pieces(at: positions)
        if quantMode == .bf16 {
            return Qwen4BlockRows.float32(pieces)
        }
        let joined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        return Qwen4KVQuantization.unpackToFloat32(
            joined, headDimension: geometry.headDimension, mode: quantMode)
    }

    /// Values of `positions`, in that order, in float32.
    func float32Values(at positions: [Int]) -> MLXArray {
        let pieces = valueRows.pieces(at: positions)
        if quantMode == .bf16 {
            return Qwen4BlockRows.float32(pieces)
        }
        let joined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        return Qwen4KVQuantization.unpackToFloat32(
            joined, headDimension: geometry.headDimension, mode: quantMode)
    }

    /// The arrays that hold the keys, in position order: every full block,
    /// then the tail. The native decode step reads them where they are.
    var heldKeys: [MLXArray] { keyRows.arrays }
    /// The arrays that hold the values, as ``heldKeys``.
    var heldValues: [MLXArray] { valueRows.arrays }
    /// The arrays that hold the compressed group keys, in group order: every
    /// full block of ``groupBlockRows`` rows, then the tail.
    var heldGroupKeys: [MLXArray] { groupKeyRows.arrays }
    /// Compressed group rows per full block (`blockPositions / compressRatio`).
    var groupBlockRows: Int { groupKeyRows.blockRows }

    /// Group keys of groups `range`, `[count, indexer_head_dim]` in float32.
    func float32GroupKeys(_ range: Range<Int>) -> MLXArray {
        Qwen4BlockRows.float32(groupKeyRows.pieces(range))
    }

    static func joined(_ held: MLXArray?, _ new: MLXArray) -> MLXArray {
        guard let held else { return new }
        return concatenated([held, new], axis: 0)
    }
}

/// Rows `0 ..< count` of one cached array, along its first axis, held as full
/// blocks of `blockRows` rows and one shorter tail.
///
/// Every block and the tail is its own buffer (`contiguous` copies a view
/// whose buffer is more than 16 KiB larger than the view), so what the arrays
/// describe is what they keep alive, and dropping a block frees it.
struct Qwen4BlockRows {
    let blockRows: Int
    /// Each exactly `blockRows` rows; never written again.
    private(set) var blocks: [MLXArray] = []
    /// `1 ..< blockRows` rows, or nil.
    private(set) var tail: MLXArray?
    private(set) var count = 0

    init(blockRows: Int) {
        precondition(blockRows > 0)
        self.blockRows = blockRows
    }

    init(blockRows: Int, chunks: [MLXArray], expectedCount: Int) throws {
        precondition(blockRows > 0)
        self.blockRows = blockRows
        var fullBlocks = [MLXArray]()
        var tailBlock: MLXArray?
        var total = 0
        for (index, chunk) in chunks.enumerated() {
            let rows = chunk.dim(0)
            guard rows > 0, rows <= blockRows else {
                throw Qwen4SparseAttentionError.configuration(
                    "restored block \(index) has \(rows) rows; blockRows is \(blockRows)")
            }
            if index + 1 < chunks.count {
                guard rows == blockRows else {
                    throw Qwen4SparseAttentionError.configuration(
                        "non-final restored block \(index) has \(rows) rows, expected \(blockRows)")
                }
                fullBlocks.append(chunk)
            } else if rows == blockRows {
                fullBlocks.append(chunk)
            } else {
                tailBlock = chunk
            }
            total += rows
        }
        guard total == expectedCount else {
            throw Qwen4SparseAttentionError.configuration(
                "restored blocks hold \(total) rows, expected \(expectedCount)")
        }
        self.blocks = fullBlocks
        self.tail = tailBlock
        self.count = total
    }

    var arrays: [MLXArray] { tail.map { blocks + [$0] } ?? blocks }

    /// Every row as one array: the one held array, or the blocks joined.
    var whole: MLXArray? {
        guard count > 0 else { return nil }
        let parts = pieces(0..<count)
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    /// Append `new`'s rows. The old tail and `new` are read once; no full block
    /// is touched.
    mutating func append(_ new: MLXArray) {
        let n = new.dim(0)
        guard n > 0 else { return }
        var offset = 0
        if let held = tail {
            let need = blockRows - held.dim(0)
            if n < need {
                tail = concatenated([held, new], axis: 0)
                count += n
                return
            }
            blocks.append(concatenated([held, new[0..<need]], axis: 0))
            tail = nil
            offset = need
        }
        while n - offset >= blockRows {
            blocks.append(contiguous(new[offset..<(offset + blockRows)]))
            offset += blockRows
        }
        if offset < n {
            tail = contiguous(new[offset..<n])
        }
        count += n
    }

    /// Keep rows `0 ..< rows`.
    mutating func truncate(to rows: Int) {
        precondition(rows >= 0 && rows <= count)
        guard rows < count else { return }
        let full = rows / blockRows
        let rest = rows - full * blockRows
        let source: MLXArray? = rest == 0 ? nil : (full < blocks.count ? blocks[full] : tail)
        blocks.removeSubrange(full..<blocks.count)
        tail = source.map { contiguous($0[0..<rest]) }
        count = rows
    }

    /// Views of the held arrays that cover `range`, in order.
    func pieces(_ range: Range<Int>) -> [MLXArray] {
        precondition(range.lowerBound >= 0 && range.upperBound <= count)
        var result = [MLXArray]()
        var row = range.lowerBound
        while row < range.upperBound {
            let index = row / blockRows
            let source = index < blocks.count ? blocks[index] : tail!
            let base = index * blockRows
            let end = Swift.min(range.upperBound, base + source.dim(0))
            if row == base, end == base + source.dim(0) {
                result.append(source)
            } else {
                result.append(source[(row - base)..<(end - base)])
            }
            row = end
        }
        return result
    }

    /// The rows at `indices`, in that order: one gather for each run of
    /// indices that fall in the same block.
    func pieces(at indices: [Int]) -> [MLXArray] {
        var result = [MLXArray]()
        var first = 0
        while first < indices.count {
            precondition(indices[first] >= 0 && indices[first] < count)
            let index = indices[first] / blockRows
            var last = first + 1
            while last < indices.count, indices[last] / blockRows == index { last += 1 }
            let source = index < blocks.count ? blocks[index] : tail!
            let base = index * blockRows
            let local = indices[first..<last].map { Int32($0 - base) }
            result.append(source.take(MLXArray(local), axis: 0))
            first = last
        }
        return result
    }

    /// `pieces` as one float32 array: joined in their own dtype, then cast.
    /// Each element is the exact float32 of the stored one.
    ///
    /// Joining first costs a copy of the rows in their own dtype beside the
    /// float32 result. Writing each piece's float32 into one buffer instead
    /// was tried and measured worse: MLX frees a finished piece only when
    /// its command buffer completes, so at 262,144 positions about half the
    /// pieces were still held (42,336,256 B against 33,554,432 B of result).
    /// Joining is the one whose worst case, every array it makes alive at
    /// once, is the smallest: `rows x (dtype bytes + 4)`.
    static func float32(_ pieces: [MLXArray]) -> MLXArray {
        precondition(!pieces.isEmpty)
        let joined = pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
        return joined.asType(.float32)
    }
}

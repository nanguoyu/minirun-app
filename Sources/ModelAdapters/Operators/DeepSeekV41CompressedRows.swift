import Foundation
import MLX

/// An append-only table of rows held in fixed-size blocks: V4.1's compressed
/// KV cache.
///
/// ## Why blocks
///
/// The cache was one `[rows, headDimension]` array grown by `concatenated`,
/// and every decode pass built `concatenated([ring, cache])` on every block
/// with a compression ratio so that `sparse_attn` could index both sources in
/// one table. Both copies grow with the context: at 4,096 positions the
/// attention concatenation alone copied 126,615,552 B a pass, and at 32,768
/// positions 978,059,264 B (`docs/experiments/2026-12-05-v41-context-transient.md`).
///
/// Here an append writes into the last block, which is at most ``blockRows``
/// rows, and opens a new one when it is full, so the copy an append makes is
/// bounded by one block. A decode pass does not join the blocks at all: it
/// gathers the at most `index_topk` rows its Top-K selected
/// (``gathered(rows:)``) and hands sparse attention those, renumbered. The
/// values `sparse_attn` reads, and the order it reads them in, are the ones it
/// read from the joined table, so every logit is the same bits.
///
/// A prefill (a multi-token pass at position 0) still reads the joined table
/// (``prefix(_:)``): its queries select from every row the block produced, and
/// that copy is part of the pass's transient (``DeepSeekV41PassTransient``),
/// which the plan prices by the pass it takes. A later pass of a first block
/// gathers its rows' selections as a decode pass does.
///
/// A value type: a state that is copied is a state whose blocks are shared,
/// and an append replaces only the last block of the copy that appends.
public struct DeepSeekV41CompressedRows {
    /// Rows a block holds. 256 rows of 512 bfloat16 values are 262,144 B, the
    /// most one append copies.
    public static let defaultBlockRows = 256

    public let blockRows: Int
    public private(set) var blocks: [MLXArray]
    public private(set) var count: Int
    /// Zero rows of the table's width and dtype: what an empty prefix is.
    private let empty: MLXArray

    /// The rows of `table`, split into blocks of `blockRows`. The blocks are
    /// slices of `table`, so nothing is copied here.
    public init(_ table: MLXArray, blockRows: Int = defaultBlockRows) {
        precondition(blockRows > 0 && table.ndim == 2)
        self.blockRows = blockRows
        self.blocks = []
        self.count = 0
        self.empty = table[0..<0, 0...]
        append(table)
    }

    public var width: Int { empty.shape[1] }

    /// Bytes the rows occupy, at their dtype.
    public var byteCount: Int {
        blocks.reduce(0) { $0 + $1.shape[0] * $1.shape[1] * $1.dtype.size }
    }

    /// Append `rows` (`[n, width]`): the tail block is completed with a copy
    /// of at most ``blockRows`` rows, and any rows left over become new
    /// blocks, as slices of `rows`.
    public mutating func append(_ rows: MLXArray) {
        precondition(rows.ndim == 2)
        let incoming = rows.shape[0]
        guard incoming > 0 else { return }
        var used = 0
        if let last = blocks.last, last.shape[0] < blockRows {
            let take = Swift.min(blockRows - last.shape[0], incoming)
            blocks[blocks.count - 1] = concatenated(
                [last, rows[0..<take, 0...]], axis: 0)
            used = take
        }
        while used < incoming {
            let take = Swift.min(blockRows, incoming - used)
            blocks.append(rows[used..<(used + take), 0...])
            used += take
        }
        count += incoming
    }

    /// The first `rows` rows as one array. A copy of `rows` rows; for a
    /// prefill, a test and a session snapshot, never a decode pass.
    public func prefix(_ rows: Int) -> MLXArray {
        precondition(rows >= 0 && rows <= count)
        if rows == 0 { return empty }
        var pieces = [MLXArray]()
        var remaining = rows
        for block in blocks where remaining > 0 {
            let take = Swift.min(block.shape[0], remaining)
            pieces.append(take == block.shape[0] ? block : block[0..<take, 0...])
            remaining -= take
        }
        if pieces.count == 1 { return pieces[0] }
        return concatenated(pieces, axis: 0)
    }

    /// The contiguous slices covering rows `range` (`0 <= lower <= upper <= count`),
    /// each a slice of an existing block without joining the table.
    public func rowSlices(in range: Range<Int>) -> [MLXArray] {
        precondition(range.lowerBound >= 0 && range.upperBound <= count)
        guard !range.isEmpty else { return [] }
        var pieces = [MLXArray]()
        var rowStart = 0
        for block in blocks {
            let blockCount = block.shape[0]
            let rowEnd = rowStart + blockCount
            if rowEnd <= range.lowerBound {
                rowStart = rowEnd
                continue
            }
            if rowStart >= range.upperBound { break }
            let localStart = Swift.max(0, range.lowerBound - rowStart)
            let localEnd = Swift.min(blockCount, range.upperBound - rowStart)
            if localStart == 0 && localEnd == blockCount {
                pieces.append(block)
            } else {
                pieces.append(block[localStart..<localEnd, 0...])
            }
            rowStart = rowEnd
        }
        return pieces
    }

    /// Every row, joined.
    public var joined: MLXArray { prefix(count) }

    /// The rows named by `rows` (ascending, distinct, each in `0..<count`), in
    /// that order, as one `[rows.count, width]` array. One `take` per block
    /// that holds any of them.
    public func gathered(rows: [Int]) -> MLXArray {
        let pieces = gatheredPieces(rows: rows)
        if pieces.count == 1 { return pieces[0] }
        return concatenated(pieces, axis: 0)
    }

    /// ``gathered(rows:)`` before the join: one array per block that holds
    /// any of the rows, in order, so a caller can join them with something
    /// else in one copy.
    public func gatheredPieces(rows: [Int]) -> [MLXArray] {
        precondition(!rows.isEmpty)
        var pieces = [MLXArray]()
        var start = 0
        while start < rows.count {
            let block = rows[start] / blockRows
            var end = start
            var local = [Int32]()
            while end < rows.count, rows[end] / blockRows == block {
                local.append(Int32(rows[end] - block * blockRows))
                end += 1
            }
            pieces.append(blocks[block].take(MLXArray(local), axis: 0))
            start = end
        }
        return pieces
    }
}

extension DeepSeekV41AttentionForward {
    /// The table a decode pass's sparse attention reads, and the index rows
    /// renumbered into it: the window ring, then only the compressed rows some
    /// token selected, in ascending order.
    ///
    /// `indices` are the rows the reference hands `sparse_attn` against
    /// `concatenated([ring, compressed[0..<compressedLength]])`: ring slots
    /// below `offset`, compressed row `j` at `offset + j`, `-1` for an empty
    /// slot. The result holds at most `offset + selected` rows, where
    /// `selected` is the number of distinct compressed rows the index rows
    /// name: `index_topk` for one token, whatever the context. Building it
    /// holds the table and the gathered pieces it joins, at most
    /// `2 x (offset + selected)` rows.
    public static func decodeKeysAndValues(
        window: MLXArray,
        compressed: DeepSeekV41CompressedRows,
        compressedLength: Int,
        indices: [[Int]],
        offset: Int,
        unpackCompressed: ((MLXArray) throws -> MLXArray)? = nil
    ) throws -> (keysAndValues: MLXArray, indices: [[Int]]) {
        guard offset == window.shape[0], compressedLength <= compressed.count else {
            throw DeepSeekV41Error.configuration(
                "decode attention reads \(compressedLength) of \(compressed.count) compressed "
                    + "rows behind a \(window.shape[0])-row ring at offset \(offset)")
        }
        var selected = Set<Int>()
        for row in indices {
            for index in row where index >= offset {
                let entry = index - offset
                guard entry < compressedLength else {
                    throw DeepSeekV41Error.configuration(
                        "a token names compressed row \(entry) of \(compressedLength)")
                }
                selected.insert(entry)
            }
        }
        guard !selected.isEmpty else { return (window, indices) }
        let ordered = selected.sorted()
        var renumbered = [Int: Int]()
        renumbered.reserveCapacity(ordered.count)
        for (position, entry) in ordered.enumerated() {
            renumbered[entry] = offset + position
        }
        let mapped = indices.map { row in
            row.map { index in index >= offset ? renumbered[index - offset]! : index }
        }
        // One join: the ring and the gathered (and optionally unpacked) pieces,
        // never an intermediate table of the whole cache.
        let rawPieces = compressed.gatheredPieces(rows: ordered)
        let pieces: [MLXArray]
        if let unpackCompressed {
            pieces = try rawPieces.map(unpackCompressed)
        } else {
            pieces = rawPieces
        }
        let table = concatenated([window] + pieces, axis: 0)
        return (table, mapped)
    }
}

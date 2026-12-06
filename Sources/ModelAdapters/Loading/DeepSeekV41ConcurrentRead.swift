import Darwin
import Dispatch
import Foundation
import StorageCore

/// One contiguous range of a file read into one buffer by several `pread`s in
/// flight at once.
///
/// ## Why
///
/// A streamed V4.1 block's dense tensors and the head's row windows were read
/// with one `pread` at a time, 4 MiB each, on the pass's own thread. On the
/// owner's iPhone 16 Pro over a 10 Gb/s enclosure that stream ran flat at
/// about 586 MB/s, 12.2 s of a 24.7 s floor pass, while the same drive served
/// the expert pool's four concurrent reads at a higher combined rate. An NVMe
/// drive behind USB answers one outstanding request at a time far below what
/// it answers several. This keeps the bytes, the destination and the order of
/// every later step; it only lets `depth` pieces of the range be outstanding
/// together.
///
/// ## What it holds
///
/// Nothing beyond the caller's destination: the pieces are written in place.
/// The calling thread waits for every piece, and the cancellation check runs on
/// it between rounds of at most `depth` pieces, as it ran between 4 MiB reads
/// before.
enum DeepSeekV41ConcurrentRead {
    /// The largest piece, the serial reader's chunk.
    static let maximumPieceBytes = 4 * 1_024 * 1_024
    /// The smallest piece a range is cut into to give it depth: a medium
    /// tensor is spread over `depth` reads, but never into pieces this small.
    static let minimumPieceBytes = 1_024 * 1_024

    /// The piece length for a range of `length` bytes at `depth`: at most
    /// 4 MiB, and small enough that a range of up to `depth x 4 MiB` still
    /// has `depth` pieces, but not below 1 MiB. Whole pages, so every piece
    /// but the last starts page-aligned when the range does.
    static func pieceBytes(length: Int, depth: Int) -> Int {
        guard depth > 1 else { return maximumPieceBytes }
        let page = Int(getpagesize())
        let spread = (length + depth - 1) / depth
        let rounded = (spread + page - 1) / page * page
        return min(maximumPieceBytes, max(minimumPieceBytes, rounded))
    }

    static func readExactly(
        descriptor: Int32,
        reference: String,
        offset: UInt64,
        length: Int,
        destination: UnsafeMutableRawPointer,
        depth: Int,
        cancellationCheck: () throws -> Void
    ) throws {
        guard length > 0, let start = off_t(exactly: offset),
            !start.addingReportingOverflow(off_t(length)).overflow
        else {
            throw DeepSeekV41Error.artifact("\(reference) has an unrepresentable read range")
        }
        let piece = pieceBytes(length: length, depth: depth)
        let pieces = (length + piece - 1) / piece
        let width = max(1, depth)
        var first = 0
        while first < pieces {
            try cancellationCheck()
            let round = min(width, pieces - first)
            if round == 1 {
                try readPiece(
                    descriptor: descriptor, reference: reference, start: start,
                    offset: offset, from: first * piece,
                    count: min(piece, length - first * piece), destination: destination)
            } else {
                let failure = Failure()
                let base = first
                DispatchQueue.concurrentPerform(iterations: round) { index in
                    let from = (base + index) * piece
                    do {
                        try readPiece(
                            descriptor: descriptor, reference: reference, start: start,
                            offset: offset, from: from, count: min(piece, length - from),
                            destination: destination)
                    } catch {
                        failure.record(error)
                    }
                }
                if let error = failure.first { throw error }
            }
            first += round
        }
        try cancellationCheck()
    }

    /// `[from, from + count)` of the range, retried on `EINTR` and continued
    /// on a short read, as the serial reader did.
    private static func readPiece(
        descriptor: Int32, reference: String, start: off_t, offset: UInt64,
        from: Int, count: Int, destination: UnsafeMutableRawPointer
    ) throws {
        var completed = 0
        while completed < count {
            let result = pread(
                descriptor, destination + from + completed, count - completed,
                start + off_t(from + completed))
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: reference, code: errno)
            }
            guard result > 0 else {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: reference,
                    offset: offset + UInt64(from + completed), expected: count - completed,
                    actual: 0)
            }
            completed += result
        }
    }

    /// The first error any piece met; the others are dropped, as a serial
    /// reader would never have reached them.
    private final class Failure: @unchecked Sendable {
        private let lock = NSLock()
        private var error: Error?

        func record(_ error: Error) {
            lock.lock()
            if self.error == nil { self.error = error }
            lock.unlock()
        }

        var first: Error? {
            lock.lock()
            defer { lock.unlock() }
            return error
        }
    }
}

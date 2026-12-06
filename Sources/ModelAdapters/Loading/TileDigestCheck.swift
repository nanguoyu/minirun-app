import CryptoKit
import Foundation
import StorageCore

/// A tile's SHA-256 checked against its container header, as
/// ``QuantizedTileContainer/verifyTileDigest(_:layout:tile:)`` checks it, with
/// the hash computed by CryptoKit.
///
/// ## Why not the storage core's hash
///
/// `StorageCore` hashes in plain Swift so a container can be checked on any
/// host (its `SHA256` explains why). On this Mac that runs at about 165 MB/s,
/// 3.6 ms for one 589,824-byte Qwen4 expert tile, so a decode token's 960
/// tiles cost 3.4 s of reader-thread time
/// (`docs/experiments/2026-12-05-qwen4-decode-profile.md`). CryptoKit uses the
/// processor's SHA-256 instructions: about 2.4 GB/s, the same digest. This
/// layer already links MLX and Metal, so an Apple-only hash adds no platform.
///
/// The same refusals, in the same order, with the same errors: no digest
/// table, a tile outside it, too few bytes, a different digest.
///
/// Every tile and group digest a read checks goes through here: the V4.1
/// pools, dense blocks and expert reader, the Qwen4 store, V4's dense
/// matrices and K3's expert backend through ``sha256(_:)``.
enum TileDigestCheck {
    /// The SHA-256 of `bytes`, the 32 bytes `StorageCore.SHA256.hash` returns.
    static func sha256(_ bytes: UnsafeRawBufferPointer) -> [UInt8] {
        Array(CryptoKit.SHA256.hash(data: bytes))
    }

    static func verify(
        _ bytes: UnsafeRawBufferPointer, layout: QuantizedTileContainer.Layout, tile: Int
    ) throws {
        guard let digests = layout.tileDigests else {
            throw TileContainerError.contentKindMismatch(
                "this container carries no per-tile digests")
        }
        guard tile >= 0, tile < digests.count else {
            throw TileContainerError.tileOutOfRange(index: tile, tileCount: layout.tileCount)
        }
        guard bytes.count >= layout.tileStride else {
            throw TileContainerError.truncated(
                path: "<memory>", expectedBytes: UInt64(layout.tileStride),
                actualBytes: UInt64(bytes.count))
        }
        let actual = Data(CryptoKit.SHA256.hash(data: UnsafeRawBufferPointer(
            rebasing: bytes[0..<layout.tileStride])))
        guard actual == digests[tile] else {
            throw TileContainerError.digestMismatch(
                tile: tile,
                expected: digests[tile].map { String(format: "%02x", $0) }.joined(),
                actual: actual.map { String(format: "%02x", $0) }.joined())
        }
    }

    /// The same check over a tile whose bytes were read into several
    /// buffers: `regions`, in the tile's order, are hashed as one image of
    /// its first `tileStride` bytes. The same refusals, in the same order.
    static func verify(
        regions: [UnsafeRawBufferPointer], layout: QuantizedTileContainer.Layout, tile: Int
    ) throws {
        guard let digests = layout.tileDigests else {
            throw TileContainerError.contentKindMismatch(
                "this container carries no per-tile digests")
        }
        guard tile >= 0, tile < digests.count else {
            throw TileContainerError.tileOutOfRange(index: tile, tileCount: layout.tileCount)
        }
        let total = regions.reduce(0) { $0 + $1.count }
        guard total >= layout.tileStride else {
            throw TileContainerError.truncated(
                path: "<memory>", expectedBytes: UInt64(layout.tileStride),
                actualBytes: UInt64(total))
        }
        var hasher = CryptoKit.SHA256()
        var remaining = layout.tileStride
        for region in regions where remaining > 0 {
            let count = Swift.min(region.count, remaining)
            hasher.update(bufferPointer: UnsafeRawBufferPointer(rebasing: region[0..<count]))
            remaining -= count
        }
        let actual = Data(hasher.finalize())
        guard actual == digests[tile] else {
            throw TileContainerError.digestMismatch(
                tile: tile,
                expected: digests[tile].map { String(format: "%02x", $0) }.joined(),
                actual: actual.map { String(format: "%02x", $0) }.joined())
        }
    }
}

import Foundation
import MLXBridge

/// The tensors whose packed E4M3 bytes this run has already scanned for
/// non-finite codes, and the one place a V4.1 dense adoption decides whether to
/// scan again.
///
/// It is V4's `scannedPackedTensors` (`DeepSeekV4LayerArtifact`) under the
/// same rule, held in a type of its own so that the fixture model can stream
/// its matrices through the identical bookkeeping the container reader uses.
///
/// ## When a load may take the scan as established
///
/// Finiteness is a pure function of a byte string, so a second scan of the
/// same bytes re-derives an answer the run already holds. What makes them the
/// *same* bytes is not this type's knowledge; it is what the caller states as
/// `trusted`, and a caller may only state it when all of these hold, which is
/// exactly what V4 admits as ``TileDigestPolicy/trustHeldAuthority(_:)``:
///
/// - the load does not recompute the tile's recorded SHA-256, because the run
///   holds a completed verification authority over this exact revision. A
///   load that does recompute it has not been told its bytes are stable, and
///   neither consults nor feeds the memo;
/// - every open is serviced by a rooted opener that rechecks the recorded file
///   identity (``ModelFileAccess/IdentityAssurance/rootedDescriptorIdentity``),
///   so a file replaced mid-run is refused before a byte of it is read. A path
///   reopen cannot tell, and never memoizes;
/// - the memo lives no longer than that authority. It is owned by one block
///   reader, which lives inside one run's model artifact, whose rooted opener
///   retains the authority; a new run builds new readers and scans again.
///
/// Only a scan that *returned* is recorded, so a matrix carrying a non-finite
/// code is refused on every load. The integrity of the bytes is untouched by
/// any of this: it is whatever the full verification pass and the opener's
/// identity recheck make it, memo or not. See
/// ``BlockFP8Weights/PackedFinitenessCheck``.
final class DeepSeekV41PackedFinitenessMemo: @unchecked Sendable {
    private let lock = NSLock()
    private var scanned = Set<String>()

    init() {}

    /// Whether `tensor` has been scanned under trust in this memo's lifetime.
    func contains(_ tensor: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return scanned.contains(tensor)
    }

    /// Adopt one matrix, scanning its packed bytes unless a trusted earlier
    /// load already did.
    ///
    /// `adopt` receives the check to pass to
    /// ``BlockFP8Weights/adopting(packedPointer:packedByteCount:compactScaleBytes:outFeatures:inFeatures:scaleBlockRows:scaleBlockColumns:packedFiniteness:finalizer:)``.
    /// The adoption is bracketed as ``DeepSeekV4PhaseMetrics/tileAdoptionSeconds``,
    /// V4's term for the same work, and a skipped scan is counted as a
    /// ``DeepSeekV4PhaseMetrics/packedFinitenessMemoHitCount``. Nothing after
    /// `adopt` returns can throw, so a caller that transfers ownership inside
    /// `adopt` may treat this function's return as the transfer.
    func adopt(
        tensor: String,
        trusted: Bool,
        phaseAccounting: DeepSeekV4PhaseAccounting?,
        _ adopt: (BlockFP8Weights.PackedFinitenessCheck) throws -> BlockFP8Weights
    ) rethrows -> BlockFP8Weights {
        let check: BlockFP8Weights.PackedFinitenessCheck =
            trusted && contains(tensor) ? .establishedForTheseBytes : .scan
        let weights = try measuringPhase(
            phaseAccounting,
            excludingGPUBoundaryFrom: phaseAccounting?.recordTileAdoption(nanoseconds:)
        ) {
            try adopt(check)
        }
        if check == .establishedForTheseBytes {
            phaseAccounting?.recordPackedFinitenessMemoHit()
        } else if trusted {
            lock.lock()
            scanned.insert(tensor)
            lock.unlock()
        }
        return weights
    }
}

import Foundation
import MinirunKit

/// A measured read ceiling for one volume, from the speed test in Storage.
/// A run reads it as the link's ceiling.
///
/// Called `LinkCalibration` until the memory dial started importing the kit's
/// planner, which has a public type of that name for a different thing: a
/// seconds-per-byte fit over one rig's inline and staged arms. This one is per
/// volume and the name says so.
struct VolumeCalibration: Equatable, Sendable, Codable, Identifiable {
    let volumeMountPath: String
    let volumeName: String?
    /// The measured ceiling. Not a bus rating.
    let bytesPerSecond: Double
    /// `USB4 40 Gb/s`, `USB3 10 Gb/s`, `internal NVMe`: reported, not inferred
    /// from the rate.
    let busDescription: String
    let measuredAt: Date
    let sampleSeconds: Double

    var id: String { volumeMountPath }
}

/// The per-token byte and compute terms of a model.
struct WorkloadTerms: Equatable, Sendable {
    /// Deterministic bytes a token reads.
    let deterministicBytesPerToken: UInt64
    /// Routed-expert bytes a token reads.
    let expertBytesPerToken: UInt64
    /// Time the GPU spends, measured, with the reads taken out.
    let computeSecondsPerToken: Double
    /// Whether these came from a run on this device or from the archive.
    let isMeasuredHere: Bool

    var totalBytesPerToken: UInt64 { deterministicBytesPerToken &+ expertBytesPerToken }
}

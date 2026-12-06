import Foundation

/// The free space a download leaves on its destination's volume, decided in
/// one place from the platform and the destination.
///
/// Every capacity decision reads this: the downloader's preflight (through
/// ``DownloadOptions/freeSpaceHeadroomBytes(for:platform:)``), the volume
/// assessment's fit checks, and the Destination sheet's rows, summary and
/// refusal. A preflight records the figure it decided with
/// (``DownloadPreflight/headroomBytes``); nothing compares a recorded figure
/// with this one later, so a job paused under an older figure resumes as it
/// was.
///
/// **iPhone or iPad, the device's own storage: 2 GB.** A download lands file by
/// file into its destination and is verified in place: each file streams into
/// its own part file (`pwrite` at the part file's length), is digested from
/// that file, and is renamed to its final name in the same directory. No step
/// writes a second copy of a file or keeps temporary bytes elsewhere on the
/// volume, so the headroom does not cover the transfer. It only keeps the
/// system volume from filling up under the rest of the device.
///
/// **A Mac: 8 GiB, everywhere,** as it has been since the downloader's first
/// commit (owner's decision, 2026-12-05).
///
/// **An external drive on an iPhone or iPad: 8 GiB.** The 2 GB figure rests on
/// the destination being the system volume, and there it is not: filling the
/// drive does not touch the volume the device runs from, so that argument
/// gives no figure at all. What is left is the drive's own condition, and that
/// is the same whichever machine it is plugged into. A drive keeps the
/// headroom a Mac keeps on it, so a download started on a Mac and finished on
/// an iPad (or the reverse) is judged by one figure on one drive.
public enum FreeSpaceHeadroom {
    /// An iPhone or iPad writing to its own storage.
    public static let deviceStorageBytes: UInt64 = 2_000_000_000
    /// A Mac, and any external drive.
    public static let standardBytes: UInt64 = 8 << 30

    /// The platform this process runs on.
    public static var currentPlatform: Platform {
        #if os(macOS)
            return .macOS
        #else
            return .iOS
        #endif
    }

    /// The rule itself.
    public static func bytes(onDeviceStorage: Bool, platform: Platform = currentPlatform)
        -> UInt64
    {
        platform == .iOS && onDeviceStorage ? deviceStorageBytes : standardBytes
    }

    /// The headroom on the volume a ``FreeSpace`` describes.
    public static func bytes(for space: FreeSpace, platform: Platform = currentPlatform)
        -> UInt64
    {
        bytes(onDeviceStorage: space.isOnDeviceStorage, platform: platform)
    }
}

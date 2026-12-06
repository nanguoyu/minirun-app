import Foundation
import MinirunKit

/// The memory ceilings the product states for a device, and the one rule they
/// come from (`docs/design/ipad-mini.md`, `docs/design/ios-device-limits.md`).
///
/// Every model's policy reads its ceiling here: the app's device profile (the
/// memory dial), ``K3ProductMemoryBudget``, ``DeepSeekV41ProductMemoryBudget``
/// and ``Qwen4MemoryPolicy``. A second literal for the same ceiling is what
/// this type exists to prevent.
///
/// **The rule.** Where the system enforces a per-process limit (every iPhone
/// and iPad), the stated ceiling is that limit times 5,800,000,000 /
/// 6,442,450,944, the fraction K3's iPhone boundary completed at, and the
/// dial's ceiling is the smaller of that and what the system says is
/// available now. The limit is the device's own, read at launch
/// (`DeviceProfile.processLimitBytes`); nothing here is a test device's
/// number. The 10 % the fraction leaves between the ceiling and the limit is
/// the jetsam margin: the budget sentry's overshoot allowance, the app's own
/// footprint and every unpriced allocation live there, and iOS answers a
/// crossing of the limit with `SIGKILL`, not a refusal.
///
/// Where the system enforces none (a Mac, and an iPhone or iPad app running on
/// a Mac), the ceiling is physical memory, as it always was on the Mac.
public enum StatedDeviceCeiling {
    /// K3's iPhone boundary: the largest budget that has completed on an
    /// iPhone, twice, with matching logits (ADR 0011). It is also the stated
    /// app budget of an 8 GB iPhone (`docs/design/memory-dial.md` section 7).
    public static let evidencedBudgetBytes: UInt64 = 5_800_000_000
    /// `os_proc_available_memory() + phys_footprint` on the iPhone 16 Pro
    /// that boundary ran on, with `increased-memory-limit` (6,421,805,312 +
    /// 20,645,632 = 6.0 GiB).
    public static let evidencedProcessLimitBytes: UInt64 = 6_442_450_944
    /// `os_proc_available_memory() + phys_footprint` measured on `iPad19,1`
    /// (iPad mini A20 Pro, iPadOS 27.2.1 24B8156) with `increased-memory-limit`
    /// (`12_878_231_928 + 6_669_960` = 12.0 GiB). A record of one device, not
    /// a ceiling for others: every device reads its own limit.
    public static let measuredIPadMiniProcessLimitBytes: UInt64 = 12_884_901_888

    /// `limit x 5,800,000,000 / 6,442,450,944`, rounded down. The fraction is
    /// below one, so the quotient always fits.
    public static func statedCeiling(forProcessLimit limit: UInt64) -> UInt64 {
        let product = limit.multipliedFullWidth(by: evidencedBudgetBytes)
        return evidencedProcessLimitBytes.dividingFullWidth(product).quotient
    }

    /// The dial's ceiling on a device whose process limit is `processLimitBytes`
    /// and which reports `reportedAvailableBytes` available now: the stated
    /// ceiling, or less when the system reports less.
    public static func deviceCeiling(
        processLimitBytes: UInt64, reportedAvailableBytes: UInt64?
    ) -> UInt64 {
        let stated = statedCeiling(forProcessLimit: processLimitBytes)
        guard let reportedAvailableBytes else { return stated }
        return min(reportedAvailableBytes, stated)
    }

    /// The ceiling of the device `profile` describes, as the system reports
    /// it (`DeviceProfile.current()`): the rule where it reports a process
    /// limit, its memory figure where it reports none.
    public static func deviceCeiling(of profile: DeviceProfile) -> UInt64 {
        guard let limit = profile.processLimitBytes else {
            return profile.processMemoryBudgetBytes
        }
        return deviceCeiling(
            processLimitBytes: limit, reportedAvailableBytes: profile.processMemoryBudgetBytes)
    }

    /// The largest budget this device could ever be given, for a runner's
    /// capabilities: the stated ceiling of its limit, or physical memory where
    /// it has none. Not the dial's ceiling, which also follows what is
    /// available now.
    public static func largestBudget(processLimitBytes: UInt64?) -> UInt64 {
        guard let processLimitBytes else { return ProcessInfo.processInfo.physicalMemory }
        return statedCeiling(forProcessLimit: processLimitBytes)
    }

    /// The process limit of the running process, read once, at the first
    /// question (which is launch: the app builds its device profile before
    /// anything else). Nil on a Mac and for an iPhone or iPad app on a Mac.
    public static let runningProcessLimitBytes: UInt64? = DeviceProfile.current().processLimitBytes

    /// ``largestBudget(processLimitBytes:)`` for the running process.
    public static var runningLargestBudgetBytes: UInt64 {
        largestBudget(processLimitBytes: runningProcessLimitBytes)
    }

    /// An 8 GB iPhone: the evidenced budget itself.
    public static var iPhone8GBBytes: UInt64 { evidencedBudgetBytes }

    /// The iPad mini (A20 Pro): 11,600,000,000 B from its measured limit.
    public static var iPadMiniBytes: UInt64 {
        statedCeiling(forProcessLimit: measuredIPadMiniProcessLimitBytes)
    }
}

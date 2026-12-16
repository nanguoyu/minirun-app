import Darwin
import Foundation
import MinirunKit
import MinirunRunners
import OSLog
import StorageCore

#if os(iOS)
    import BackgroundTasks
#endif
#if canImport(UIKit)
    import UIKit
#endif

/// Which kind of device this process runs on, in the product's own words.
///
/// `#if os(iOS)` answers "phone or tablet" with "both". A few sentences of copy
/// need the difference, and nothing else in the app may branch on it: layout
/// follows the size class and the window, never the idiom, and memory follows
/// the process limit the system reports (``MinirunDeviceProfile``), never the
/// class.
enum MinirunDeviceClass: Equatable, Sendable {
    case phone
    case pad
    case mac

    @MainActor
    static var current: MinirunDeviceClass {
        #if os(macOS)
            return .mac
        #else
            // An iPhone or iPad app running on a Mac reports the pad idiom.
            // It is not an iPad, so its copy says iPhone, as it always has.
            // Its memory is the Mac's: the system enforces no process limit
            // on it, and `MinirunDeviceProfile` reads that, not this.
            if ProcessInfo.processInfo.isiOSAppOnMac { return .phone }
            return UIDevice.current.userInterfaceIdiom == .pad ? .pad : .phone
        #endif
    }

    var displayName: String {
        switch self {
        case .phone: "iPhone"
        case .pad: "iPad"
        case .mac: "Mac"
        }
    }
}

/// The memory policy of an iPhone or iPad, from the process limit it reports.
///
/// The product rule is that memory is a stated budget, never an emergent one,
/// and that the ceiling is the user's device's, never a test device's. So
/// every iPhone and iPad states its ceiling from its own process limit
/// (`os_proc_available_memory() + phys_footprint`, read at launch), by the one
/// rule in ``StatedDeviceCeiling``:
///
/// * **The rule.** The largest budget that has completed on an iPhone is K3's
///   5,800,000,000 B boundary (ADR 0011), against the 6,442,450,944 B that
///   `os_proc_available_memory()` + `phys_footprint` reported on that phone
///   (6,421,805,312 + 20,645,632 = 6.0 GiB). A device's stated ceiling is its
///   process limit times that same fraction, 5.8 / 6.442. The 10 % it leaves
///   below the limit is the jetsam margin.
/// * **The limit.** The device's own. An 8 GB iPhone (6.0 GiB) comes out at
///   5.80 GB and the owner's iPad mini (A20 Pro) (12.0 GiB, measured on
///   `iPad19,1`) at 11.60 GB, both as before; a device that reports more gets
///   more. The dial's ceiling is the smaller of that and what the system says
///   is available now.
/// * **The policies.** Every device with a process limit gets the iOS terms
///   of K3 and DeepSeek V4.1 (floors, envelopes, the reserves that protect a
///   process iOS kills rather than refuses), and from them, at its own budget,
///   the replies and conversations that budget holds.
///
/// ``iPhone8GB`` and ``iPadMiniA20Pro`` are records of the two devices the
/// rule was evidenced and measured on, not policies other devices inherit.
struct IOSMemoryPolicy: Equatable, Sendable {
    let name: String
    /// The per-process limit the ceiling is derived from.
    let processLimitBytes: UInt64

    /// A device whose system reports `processLimitBytes`.
    static func device(processLimitBytes: UInt64, name: String = "iOS") -> IOSMemoryPolicy {
        IOSMemoryPolicy(name: name, processLimitBytes: processLimitBytes)
    }

    /// The iPhone 16 Pro the rule was evidenced on: 6.0 GiB, 5.80 GB stated.
    static let iPhone8GB = device(
        processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes, name: "iPhone 8 GB")

    /// The owner's iPad mini (A20 Pro), measured on `iPad19,1` (iPadOS 27.2.1
    /// 24B8156) with `increased-memory-limit`: `os_proc_available_memory()`
    /// 12,878,231,928 B at a `phys_footprint` of 6,669,960 B, 12.0 GiB, and
    /// 11.60 GB stated. `BGTaskScheduler.supportedResources` returned `.gpu`.
    static let iPadMiniA20Pro = device(
        processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
        name: "iPad mini (A20 Pro)")

    /// K3's policy on this device: the iOS terms; the reply is what the budget
    /// holds.
    var k3: K3ProductMemoryBudget.Policy {
        K3ProductMemoryBudget.policy(processLimitBytes: processLimitBytes)
    }

    /// DeepSeek V4.1's policy on this device: the iOS terms; the conversation
    /// is what the budget holds.
    var deepSeekV41: DeepSeekV41ProductMemoryBudget.Policy {
        DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: processLimitBytes)
    }

    /// The largest budget the product states on this device.
    var statedCeilingBytes: UInt64 {
        StatedDeviceCeiling.statedCeiling(forProcessLimit: processLimitBytes)
    }

    /// What the dial and the platform gate may treat as this device's ceiling:
    /// the stated ceiling, or less when the system reports less right now.
    func deviceCeilingBytes(reportedAvailableBytes: UInt64?) -> UInt64 {
        StatedDeviceCeiling.deviceCeiling(
            processLimitBytes: processLimitBytes, reportedAvailableBytes: reportedAvailableBytes)
    }
}

/// The device profile `AppModel` plans against.
///
/// Where the system enforces a per-process limit (every iPhone and iPad), the
/// memory term is the ceiling ``IOSMemoryPolicy`` states from that limit, or
/// less when less is available. Where it enforces none (a Mac, and an iPhone
/// or iPad app running on a Mac), the profile is what `DeviceProfile.current()`
/// has always given: physical memory.
enum MinirunDeviceProfile {
    @MainActor
    static func current() -> DeviceProfile {
        #if os(iOS)
            return resolve(base: withAppEntitlement(DeviceProfile.current(), granted: true))
        #else
            return resolve(base: DeviceProfile.current())
        #endif
    }

    /// Stamps the App target's `com.apple.developer.kernel.increased-memory-limit`
    /// entitlement onto an iOS profile (`MinirunKit` cannot read the host app's
    /// entitlements); leaves macOS profiles untouched.
    static func withAppEntitlement(_ base: DeviceProfile, granted: Bool) -> DeviceProfile {
        guard base.platform == .iOS, base.hasIncreasedMemoryLimitEntitlement != granted else {
            return base
        }
        return DeviceProfile(
            platform: base.platform,
            processMemoryBudgetBytes: base.processMemoryBudgetBytes,
            hasMLXGPU: base.hasMLXGPU,
            hasIncreasedMemoryLimitEntitlement: granted,
            processLimitBytes: base.processLimitBytes)
    }

    static func resolve(base: DeviceProfile) -> DeviceProfile {
        guard base.processLimitBytes != nil else { return base }
        return DeviceProfile(
            platform: base.platform,
            processMemoryBudgetBytes: StatedDeviceCeiling.deviceCeiling(of: base),
            hasMLXGPU: base.hasMLXGPU,
            hasIncreasedMemoryLimitEntitlement: base.hasIncreasedMemoryLimitEntitlement,
            processLimitBytes: base.processLimitBytes)
    }
}

/// Hardware and OS capability snapshot captured on launch.
///
/// Always logged via `os.Logger` on iOS live launches; when `-MinirunDeviceProbe YES`
/// is present on the argument vector, also prints JSON to stdout and writes
/// `Documents/minirun-device-probe.json` so `xcrun devicectl device copy from`
/// can retrieve the exact numbers from a connected device.
struct DeviceCapabilityProbeReport: Codable, Equatable, Sendable {
    let machineIdentifier: String
    let osName: String
    let osVersion: String
    let osBuild: String?
    let operatingSystemVersionString: String
    let physicalMemoryBytes: UInt64
    let osProcAvailableMemoryBytes: UInt64?
    let footprintBytes: UInt64?
    /// `osProcAvailableMemoryBytes + footprintBytes`; nil where the system
    /// enforces no per-process limit.
    let processLimitBytes: UInt64?
    let supportsBackgroundGPU: Bool
    let deviceClass: String
    /// The dial's ceiling on this device, from ``processLimitBytes``; nil
    /// where there is no limit.
    let statedDeviceCeilingBytes: UInt64?
    let recordedAt: Date
}

enum DeviceCapabilityProbe {
    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "wang.wangdongdong.minirun",
        category: "DeviceProbe")
    static let launchFlag = "-MinirunDeviceProbe"
    static let outputFilename = "minirun-device-probe.json"

    @MainActor
    static func capture(now: Date = Date()) -> DeviceCapabilityProbeReport {
        var systemInfo = utsname()
        uname(&systemInfo)
        let machine = withUnsafePointer(to: &systemInfo.machine) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: Int(_SYS_NAMELEN)) {
                String(cString: $0)
            }
        }
        let osInfo = OSInfo.current()
        let processInfo = ProcessInfo.processInfo
        let footprint = ProcessFootprint.current()

        #if os(iOS)
            let rawAvailable: UInt64? = UInt64(os_proc_available_memory())
            let supportsGPU: Bool
            if #available(iOS 26.0, *) {
                supportsGPU = BGTaskScheduler.supportedResources.contains(.gpu)
            } else {
                supportsGPU = false
            }
        #else
            let rawAvailable: UInt64? = nil
            let supportsGPU = false
        #endif

        let available = rawAvailable.flatMap { $0 > 0 ? $0 : nil }
        let limit = DeviceProfile.processLimitBytes(
            availableBytes: available, footprintBytes: footprint?.footprintBytes)
        let statedCeiling = limit.map {
            StatedDeviceCeiling.deviceCeiling(
                processLimitBytes: $0, reportedAvailableBytes: available)
        }

        return DeviceCapabilityProbeReport(
            machineIdentifier: machine,
            osName: osInfo.name,
            osVersion: osInfo.version,
            osBuild: osInfo.build,
            operatingSystemVersionString: processInfo.operatingSystemVersionString,
            physicalMemoryBytes: processInfo.physicalMemory,
            osProcAvailableMemoryBytes: rawAvailable,
            footprintBytes: footprint?.footprintBytes,
            processLimitBytes: limit,
            supportsBackgroundGPU: supportsGPU,
            deviceClass: MinirunDeviceClass.current.displayName,
            statedDeviceCeilingBytes: statedCeiling,
            recordedAt: now)
    }

    @MainActor
    static func recordAtLaunchIfNeeded(
        arguments: [String] = ProcessInfo.processInfo.arguments,
        fileManager: FileManager = .default
    ) {
        let report = capture()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(report),
            let json = String(data: data, encoding: .utf8)
        else { return }

        #if os(iOS)
            logger.notice("\(json, privacy: .public)")
        #endif

        guard MinirunLaunchArguments.value(for: launchFlag, in: arguments) == "YES" else {
            return
        }
        print("[DeviceProbe] \(json)")
        #if os(iOS)
            if let docs = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first {
                let url = docs.appendingPathComponent(outputFilename)
                try? data.write(to: url, options: .atomic)
            }
        #endif
    }
}

import Foundation
import MinirunKit
import MinirunRunners

/// One switch on Settings, Development: a plain label, the one sentence that
/// says what it does, and the `UserDefaults` key it is kept under. Every
/// switch is read again for the next message; none needs a relaunch.
struct DevelopmentSwitch: Identifiable, Equatable, Sendable {
    /// The defaults key.
    let id: String
    let title: String
    let caption: String
    let defaultValue: Bool

    /// The value `defaults` holds, or the default where it holds none.
    func isOn(in defaults: UserDefaults) -> Bool {
        defaults.object(forKey: id) == nil ? defaultValue : defaults.bool(forKey: id)
    }
}

/// The switches of the Development page, in its order. They are the only
/// development settings: none is in the iOS Settings app, and none needs
/// `defaults write` on a Mac.
enum DevelopmentSwitches {
    static let recordTokenIDs = DevelopmentSwitch(
        id: RunTraceRecorder.TokenIDsSetting.defaultsKey,
        title: "Record token ids in run records",
        caption: "Run records list every generated token id.",
        defaultValue: false)

    /// On every platform: the next Qwen4 reply decodes through the native
    /// pass (``Qwen4NativeDecodeSetting``).
    static let nativeQwen4Decode = DevelopmentSwitch(
        id: Qwen4NativeDecodeSetting.defaultsKey,
        // copy-scan: allow engineering-term (the Development page may use engine terms, DESIGN.md section 2)
        title: "Decode with native kernels (Qwen4)",
        caption: "Writes each token with fused Metal kernels outside MLX.",
        defaultValue: Qwen4NativeDecodeSetting.defaultValue)

    /// On every platform: the native pass runs a layer's held experts while
    /// its missing ones are read (``Qwen4NativeHitWhileMissSetting``).
    static let nativeQwen4HitWhileMiss = DevelopmentSwitch(
        id: Qwen4NativeHitWhileMissSetting.defaultsKey,
        title: "Overlap expert reads (Qwen4)",
        caption: "Native kernels run the held experts while the others are read.",
        defaultValue: Qwen4NativeHitWhileMissSetting.defaultValue)

    #if os(macOS)
        // Qwen4's memory settings are on the Mac's page only; an iPhone and
        // an iPad run at their defaults (``Qwen4MemorySettings``).
        static let holdQwen4Experts = DevelopmentSwitch(
            id: Qwen4ExpertPoolSetting.defaultsKey,
            // copy-scan: allow engineering-term (the Development page may use engine terms, DESIGN.md section 2)
            title: "Hold routed experts (Qwen4)",
            caption: "Spare memory keeps recently used experts between tokens.",
            defaultValue: Qwen4ExpertPoolSetting.defaultValue)

        static let lockQwen4Weights = DevelopmentSwitch(
            id: Qwen4WeightLockSetting.defaultsKey,
            title: "Keep Qwen4 weights from being compressed",
            caption: "Locks the dense weights and head kept in memory.",
            defaultValue: Qwen4WeightLockSetting.defaultValue)

        static let lockQwen4HeldExperts = DevelopmentSwitch(
            id: Qwen4HeldExpertLockSetting.defaultsKey,
            title: "Keep held experts uncompressed (Qwen4)",
            caption: "Locks the held experts in memory too.",
            defaultValue: Qwen4HeldExpertLockSetting.defaultValue)
    #endif
    // Drafting ahead with Qwen4's MTP head is each chat's own, in Chat
    // Settings (``ConversationSettings/draftsAhead``).

    #if os(macOS)
        static let all: [DevelopmentSwitch] = [
            recordTokenIDs, nativeQwen4Decode, nativeQwen4HitWhileMiss,
            holdQwen4Experts, lockQwen4Weights, lockQwen4HeldExperts,
        ]
    #else
        static let all: [DevelopmentSwitch] = [
            recordTokenIDs, nativeQwen4Decode, nativeQwen4HitWhileMiss,
        ]
    #endif
}

/// Whether the next Qwen4 reply decodes through the native pass
/// (``Qwen4DecodeRunner/nativeDecode``): its decode steps and, when the
/// chat drafts ahead, each cycle's verify pass. The pass is priced in the
/// reply's plan and the memory dial's; a verify pass's rows buffers are
/// priced with the drafting terms in the reply's plan alone, as the dial
/// prices no drafting. On by default (owner-approved): fused native Metal
/// kernels run decode and verify steps outside MLX, falling back cleanly to
/// MLX on rungs or plans that do not admit the native pass. Set by the switch
/// **Decode with native kernels (Qwen4)** on the Development page on every
/// platform (``DevelopmentSwitches/nativeQwen4Decode``) and read when the
/// next reply starts.
enum Qwen4NativeDecodeSetting {
    static let defaultsKey = "minirun.development.qwen4NativeDecode"
    static let defaultValue = true

    static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        defaults.object(forKey: defaultsKey) == nil ? defaultValue : defaults.bool(forKey: defaultsKey)
    }
}

/// Whether the next Qwen4 reply's native decode pass runs a layer's held
/// experts and its shared expert on the GPU while its missing experts are
/// read (``Qwen4DecodeRunner/nativeHitWhileMiss``); nothing while the native
/// switch is off.
///
/// Capability-driven default (`DECISIONS.md` entry 3): enabled only when
/// routed-expert reads bypass the OS file cache (`F_NOCACHE`, i.e. flash-bound)
/// AND the GPU supports Apple9+ (where split command buffers overlap flash
/// reads without triggering the Apple7/8 389 MHz clock drop). Set by the switch
/// **Overlap expert reads (Qwen4)** on the Development page on every platform
/// (``DevelopmentSwitches/nativeQwen4HitWhileMiss``) and read when the next
/// reply starts.
enum Qwen4NativeHitWhileMissSetting {
    static let defaultsKey = "minirun.development.qwen4NativeHitWhileMiss"

    static func defaultValue(
        expertsBypassFileCache: Bool,
        supportsApple9: Bool
    ) -> Bool {
        expertsBypassFileCache && supportsApple9
    }

    static var defaultValue: Bool {
        let bypass = Qwen4MemoryPolicy.current.resolvedExpertsBypassFileCache(
            routedExpertBytes: Qwen4ExpertPoolSetting.defaultRoutedExpertBytes,
            nonExpertModelBytes: Qwen4ExpertPoolSetting.defaultNonExpertModelBytes)
        let supportsApple9 = MetalCapabilities.current()?.supportsApple9 ?? false
        return defaultValue(expertsBypassFileCache: bypass, supportsApple9: supportsApple9)
    }

    static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        defaults.object(forKey: defaultsKey) == nil ? defaultValue : defaults.bool(forKey: defaultsKey)
    }
}

#if os(macOS)
    /// The one choice on the Mac's Development page that is not a switch:
    /// Qwen4's held width, the rule's or a number set by hand
    /// (``Qwen4HeldWidthSetting``).
    enum DevelopmentHeldWidth {
        static let id = Qwen4HeldWidthSetting.defaultsKey
        static let title = "Experts held per layer (Qwen4)"
        static let caption = "Automatic sizes the pool to this device."
        static let automatic = "Automatic"
        /// The accessibility identifier, as the switches' are made.
        static let identifier = "development.qwen4HeldExpertsPerLayer"
        /// `0` stands for the rule's width in the picker.
        static let tags = [0] + Qwen4HeldWidthSetting.choices

        static func label(_ tag: Int) -> String { tag == 0 ? automatic : "\(tag)" }
    }
#endif

/// Qwen4's four memory settings as a turn and the memory dial take them.
///
/// On a Mac they are the Development page's (``DevelopmentSwitches``,
/// ``DevelopmentHeldWidth``): what `defaults` holds under the runner's own
/// keys, else the package's defaults. On an iPhone and an iPad the page has
/// none of them (owner, 2026-12-09, after one phone run) and they are always
/// the package's defaults, whatever an earlier build stored under the keys:
/// the pool held at the rule's width, the dense weights and the held experts
/// locked. The package's readers (``Qwen4ExpertPoolSetting`` and the others)
/// stay as they are for the command-line tools and the runner's suites; the
/// App is the only reader on iOS and iPadOS, so the line is drawn here.
struct Qwen4MemorySettings: Equatable, Sendable {
    var holdsRoutedExperts: Bool
    var locksResidentWeights: Bool
    var locksHeldExperts: Bool
    /// A held width set by hand; nil for the rule's.
    var heldExpertsByHand: Int?

    /// The package's capability-derived defaults for the running device.
    static var platformDefaults: Qwen4MemorySettings {
        Qwen4MemorySettings(
            holdsRoutedExperts: Qwen4ExpertPoolSetting.defaultValue,
            locksResidentWeights: Qwen4WeightLockSetting.defaultValue,
            locksHeldExperts: Qwen4HeldExpertLockSetting.defaultValue,
            heldExpertsByHand: nil)
    }

    /// The settings a turn takes now. On a Mac, `switchOverrides` and
    /// `heldWidthOverride` are a preview or test instance's own values, read
    /// before `defaults`; on an iPhone and an iPad nothing is read.
    static func read(
        from defaults: UserDefaults, switchOverrides: [String: Bool] = [:],
        heldWidthOverride: Int?? = nil
    ) -> Qwen4MemorySettings {
        #if os(macOS)
            func isOn(_ item: DevelopmentSwitch) -> Bool {
                switchOverrides[item.id] ?? item.isOn(in: defaults)
            }
            return Qwen4MemorySettings(
                holdsRoutedExperts: isOn(DevelopmentSwitches.holdQwen4Experts),
                locksResidentWeights: isOn(DevelopmentSwitches.lockQwen4Weights),
                locksHeldExperts: isOn(DevelopmentSwitches.lockQwen4HeldExperts),
                heldExpertsByHand: heldWidthOverride ?? Qwen4HeldWidthSetting.width(in: defaults))
        #else
            return platformDefaults
        #endif
    }
}

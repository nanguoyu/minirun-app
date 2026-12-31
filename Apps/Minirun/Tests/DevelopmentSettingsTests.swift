import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import SwiftUI
import XCTest

#if canImport(UIKit)
    import UIKit
#endif

@testable import MinirunApp

/// Settings, Development: every development switch lives there, nothing is
/// left in the iOS Settings app or behind `defaults write`, every switch
/// stands at its default until set, and a switch flipped or a width chosen
/// in the app changes the next turn. Qwen4's memory settings are on the
/// Mac's page only. MTP drafting is not among them: it is each chat's own,
/// in Chat Settings.
@MainActor
final class DevelopmentSettingsTests: XCTestCase {

    private static let appRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // Minirun

    // MARK: The page

    /// The keys of the switches on by default, derived from the running
    /// device's capability rules (`DECISIONS.md` entry 3).
    static var switchesOnByDefault: Set<String> {
        var keys = Set<String>()
        if Qwen4NativeDecodeSetting.defaultValue {
            keys.insert(Qwen4NativeDecodeSetting.defaultsKey)
        }
        if Qwen4NativeHitWhileMissSetting.defaultValue {
            keys.insert(Qwen4NativeHitWhileMissSetting.defaultsKey)
        }
        if Qwen4ExpertPoolSetting.defaultValue {
            keys.insert(Qwen4ExpertPoolSetting.defaultsKey)
        }
        if Qwen4WeightLockSetting.defaultValue {
            keys.insert(Qwen4WeightLockSetting.defaultsKey)
        }
        if Qwen4HeldExpertLockSetting.defaultValue {
            keys.insert(Qwen4HeldExpertLockSetting.defaultsKey)
        }
        return keys
    }

    /// The page lists every switch, by the key its reader reads, in this
    /// order, then the held width; each stands at its default until set.
    func testThePageListsEveryDevelopmentSwitchAtItsDefaultUntilSet() throws {
        var keys = [
            "minirun.development.recordTokenIDsInRunRecords",
            "minirun.development.qwen4NativeDecode",
            "minirun.development.qwen4NativeHitWhileMiss",
        ]
        var titles = [
            "Record token ids in run records", "Decode with native kernels (Qwen4)",
            "Overlap expert reads (Qwen4)",
        ]
        // Qwen4's memory settings are on the Mac's page only.
        #if os(macOS)
            keys += [
                "minirun.development.holdQwen4Experts",
                "minirun.development.lockQwen4Weights",
                "minirun.development.lockQwen4HeldExperts",
            ]
            titles += [
                "Hold routed experts (Qwen4)",
                "Keep Qwen4 weights from being compressed",
                "Keep held experts uncompressed (Qwen4)",
            ]
            XCTAssertEqual(DevelopmentSwitches.holdQwen4Experts.id, Qwen4ExpertPoolSetting.defaultsKey)
            XCTAssertEqual(DevelopmentSwitches.lockQwen4Weights.id, Qwen4WeightLockSetting.defaultsKey)
            XCTAssertEqual(
                DevelopmentSwitches.lockQwen4HeldExperts.id, Qwen4HeldExpertLockSetting.defaultsKey)
        #endif
        XCTAssertEqual(DevelopmentSwitches.all.map(\.id), keys)
        XCTAssertEqual(DevelopmentSwitches.recordTokenIDs.id, RunTraceRecorder.TokenIDsSetting.defaultsKey)
        XCTAssertEqual(DevelopmentSwitches.nativeQwen4Decode.id, Qwen4NativeDecodeSetting.defaultsKey)
        XCTAssertEqual(
            DevelopmentSwitches.nativeQwen4HitWhileMiss.id, Qwen4NativeHitWhileMissSetting.defaultsKey)
        XCTAssertFalse(
            DevelopmentSwitches.all.contains { $0.id == "minirun.development.qwen4NativePrefetch" })
        XCTAssertEqual(DevelopmentSwitches.all.map(\.title), titles)
        let suite = "minirun.development.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let banned = ["\u{00B7}", "\u{2022}", "\u{2219}", "\u{22C5}", "\u{30FB}", "\u{2014}"]
        for item in DevelopmentSwitches.all {
            let on = Self.switchesOnByDefault.contains(item.id)
            XCTAssertEqual(item.defaultValue, on, item.id)
            XCTAssertEqual(item.isOn(in: defaults), on, item.id)
            // One sentence: it ends once, and joins nothing with a dot or a dash.
            XCTAssertTrue(item.caption.hasSuffix("."), item.caption)
            XCTAssertEqual(item.caption.filter { $0 == "." }.count, 1, item.caption)
            for mark in banned {
                XCTAssertFalse(item.caption.contains(mark), item.caption)
                XCTAssertFalse(item.title.contains(mark), item.title)
            }
        }
        XCTAssertEqual(DevelopmentSettingsView.identifier(DevelopmentSwitches.recordTokenIDs),
            "development.recordTokenIDsInRunRecords")
        #if os(macOS)
            Self.assertTheHeldWidthMenu(defaults: defaults, banned: banned)
        #endif
    }

    #if os(macOS)
    /// The held width, on the Mac's page only: the rule's until set, then
    /// the widths of the sweep.
    private static func assertTheHeldWidthMenu(defaults: UserDefaults, banned: [String]) {
        XCTAssertEqual(DevelopmentHeldWidth.id, Qwen4HeldWidthSetting.defaultsKey)
        XCTAssertEqual(DevelopmentHeldWidth.tags.first, 0)
        XCTAssertEqual(DevelopmentHeldWidth.label(0), "Automatic")
        XCTAssertEqual(DevelopmentHeldWidth.label(16), "16")
        for width in [8, 16, 24, 33] {
            XCTAssertTrue(DevelopmentHeldWidth.tags.contains(width), "\(width)")
        }
        XCTAssertTrue(DevelopmentHeldWidth.caption.hasSuffix("."))
        XCTAssertEqual(DevelopmentHeldWidth.caption.filter { $0 == "." }.count, 1)
        for mark in banned {
            XCTAssertFalse(DevelopmentHeldWidth.caption.contains(mark))
            XCTAssertFalse(DevelopmentHeldWidth.title.contains(mark))
        }
        XCTAssertNil(Qwen4HeldWidthSetting.width(in: defaults))
    }
    #endif

    /// Development is a Settings section on every platform, after About.
    func testDevelopmentIsTheLastSettingsSection() {
        XCTAssertEqual(AppModel.SettingsSection.allCases.last, .development)
        XCTAssertEqual(AppModel.SettingsSection.development.rawValue, "Development")
    }

    /// No switch is left in the Settings app: the iOS target carries no
    /// `Settings.bundle`, and the project names none.
    func testNoSettingsBundleRemains() throws {
        let bundle = Self.appRoot.appendingPathComponent("Resources-iOS/Settings.bundle")
        XCTAssertFalse(FileManager.default.fileExists(atPath: bundle.path))
        let projectYML = Self.appRoot.appendingPathComponent("project.yml")
        if FileManager.default.fileExists(atPath: projectYML.path) {
            let text = try String(contentsOf: projectYML, encoding: .utf8)
            XCTAssertFalse(text.contains("Resources-iOS"))
            XCTAssertFalse(text.contains("Settings.bundle"))
        }
        let pbxproj = Self.appRoot.appendingPathComponent("Minirun.xcodeproj/project.pbxproj")
        if FileManager.default.fileExists(atPath: pbxproj.path) {
            XCTAssertFalse(
                try String(contentsOf: pbxproj, encoding: .utf8).contains("Settings.bundle"))
        }
        #if os(iOS)
            XCTAssertNil(Bundle.main.url(forResource: "Settings", withExtension: "bundle"))
        #endif
    }

    // MARK: Flipped in the app

    private func phone() -> DeviceProfile {
        MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
    }

    #if os(macOS)
    /// On the Mac's page, the expert switch flipped changes the plan of the
    /// open chat's next turn at once, and back; a preview instance keeps the
    /// value to itself and writes no defaults.
    func testTheExpertSwitchChangesTheNextTurnsPlan() throws {
        let suite = "minirun.development.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel.preview(
            userDefaults: defaults, model: .qwen4_35BA3B, device: phone(), opensAChat: true)
        let id = try XCTUnwrap(model.conversations.first?.id)
        let initial = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        model.setBudget(initial.budget(for: .generous), in: id)
        model.setDevelopmentSwitch(DevelopmentSwitches.holdQwen4Experts, isOn: false)
        XCTAssertFalse(model.isDevelopmentSwitchOn(DevelopmentSwitches.holdQwen4Experts))
        let off = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(off.qwen4HeldExpertsPerLayer, 0)

        model.setDevelopmentSwitch(DevelopmentSwitches.holdQwen4Experts, isOn: true)
        XCTAssertTrue(model.isDevelopmentSwitchOn(DevelopmentSwitches.holdQwen4Experts))
        XCTAssertTrue(model.holdsQwen4RoutedExperts)
        let on = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(on.budgetBytes, off.budgetBytes)
        XCTAssertGreaterThan(on.qwen4HeldExpertsPerLayer, 0)
        XCTAssertNil(defaults.object(forKey: Qwen4ExpertPoolSetting.defaultsKey))

        // A width set by hand is the dial's width, within the budget.
        model.setQwen4HeldExpertsByHand(16)
        XCTAssertEqual(model.qwen4HeldExpertsByHand, 16)
        let byHand = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(byHand.qwen4HeldExpertsPerLayer, 16)
        XCTAssertEqual(byHand.budgetBytes, on.budgetBytes)
        model.setQwen4HeldExpertsByHand(nil)
        XCTAssertNil(model.qwen4HeldExpertsByHand)
        let automatic = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(automatic.qwen4HeldExpertsPerLayer, on.qwen4HeldExpertsPerLayer)
        XCTAssertNil(defaults.object(forKey: Qwen4HeldWidthSetting.defaultsKey))

        model.setDevelopmentSwitch(DevelopmentSwitches.holdQwen4Experts, isOn: false)
        let again = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(again.qwen4HeldExpertsPerLayer, 0)
    }
    #endif

    /// The product instance stores each switch under the key its reader
    /// reads when the next run starts: the runner's own setting types and
    /// the run record's.
    func testTheProductInstanceStoresEachSwitchWhereItsReaderReadsIt() throws {
        let suite = "minirun.development.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
            store: .ephemeral(), userDefaults: defaults, persistsDefaults: true,
            downloadServices: .preview(entries: CatalogFixtures.all), startDiscovery: false)
        XCTAssertFalse(RunTraceRecorder.TokenIDsSetting.isEnabled(in: defaults))
        XCTAssertEqual(
            Qwen4HeldExpertLockSetting.isEnabled(in: defaults),
            Qwen4HeldExpertLockSetting.defaultValue)

        model.setDevelopmentSwitch(DevelopmentSwitches.recordTokenIDs, isOn: true)
        XCTAssertTrue(RunTraceRecorder.TokenIDsSetting.isEnabled(in: defaults))
        XCTAssertTrue(model.isDevelopmentSwitchOn(DevelopmentSwitches.recordTokenIDs))
        #if os(macOS)
            // Qwen4's memory settings, on the Mac's page only.
            model.setDevelopmentSwitch(DevelopmentSwitches.lockQwen4Weights, isOn: true)
            model.setDevelopmentSwitch(DevelopmentSwitches.holdQwen4Experts, isOn: true)
            model.setDevelopmentSwitch(DevelopmentSwitches.lockQwen4HeldExperts, isOn: true)
            XCTAssertTrue(Qwen4WeightLockSetting.isEnabled(in: defaults))
            XCTAssertTrue(Qwen4ExpertPoolSetting.isEnabled(in: defaults))
            XCTAssertTrue(Qwen4HeldExpertLockSetting.isEnabled(in: defaults))
            XCTAssertTrue(model.holdsQwen4RoutedExperts)
            for item in [
                DevelopmentSwitches.lockQwen4Weights, DevelopmentSwitches.holdQwen4Experts,
                DevelopmentSwitches.lockQwen4HeldExperts,
            ] {
                XCTAssertTrue(model.isDevelopmentSwitchOn(item), item.id)
            }

            model.setDevelopmentSwitch(DevelopmentSwitches.lockQwen4Weights, isOn: false)
            XCTAssertFalse(Qwen4WeightLockSetting.isEnabled(in: defaults))
            XCTAssertFalse(model.isDevelopmentSwitchOn(DevelopmentSwitches.lockQwen4Weights))

            // The held width is kept where the runner reads it, and taken
            // away for the rule's.
            model.setQwen4HeldExpertsByHand(24)
            XCTAssertEqual(Qwen4HeldWidthSetting.width(in: defaults), 24)
            XCTAssertEqual(model.qwen4HeldExpertsByHand, 24)
            model.setQwen4HeldExpertsByHand(nil)
            XCTAssertNil(defaults.object(forKey: Qwen4HeldWidthSetting.defaultsKey))
            XCTAssertNil(model.qwen4HeldExpertsByHand)
        #endif
    }

    // MARK: The native decode pass

    /// On every platform the native switch is on by default (owner-approved)
    /// and sends the next Qwen4 reply through the native decode pass; turning
    /// it off switches back to MLX: the product instance stores it where the
    /// turn's runner reads it, the runner takes it for the model's options and
    /// prices it in its memory policy, and the memory dial's plan prices it
    /// while it is on. A preview instance keeps the value to itself.
    func testTheNativeSwitchSendsTheNextQwen4ReplyThroughTheNativePass() throws {
        let item = DevelopmentSwitches.nativeQwen4Decode
        XCTAssertTrue(DevelopmentSwitches.all.contains(item))
        XCTAssertEqual(item.id, "minirun.development.qwen4NativeDecode")
        XCTAssertTrue(item.defaultValue)
        let suite = "minirun.development.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let chat = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1))
        let defaultRunner = Qwen4ProductRuntimeProvider.runner(for: chat, chat: nil, defaults: defaults)
        XCTAssertTrue(defaultRunner.nativeDecode)
        XCTAssertEqual(defaultRunner.policy.nativeDecode, true)

        let product = AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
            store: .ephemeral(), userDefaults: defaults, persistsDefaults: true,
            downloadServices: .preview(entries: CatalogFixtures.all), startDiscovery: false)
        XCTAssertTrue(product.isDevelopmentSwitchOn(item))
        product.setDevelopmentSwitch(item, isOn: false)
        XCTAssertFalse(product.isDevelopmentSwitchOn(item))
        XCTAssertFalse(Qwen4NativeDecodeSetting.isEnabled(in: defaults))
        let off = Qwen4ProductRuntimeProvider.runner(for: chat, chat: nil, defaults: defaults)
        XCTAssertFalse(off.nativeDecode)
        XCTAssertNotEqual(off.policy.nativeDecode, true)
        product.setDevelopmentSwitch(item, isOn: true)
        XCTAssertTrue(product.isDevelopmentSwitchOn(item))
        XCTAssertTrue(Qwen4NativeDecodeSetting.isEnabled(in: defaults))
        let on = Qwen4ProductRuntimeProvider.runner(for: chat, chat: nil, defaults: defaults)
        XCTAssertTrue(on.nativeDecode)
        XCTAssertEqual(on.policy.nativeDecode, true)

        // The dial prices the pass the next reply takes, at a budget whose
        // plan the pass runs on (Generous: dense weights, head and a held
        // pool, or every expert).
        let previewSuite = "minirun.development.\(UUID().uuidString)"
        let previewDefaults = try XCTUnwrap(UserDefaults(suiteName: previewSuite))
        defer { previewDefaults.removePersistentDomain(forName: previewSuite) }
        // The held pool on, as on iOS by default: the macOS default holds
        // none, and the pass does not run on dense weights and head alone.
        previewDefaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        let model = AppModel.preview(
            userDefaults: previewDefaults, model: .qwen4_35BA3B, device: phone(), opensAChat: true)
        let id = try XCTUnwrap(model.conversations.first?.id)
        let start = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        model.setBudget(start.budget(for: .generous), in: id)
        let nativeDefault = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        let defaultPlan = try XCTUnwrap(nativeDefault.qwen4Plan)
        let priced = try XCTUnwrap(defaultPlan.nativeDecodeBytes)
        XCTAssertGreaterThan(priced, 0)
        XCTAssertTrue(
            defaultPlan.rung == .everything || defaultPlan.heldExpertsPerLayer > 0,
            "\(defaultPlan.rung), \(defaultPlan.heldExpertsPerLayer) a layer")
        model.setDevelopmentSwitch(item, isOn: false)
        let mlx = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertNil(try XCTUnwrap(mlx.qwen4Plan).nativeDecodeBytes)
        XCTAssertNil(previewDefaults.object(forKey: item.id))
        model.setDevelopmentSwitch(item, isOn: true)
        let again = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertGreaterThan(try XCTUnwrap(try XCTUnwrap(again.qwen4Plan).nativeDecodeBytes), 0)
    }

    /// The overlap switch defaults from capability (`expertsBypassFileCache && supportsApple9`):
    /// Apple7/8 Macs stay false even when flash-bound, warm-UBC Macs stay false,
    /// and Apple9/10 flash-bound devices default true. An explicit user override
    /// reaches the next Qwen4 reply's runner, which takes it beside the native
    /// switch and not in its place. It moves no plan: the memory dial's is the
    /// same either way. A preview instance keeps the value to itself.
    func testTheOverlapSwitchReachesTheNextQwen4RepliesRunner() throws {
        // Capability truth table: Apple7/8 Mac = false, warm UBC = false, Apple9+ flash-bound = true.
        XCTAssertFalse(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: false, supportsApple9: false))
        XCTAssertFalse(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: true, supportsApple9: false))
        XCTAssertFalse(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: false, supportsApple9: true))
        XCTAssertTrue(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: true, supportsApple9: true))

        // F-A1 integration: 16 GB Mac with oQ3e-mtp and 16/24 GB Mac with default Qwen4 footprint
        // activate F_NOCACHE -> ov=1 on Apple9+, while 32/64 GB Mac stay warm-UBC -> ov=0.
        let gib: UInt64 = 1 << 30
        let mac16BypassOQ3E = Qwen4MemoryPolicy.forMac(memoryBytes: 16 * gib)
            .resolvedExpertsBypassFileCache(
                routedExpertBytes: 14_092_861_440, nonExpertModelBytes: 2_075_765_632)
        let mac24BypassDefault = Qwen4MemoryPolicy.forMac(memoryBytes: 24 * gib)
            .resolvedExpertsBypassFileCache(
                routedExpertBytes: Qwen4ExpertPoolSetting.defaultRoutedExpertBytes,
                nonExpertModelBytes: Qwen4ExpertPoolSetting.defaultNonExpertModelBytes)
        let mac32BypassDefault = Qwen4MemoryPolicy.forMac(memoryBytes: 32 * gib)
            .resolvedExpertsBypassFileCache(
                routedExpertBytes: Qwen4ExpertPoolSetting.defaultRoutedExpertBytes,
                nonExpertModelBytes: Qwen4ExpertPoolSetting.defaultNonExpertModelBytes)
        XCTAssertTrue(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: mac16BypassOQ3E, supportsApple9: true))
        XCTAssertFalse(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: mac16BypassOQ3E, supportsApple9: false))
        XCTAssertTrue(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: mac24BypassDefault, supportsApple9: true))
        XCTAssertFalse(
            Qwen4NativeHitWhileMissSetting.defaultValue(
                expertsBypassFileCache: mac32BypassDefault, supportsApple9: true))

        let item = DevelopmentSwitches.nativeQwen4HitWhileMiss
        XCTAssertTrue(DevelopmentSwitches.all.contains(item))
        XCTAssertEqual(item.id, "minirun.development.qwen4NativeHitWhileMiss")
        let expectedDefault = Qwen4NativeHitWhileMissSetting.defaultValue
        XCTAssertEqual(item.defaultValue, expectedDefault)
        let suite = "minirun.development.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let chat = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1))
        func runner() -> Qwen4DecodeRunner {
            Qwen4ProductRuntimeProvider.runner(for: chat, chat: nil, defaults: defaults)
        }
        XCTAssertEqual(Qwen4NativeHitWhileMissSetting.isEnabled(in: defaults), expectedDefault)
        XCTAssertEqual(runner().nativeHitWhileMiss, expectedDefault)

        let product = AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
            store: .ephemeral(), userDefaults: defaults, persistsDefaults: true,
            downloadServices: .preview(entries: CatalogFixtures.all), startDiscovery: false)
        XCTAssertEqual(product.isDevelopmentSwitchOn(item), expectedDefault)

        let overridden = !expectedDefault
        product.setDevelopmentSwitch(item, isOn: overridden)
        XCTAssertEqual(product.isDevelopmentSwitchOn(item), overridden)
        XCTAssertEqual(Qwen4NativeHitWhileMissSetting.isEnabled(in: defaults), overridden)
        XCTAssertEqual(runner().nativeHitWhileMiss, overridden)
        XCTAssertTrue(runner().nativeDecode)

        product.setDevelopmentSwitch(DevelopmentSwitches.nativeQwen4Decode, isOn: false)
        XCTAssertFalse(runner().nativeDecode)
        XCTAssertEqual(runner().nativeHitWhileMiss, overridden)

        product.setDevelopmentSwitch(DevelopmentSwitches.nativeQwen4Decode, isOn: true)
        XCTAssertTrue(runner().nativeDecode)
        XCTAssertEqual(runner().nativeHitWhileMiss, overridden)

        product.setDevelopmentSwitch(item, isOn: expectedDefault)
        XCTAssertEqual(product.isDevelopmentSwitchOn(item), expectedDefault)
        XCTAssertEqual(Qwen4NativeHitWhileMissSetting.isEnabled(in: defaults), expectedDefault)
        XCTAssertEqual(runner().nativeHitWhileMiss, expectedDefault)
        XCTAssertTrue(runner().nativeDecode)

        let previewSuite = "minirun.development.\(UUID().uuidString)"
        let previewDefaults = try XCTUnwrap(UserDefaults(suiteName: previewSuite))
        defer { previewDefaults.removePersistentDomain(forName: previewSuite) }
        previewDefaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        let model = AppModel.preview(
            userDefaults: previewDefaults, model: .qwen4_35BA3B, device: phone(), opensAChat: true)
        let id = try XCTUnwrap(model.conversations.first?.id)
        let start = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        model.setBudget(start.budget(for: .generous), in: id)
        model.setDevelopmentSwitch(DevelopmentSwitches.nativeQwen4Decode, isOn: true)
        model.setDevelopmentSwitch(item, isOn: false)
        XCTAssertFalse(model.isDevelopmentSwitchOn(item))
        let without = try XCTUnwrap(
            try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id)))).qwen4Plan)
        model.setDevelopmentSwitch(item, isOn: true)
        XCTAssertTrue(model.isDevelopmentSwitchOn(item))
        let with = try XCTUnwrap(
            try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id)))).qwen4Plan)
        XCTAssertNotNil(with.nativeDecodeBytes)
        XCTAssertEqual(with.nativeDecodeBytes, without.nativeDecodeBytes)
        XCTAssertEqual(with.requiredBytes, without.requiredBytes)
        XCTAssertNil(previewDefaults.object(forKey: item.id))
    }

    /// Native expert prefetch is removed from the App: the switch is absent
    /// from the Development page, the runner receives `nativePrefetch: false`
    /// unconditionally even when a stale value is stored in `UserDefaults` from
    /// an earlier build, and the memory dial prices no prefetch staging slots.
    func testPrefetchIsRemovedFromTheAppAndIgnoresStaleDefaults() throws {
        let staleKey = "minirun.development.qwen4NativePrefetch"
        XCTAssertFalse(DevelopmentSwitches.all.contains { $0.id == staleKey })
        XCTAssertFalse(
            DevelopmentSwitches.all.contains { $0.title == "Prefetch expert reads (Qwen4)" })

        let suite = "minirun.development.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(true, forKey: staleKey)

        let chat = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1))
        func runner() -> Qwen4DecodeRunner {
            Qwen4ProductRuntimeProvider.runner(for: chat, chat: nil, defaults: defaults)
        }
        XCTAssertFalse(runner().nativePrefetch)
        XCTAssertNotEqual(runner().policy.nativePrefetch, true)

        defaults.set(true, forKey: Qwen4NativeDecodeSetting.defaultsKey)
        XCTAssertTrue(runner().nativeDecode)
        XCTAssertFalse(runner().nativePrefetch)
        XCTAssertNotEqual(runner().policy.nativePrefetch, true)

        let previewSuite = "minirun.development.\(UUID().uuidString)"
        let previewDefaults = try XCTUnwrap(UserDefaults(suiteName: previewSuite))
        defer { previewDefaults.removePersistentDomain(forName: previewSuite) }
        previewDefaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        previewDefaults.set(true, forKey: staleKey)
        let model = AppModel.preview(
            userDefaults: previewDefaults, model: .qwen4_35BA3B, device: phone(), opensAChat: true)
        let id = try XCTUnwrap(model.conversations.first?.id)
        let start = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        model.setBudget(start.budget(for: .generous), in: id)
        model.setDevelopmentSwitch(DevelopmentSwitches.nativeQwen4Decode, isOn: true)
        let plan = try XCTUnwrap(
            try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id)))).qwen4Plan)
        XCTAssertNotNil(plan.nativeDecodeBytes)
        XCTAssertNil(plan.nativeExpertStagingBytes)
    }

    // MARK: The memory figures

    /// Instruments' memory figures name the compressed bytes when they are a
    /// quarter of what the app uses or more, as one more figure.
    func testTheMemoryFiguresNameALargeCompressedShare() {
        XCTAssertNil(InstrumentMemory.compressedShown(compressed: nil, footprint: 2_700_000_000))
        XCTAssertNil(InstrumentMemory.compressedShown(compressed: 0, footprint: 2_700_000_000))
        XCTAssertNil(
            InstrumentMemory.compressedShown(compressed: 600_000_000, footprint: 2_700_000_000))
        XCTAssertEqual(
            InstrumentMemory.compressedShown(compressed: 2_430_000_000, footprint: 2_700_000_000),
            2_430_000_000)
        let memory = InstrumentMemory(
            usedBytes: 2_700_000_000, peakBytes: 2_770_000_000,
            limitBytes: 3_480_000_000, compressedBytes: 2_430_000_000)
        XCTAssertEqual(memory.figures.count, 4)
        XCTAssertEqual(memory.figures.last?.label, "Compressed")
        XCTAssertEqual(memory.figures.last?.value, "2.43 GB")
        let plain = InstrumentMemory(
            usedBytes: 2_700_000_000, peakBytes: 2_770_000_000, limitBytes: 3_480_000_000)
        XCTAssertEqual(plain.figures.map(\.label), ["Used", "Peak", "Limit"])
    }

    func testNativeDecodeDefaultsTrueOnFreshInstall() throws {
        XCTAssertTrue(
            Qwen4NativeDecodeSetting.defaultValue,
            "F-B14: Qwen4NativeDecodeSetting.defaultValue must be true on fresh installs")
        let suite = "minirun.development.fb14.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertTrue(Qwen4NativeDecodeSetting.isEnabled(in: defaults))
    }
}

// MARK: - Settings: General, Storage, About

/// The words and states of General, Storage and About, and the two download
/// options of General, Advanced.
@MainActor
final class SettingsSectionsTests: XCTestCase {

    /// Settings shows General, Storage, About (not on the Mac, where About is
    /// the standard About panel) and Development, last.
    func testTheSectionsAndTheirOrder() {
        #if os(macOS)
            XCTAssertEqual(SettingsSections.shown, [.general, .storage, .models, .development])
        #else
            XCTAssertEqual(SettingsSections.shown, [.general, .storage, .models, .about, .development])
        #endif
        XCTAssertEqual(SettingsSections.shown.last, .development)
    }

    func testGeneralSaysWhatEachSettingIs() {
        XCTAssertEqual(GeneralSettingsCopy.newChats, "New chats")
        XCTAssertEqual(GeneralSettingsCopy.defaultModel, "Default model")
        XCTAssertEqual(GeneralSettingsCopy.none, "None")
        XCTAssertEqual(
            GeneralSettingsCopy.showInstruments, "Show Instruments when a reply finishes")
        XCTAssertEqual(GeneralSettingsCopy.updates, "Updates")
        XCTAssertEqual(GeneralSettingsCopy.checkAutomatically, "Check for updates automatically")
        XCTAssertEqual(GeneralSettingsCopy.checkNow, "Check Now")
        XCTAssertEqual(GeneralSettingsCopy.filesAtOnce, "Files at once")
        XCTAssertEqual(GeneralSettingsCopy.checkEachFile, "Check each file as it arrives")
    }

    /// The two options of General, Advanced start from the download
    /// defaults, keep what is stored, and ignore a stored number outside the
    /// allowed range.
    func testTheDownloadOptionsOfAdvancedRoundTrip() throws {
        let suite = "minirun.download-options.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        XCTAssertEqual(DownloadOptionDefaults.options(in: defaults), DownloadOptions())

        var options = DownloadOptions()
        options.maximumConcurrentFiles = 8
        options.verifyAfterEachFile = false
        DownloadOptionDefaults.store(options, in: defaults)
        let read = DownloadOptionDefaults.options(in: defaults)
        XCTAssertEqual(read.maximumConcurrentFiles, 8)
        XCTAssertFalse(read.verifyAfterEachFile)
        XCTAssertEqual(read.chunkBytes, DownloadOptions().chunkBytes)
        XCTAssertNoThrow(try read.validated())

        defaults.set(99, forKey: DownloadOptionDefaults.filesAtOnceKey)
        XCTAssertEqual(
            DownloadOptionDefaults.options(in: defaults).maximumConcurrentFiles,
            DownloadOptions().maximumConcurrentFiles)
    }

    // MARK: Storage

    func testAFolderRowSaysWhereItIsAndWhatIsAvailable() {
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: true, isMounted: true, driveIsPresent: true,
                availableBytes: 1_400_000_000_000),
            .available("1.40 TB", spoken: "1.40 terabytes"))
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: true, isMounted: true, driveIsPresent: true,
                availableBytes: 36_000_000_000),
            .available("36.0 GB", spoken: "36.0 gigabytes"))
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: true, isMounted: true, driveIsPresent: true, availableBytes: 0),
            .available("Full", spoken: "Full"))
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: true, isMounted: true, driveIsPresent: true, availableBytes: nil),
            .unknownSpace)
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: true, isMounted: false, driveIsPresent: false,
                availableBytes: nil),
            .notConnected)
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: true, isMounted: false, driveIsPresent: true,
                availableBytes: 1_000_000_000),
            .cannotOpen)
        XCTAssertEqual(
            StorageFolder.resolve(
                hasRecordedPath: false, isMounted: true, driveIsPresent: true,
                availableBytes: 1_000_000_000),
            .lostAccess)

        XCTAssertEqual(StorageCopy.notConnected, "Not connected")
        XCTAssertEqual(StorageCopy.cannotOpen, "Can't open")
        XCTAssertEqual(
            StorageCopy.lostAccess, "Minirun lost access to this folder. Add it again.")
        XCTAssertEqual(StorageCopy.noFolders, "No Folders")
        XCTAssertEqual(StorageCopy.addFolder, "Add Folder\u{2026}")
        XCTAssertEqual(StorageCopy.lookingForModels, "Looking for models\u{2026}")
    }

    /// An unplugged drive's folder is on no volume, though `/` prefixes it;
    /// a folder on the startup disk is on `/`.
    func testAnUnpluggedDriveIsOnNoVolume() {
        let volumes = [
            SettingsFixtures.volume(name: "Macintosh HD", path: "/", isInternal: true, available: 1),
            SettingsFixtures.volume(
                name: "K3NVME", path: "/Volumes/K3NVME", isInternal: false, available: 1),
        ]
        XCTAssertNil(StorageFolder.volume(holding: "/Volumes/ARCHIVE/models", in: volumes))
        XCTAssertEqual(
            StorageFolder.volume(holding: "/Volumes/K3NVME/models", in: volumes)?.name, "K3NVME")
        XCTAssertEqual(StorageFolder.volume(holding: "/Volumes/K3NVME", in: volumes)?.name, "K3NVME")
        XCTAssertEqual(
            StorageFolder.volume(holding: "/Library/Application Support/Minirun/Models", in: volumes)?.name,
            "Macintosh HD")
        XCTAssertEqual(StorageCopy.available("1.40 TB"), "1.40 TB available")
    }

    func testTheDeviceShowsItselfAndADriveShowsADrive() {
        XCTAssertEqual(StorageFolder.systemImage(isInternal: true, device: .phone), "iphone")
        XCTAssertEqual(StorageFolder.systemImage(isInternal: true, device: .pad), "ipad")
        XCTAssertEqual(StorageFolder.systemImage(isInternal: true, device: .mac), "internaldrive")
        XCTAssertEqual(StorageFolder.systemImage(isInternal: false, device: .mac), "externaldrive")
        XCTAssertEqual(StorageFolder.systemImage(isInternal: nil, device: .phone), "externaldrive")
    }

    /// Add Folder… speaks only when there is something to say.
    func testAddFolderSaysOnlyWhatNeedsSaying() {
        XCTAssertNil(StorageCopy.addNotice(outcome: nil, locationError: nil))
        XCTAssertNil(StorageCopy.addNotice(outcome: .added(path: "/Volumes/K3NVME"), locationError: nil))
        XCTAssertNil(StorageCopy.addNotice(outcome: .cancelled, locationError: nil))
        XCTAssertEqual(
            StorageCopy.addNotice(
                outcome: .alreadyRegistered(path: "/Volumes/K3NVME"), locationError: nil)?.text,
            "That folder is already added.")
        let failed = StorageCopy.addNotice(
            outcome: .failed("the sandbox refused access"), locationError: "x")
        XCTAssertEqual(failed?.text, "Minirun can't use that folder.")
        XCTAssertEqual(failed?.details, "the sandbox refused access")
        XCTAssertEqual(
            StorageCopy.addNotice(outcome: nil, locationError: "bookmark refused")?.details,
            "bookmark refused")
    }

    /// A speed test reads as four rows and at most two lines.
    func testASpeedTestReadsAsRows() {
        let now = Date(timeIntervalSince1970: 1_786_000_000)
        let result = SpeedTestResult(
            report: SettingsFixtures.assessment(
                locationPath: "/Volumes/K3NVME", assessedAt: now.addingTimeInterval(-3 * 86400)),
            now: now)
        XCTAssertEqual(
            result.rows.map(\.label), ["Read speed", "Random read speed", "Connection", "Tested"])
        XCTAssertEqual(result.rows[0].value, "1.85 GB/s")
        XCTAssertEqual(result.rows[1].value, "284 MB/s")
        XCTAssertEqual(result.rows[2].value, "USB4 or Thunderbolt")
        XCTAssertEqual(result.rows[3].value, "3 days ago")
        XCTAssertTrue(result.notes.isEmpty)

        XCTAssertEqual(
            StorageCopy.fasterPort(multiple: 2.99),
            "A USB4 or Thunderbolt port would be about 3 times faster.")
        XCTAssertEqual(
            StorageCopy.fasterPort(multiple: 1.5),
            "A USB4 or Thunderbolt port would be about 1.5 times faster.")
        XCTAssertNil(StorageCopy.connection(.ambiguous))
    }

    // MARK: Every string, by the voice rules

    /// No string of these sections carries a negative assurance, an engine
    /// noun, an em dash or a middle dot.
    func testEveryStringFollowsTheVoice() {
        var strings = [
            GeneralSettingsCopy.newChats, GeneralSettingsCopy.defaultModel,
            GeneralSettingsCopy.none, GeneralSettingsCopy.showInstruments,
            GeneralSettingsCopy.updates, GeneralSettingsCopy.checkAutomatically,
            GeneralSettingsCopy.checkNow, GeneralSettingsCopy.chatsFolder,
            GeneralSettingsCopy.showInFinder, GeneralSettingsCopy.advanced,
            GeneralSettingsCopy.filesAtOnce, GeneralSettingsCopy.checkEachFile,
            StorageCopy.title, StorageCopy.folders, StorageCopy.noFolders, StorageCopy.addFolder,
            StorageCopy.lookingForModels, StorageCopy.notConnected, StorageCopy.cannotOpen,
            StorageCopy.lostAccess, StorageCopy.full, StorageCopy.remove,
            StorageCopy.removeEllipsis, StorageCopy.removeMessage, StorageCopy.alreadyAdded,
            StorageCopy.cannotUse, StorageCopy.pickerPrompt, StorageCopy.pickerMessage,
            StorageCopy.availableLabel, StorageCopy.speedTest, StorageCopy.testSpeed,
            StorageCopy.testAgain, StorageCopy.testing, StorageCopy.speedTestFailed,
            StorageCopy.readSpeed, StorageCopy.randomReadSpeed, StorageCopy.connectionLabel,
            StorageCopy.tested, StorageCopy.incompleteData, StorageCopy.removeTitle("K3NVME"),
            StorageCopy.fasterPort(multiple: 3),
            AboutPresentation.title, AboutPresentation.websiteTitle,
            AboutPresentation.privacyTitle, AboutPresentation.termsTitle,
            AboutPresentation.acknowledgementsTitle,
        ]
        strings += DevelopmentSwitches.all.flatMap { [$0.title, $0.caption] }
        let banned = [
            "nothing was", "will not", "never", "refus", "safely", "honestly", "quietly",
            "no files", "verif", "artifact", "container", "grant", "storage location",
            "budget", "runner", "runtime", "volume", "conversation", "\u{2014}",
        ]
        let lookAlikes: [Character] = ["\u{00B7}", "\u{2022}", "\u{2219}", "\u{22C5}", "\u{30FB}"]
        for string in strings {
            for word in banned {
                XCTAssertFalse(string.localizedCaseInsensitiveContains(word), "\(string): \(word)")
            }
            for character in lookAlikes {
                XCTAssertFalse(string.contains(character), string)
            }
            XCTAssertFalse(string.contains(";"), string)
        }
    }
}

// MARK: - Draft ahead, kept with the chat

/// Drafting ahead with a model's draft head (Qwen4's MTP head) is each
/// chat's own: Chat Settings shows it for a model that has a draft head, a
/// new chat starts off on an iPhone and on on an iPad and a Mac, the run
/// takes the chat's value, and a chat stored by build 2026120902
/// (`fc6122cc`), when the Development page held the switch, keeps what that
/// switch gave it.
@MainActor
final class DraftAheadTests: XCTestCase {

    /// A chat document as build 2026120902 wrote it: `ConversationStore`'s
    /// encoder (sorted keys, ISO 8601 dates) over that build's
    /// `ConversationSettings`, which had no `draftsAhead`.
    static func documentOfBuild2026120902(id: UUID) -> String {
        """
        {
          "createdAt" : "2026-12-09T18:03:27Z",
          "id" : "\(id.uuidString)",
          "messages" : [
            {
              "createdAt" : "2026-12-09T18:03:30Z",
              "id" : "6D0D4C5E-3A57-4C47-9E1B-2F2A4B0C9A11",
              "role" : "user",
              "text" : "What is the capital of Austria?",
              "tokenIDs" : [

              ]
            },
            {
              "createdAt" : "2026-12-09T18:03:41Z",
              "id" : "0B7C2F4E-91A3-4E55-8C6D-7A1B2C3D4E5F",
              "role" : "assistant",
              "text" : "Vienna.",
              "tokenIDs" : [
                53,
                1119
              ]
            }
          ],
          "settings" : {
            "maximumNewTokens" : 4096,
            "memoryBudgetBytes" : 4320557952,
            "model" : "qwen4-35b-a3b",
            "telemetryDensity" : "cockpit"
          },
          "title" : "What is the capital of Austria?",
          "titleIsCustom" : false,
          "updatedAt" : "2026-12-09T18:03:41Z"
        }
        """
    }

    /// Chats stored by build 2026120902 keep what the Development switch gave
    /// them: on where it was never set (its default), on or off where it was
    /// set. The value is written into the chat at the load, so the switch is
    /// not read for it again.
    func testAChatStoredByTheEarlierBuildKeepsWhatTheSwitchGaveIt() throws {
        for legacy in [nil, true, false] as [Bool?] {
            let name = String(describing: legacy)
            let directory = Self.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let id = UUID()
            try Data(Self.documentOfBuild2026120902(id: id).utf8).write(
                to: directory.appendingPathComponent("\(id.uuidString).json"))
            let defaults = try XCTUnwrap(
                UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)"))
            if let legacy { defaults.set(legacy, forKey: Qwen4MTPSetting.defaultsKey) }
            let expected = legacy ?? true

            let store = ConversationStore(directory: directory)
            let model = Self.model(defaults: defaults, store: store)
            let chat = try XCTUnwrap(model.conversation(id), name)
            XCTAssertEqual(chat.messages.count, 2, name)
            XCTAssertEqual(chat.settings.memoryBudgetBytes, 4_320_557_952, name)
            XCTAssertEqual(chat.settings.draftsAhead, expected, name)
            XCTAssertEqual(model.draftsAhead(in: chat), expected, name)
            XCTAssertEqual(Qwen4ProductRuntimeProvider.runner(
                for: chat, chat: nil, defaults: defaults).draftsWithMTP, expected, name)
            // Written into the document: the chat owns it from now on.
            let stored = try XCTUnwrap(store.load().conversations.first { $0.id == id }, name)
            XCTAssertEqual(stored.settings.draftsAhead, expected, name)
            defaults.set(!expected, forKey: Qwen4MTPSetting.defaultsKey)
            let relaunched = Self.model(defaults: defaults, store: store)
            let again = try XCTUnwrap(relaunched.conversation(id), name)
            XCTAssertEqual(again.settings.draftsAhead, expected, name)
            XCTAssertEqual(relaunched.draftsAhead(in: again), expected, name)
        }
    }

    /// The load on its own: only a chat without a value takes the switch's.
    func testOnlyAChatWithoutAValueTakesTheSwitchs() {
        var old = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1))
        XCTAssertNil(old.settings.draftsAhead)
        XCTAssertTrue(AppModel.migrateDraftAhead(&old, legacySwitch: false))
        XCTAssertEqual(old.settings.draftsAhead, false)
        XCTAssertFalse(AppModel.migrateDraftAhead(&old, legacySwitch: true))
        XCTAssertEqual(old.settings.draftsAhead, false)
    }

    /// On on every device; a new chat on this device
    /// starts at this device's default, and a choice in the chat stays with
    /// it across a relaunch and is what its run takes. The Development page
    /// holds no such switch.
    func testANewChatStartsAtTheDevicesDefaultAndKeepsItsChoice() throws {
        XCTAssertTrue(DraftAheadDefault.isOn(on: .phone))
        XCTAssertTrue(DraftAheadDefault.isOn(on: .pad))
        XCTAssertTrue(DraftAheadDefault.isOn(on: .mac))
        XCTAssertFalse(DevelopmentSwitches.all.contains { $0.id == Qwen4MTPSetting.defaultsKey })

        let defaults = try XCTUnwrap(UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)"))
        let directory = Self.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ConversationStore(directory: directory)
        let model = Self.model(defaults: defaults, store: store)
        let id = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
        let device = MinirunDeviceClass.current
        let expected = DraftAheadDefault.isOn(on: device)
        XCTAssertEqual(model.conversation(id)?.settings.draftsAhead, expected, "\(device)")

        model.setDraftsAhead(!expected, in: id)
        XCTAssertEqual(model.conversation(id)?.settings.draftsAhead, !expected)
        let relaunched = Self.model(defaults: defaults, store: store)
        let chat = try XCTUnwrap(relaunched.conversation(id))
        XCTAssertEqual(relaunched.draftsAhead(in: chat), !expected)
        XCTAssertEqual(
            Qwen4ProductRuntimeProvider.runner(for: chat, chat: nil, defaults: defaults)
                .draftsWithMTP, !expected)
    }

    /// The model with a draft head offers the choice; the others do not.
    func testOnlyAModelWithADraftHeadOffersIt() {
        XCTAssertTrue(Qwen4DecodeRunner().capabilities.hasDraftHead)
        let model = Self.model()
        XCTAssertEqual(model.capabilities(for: .qwen4_35BA3B)?.hasDraftHead, true)
        XCTAssertEqual(model.capabilities(for: .deepseekV41Flash)?.hasDraftHead, false)
        XCTAssertEqual(ChatSettingsText.draftAhead, "Draft ahead")
    }

    private static func model(
        defaults: UserDefaults? = nil, store: ConversationStore? = nil
    ) -> AppModel {
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let entries = CatalogFixtures.productPreview
        let snapshot = CatalogFixtures.productPreviewSnapshot
        return AppModel(
            entries: entries,
            catalogSnapshot: snapshot,
            runtimes: .preview(entries: entries),
            store: store ?? ConversationStore(directory: temporaryDirectory()),
            userDefaults: defaults
                ?? UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: .preview(entries: entries),
            installed: AppModel.previewInstalledModels(
                models: [.qwen4_35BA3B, .deepseekV41Flash], snapshot: snapshot,
                verification: .fullyVerified, storage: storage),
            seedRecordedRuns: false,
            startDiscovery: false)
    }

    private static func temporaryDirectory() -> URL {
        URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("DraftAheadTests-\(UUID().uuidString)", isDirectory: true)
    }
}

// MARK: - The sections, drawn

/// General, Advanced, Storage (three folders, and none), a folder's page on
/// the Mac, About, Acknowledgements and Development, each drawn in the
/// container it is shown in: a navigation stack at the iPhone's and the iPad
/// sheet's widths, and the Mac Settings window's pane width. Both appearances.
/// Attached to the result, and written to the folder in `MINIRUN_SCREENSHOTS`
/// when it is set.
@MainActor
final class SettingsSectionsRenderTests: XCTestCase {

    private struct Target {
        let name: String
        let view: AnyView
    }

    func testEverySectionDrawsInBothAppearances() throws {
        let folders = SettingsFixtures.model(folders: true)
        let empty = SettingsFixtures.model(folders: false)
        var targets: [Target] = [
            Target(name: "settings-general", view: section(.general, folders)),
            Target(
                name: "settings-general-advanced",
                view: stack(DownloadOptionsSettingsView(), folders)),
            Target(name: "settings-storage", view: section(.storage, folders)),
            Target(name: "settings-storage-empty", view: section(.storage, empty)),
            Target(name: "settings-development", view: section(.development, folders)),
            Target(name: "settings-acknowledgements", view: stack(AcknowledgementsView(), folders)),
        ]
        #if os(macOS)
            targets += [
                Target(
                    name: "settings-storage-folder-k3nvme",
                    view: stack(StorageFolderPage(key: SettingsFixtures.k3nvme), folders)),
                Target(
                    name: "settings-storage-folder-archive",
                    view: stack(StorageFolderPage(key: SettingsFixtures.archive), folders)),
            ]
        #else
            targets += [
                Target(name: "settings-index", view: stack(SettingsContent(), folders)),
                Target(name: "settings-about", view: section(.about, folders)),
            ]
        #endif

        for (look, scheme) in [("light", ColorScheme.light), ("dark", ColorScheme.dark)] {
            for target in targets {
                #if os(macOS)
                    try snapshot(
                        target.view, name: "render-mac-\(target.name)-\(look)",
                        size: CGSize(width: SettingsLayout.macPaneWidth, height: 480),
                        scheme: scheme)
                #else
                    try snapshot(
                        target.view, name: "render-iphone-\(target.name)-\(look)",
                        size: CGSize(width: 402, height: 874), scheme: scheme, regular: false)
                    try snapshot(
                        target.view, name: "render-ipad-\(target.name)-\(look)",
                        size: CGSize(width: 744, height: 1133), scheme: scheme, regular: true)
                #endif
            }
        }
    }

    private func section(_ section: AppModel.SettingsSection, _ model: AppModel) -> AnyView {
        stack(SettingsSectionView(section: section), model)
    }

    private func stack<V: View>(_ view: V, _ model: AppModel) -> AnyView {
        #if os(macOS)
            AnyView(
                NavigationStack { view }
                    .environment(model)
                    .frame(width: SettingsLayout.macPaneWidth))
        #else
            AnyView(NavigationStack { view }.environment(model))
        #endif
    }

    // MARK: Drawing

    #if os(macOS)
        private func snapshot(
            _ view: AnyView, name: String, size: CGSize, scheme: ColorScheme
        ) throws {
            let host = NSHostingView(rootView: view.environment(\.colorScheme, scheme))
            let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
            host.appearance = appearance
            host.frame = NSRect(origin: .zero, size: size)
            let window = KeyWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                defer: false)
            window.appearance = appearance
            window.contentView = host
            window.makeKey()
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.4))
            host.layoutSubtreeIfNeeded()
            host.display()
            let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: rep)
            window.contentView = nil
            let png = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
            try keep(png, name: name)
        }
    #else
        private func snapshot(
            _ view: AnyView, name: String, size: CGSize, scheme: ColorScheme, regular: Bool
        ) throws {
            let controller = UIHostingController(rootView: view)
            let style: UIUserInterfaceStyle = scheme == .dark ? .dark : .light
            controller.overrideUserInterfaceStyle = style
            controller.traitOverrides.horizontalSizeClass = regular ? .regular : .compact
            let window: UIWindow
            if let scene = UIApplication.shared.connectedScenes
                .compactMap({ $0 as? UIWindowScene }).first
            {
                window = UIWindow(windowScene: scene)
            } else {
                window = UIWindow()
            }
            window.frame = CGRect(origin: .zero, size: size)
            window.overrideUserInterfaceStyle = style
            window.rootViewController = controller
            window.isHidden = false
            controller.view.frame = window.bounds
            controller.view.layoutIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.6))
            controller.view.layoutIfNeeded()
            let format = UIGraphicsImageRendererFormat()
            format.scale = 2
            let image = UIGraphicsImageRenderer(bounds: window.bounds, format: format).image { _ in
                window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
            }
            window.isHidden = true
            window.rootViewController = nil
            let png = try XCTUnwrap(image.pngData())
            try keep(png, name: name)
        }
    #endif

    private func keep(_ png: Data, name: String) throws {
        XCTAssertGreaterThan(png.count, 4_000, "\(name) drew almost nothing")
        let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
        attachment.name = "\(name).png"
        attachment.lifetime = .keepAlways
        add(attachment)
        if let folder = ProcessInfo.processInfo.environment["MINIRUN_SCREENSHOTS"],
            !folder.isEmpty
        {
            let url = URL(fileURLWithPath: folder, isDirectory: true)
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            try? png.write(to: url.appendingPathComponent("\(name).png"))
        }
    }
}

// MARK: - Fixtures

/// A model with three folders (the device's own storage, K3NVME plugged in
/// and tested three days ago with Qwen4 on it, ARCHIVE not connected), or
/// with none.
@MainActor
enum SettingsFixtures {
    static let device = StorageKey("artifact-location.device")
    static let k3nvme = StorageKey("artifact-location.k3nvme")
    static let archive = StorageKey("artifact-location.archive")

    static var devicePath: String {
        #if os(macOS)
            "/Library/Application Support/Minirun/Models"
        #else
            "/private/var/mobile/Containers/Shared/AppGroup/Models"
        #endif
    }

    static var deviceName: String {
        #if os(macOS)
            "Models"
        #else
            "On My \(MinirunDeviceClass.current.displayName)"
        #endif
    }

    static func model(folders: Bool) -> AppModel {
        let scannedAt = Date().addingTimeInterval(-60)
        let entries = CatalogFixtures.all + [CatalogFixtures.qwen4]
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 1_786_000_000),
            origin: .bundled,
            models: entries.map(\.descriptor))
        let storage = SettingsFixtureStorage(
            locations: folders
                ? [device: devicePath, k3nvme: "/Volumes/K3NVME", archive: "/Volumes/ARCHIVE"]
                : [:],
            volumes: folders
                ? [
                    volume(name: "Macintosh HD", path: "/", isInternal: true, available: 36_000_000_000),
                    volume(
                        name: "K3NVME", path: "/Volumes/K3NVME", isInternal: false,
                        available: 1_400_000_000_000),
                ]
                : [])
        let qwen4 = CatalogFixtures.qwen4.descriptor
        let artifact = DiscoveredArtifact(
            rootPath: "/Volumes/K3NVME/\(qwen4.id.rawValue)",
            locationPath: "/Volumes/K3NVME",
            index: .unreadable,
            model: qwen4.id,
            displayName: qwen4.displayName,
            bytesOnDisk: qwen4.totalBytes,
            fileCount: qwen4.totalFileCount,
            expectedFileCount: qwen4.totalFileCount,
            expectedBytes: qwen4.totalBytes,
            verification: .fullyVerified,
            verifiedAt: scannedAt,
            scannedAt: scannedAt)
        let report =
            folders
            ? DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: devicePath, displayName: deviceName, isMounted: true,
                        storageKey: device, artifacts: [], unreadable: [:],
                        scannedAt: scannedAt),
                    LocationScan(
                        rootPath: "/Volumes/K3NVME", displayName: "K3NVME", isMounted: true,
                        storageKey: k3nvme, artifacts: [artifact], unreadable: [:],
                        scannedAt: scannedAt),
                    LocationScan(
                        rootPath: "/Volumes/ARCHIVE", displayName: "ARCHIVE", isMounted: false,
                        storageKey: archive, artifacts: [], unreadable: [:],
                        scannedAt: scannedAt),
                ],
                scannedAt: scannedAt)
            : DiscoveryReport.empty
        let ledger = InMemoryAssessmentLedger()
        if folders {
            ledger.record(
                assessment(
                    locationPath: "/Volumes/K3NVME",
                    assessedAt: Date().addingTimeInterval(-3 * 86400)))
        }
        let installed = InstalledModels(
            storage: storage, catalog: snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        let model = AppModel(
            entries: entries,
            catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false,
            runtimes: .preview(entries: entries),
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .preview(entries: entries),
            installed: installed,
            assessments: VolumeAssessments(storage: storage, catalog: snapshot, ledger: ledger),
            seedRecordedRuns: false,
            startDiscovery: false)
        model.defaults.model = .qwen4_35BA3B
        model.refreshVolumes()
        model.assessments.load(locationPaths: ["/Volumes/K3NVME", "/Volumes/ARCHIVE"])
        return model
    }

    static func volume(
        name: String, path: String, isInternal: Bool, available: Int64
    ) -> VolumeDescriptor {
        VolumeDescriptor(
            mountPath: path, name: name, filesystemType: "apfs",
            space: FreeSpace(
                optimisticBytes: available,
                dependableBytes: available,
                totalBytes: 2_000_000_000_000,
                volumeName: name, isReadOnly: false, isRemovable: !isInternal),
            isInternal: isInternal, isEjectable: !isInternal, writeRefusal: nil)
    }

    /// A USB4-class drive with both halves measured: 1.85 GB/s and 284 MB/s.
    static func assessment(locationPath: String, assessedAt: Date) -> VolumeAssessmentReport {
        let spot = ReadSpotResult(
            locationPath: locationPath, targets: [],
            sequentialBytesRead: 12_025_000_000, sequentialSeconds: 6.5,
            scatteredBytesRead: 511_200_000, scatteredSeconds: 1.8,
            scatteredReadCount: 4096, scatteredReadBytes: 131_072,
            shortReadCount: 0, cacheBypassed: true,
            startedAt: assessedAt,
            durationSeconds: 8.3)
        return VolumeAssessmentReport(
            locationPath: locationPath, volumeName: "K3NVME",
            volumeMountPath: locationPath,
            space: FreeSpace(
                optimisticBytes: 1_400_000_000_000,
                dependableBytes: 1_400_000_000_000,
                totalBytes: 2_000_000_000_000,
                volumeName: "K3NVME", isReadOnly: false, isRemovable: true),
            assessedAt: assessedAt,
            spot: spot, caution: nil,
            classification: LinkClassification(
                linkClass: .usb4OrThunderbolt,
                measuredBytesPerSecond: 12_025_000_000 / 6.5,
                provenance: .measurement, hardware: nil,
                fasterTierMultiple: nil, fasterTierName: nil),
            verdicts: [])
    }
}

/// The folders and drives the Settings fixtures register. Nothing here
/// touches the filesystem.
private final class SettingsFixtureStorage: StorageManaging, @unchecked Sendable {
    private let registered: [StorageKey: String]
    private let mounted: [VolumeDescriptor]

    init(locations: [StorageKey: String], volumes: [VolumeDescriptor]) {
        self.registered = locations
        self.mounted = volumes
    }

    private func descriptor(for url: URL) -> VolumeDescriptor? {
        let path = url.standardizedFileURL.path
        return mounted
            .filter { volume in
                if volume.mountPath == "/" { return path.hasPrefix("/") }
                return path == volume.mountPath || path.hasPrefix(volume.mountPath + "/")
            }
            .max { $0.mountPath.count < $1.mountPath.count }
    }

    func volumes() throws -> [VolumeDescriptor] { mounted }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace {
        if let space = descriptor(for: url)?.space { return space }
        return FreeSpace(describe(url))
    }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        if let space = descriptor(for: url)?.space {
            return StorageManager.verdict(
                bytes: bytes, headroomBytes: headroomBytes, space: space, path: url.path)
        }
        return .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url) }

    @discardableResult
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        StorageBookmark(key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        guard let path = registered[key] else { throw StorageError.noBookmark(key) }
        return StorageScope(url: URL(fileURLWithPath: path))
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        registered[key].map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0, byteCount: 0)
        }
    }

    func forget(_ key: StorageKey) {}

    func knownLocations() -> [StorageKey] {
        registered.keys.sorted { $0.rawValue < $1.rawValue }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

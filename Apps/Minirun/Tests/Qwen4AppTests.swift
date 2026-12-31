import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import Observation
import XCTest

@testable import MinirunApp

/// Qwen4-35B-A3B in the App: a shipped model with no switch in front of it,
/// its chat template's thinking switch, the history its held state stands
/// for, and the catalogue entry a container on a drive binds.
@MainActor
final class Qwen4AppTests: XCTestCase {

    // MARK: Shipped, with no switch

    /// The shipped registry has Qwen4 beside the other chat models, and only
    /// while its entry pins the promoted `main` commit.
    func testQwen4IsInTheShippedRegistryAtThePromotedCommit() {
        let shipped = ModelRuntimeRegistry.product.registeredModelIDs
        #if arch(arm64)
            XCTAssertTrue(shipped.contains(.qwen4_35BA3B))
            XCTAssertTrue(
                shipped.isSuperset(of: [.kimiK3, .deepseekV4Flash, .deepseekV41Flash]))
        #endif
        let ships = ProductRuntimeProviders.all.contains { $0.model == .qwen4_35BA3B }
        XCTAssertTrue(
            !ships || Qwen4Publication.pinsPromotedMain,
            "Qwen4 is in the shipped registry while its entry pins the candidate commit")
        #if arch(arm64)
            XCTAssertTrue(shipped.contains(.qwen4_35BA3B_oQ3e))
        #endif
        let shipsOQ3E = ProductRuntimeProviders.all.contains { $0.model == .qwen4_35BA3B_oQ3e }
        XCTAssertTrue(
            !shipsOQ3E || Qwen4OQ3EPublication.pinsPromotedMain,
            "Qwen4 oQ3e-mtp is in the shipped registry while its entry pins the candidate commit")
    }

    /// Qwen4 `oQ3e-mtp` shares thinking, Draft ahead, KV cache, `.qwen4session`
    /// persistence, and runner feature parity with 4-bit `oQ4e-mtp`, while
    /// reporting 3-bit format text and refusing `oQ4e-mtp` artifacts.
    func testQwen4OQ3ERuntimeParityAndCrossModelIsolation() throws {
        #if arch(arm64)
            let oq3Runtime = try XCTUnwrap(
                ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B_oQ3e))
            let oq4Runtime = try XCTUnwrap(
                ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B))
            XCTAssertEqual(oq3Runtime.capabilities.model, .qwen4_35BA3B_oQ3e)
            XCTAssertEqual(oq3Runtime.capabilities.layout, .qwen4Container)
            XCTAssertTrue(oq3Runtime.capabilities.hasDraftHead)
            XCTAssertTrue(oq3Runtime.capabilities.supportsKVQuantization)
            XCTAssertEqual(
                oq3Runtime.capabilities.thinkingLevels, oq4Runtime.capabilities.thinkingLevels)
            XCTAssertEqual(
                oq3Runtime.capabilities.thinkingMarkers, oq4Runtime.capabilities.thinkingMarkers)

            func discovered(sourceRepo: String, sourceRev: String) -> DiscoveredArtifact {
                let index = ArtifactIndexIdentity(
                    shape: .singleSourceUnits,
                    repositories: [ArtifactSourceRepo(repoID: sourceRepo, revision: sourceRev)],
                    format: "qwen4_moe_container", relationship: "byte-preserving repack",
                    declaredFileCount: 85, declaredBytes: 30_022_475_776,
                    tokenizer: ArtifactTokenizerIdentity(
                        file: "tiktoken.model",
                        bytes: UInt64(Qwen4Tokenizer.tiktokenModelBytes),
                        sha256: Qwen4Tokenizer.tiktokenModelSHA256,
                        sourceRepo: sourceRepo, sourceRevision: sourceRev, license: "LICENSE"),
                    configuration: ArtifactConfigurationIdentity(
                        file: "config.json", bytes: 2_048,
                        sha256: String(repeating: "a", count: 64),
                        sourceRepo: sourceRepo, sourceRevision: sourceRev),
                    topLevelKeys: ["files", "format", "metadata_files", "source"],
                    containerFormatVersion: 2)
                return DiscoveredArtifact(
                    rootPath: "/tmp/model", locationPath: "/tmp", index: index, model: nil,
                    displayName: "Qwen4 35B-A3B", bytesOnDisk: 30_022_475_776, fileCount: 93,
                    expectedFileCount: 93, expectedBytes: 30_022_475_776,
                    verification: .fullyVerified, verifiedAt: Date(), scannedAt: Date())
            }
            let oq3Copy = discovered(
                sourceRepo: Qwen4OQ3EPublication.sourceRepository,
                sourceRev: Qwen4OQ3EPublication.sourceRevision)
            let oq4Copy = discovered(
                sourceRepo: Qwen4Publication.sourceRepository,
                sourceRev: Qwen4Publication.sourceRevision)
            XCTAssertTrue(oq3Runtime.accepts(oq3Copy))
            XCTAssertFalse(oq3Runtime.accepts(oq4Copy))
            XCTAssertTrue(oq4Runtime.accepts(oq4Copy))
            XCTAssertFalse(oq4Runtime.accepts(oq3Copy))
        #endif

        var settings = ConversationSettings(
            model: .qwen4_35BA3B_oQ3e, memoryBudgetBytes: 4_000_000_000)
        settings.kvQuantMode = Qwen4KVQuantMode.q8.rawValue
        let conversation = Conversation(settings: settings)
        let runner = Qwen4ProductRuntimeProvider.runner(for: conversation, chat: nil)
        XCTAssertEqual(runner.model, .qwen4_35BA3B_oQ3e)
        XCTAssertEqual(runner.kvQuantMode, .q8)
        XCTAssertEqual(
            ConversationSessionStore.fileExtension(for: .qwen4_35BA3B_oQ3e),
            ConversationSessionStore.qwen4FileExtension)
        XCTAssertEqual(
            ArtifactPrecisionPresentation.sentence(for: CatalogFixtures.qwen4OQ3E.descriptor),
            "3-bit experts, mixed-bit layers, 6-bit output head")
        XCTAssertEqual(
            ArtifactPrecisionPresentation.sentence(for: CatalogFixtures.qwen4.descriptor),
            "4-bit experts, 8-bit layers, 6-bit output head")
    }

    /// Until the Development page sets them, the expert pool, the lock of
    /// the resident weights and the pool's own lock are on on an iPhone and
    /// an iPad and off on a Mac, and the held width is the rule's. A value
    /// set is what they read, so the page still overrides each.
    func testQwen4MemorySettingsDefaultByPlatformUntilSet() throws {
        let suite = "minirun-qwen4-expert-pool-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(
            Qwen4ExpertPoolSetting.defaultsKey,
            "minirun.development.holdQwen4Experts")
        let expectedPoolDefault = Qwen4ExpertPoolSetting.defaultValue(
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes,
            residencyCeilingBytes: Qwen4MemoryPolicy.runningResidencyCeilingBytes)
        let expectedLockDefault = StatedDeviceCeiling.runningProcessLimitBytes != nil
        XCTAssertEqual(Qwen4ExpertPoolSetting.defaultValue, expectedPoolDefault)
        XCTAssertEqual(Qwen4ExpertPoolSetting.isEnabled(in: defaults), expectedPoolDefault)
        XCTAssertEqual(Qwen4WeightLockSetting.isEnabled(in: defaults), expectedLockDefault)
        XCTAssertEqual(Qwen4HeldExpertLockSetting.isEnabled(in: defaults), expectedLockDefault)
        XCTAssertNil(Qwen4HeldWidthSetting.width(in: defaults))
        defaults.set(!expectedPoolDefault, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        XCTAssertEqual(Qwen4ExpertPoolSetting.isEnabled(in: defaults), !expectedPoolDefault)
        defaults.set(!expectedLockDefault, forKey: Qwen4HeldExpertLockSetting.defaultsKey)
        XCTAssertEqual(Qwen4HeldExpertLockSetting.isEnabled(in: defaults), !expectedLockDefault)
        Qwen4HeldWidthSetting.set(16, in: defaults)
        XCTAssertEqual(Qwen4HeldWidthSetting.width(in: defaults), 16)
        Qwen4HeldWidthSetting.set(nil, in: defaults)
        XCTAssertNil(Qwen4HeldWidthSetting.width(in: defaults))
    }

    #if os(macOS)
    /// On a Mac, flipping `minirun.development.holdQwen4Experts` outside the
    /// app updates `AppModel`'s observable state and recomputes an open
    /// chat's memory dial when Minirun becomes active again. An iPhone and an
    /// iPad do not read it (``testAPhoneAndAnIPadRunAtTheDefaultsWhateverWasStored``).
    func testFlippingHoldQwen4ExpertsRefreshesOpenChatsDialOnForeground() throws {
        let suite = "minirun-qwen4-foreground-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let phone = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
        // Off as set outside the app, whatever the platform's default.
        defaults.set(false, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        let model = AppModel.preview(
            userDefaults: defaults, model: .qwen4_35BA3B, device: phone, opensAChat: true)
        let id = try XCTUnwrap(model.conversations.first?.id)
        let initialPlan = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        let generous = initialPlan.budget(for: .generous)
        model.setBudget(generous, in: id)
        model.transitionScene(to: .active)

        XCTAssertFalse(model.holdsQwen4RoutedExperts)
        let unsetPlan = try XCTUnwrap(
            model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(unsetPlan.qwen4HeldExpertsPerLayer, 0)

        // Flip ON in external defaults and foreground Minirun.
        defaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        var didObserve = false
        withObservationTracking {
            _ = model.budgetPlan(for: model.conversation(id)!)
        } onChange: {
            didObserve = true
        }
        model.transitionScene(to: .background)
        model.transitionScene(to: .active)
        XCTAssertTrue(model.holdsQwen4RoutedExperts)
        XCTAssertTrue(didObserve)
        let onPlan = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertGreaterThan(onPlan.qwen4HeldExpertsPerLayer, 0)
        XCTAssertLessThanOrEqual(try XCTUnwrap(onPlan.qwen4Plan?.requiredBytes), generous)
        XCTAssertGreaterThan(onPlan.qwen4HeldExpertBytes, 0)

        // Flip OFF in external defaults and foreground Minirun again: the dial
        // updates without relaunching and keeps longestChat intact.
        defaults.set(false, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        var didObserveOff = false
        withObservationTracking {
            _ = model.budgetPlan(for: model.conversation(id)!)
        } onChange: {
            didObserveOff = true
        }
        model.transitionScene(to: .background)
        model.transitionScene(to: .active)
        XCTAssertFalse(model.holdsQwen4RoutedExperts)
        XCTAssertTrue(didObserveOff)
        let offPlan = try XCTUnwrap(model.budgetPlan(for: try XCTUnwrap(model.conversation(id))))
        XCTAssertEqual(offPlan.budgetBytes, onPlan.budgetBytes)
        XCTAssertEqual(offPlan.qwen4HeldExpertsPerLayer, 0)
        XCTAssertEqual(offPlan.hotSetBytes, 0)
        XCTAssertEqual(offPlan.conversationTokenCeiling, onPlan.conversationTokenCeiling)
    }
    #endif

    // MARK: Qwen4's memory settings on an iPhone and an iPad

    /// What build 2026121002 can leave under the four keys its Development
    /// page had: the owner's phone after the second pair of 2026-12-10, a
    /// width of 12 stated and the held experts' lock off
    /// (`docs/experiments/2026-12-10-iphone-held-rule-first-run.md`), and
    /// each of the four set away from its default.
    static let storedByBuild2026121002: [[String: Any]] = [
        [
            "minirun.development.qwen4HeldExpertsPerLayer": 12,
            "minirun.development.lockQwen4HeldExperts": false,
        ],
        [
            "minirun.development.holdQwen4Experts": false,
            "minirun.development.lockQwen4Weights": false,
            "minirun.development.lockQwen4HeldExperts": false,
            "minirun.development.qwen4HeldExpertsPerLayer": 33,
        ],
    ]

    /// On an iPhone and an iPad, whose Development page no longer has Qwen4's
    /// memory settings, what an earlier build stored under them has no
    /// effect: a turn holds experts at the rule's width with the weights and
    /// the held experts locked, and a new chat starts where it starts with
    /// nothing stored (on the 8 GB iPhone with nothing mapped, Balanced, 4.67 GB,
    /// 19 a layer).
    /// On a Mac the page keeps them, and what is stored is what a turn takes.
    func testAPhoneAndAnIPadRunAtTheDefaultsWhateverWasStored() throws {
        #if os(iOS)
            let clean = try phoneModel(stored: [:])
            let cleanStart = try Self.newChatOnThe8GBPhone(clean.model)
            XCTAssertEqual(cleanStart.preset, .balanced)
            XCTAssertEqual(MRFormat.bytesDecimal(cleanStart.plan.budgetBytes), "4.68 GB")
            XCTAssertEqual(cleanStart.plan.qwen4HeldExpertsPerLayer, 19)
        #endif
        for stored in Self.storedByBuild2026121002 {
            let (model, defaults) = try phoneModel(stored: stored)
            let conversation = try XCTUnwrap(model.conversations.first)
            let runner = Qwen4ProductRuntimeProvider.runner(
                for: conversation, chat: nil, defaults: defaults)
            #if os(iOS)
                // The turn.
                XCTAssertTrue(runner.holdsRoutedExperts, "\(stored)")
                XCTAssertTrue(runner.locksResidentWeights, "\(stored)")
                XCTAssertTrue(runner.locksHeldExperts, "\(stored)")
                XCTAssertNil(runner.heldExpertsByHand, "\(stored)")
                // The dial: what it reads, a new chat on the 8 GB iPhone, and
                // this device's new chat and open chat.
                XCTAssertTrue(model.holdsQwen4RoutedExperts, "\(stored)")
                XCTAssertNil(model.qwen4HeldExpertsByHand, "\(stored)")
                let start = try Self.newChatOnThe8GBPhone(model)
                XCTAssertEqual(start.preset, cleanStart.preset, "\(stored)")
                XCTAssertEqual(start.plan.budgetBytes, cleanStart.plan.budgetBytes, "\(stored)")
                XCTAssertEqual(
                    start.plan.qwen4HeldExpertsPerLayer, cleanStart.plan.qwen4HeldExpertsPerLayer,
                    "\(stored)")
                let newChat = try XCTUnwrap(model.defaultBudgetPlan(for: .qwen4_35BA3B))
                let cleanNewChat = try XCTUnwrap(clean.model.defaultBudgetPlan(for: .qwen4_35BA3B))
                XCTAssertEqual(newChat.budgetBytes, cleanNewChat.budgetBytes, "\(stored)")
                XCTAssertEqual(
                    newChat.qwen4HeldExpertsPerLayer, cleanNewChat.qwen4HeldExpertsPerLayer,
                    "\(stored)")
                let open = try XCTUnwrap(model.budgetPlan(for: conversation))
                let cleanOpen = try XCTUnwrap(
                    clean.model.budgetPlan(for: try XCTUnwrap(clean.model.conversations.first)))
                XCTAssertEqual(open.budgetBytes, cleanOpen.budgetBytes, "\(stored)")
                XCTAssertEqual(
                    open.qwen4HeldExpertsPerLayer, cleanOpen.qwen4HeldExpertsPerLayer, "\(stored)")
            #else
                XCTAssertEqual(
                    runner.holdsRoutedExperts,
                    stored["minirun.development.holdQwen4Experts"] as? Bool
                        ?? Qwen4ExpertPoolSetting.defaultValue)
                XCTAssertEqual(
                    runner.locksResidentWeights,
                    stored["minirun.development.lockQwen4Weights"] as? Bool
                        ?? Qwen4WeightLockSetting.defaultValue)
                XCTAssertFalse(runner.locksHeldExperts)
                XCTAssertEqual(
                    runner.heldExpertsByHand,
                    stored["minirun.development.qwen4HeldExpertsPerLayer"] as? Int)
                XCTAssertEqual(model.qwen4HeldExpertsByHand, runner.heldExpertsByHand)
            #endif
        }
    }

    /// A preview instance on the 8 GB iPhone's terms over a defaults domain
    /// holding `stored`, removed when the test ends.
    private func phoneModel(stored: [String: Any]) throws -> (model: AppModel, defaults: UserDefaults) {
        let suite = "minirun-qwen4-stored-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        addTeardownBlock { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        for (key, value) in stored { defaults.set(value, forKey: key) }
        let phone = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
        let model = AppModel.preview(
            userDefaults: defaults, model: .qwen4_35BA3B, device: phone, opensAChat: true)
        return (model, defaults)
    }

    /// The dial of a new Qwen4 chat on the 8 GB iPhone 16 Pro, as `model`
    /// reads the pool and the held width (``AppModel/qwen4BudgetPlan``), at
    /// the phone's held-expert rule from the records' 96 MB entry rather than
    /// the running host's: the preset it starts at and its plan there.
    private static func newChatOnThe8GBPhone(
        _ model: AppModel
    ) throws -> (preset: BudgetPlan.Preset, plan: BudgetPlan) {
        let ceiling = StatedDeviceCeiling.iPhone8GBBytes
        let ladder = Qwen4DialLadder(
            census: CatalogFixtures.qwen4PreviewCensus,
            config: try CatalogFixtures.qwen4PreviewConfig(),
            policy: AppModel.qwen4Policy(for: model.device), residencyCeilingBytes: ceiling,
            heldExpertRule: Qwen4HeldExpertRule(
                physicalMemoryBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                entryFootprintBytes: 96_290_872),
            heldExpertsByHand: model.qwen4HeldExpertsByHand)
        let positions = Qwen4DecodeRunner.defaultNewTokens
        let base = BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(
                    ladder: ladder, positions: positions,
                    holdsExperts: model.holdsQwen4RoutedExperts)),
            budgetBytes: 0, maximumNewTokens: positions, deviceCeilingBytes: ceiling,
            residencyCeilingBytes: ceiling, readAheadDepth: 0)
        let preset = AppModel.newChatPreset(
            for: .qwen4_35BA3B, processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
            plan: base)
        return (preset, base.with(budgetBytes: base.budget(for: preset)))
    }

    // MARK: The clean mapping and the native pass on the 8 GB iPhone

    /// A's clean mapping as the M1 Max's run 48911816955 recorded it, the
    /// census of the container on internal storage that the phone runs
    /// (`docs/experiments/2026-12-12-qwen4-mmap-pool.md`): 2,291,466,240 B
    /// of the 2,351,791,360 B the dense weights, the final mixer and the
    /// head pin, the head's 413,204,480 B among them.
    static let aCleanMapping = Qwen4CleanMappingCensus(
        layerDenseBytes: 2_291_466_240 - 413_204_480, headBytes: 413_204_480)

    /// The phone's GPU residency ceiling the record priced: the least at
    /// which its 33 a layer of 2026-12-10 holds with nothing mapped.
    static let phoneGPUCeilingBytes: UInt64 = 5_666_146_688

    /// The dial of a new Qwen4 chat on the 8 GB iPhone 16 Pro over `census`,
    /// as `AppModel.qwen4BudgetPlan` builds it there: the phone's policy
    /// (with no Metal buffer limit of the host's), its GPU ceiling, the
    /// held rule at the records' 96 MB entry with the weights locked (the
    /// iOS default), the pool on, and the native decode pass priced when
    /// `native` (the Development switch). At budget 0; `with(budgetBytes:)`
    /// moves it.
    static func phoneDial(
        census: Qwen4ByteCensus, config: Qwen4Config, native: Bool,
        positions: Int = Qwen4DecodeRunner.defaultNewTokens
    ) -> BudgetPlan {
        var policy = Qwen4MemoryPolicy.iPhone8GB
        policy.maximumBufferBytes = .max
        if native { policy.nativeDecode = true }
        let ladder = Qwen4DialLadder(
            census: census, config: config, policy: policy,
            residencyCeilingBytes: phoneGPUCeilingBytes,
            heldExpertRule: Qwen4HeldExpertRule(
                physicalMemoryBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                entryFootprintBytes: 96_290_872))
        return BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: ladder, positions: positions, holdsExperts: true)),
            budgetBytes: 0, maximumNewTokens: positions,
            deviceCeilingBytes: StatedDeviceCeiling.iPhone8GBBytes,
            residencyCeilingBytes: phoneGPUCeilingBytes, readAheadDepth: 0)
    }

    /// The budgets a person can put a Qwen4 dial at, `dial` at any of them:
    /// every preset, every rung's smallest budget, the refusal line, the
    /// ceiling, and every 100 MB between the line and the ceiling.
    static func dialBudgets(_ dial: BudgetPlan) -> [UInt64] {
        var budgets = BudgetPlan.Preset.allCases.map { dial.budget(for: $0) }
        budgets += dial.snapPoints
        budgets += [dial.profile.refusalThresholdBytes, dial.deviceCeilingBytes]
        var budget = dial.profile.refusalThresholdBytes
        while budget < dial.deviceCeilingBytes {
            budgets.append(budget)
            budget += 100_000_000
        }
        return Array(Set(budgets)).sorted()
    }

    /// Every figure the dial, Instruments' Memory plan and its words read off
    /// `plan`, as text. A figure that traps stops the test where it is read.
    static func everyFigure(_ plan: BudgetPlan) -> [String] {
        var words = [
            plan.floorBytes, plan.stagedBytes, plan.pinnedBytes, plan.hotSetBytes, plan.freeBytes,
            plan.bytesReadPerToken, plan.bytesSavedPerToken, plan.nextPinBudgetBytes ?? 0,
            plan.qwen4HeldExpertBytes,
        ].map { "\($0)" }
        words += [
            plan.residentUnitsLabel, MemoryDialText.spokenValue(plan),
            MemoryPlanText.spoken(plan), MemoryPlanText.nextStep(plan) ?? "",
            plan.nextPinSentence ?? "", "\(MemoryPlanText.expertsLimitedByGPU(plan))",
            "\(plan.conversationTokenCeiling ?? -1)", "\(plan.qwen4HeldExpertsPerLayer)",
            "\(plan.tiersAccountForBudget)", "\(plan.balancedFundsTheRulesPool)",
        ]
        words += MemoryDialText.outcomes(plan).map {
            "\($0.label) \($0.value) \($0.spokenValue ?? "")"
        }
        words += MemoryPlanText.parts(plan).map {
            "\($0.name) \(MemoryPlanText.size($0.bytes)) \(MemoryPlanText.share($0, of: plan))"
        }
        for preset in BudgetPlan.Preset.allCases {
            words.append("\(preset) \(plan.budget(for: preset)) \(plan.presetDeficit(preset) ?? 0)")
        }
        return words
    }

    /// Reads every figure of `dial` at every budget of ``dialBudgets(_:)``
    /// and holds the Memory plan to the budget: its parts account for it
    /// exactly, and its Layers part is what the budget pays for the
    /// weights it pins, the mapped ones left out. Returns how many plans
    /// mapped weights clean.
    @discardableResult
    static func readEveryFigure(of dial: BudgetPlan, _ name: String) -> Int {
        var mapping = 0
        for budget in dialBudgets(dial) {
            let plan = dial.with(budgetBytes: budget)
            XCTAssertFalse(everyFigure(plan).isEmpty, "\(name) at \(budget) B")
            guard plan.isRunnable, let qwen4 = plan.qwen4Plan else { continue }
            if qwen4.mappedResidentBytes > 0 { mapping += 1 }
            XCTAssertTrue(plan.tiersAccountForBudget, "\(name) at \(budget) B")
            XCTAssertEqual(
                plan.pinnedBytes,
                qwen4.pinnedBytes - qwen4.mappedResidentBytes - qwen4.pinnedExpertBytes,
                "\(name) at \(budget) B")
            XCTAssertEqual(
                MemoryPlanText.parts(plan).reduce(UInt64(0)) { $0 + $1.bytes }, budget,
                "\(name) at \(budget) B")
        }
        return mapping
    }

    /// The census of the phone's container, from the fixture's geometry
    /// (``CatalogFixtures/qwen4PreviewCensus``), mapped as A maps on
    /// internal storage, or not.
    static func phoneCensus(mapped: Bool) -> Qwen4ByteCensus {
        var census = CatalogFixtures.qwen4PreviewCensus
        census.cleanMapping = mapped ? aCleanMapping : .none
        return census
    }

    /// The owner's phone stopped at the end of every reply on build
    /// 2026121201: Instruments read the Memory plan's working memory,
    /// `requiredBytes - pinnedBytes - heldExpertBytes`, and a plan that maps
    /// its weights clean leaves them out of the first and keeps them in the
    /// second. Every figure the dial, Instruments and their words show is
    /// read here at every budget of a dial that maps clean, with the native
    /// pass and without, and the Memory plan accounts for the budget.
    func testEveryFigureOfAPlanThatMapsCleanReadsOnThePhone() throws {
        let config = try CatalogFixtures.qwen4PreviewConfig()
        for native in [false, true] {
            let mapped = Self.phoneDial(
                census: Self.phoneCensus(mapped: true), config: config, native: native)
            XCTAssertGreaterThan(Self.readEveryFigure(of: mapped, "mapped, native \(native)"), 0)
            Self.readEveryFigure(
                of: Self.phoneDial(
                    census: Self.phoneCensus(mapped: false), config: config, native: native),
                "nothing mapped, native \(native)")
        }
    }

    /// Balanced on the 8 GB iPhone with the weights mapped clean is the
    /// budget it was with nothing mapped: three fifths of the ceiling,
    /// 3.48 GB, the rung and the conversation it bought then. Mapping frees
    /// footprint inside it, which the held pool takes: 19 a layer, what the
    /// rule's margin allows, the width the 4.67 GB Balanced that funds the
    /// margin's pool gives with nothing mapped (design section 19.7). Build
    /// 2026121201 showed 1.85 GB and 11 a layer, and 1.92 GB with the native
    /// switch on.
    func testTheCleanMappingKeepsBalancedOnThePhone() throws {
        let config = try CatalogFixtures.qwen4PreviewConfig()
        for native in [false, true] {
            let unmapped = Self.phoneDial(
                census: Self.phoneCensus(mapped: false), config: config, native: native)
            let mapped = Self.phoneDial(
                census: Self.phoneCensus(mapped: true), config: config, native: native)
            let share = mapped.balancedShareBytes
            XCTAssertEqual(MRFormat.bytesDecimal(share), "3.48 GB")

            let balanced = mapped.with(budgetBytes: mapped.budget(for: .balanced))
            XCTAssertEqual(balanced.budgetBytes, share, "native \(native)")
            XCTAssertEqual(
                AppModel.newChatPreset(
                    for: .qwen4_35BA3B,
                    processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes, plan: mapped),
                .balanced)
            let plan = try XCTUnwrap(balanced.qwen4Plan)
            XCTAssertEqual(plan.rung, .layerDenseAndHead)
            XCTAssertEqual(plan.mappedResidentBytes, 2_291_466_240)
            // With clean mapping decoupled from Jetsam dirty limits (`F-B2`), clean
            // read-only pages count against physical RAM 3/4 (`5.92 GB`) and the
            // GPU residency ceiling (`5.67 GB`) rather than Jetsam 3/4 (`4.74 GB`),
            // unlocking the GPU-bound width at Balanced (`3.48 GB`). Native decode
            // further reclaims MLX cache + unattributed over-reservation.
            if native {
                XCTAssertGreaterThanOrEqual(plan.heldExpertsPerLayer, 36)
                XCTAssertEqual(plan.heldWidthChoice?.bound, .device)
            } else {
                XCTAssertEqual(plan.heldExpertsPerLayer, 32)
                XCTAssertEqual(plan.heldWidthChoice?.bound, .device)
            }
            XCTAssertFalse(balanced.balancedFundsTheRulesPool)

            // With nothing mapped the share funds no pool, and Balanced is
            // the budget that funds the margin's (4.68 GB with honest sparse
            // gather `2*e + 4` K/V pricing at 4,096 positions; 19 a layer unchanged).
            let before = unmapped.with(budgetBytes: unmapped.budget(for: .balanced))
            XCTAssertEqual(
                MRFormat.bytesDecimal(before.budgetBytes), "4.68 GB", "native \(native)")
            XCTAssertTrue(before.balancedFundsTheRulesPool)
            if !native {
                XCTAssertEqual(before.qwen4HeldExpertsPerLayer, 19)
                XCTAssertGreaterThan(plan.heldExpertsPerLayer, before.qwen4HeldExpertsPerLayer)
            }
            XCTAssertEqual(
                unmapped.with(budgetBytes: share).qwen4HeldExpertsPerLayer, 0, "native \(native)")
            print(
                "[qwen4-phone-balanced] native \(native): mapped \(balanced.budgetBytes) B, "
                    + "\(plan.heldExpertsPerLayer) a layer (\(plan.heldWidthChoice?.bound.rawValue ?? "-")); "
                    + "nothing mapped \(before.budgetBytes) B, \(before.qwen4HeldExpertsPerLayer) a layer; "
                    + "Memory plan " + MemoryPlanText.parts(balanced).map {
                        "\($0.name) \($0.bytes) B"
                    }.joined(separator: ", "))
        }
    }

    /// A Qwen4 dial on a Mac of `memoryBytes` over `census`, as
    /// `AppModel.qwen4BudgetPlan` builds it there: the Mac's policy (with no
    /// Metal buffer limit of the host's), no GPU ceiling stated, the held rule at the records' 96 MB entry, the pool
    /// on, and the native decode pass priced when `native`.
    static func macDial(
        memoryBytes: UInt64, census: Qwen4ByteCensus, config: Qwen4Config, native: Bool,
        positions: Int = Qwen4DecodeRunner.defaultNewTokens
    ) -> BudgetPlan {
        var policy = Qwen4MemoryPolicy.forMac(memoryBytes: memoryBytes)
        policy.maximumBufferBytes = .max
        if native { policy.nativeDecode = true }
        let ladder = Qwen4DialLadder(
            census: census, config: config, policy: policy,
            heldExpertRule: Qwen4HeldExpertRule(
                physicalMemoryBytes: memoryBytes, processLimitBytes: nil,
                entryFootprintBytes: 96_290_872))
        return BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: ladder, positions: positions, holdsExperts: true)),
            budgetBytes: 0, maximumNewTokens: positions,
            deviceCeilingBytes: policy.resolvedCeilingBytes, residencyCeilingBytes: nil,
            readAheadDepth: 0)
    }

    /// The native decode pass (the Development switch) changes no preset's
    /// budget and no rung, on the 8 GB iPhone mapped and not and on a 16 GB
    /// and a 32 GB Mac, at a new chat's length, Balanced's 32,768, 108,000,
    /// 156,000 and 176,000 (where Floor and Generous moved with it), and the
    /// longest conversation the device holds. At every budget the dial
    /// reaches, the plan with the pass is at the plan without it's rung, and
    /// either prices the pass within the budget (reclaiming MLX cache and
    /// unattributed headroom into the held pool), or leaves it out and says why
    /// (that turn decodes through MLX). It is
    /// priced only on a plan it runs on: every expert, or dense and head
    /// with a held pool, never one the pass empties. At a new chat's length
    /// every preset whose plan the pass runs on holds it.
    func testTheNativeSwitchMovesNoPresetAndNoRung() throws {
        let config = try CatalogFixtures.qwen4PreviewConfig()
        var dials = [(name: String, make: (Bool, Int) -> BudgetPlan)]()
        for mapped in [false, true] {
            let census = Self.phoneCensus(mapped: mapped)
            dials.append((
                "phone, mapped \(mapped)",
                { Self.phoneDial(census: census, config: config, native: $0, positions: $1) }
            ))
        }
        for gib: UInt64 in [16, 32] {
            let census = Self.phoneCensus(mapped: false)
            dials.append((
                "\(gib) GB Mac",
                {
                    Self.macDial(
                        memoryBytes: gib << 30, census: census, config: config, native: $0,
                        positions: $1)
                }
            ))
        }
        var fallbacks = 0
        for (name, make) in dials {
            let probe = make(false, 1)
            let longest = try XCTUnwrap(
                probe.profile.qwen4?.ladder.largestContext(budgetBytes: probe.deviceCeilingBytes),
                name)
            let lengths = [Qwen4DecodeRunner.defaultNewTokens, 32_768, 108_000, 156_000, 176_000]
                .filter { $0 < longest } + [longest]
            for positions in lengths {
                let off = make(false, positions)
                let on = make(true, positions)
                let ladder = try XCTUnwrap(on.profile.qwen4?.ladder)
                XCTAssertEqual(on.profile.refusalThresholdBytes, off.profile.refusalThresholdBytes)
                for preset in BudgetPlan.Preset.allCases {
                    let key = "\(name), \(positions) positions, \(preset)"
                    let budget = off.budget(for: preset)
                    XCTAssertEqual(on.budget(for: preset), budget, key)
                    guard positions == Qwen4DecodeRunner.defaultNewTokens else { continue }
                    let without = try XCTUnwrap(off.with(budgetBytes: budget).qwen4Plan, key)
                    let with = try XCTUnwrap(on.with(budgetBytes: budget).qwen4Plan, key)
                    if without.rung == .everything || without.heldExpertsPerLayer > 0 {
                        XCTAssertGreaterThan(try XCTUnwrap(with.nativeDecodeBytes, key), 0, key)
                    } else {
                        XCTAssertNil(with.nativeDecodeBytes, key)
                    }
                }
                for budget in Self.dialBudgets(off) {
                    let key = "\(name), \(positions) positions, \(budget) B"
                    let without = off.with(budgetBytes: budget).qwen4Plan
                    let with = on.with(budgetBytes: budget).qwen4Plan
                    XCTAssertEqual(with?.rung, without?.rung, key)
                    guard let with, let without else { continue }
                    XCTAssertNil(without.nativeDecodeBytes, key)
                    if with.nativeDecodeBytes != nil {
                        XCTAssertLessThanOrEqual(with.requiredBytes, budget, key)
                        XCTAssertTrue(with.rung == .everything || with.heldExpertsPerLayer > 0, key)
                        XCTAssertGreaterThanOrEqual(
                            with.heldExpertsPerLayer, without.heldExpertsPerLayer, key)
                    } else {
                        fallbacks += 1
                        XCTAssertEqual(with, without, key)
                        XCTAssertNotNil(
                            ladder.nativePassRefusal(
                                budgetBytes: budget, positions: positions, holdsExperts: true),
                            key)
                    }
                }
            }
        }
        // The floor's budgets and the rungs' smallest are among those read:
        // there the pass does not run or does not fit.
        XCTAssertGreaterThan(fallbacks, 0)
    }

    // MARK: The download on an iPhone

    /// A 34.4 GB download on an iPhone's own storage keeps 2 GB free beside
    /// it, so it needs 36.4 GB; on a Mac it keeps 8.59 GB and needs 43.0 GB.
    /// The place that is short says that one number, once.
    func testTheDownloadNamesTheSpaceItNeedsWithWhatItKeepsFree() {
        let need = CatalogFixtures.qwen4.descriptor.totalBytes
        let options = DownloadOptions()
        let phone = options.freeSpaceHeadroomBytes(onDeviceStorage: true, platform: .iOS)
        let mac = options.freeSpaceHeadroomBytes(onDeviceStorage: true, platform: .macOS)
        XCTAssertEqual(MRFormat.size(need), "34.4 GB")

        func verdict(_ headroom: UInt64, available: Int64) -> DestinationVerdict? {
            DestinationVerdict.resolve(
                .refused(
                    .insufficientFreeSpace(
                        needBytes: need, headroomBytes: headroom, availableBytes: available,
                        volume: nil)),
                folderRefusal: nil)
        }
        XCTAssertEqual(
            verdict(phone, available: 36_000_000_000)?.line,
            "Not enough space. This download needs 36.4 GB.")
        XCTAssertEqual(
            verdict(mac, available: 40_000_000_000)?.line,
            "Not enough space. This download needs 43.0 GB.")
        XCTAssertNil(DestinationVerdict.resolve(.fits(spareBytes: 1), folderRefusal: nil)?.line)
        XCTAssertEqual(StorageCapacityPresentation.available(36_000_000_000), "36.0 GB available")
        XCTAssertEqual(StorageCapacityPresentation.available(1_400_000_000_000), "1.40 TB available")
        XCTAssertEqual(StorageCapacityPresentation.available(0), "Full")
        XCTAssertNil(StorageCapacityPresentation.available(nil))
    }

    /// Every reason a place cannot take a download is one line in the voice
    /// of the product: no byte counts, no internal names, no dashes.
    func testEveryDestinationRefusalIsOneSentenceWithItsFix() {
        let verdicts: [DestinationVerdict] = [
            .tooSmall(neededBytes: 36_390_043_665), .readOnly, .occupied, .unknownSpace,
            .unusable,
        ]
        XCTAssertEqual(
            verdicts.compactMap(\.line),
            [
                "Not enough space. This download needs 36.4 GB.",
                "This drive is read-only.",
                "This folder already has other files under the model's name. Choose another.",
                "Minirun can't read the free space here. Choose another folder.",
                "Minirun can't save to this folder. Choose another.",
            ])
        XCTAssertEqual(
            DestinationVerdict.resolve(
                .refused(.destinationIsReadOnlyVolume(path: "/Volumes/X")), folderRefusal: nil),
            .readOnly)
        XCTAssertEqual(
            DestinationVerdict.resolve(.unknown(reason: "statfs"), folderRefusal: nil),
            .unknownSpace)
        XCTAssertEqual(
            DestinationVerdict.resolve(.fits(spareBytes: 1), folderRefusal: "holds K3"),
            .occupied)
        for line in verdicts.compactMap(\.line) {
            XCTAssertFalse(line.contains("bytes"))
            XCTAssertFalse(line.contains("headroom"))
            XCTAssertFalse(line.contains("\u{2014}"))
        }
    }

    /// The folder the owner picked under "On My iPhone", a folder in the
    /// App's own Documents and one on a drive, each shown the way Files
    /// names it rather than by its container path.
    func testAChosenFolderIsNamedTheWayFilesNamesIt() {
        let group = "/private/var/mobile/Containers/Shared/AppGroup/"
            + "2B1C4D7E-0000-4000-8000-000000000000/File Provider Storage"
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(fileURLWithPath: group + "/Models/Qwen4-35B-A3B-minirun"),
                device: "iPhone", ownContainer: nil),
            "On My iPhone/Models/Qwen4-35B-A3B-minirun")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(fileURLWithPath: group), device: "iPad", ownContainer: nil),
            "On My iPad")
        let container = URL(
            fileURLWithPath: "/private/var/mobile/Containers/Data/Application/"
                + "11111111-2222-4333-8444-555555555555")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: container.appendingPathComponent("Documents/Models"), device: "iPhone",
                ownContainer: container),
            "On My iPhone/Minirun/Models")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(
                    fileURLWithPath: "/private/var/mobile/Library/LiveFiles/"
                        + "com.apple.filesystems.userfsd/K3NVME/Models"),
                device: "iPhone", ownContainer: nil),
            "K3NVME/Models")
        XCTAssertEqual(
            FolderLocationPresentation.displayPath(
                for: URL(fileURLWithPath: "/Volumes/K3NVME/Models"), device: "Mac",
                ownContainer: nil),
            "/Volumes/K3NVME/Models")
    }

    // MARK: Thinking

    func testTheThinkingDefaultIsOneConstantAndOlderChatsDecode() throws {
        var settings = ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1)
        XCTAssertNil(settings.reasoningEffort)
        XCTAssertEqual(settings.qwen4ReasoningEffort, Qwen4ThinkingDefault.reasoningEffort)
        XCTAssertEqual(Qwen4ThinkingDefault.reasoningEffort, .off)
        settings.reasoningEffort = Qwen4ReasoningEffort.high.rawValue
        XCTAssertEqual(settings.qwen4ReasoningEffort, .high)
        let encoded = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(ConversationSettings.self, from: encoded), settings)
        // A chat written before the setting existed has no key for it.
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "reasoningEffort")
        let older = try JSONDecoder().decode(
            ConversationSettings.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(older.reasoningEffort)
        XCTAssertEqual(older.qwen4ReasoningEffort, .off)
    }

    /// A reply that thought is recorded as its reasoning, `</think>` and its
    /// answer, and the next turn renders the two where the template puts them.
    func testAThinkingReplyRendersItsReasoningInTheThinkBlock() {
        let thought = Qwen4ProductTokenizer.message(
            for: PromptTurn(role: .assistant, text: "Paris is the capital.</think>Paris."))
        XCTAssertEqual(thought, .assistant("Paris.", reasoning: "Paris is the capital."))
        XCTAssertEqual(
            Qwen4ProductTokenizer.message(for: PromptTurn(role: .assistant, text: "Paris.")),
            .assistant("Paris."))
        XCTAssertEqual(
            Qwen4ProductTokenizer.message(for: PromptTurn(role: .user, text: "a</think>b")),
            .user("a</think>b"))
    }

    // MARK: Reading the message in

    /// Qwen4 states its prompt passes as every runner does, so its line is
    /// the App's one sentence: a first turn in one pass reads "Reading your
    /// message", and a later turn's block and its last id read it in parts.
    func testAQwen4PromptPassReadsAsTheAppsSentence() {
        func snapshot(_ pass: Int, of count: Int) -> RunSnapshot {
            var snapshot = RunSnapshot()
            snapshot.state = .running
            snapshot.apply(
                RunPhase(
                    name: "prefill", generationStage: .prefill, fraction: 0,
                    detail: "pass \(pass) of \(count)",
                    promptPass: RunPromptPassProgress(pass: pass, of: count)))
            return snapshot
        }
        XCTAssertEqual(snapshot(1, of: 1).readingSentence, "Reading")
        XCTAssertEqual(snapshot(1, of: 2).readingSentence, "Reading")
        XCTAssertEqual(snapshot(1, of: 1).readingStatus, "Reading")
        XCTAssertEqual(snapshot(1, of: 2).readingStatus, "Reading 1 of 2")
        XCTAssertEqual(InstrumentStatus(snapshot: snapshot(2, of: 2)).trailing, "Part 2 of 2")
    }

    // MARK: The history a held state stands for

    /// The key the runner computes after an answer is the key the App
    /// computes over the next turn's history, so the held state continues
    /// exactly when the chat is the one it consumed, and a changed setting, an
    /// edited answer or another chat prefills instead.
    func testTheRunnersKeyAfterAnAnswerIsTheNextTurnsKey() throws {
        var conversation = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1))
        conversation.append(Message(role: .user, text: "What is the capital of France?"))
        let tokenizer = PreviewTokenizer()
        let first = try XCTUnwrap(
            Qwen4ProductRuntimeProvider.chatContext(for: conversation, tokenizer: tokenizer))
        XCTAssertEqual(first.conversationID, conversation.id.uuidString)
        XCTAssertEqual(
            first.historyKeyThroughUser,
            Qwen4ChatHistory.adding(
                role: "user", text: "What is the capital of France?",
                to: first.historyKeyBeforeUser))

        let answerIDs = [5, 9, 12]
        let answer = tokenizer.decode(tokenIDs: answerIDs)
        let held = Qwen4ChatHistory.adding(
            role: "assistant", text: first.decodeAnswer(answerIDs), to: first.historyKeyThroughUser)
        conversation.append(Message(role: .assistant, text: answer))
        conversation.append(Message(role: .user, text: "And of Italy?"))
        let second = try XCTUnwrap(
            Qwen4ProductRuntimeProvider.chatContext(for: conversation, tokenizer: tokenizer))
        XCTAssertEqual(second.historyKeyBeforeUser, held)

        var thinking = conversation
        thinking.settings.reasoningEffort = "high"
        let thinkingDefault = try XCTUnwrap(
            Qwen4ProductRuntimeProvider.chatContext(
                for: thinking, tokenizer: tokenizer, continuesAcrossThinkingSwitch: false))
        XCTAssertNotEqual(thinkingDefault.historyKeyBeforeUser, held)
        XCTAssertFalse(thinkingDefault.continuesAcrossThinkingSwitch)
        XCTAssertNil(thinkingDefault.thinkingSwitchContinuationTokenIDs)
        XCTAssertEqual(thinkingDefault.transcriptHistoryKeyBeforeUser, second.transcriptHistoryKeyBeforeUser)

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-app-session-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let sessionURL = dir.appendingPathComponent("\(thinking.id.uuidString).qwen4session")
        let thinkingOptIn = try XCTUnwrap(
            Qwen4ProductRuntimeProvider.chatContext(
                for: thinking, tokenizer: tokenizer, sessionFile: sessionURL,
                continuesAcrossThinkingSwitch: true))
        XCTAssertEqual(thinkingOptIn.sessionFile, sessionURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.path))
        XCTAssertTrue(thinkingOptIn.continuesAcrossThinkingSwitch)
        XCTAssertEqual(
            thinkingOptIn.transcriptHistoryKeyBeforeUser, second.transcriptHistoryKeyBeforeUser)
        // A conversation that does not end with a user message answers nothing.
        conversation.append(Message(role: .assistant, text: "Rome."))
        XCTAssertNil(
            try Qwen4ProductRuntimeProvider.chatContext(for: conversation, tokenizer: tokenizer))
    }

    // MARK: The binding: the pinned publication only

    /// The shipped App binds Qwen4 only from the pinned publication on the
    /// Hub. Unreachable, nothing is bound: there is no path that builds an
    /// entry, or a table to verify against, from a container's own manifest.
    func testWithoutTheHubNothingIsBound() async throws {
        let binding = Qwen4Binding(transport: OfflineTransport())
        await XCTAssertThrowsErrorAsync(try await binding.bindPublication())
        XCTAssertNil(binding.descriptor)
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [CatalogFixtures.deepseekV41Flash.descriptor])
        XCTAssertEqual(binding.applying(to: snapshot).models.map(\.id), [.deepseekV41Flash])
    }

    /// An entry a previous launch built from the publication's tree is kept,
    /// as the catalogue keeps its last response, and replaces the live
    /// listing's row of the same repository; one that names anything but the
    /// pinned publication is ignored.
    func testARememberedEntryIsThePinnedPublicationsOnly() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "qwen4-binding-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Qwen4ContainerFixture.write(into: root)
        let files = try Qwen4ContainerFixture.publishedTree(of: root)
        let published = try XCTUnwrap(Qwen4Publication.published)
        let descriptor = try PreparedCatalogEntries.qwen4A(repository: published, files: files)
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        defaults.set(
            try JSONEncoder().encode(descriptor), forKey: Qwen4Binding.rememberedEntryKey)
        let binding = Qwen4Binding(transport: OfflineTransport(), defaults: defaults)
        XCTAssertEqual(binding.descriptor, descriptor)

        let unrecognized = ModelDescriptor(
            id: .discoveredHuggingFaceRepository(published.repoID),
            displayName: "Qwen4-35B-A3B-oQ4e", architecture: .unrecognized, layout: .unrecognized,
            source: .huggingFaceRepo(published), payloadBytes: 1, metadataBytes: 1,
            payloadFileCount: 1, metadataFileCount: 1, largestFileBytes: 1,
            minimumBudgetBytes: nil, runner: .none, licenseName: "unstated",
            licenseAcknowledgementRequired: true, notes: [])
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [CatalogFixtures.deepseekV41Flash.descriptor, unrecognized])
        XCTAssertEqual(
            binding.applying(to: snapshot).models.map(\.id), [.deepseekV41Flash, .qwen4_35BA3B])
        let entry = AppCatalogAdapter.entry(from: descriptor)
        XCTAssertEqual(entry.index.layers, 40)
        XCTAssertEqual(entry.architectureSubtitle, "Qwen4 MoE")

        // The former stand-in, or another commit, is not the publication.
        let encoded = try XCTUnwrap(String(data: JSONEncoder().encode(descriptor), encoding: .utf8))
        for (from, to) in [
            (published.repoID, "unpublished/Qwen4-35B-A3B-oQ4e-minirun"),
            (published.revision, String(repeating: "b", count: 40)),
        ] {
            let other = encoded.replacingOccurrences(
                of: from.replacingOccurrences(of: "/", with: "\\/"),
                with: to.replacingOccurrences(of: "/", with: "\\/"))
            XCTAssertNotEqual(other, encoded, to)
            defaults.set(Data(other.utf8), forKey: Qwen4Binding.rememberedEntryKey)
            XCTAssertNil(Qwen4Binding.remembered(in: defaults), to)
        }
    }

    /// A catalogue refresh leaves a model that starts at Balanced without a
    /// stored default, so its default is still derived from its ladder: a
    /// refresh that carried Qwen4 used to store its floor, and a new chat
    /// opened below what it needs.
    func testARefreshStoresNoDefaultForAModelThatStartsAtBalanced() async throws {
        let entries = CatalogFixtures.all + [CatalogFixtures.qwen4]
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: entries.map(\.descriptor))
        let model = AppModel(
            entries: entries, catalogSnapshot: snapshot,
            catalogService: ModelCatalog(
                live: StaticCatalogSource(snapshot: snapshot), bundled: snapshot, cache: nil),
            runtimes: .product, store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false, downloadServices: .preview(entries: entries),
            startDiscovery: false)
        await model.refreshCatalog()
        XCTAssertNil(model.catalogError)
        for id in [ModelID.qwen4_35BA3B, .deepseekV41Flash, .deepseekV4Flash] {
            XCTAssertNil(model.defaults.budget(for: id), id.rawValue)
        }
        XCTAssertNotNil(model.defaults.budget(for: .kimiK3))
    }

    // MARK: Per-chat KV cache precision

    func testKVQuantModePersistenceAndBackwardCompatibility() throws {
        var settings = ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 1)
        XCTAssertNil(settings.kvQuantMode)
        XCTAssertEqual(settings.qwen4KVQuantMode, .bf16)

        settings.kvQuantMode = Qwen4KVQuantMode.q8.rawValue
        XCTAssertEqual(settings.qwen4KVQuantMode, .q8)
        let encoded = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(ConversationSettings.self, from: encoded), settings)

        settings.kvQuantMode = Qwen4KVQuantMode.q4.rawValue
        XCTAssertEqual(settings.qwen4KVQuantMode, .q4)

        // Unknown raw value falls back safely to .bf16.
        settings.kvQuantMode = "fp8"
        XCTAssertEqual(settings.qwen4KVQuantMode, .bf16)

        // A chat stored before `kvQuantMode` existed decodes as nil -> .bf16.
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "kvQuantMode")
        let older = try JSONDecoder().decode(
            ConversationSettings.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(older.kvQuantMode)
        XCTAssertEqual(older.qwen4KVQuantMode, .bf16)

        // Restoring an existing chat from disk keeps kvQuantMode nil without rewriting it.
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunKVCompat-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ConversationStore(directory: root)
        try store.createDirectoryIfNeeded()
        let savedChat = Conversation(
            settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 4 << 30))
        try store.save(savedChat)
        let reloaded = try XCTUnwrap(
            store.load().conversations.first { $0.id == savedChat.id })
        XCTAssertNil(reloaded.settings.kvQuantMode)
        XCTAssertEqual(reloaded.settings.qwen4KVQuantMode, .bf16)
    }

    func testKVQuantModeUpdatesDialLongestChatReplyCeilingAndRunner() throws {
        // Exact 8 GB iPhone .floor longest-chat capacity across .bf16 / .q8 / .q4:
        // both at the capacity pass (2,048 tokens) and at the dial's shortest pass.
        let config = try CatalogFixtures.qwen4PreviewConfig()
        var phonePolicy = Qwen4MemoryPolicy.iPhone8GB
        phonePolicy.maximumBufferBytes = .max
        let phoneLadder = Qwen4DialLadder(
            census: CatalogFixtures.qwen4PreviewCensus, config: config, policy: phonePolicy)
        let phoneCeiling = phonePolicy.resolvedCeilingBytes
        XCTAssertEqual(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: CatalogFixtures.qwen4PreviewCensus, config: config,
                policy: phonePolicy),
            128_959)
        XCTAssertEqual(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: CatalogFixtures.qwen4PreviewCensus, config: config,
                policy: phonePolicy.withKVQuantMode(.q8)),
            233_831)
        XCTAssertEqual(
            Qwen4MemoryPlan.largestContext(
                rung: .floor, census: CatalogFixtures.qwen4PreviewCensus, config: config,
                policy: phonePolicy.withKVQuantMode(.q4)),
            421_551)
        XCTAssertEqual(
            phoneLadder.largestContext(rung: .floor, budgetBytes: phoneCeiling), 227_246)
        XCTAssertEqual(
            phoneLadder.withKVQuantMode(.q8).largestContext(rung: .floor, budgetBytes: phoneCeiling),
            415_992)
        XCTAssertEqual(
            phoneLadder.withKVQuantMode(.q4).largestContext(rung: .floor, budgetBytes: phoneCeiling),
            744_360)

        // Live wiring through AppModel: dial Longest chat, reply ceiling, and runner policy.
        let (model, defaults) = try phoneModel(stored: [:])
        let id = try XCTUnwrap(model.conversations.first?.id)
        let initial = try XCTUnwrap(model.conversation(id))
        XCTAssertNil(initial.settings.kvQuantMode)
        XCTAssertEqual(model.kvQuantMode(in: initial), .bf16)

        // Baseline .bf16 runner policy stays default (kvQuantMode == nil).
        let bf16Runner = Qwen4ProductRuntimeProvider.runner(
            for: initial, chat: nil, defaults: defaults)
        XCTAssertEqual(bf16Runner.kvQuantMode, .bf16)
        XCTAssertNil(bf16Runner.policy.kvQuantMode)
        XCTAssertEqual(bf16Runner.policy.resolvedKVQuantMode, .bf16)

        // Evaluate at a floor-rung budget and at Balanced so both rungs exercise the ladder.
        let bf16Plan = try XCTUnwrap(model.budgetPlan(for: initial))
        let floorBudget = bf16Plan.budget(for: .floor)
        model.setBudget(floorBudget, in: id)

        let chatBF16 = try XCTUnwrap(model.conversation(id))
        let planBF16 = try XCTUnwrap(model.budgetPlan(for: chatBF16))
        let longestBF16 = try XCTUnwrap(planBF16.conversationTokenCeiling)
        let replyBF16 = model.responseTokenCeiling(for: chatBF16)

        model.setKVQuantMode(.q8, in: id)
        let chatQ8 = try XCTUnwrap(model.conversation(id))
        XCTAssertEqual(chatQ8.settings.kvQuantMode, "q8")
        XCTAssertEqual(model.kvQuantMode(in: chatQ8), .q8)
        let planQ8 = try XCTUnwrap(model.budgetPlan(for: chatQ8))
        let longestQ8 = try XCTUnwrap(planQ8.conversationTokenCeiling)
        let replyQ8 = model.responseTokenCeiling(for: chatQ8)
        let q8Runner = Qwen4ProductRuntimeProvider.runner(
            for: chatQ8, chat: nil, defaults: defaults)
        XCTAssertEqual(q8Runner.kvQuantMode, .q8)
        XCTAssertEqual(q8Runner.policy.kvQuantMode, .q8)

        model.setKVQuantMode(.q4, in: id)
        let chatQ4 = try XCTUnwrap(model.conversation(id))
        XCTAssertEqual(chatQ4.settings.kvQuantMode, "q4")
        XCTAssertEqual(model.kvQuantMode(in: chatQ4), .q4)
        let planQ4 = try XCTUnwrap(model.budgetPlan(for: chatQ4))
        let longestQ4 = try XCTUnwrap(planQ4.conversationTokenCeiling)
        let replyQ4 = model.responseTokenCeiling(for: chatQ4)
        let q4Runner = Qwen4ProductRuntimeProvider.runner(
            for: chatQ4, chat: nil, defaults: defaults)
        XCTAssertEqual(q4Runner.kvQuantMode, .q4)
        XCTAssertEqual(q4Runner.policy.kvQuantMode, .q4)

        XCTAssertLessThan(longestBF16, longestQ8)
        XCTAssertLessThan(longestQ8, longestQ4)
        XCTAssertLessThan(replyBF16, replyQ8)
        XCTAssertLessThan(replyQ8, replyQ4)

        // Switching back to .bf16 stores nil and restores exact baseline dial & reply ceiling.
        // Compare the deterministic plan outputs rather than the whole BudgetPlan struct,
        // whose `heldExpertRule.entryFootprintBytes` snapshots live process `phys_footprint`.
        model.setKVQuantMode(.bf16, in: id)
        let chatBack = try XCTUnwrap(model.conversation(id))
        XCTAssertNil(chatBack.settings.kvQuantMode)
        let planBack = try XCTUnwrap(model.budgetPlan(for: chatBack))
        XCTAssertEqual(planBack.budgetBytes, planBF16.budgetBytes)
        XCTAssertEqual(planBack.qwen4Plan, planBF16.qwen4Plan)
        XCTAssertEqual(planBack.conversationTokenCeiling, planBF16.conversationTokenCeiling)
        XCTAssertEqual(
            planBack.profile.qwen4?.presetSnapPoints, planBF16.profile.qwen4?.presetSnapPoints)
        XCTAssertEqual(
            planBack.profile.qwen4?.ladder.policy.kvQuantMode,
            planBF16.profile.qwen4?.ladder.policy.kvQuantMode)
        XCTAssertEqual(model.responseTokenCeiling(for: chatBack), replyBF16)
        let backRunner = Qwen4ProductRuntimeProvider.runner(
            for: chatBack, chat: nil, defaults: defaults)
        XCTAssertEqual(backRunner.kvQuantMode, .bf16)
        XCTAssertNil(backRunner.policy.kvQuantMode)
    }

    func testKVQuantModeOnlyOfferedForSupportingModelsAndClearedOnModelSwitch() throws {
        XCTAssertEqual(ChatSettingsText.kvCache, "KV cache")
        XCTAssertEqual(KVCacheOptions.options.map(\.title), ["Full", "8-bit", "4-bit"])
        XCTAssertEqual(
            KVCacheOptions.options.map(\.mode), [Qwen4KVQuantMode.bf16, .q8, .q4])
        XCTAssertEqual(KVCacheOptions.label(.bf16), "Full")
        XCTAssertEqual(KVCacheOptions.label(.q8), "8-bit")
        XCTAssertEqual(KVCacheOptions.label(.q4), "4-bit")

        let entries = CatalogFixtures.productPreview
        let snapshot = CatalogFixtures.productPreviewSnapshot
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let installed = AppModel.previewInstalledModels(
            models: [.qwen4_35BA3B, .deepseekV41Flash], snapshot: snapshot, storage: storage)
        let suite = "minirun-qwen4-kv-switch-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        addTeardownBlock { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let model = AppModel(
            entries: entries, catalogSnapshot: snapshot,
            runtimes: .preview(entries: entries), store: .ephemeral(),
            userDefaults: defaults, persistsDefaults: false,
            storage: storage,
            downloadServices: .preview(entries: entries),
            installed: installed,
            seedRecordedRuns: false,
            startDiscovery: false)
        model.previewQwen4Ladder(try CatalogFixtures.qwen4PreviewLadder())
        XCTAssertEqual(model.capabilities(for: .qwen4_35BA3B)?.supportsKVQuantization, true)
        XCTAssertEqual(model.capabilities(for: .deepseekV41Flash)?.supportsKVQuantization, false)
        XCTAssertEqual(model.capabilities(for: .deepseekV4Flash)?.supportsKVQuantization, false)
        XCTAssertEqual(model.capabilities(for: .kimiK3)?.supportsKVQuantization, false)

        let id = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        // On DeepSeek V4.1 Flash: setting KV cache mode is a no-op.
        XCTAssertEqual(model.conversation(id)?.settings.model, .deepseekV41Flash)
        model.setKVQuantMode(.q4, in: id)
        XCTAssertNil(model.conversation(id)?.settings.kvQuantMode)

        // Switch to Qwen4: setting KV cache mode works.
        model.selectModel(.qwen4_35BA3B, in: id)
        XCTAssertEqual(model.conversation(id)?.settings.model, .qwen4_35BA3B)
        model.setKVQuantMode(.q8, in: id)
        XCTAssertEqual(model.conversation(id)?.settings.kvQuantMode, "q8")

        // Switching back to a model without KV cache quantization clears the stored mode.
        model.selectModel(.deepseekV41Flash, in: id)
        XCTAssertEqual(model.conversation(id)?.settings.model, .deepseekV41Flash)
        XCTAssertNil(model.conversation(id)?.settings.kvQuantMode)
    }
}

/// Refuses every request: the Hub cannot be reached.
private struct OfflineTransport: HTTPTransport {
    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }
}

/// A catalogue source that answers with one snapshot.
private struct StaticCatalogSource: ModelCatalogSource {
    let snapshot: ModelCatalogSnapshot
    func fetch() async throws -> ModelCatalogSnapshot { snapshot }
}

private func XCTAssertThrowsErrorAsync<T>(
    _ expression: @autoclosure () async throws -> T, file: StaticString = #filePath,
    line: UInt = #line
) async {
    do {
        _ = try await expression()
        XCTFail("no error was thrown", file: file, line: line)
    } catch {}
}

/// A container of artifact A's shape, small, as published: the manifest the
/// builder seals and the licence beside it, no `index.json`. The tokenizer is
/// a stand-in of the official file's size, recorded under the official
/// digest, which is what the identity gate reads.
enum Qwen4ContainerFixture {
    /// `sourceRevision` is the source commit the manifest states; `gate` is
    /// the fill byte of one tile, so two releases can differ in one file of
    /// the same size, as the publication's tiles do.
    ///
    /// `largeFiles` are further payload files of the given sizes, written a
    /// megabyte at a time (each megabyte filled with its own byte), for a
    /// release whose update moves hundreds of megabytes.
    static func write(
        into container: URL, sourceRevision: String = Qwen4Publication.sourceRevision,
        gate: UInt8 = 2, formatVersion: Int? = nil, largeFiles: [(path: String, bytes: Int)] = []
    ) throws {
        let payload: [(String, Data)] = [
            ("layer00/layer00-deterministic.bin", Data(repeating: 1, count: 64)),
            ("layer00/layer00-gate.tile", Data(repeating: gate, count: 32)),
            ("global00/global00-head.tile", Data(repeating: 3, count: 48)),
            ("ple01/ple01-ngram.rowpage", Data(repeating: 4, count: 16)),
        ]
        let config = Data("{\"model_type\": \"qwen4_moe\"}\n".utf8)
        let tokenizer = Data(count: Qwen4Tokenizer.tiktokenModelBytes)
        for (path, data) in payload + [("config.json", config), ("tiktoken.model", tokenizer)] {
            let url = container.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        func record(_ data: Data) -> [String: Any] {
            ["bytes": data.count, "sha256": FileDigestComputer.sha256(of: data)]
        }
        var large: [String: [String: Any]] = [:]
        for (index, file) in largeFiles.enumerated() {
            let url = container.appendingPathComponent(file.path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: url.path, contents: nil)
            let handle = try FileHandle(forWritingTo: url)
            var written = 0
            while written < file.bytes {
                let count = min(1 << 20, file.bytes - written)
                let fill = UInt8(truncatingIfNeeded: index &* 31 &+ (written >> 20))
                try handle.write(contentsOf: Data(repeating: fill, count: count))
                written += count
            }
            try handle.close()
            large[file.path] = [
                "bytes": file.bytes, "sha256": try FileDigestComputer.sha256(ofFileAt: url),
            ]
        }
        var manifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "source": [
                "repo": Qwen4Publication.sourceRepository,
                "revision": sourceRevision,
            ],
            "files": Dictionary(uniqueKeysWithValues: payload.map { ($0.0, record($0.1)) })
                .merging(large) { first, _ in first },
            "metadata_files": [
                "config.json": record(config),
                "tiktoken.model": [
                    "bytes": Qwen4Tokenizer.tiktokenModelBytes,
                    "sha256": Qwen4Tokenizer.tiktokenModelSHA256,
                ],
            ],
        ]
        if let formatVersion {
            manifest["format_version"] = formatVersion
        }
        try JSONSerialization.data(withJSONObject: manifest).write(
            to: container.appendingPathComponent("manifest.json"))
        try Data("Apache License, Version 2.0\n".utf8).write(
            to: container.appendingPathComponent("LICENSE"))
    }

    /// The container's files as the Hub lists a published tree.
    static func publishedTree(of container: URL) throws -> [RepoFile] {
        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: container, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]))
        let base = container.resolvingSymlinksInPath().standardizedFileURL.path
        var files: [RepoFile] = []
        for case let url as URL in enumerator
        where try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
            let path = String(
                url.resolvingSymlinksInPath().standardizedFileURL.path.dropFirst(base.count + 1))
            let size = try XCTUnwrap(
                FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)
            files.append(
                RepoFile(
                    path: path, sizeBytes: size.uint64Value,
                    digest: try FileDigestComputer.digest(ofFileAt: url, algorithm: .sha256),
                    isPayload: !path.hasSuffix(".json") && !path.hasSuffix(".model")
                        && path != "LICENSE"))
        }
        return files.sorted { $0.path < $1.path }
    }
}

/// The 8 GB iPhone's dial over the real Qwen4 container's census, as the
/// phone builds it from a copy on its own storage: the manifest's byte
/// census and what the loader maps clean
/// (`Qwen4Model.cleanMappingCensus(container:)`). Opening the container
/// reads its configuration, its manifest and its files' headers; no weight.
///
/// Skipped without the container. It is the directory in
/// `MINIRUN_QWEN4_DIAL_CONTAINER` (with `xcodebuild`, set
/// `TEST_RUNNER_MINIRUN_QWEN4_DIAL_CONTAINER`), or else the published A
/// (`b2ba2a33`, container v2) in the local model cache, stamped by its
/// `verified.json`: `<cache>/containers/` and ``containerName``, the cache
/// being `MINIRUN_MODEL_CACHE` or `/var/minirun-models`.
///
/// Its summary must say 1 test, none skipped.
@MainActor
final class Qwen4RealContainerDialTests: XCTestCase {
    static let containerName =
        "mlx-community--Qwen4-35B-A3B-oQ4e-mtp@b2ba2a33a33b9885ec2795ad418bcf54735499d1-v2"

    /// The container this run reads, or nil.
    static func containerDirectory() -> URL? {
        let environment = ProcessInfo.processInfo.environment
        if let stated = environment["MINIRUN_QWEN4_DIAL_CONTAINER"], !stated.isEmpty {
            return URL(fileURLWithPath: stated, isDirectory: true)
        }
        let cache = environment["MINIRUN_MODEL_CACHE"] ?? "/var/minirun-models"
        let directory = URL(fileURLWithPath: cache, isDirectory: true)
            .appendingPathComponent("containers", isDirectory: true)
            .appendingPathComponent(containerName, isDirectory: true)
        let stamp = directory.appendingPathComponent("verified.json").path
        return FileManager.default.fileExists(atPath: stamp) ? directory : nil
    }

    /// Every figure of the dial reads at every budget, with the native pass
    /// and without; the container maps what the M1 Max's run recorded;
    /// Balanced is 3.48 GB, with clean mapping decoupled from Jetsam dirty
    /// limits so the GPU residency ceiling binds at 32 a layer without the
    /// native pass and >= 36 with it; and no preset and no preset's rung
    /// moves with the native switch.
    func testThePhonesDialOverTheRealContainer() throws {
        guard let directory = Self.containerDirectory() else {
            throw XCTSkip(
                "no Qwen4 container: set MINIRUN_QWEN4_DIAL_CONTAINER, or run on the M1 Max")
        }
        let container = try Qwen4Container(directory: directory)
        var census = try Qwen4ByteCensus(manifest: container.manifest, config: container.config)
        census.cleanMapping = try Qwen4Model.cleanMappingCensus(container: container)
        let mapping = census.cleanMapping
        XCTAssertEqual(
            mapping.layerDenseBytes + mapping.finalMixerBytes + mapping.headBytes, 2_291_466_240)
        XCTAssertEqual(mapping.headBytes, 413_204_480)

        var lines = ["container \(directory.path)", "mapped \(mapping)"]
        for native in [false, true] {
            let dial = Qwen4AppTests.phoneDial(
                census: census, config: container.config, native: native)
            XCTAssertGreaterThan(
                Qwen4AppTests.readEveryFigure(of: dial, "native \(native)"), 0, "native \(native)")
            let balanced = dial.with(budgetBytes: dial.budget(for: .balanced))
            XCTAssertEqual(
                MRFormat.bytesDecimal(balanced.budgetBytes), "3.48 GB", "native \(native)")
            XCTAssertEqual(balanced.budgetBytes, balanced.balancedShareBytes, "native \(native)")
            let plan = try XCTUnwrap(balanced.qwen4Plan, "native \(native)")
            XCTAssertEqual(plan.rung, .layerDenseAndHead, "native \(native)")
            // With clean mapping decoupled from Jetsam dirty limits (`F-B2`), clean
            // read-only pages count against physical RAM 3/4 (`5.92 GB`) and the
            // GPU residency ceiling (`5.67 GB`) rather than Jetsam 3/4 (`4.74 GB`),
            // unlocking the GPU-bound width at Balanced (`3.48 GB`). Native decode
            // further reclaims MLX cache + unattributed over-reservation.
            if native {
                XCTAssertGreaterThanOrEqual(plan.heldExpertsPerLayer, 36)
                XCTAssertEqual(plan.heldWidthChoice?.bound, .device)
            } else {
                XCTAssertEqual(plan.heldExpertsPerLayer, 32)
                XCTAssertEqual(plan.heldWidthChoice?.bound, .device)
            }
            XCTAssertEqual(
                AppModel.newChatPreset(
                    for: .qwen4_35BA3B,
                    processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes, plan: dial),
                .balanced)
            for preset in BudgetPlan.Preset.allCases {
                let at = dial.with(budgetBytes: dial.budget(for: preset))
                lines.append(
                    "native \(native) \(preset): \(at.budgetBytes) B, "
                        + "\(at.qwen4HeldExpertsPerLayer) a layer: "
                        + Qwen4AppTests.everyFigure(at).joined(separator: " | "))
            }
        }
        let off = Qwen4AppTests.phoneDial(census: census, config: container.config, native: false)
        let on = Qwen4AppTests.phoneDial(census: census, config: container.config, native: true)
        for preset in BudgetPlan.Preset.allCases {
            XCTAssertEqual(on.budget(for: preset), off.budget(for: preset), "\(preset)")
            let budget = off.budget(for: preset)
            XCTAssertEqual(
                on.with(budgetBytes: budget).qwen4Plan?.rung,
                off.with(budgetBytes: budget).qwen4Plan?.rung, "\(preset)")
        }
        print("[qwen4-real-dial]\n" + lines.joined(separator: "\n"))
    }
}

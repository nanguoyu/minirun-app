import Foundation
import MinirunKit
import MinirunRunners
import XCTest

@testable import MinirunApp

/// What the app says about DeepSeek V4.1, and what it will do about it.
///
/// The tokenizer and configuration halves need a synthetic 517 GB-shaped
/// artifact and are exercised by `DeepSeekV41ProductGateTests` against the real
/// one. What is checked here is everything the app decides *before* an artifact
/// exists: the catalog entry, the fitness verdict that entry produces, the
/// registration, and the scale the memory dial hands the runner.
@MainActor
final class DeepSeekV41ProductRuntimeTests: XCTestCase {

    /// **The catalog row names a runner; the policy names the floor.**
    ///
    /// This used to assert that the bundled row's `minimumBudgetBytes` *was*
    /// the runner's floor, and on the iPhone simulator it failed with the whole
    /// defect in one line: `Optional(3400000000)` against `Optional(1900000000)`.
    ///
    /// A published catalog row carries **one** `minimumBudgetBytes`, and this
    /// model's two platform policies do not share one — 3.41 GB on the Mac, and
    /// 1.9 GB on the phone that keeps being killed at the Mac's number. A
    /// single JSON field cannot express both, so it is not allowed to be the
    /// floor: the runtime capability is, and every floor the app actually
    /// consults comes from ``DeepSeekV41ProductMemoryBudget/currentPolicy``
    /// — `AppModel.effectiveProductFitness` reads
    /// `runtime.capabilities.minimumBudgetBytes`, and the dial reads the
    /// profile's `refusalThresholdBytes`. K3's row already worked this way: it
    /// states 5.80 GB while the supported Mac boundary is 8.00 GB.
    ///
    /// What the row still has to be is *consistent with the publication*, so it
    /// is checked against the macOS policy by name rather than against
    /// whichever platform is hosting the test.
    /// The App reaches V4.1 only through the runner's public initializers,
    /// and a runner they build reads none of the `MINIRUN_V41_*` instrument
    /// variables: a person launching the App with
    /// `MINIRUN_V41_FORCE_SELECTIONS`, the index probe, the trace or the
    /// logits dump set changes nothing and has nothing written. The option
    /// that allows them is internal to `MinirunRunners`, so the App cannot
    /// name it.
    func testTheAppsV41RunnersTakeNoInstrumentFromTheEnvironment() {
        let state = FileManager.default.temporaryDirectory.appendingPathComponent("v41-state")
        XCTAssertFalse(DeepSeekV41DecodeRunner(scale: .product).claimsEnvironmentInstruments)
        XCTAssertFalse(
            DeepSeekV41DecodeRunner(
                scale: .product,
                session: DeepSeekV41SessionOptions(
                    restoreFrom: state, writeTo: state, firstTurnTokenCount: 3)
            ).claimsEnvironmentInstruments)
    }

    func testTheCatalogEntryNamesARunnerAndItsFloor() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        XCTAssertEqual(descriptor.runner, .decodeRunner)
        XCTAssertEqual(descriptor.layout, .v41FlashUnitBundle)
        XCTAssertEqual(
            descriptor.minimumBudgetBytes,
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes,
            "the published row states the Mac's floor; it cannot state two")

        // The authority, on whichever platform this is hosted.
        let policy = DeepSeekV41ProductMemoryBudget.currentPolicy
        XCTAssertEqual(DeepSeekV41ProductMemoryBudget.minimumBudgetBytes, policy.minimumBudgetBytes)
        XCTAssertEqual(
            DeepSeekV41DecodeRunner(scale: .product).capabilities.minimumBudgetBytes,
            policy.minimumBudgetBytes,
            "the runner's own capability is what the fitness verdict quotes")
        XCTAssertEqual(
            CatalogFixtures.deepseekV41Flash.memory.refusalThresholdBytes,
            policy.minimumBudgetBytes,
            "and the dial refuses below the same number")
        // The iOS terms follow a process limit the system enforces, not the OS.
        if StatedDeviceCeiling.runningProcessLimitBytes != nil {
            XCTAssertEqual(policy.minimumBudgetBytes, 1_900_000_000)
            XCTAssertNotEqual(descriptor.minimumBudgetBytes, policy.minimumBudgetBytes)
        } else {
            XCTAssertEqual(policy.minimumBudgetBytes, 3_410_000_000)
        }
    }

    func testTheEntryIsRunnableOnAMacWithRoomAndRefusedOnOneWithout() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let roomy = descriptor.fitness(
            on: DeviceProfile(
                platform: .macOS, processMemoryBudgetBytes: 32_000_000_000,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false))
        XCTAssertNotEqual(
            roomy.verdict, PlatformFitness.Verdict.noRunner,
            "the catalog now names a runner, so no verdict may say there is none")
        XCTAssertEqual(roomy.requiredFreeBytes, descriptor.totalBytes)

        // A phone whose whole process budget is under the product floor is
        // refused by name, and the reason is the number rather than a category.
        let phone = descriptor.fitness(
            on: DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: 2_000_000_000,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true))
        XCTAssertNotEqual(phone.verdict, PlatformFitness.Verdict.runnable)
    }

    /// The dial states memory and must reach the *runner*, not only the
    /// request — the decision V4's provider records in as many words.
    func testTheRunnerScaleFollowsTheStatedBudget() {
        let floor = DeepSeekV41ProductMemoryBudget.minimumBudgetBytes
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(statedBudgetBytes: floor),
            .product)
        // Below the floor stays `.product`: the dial already refuses that
        // region, and passing a sub-floor number in as a stated minimum would
        // be the runner being talked into admitting a budget by being handed it.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(statedBudgetBytes: floor - 1),
            .product)
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: 12_300_000_000),
            .stated(
                minimumBudgetBytes: 12_300_000_000,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: 12_300_000_000)))
    }

    /// Registration is a runtime this build can actually execute, and its
    /// capabilities are the product-scale ones — "the least memory this model
    /// needs" and "the most tokens it will produce" are facts about the model
    /// and not about whichever conversation is open.
    func testTheProductRegistryOffersV41WithItsProductCapabilities() throws {
        #if arch(arm64)
            let registry = ModelRuntimeRegistry.product
            let runtime = try XCTUnwrap(registry.runtime(for: .deepseekV41Flash))
            XCTAssertTrue(runtime.trust.isVerified)
            XCTAssertEqual(runtime.capabilities.model, .deepseekV41Flash)
            XCTAssertEqual(
                runtime.capabilities.minimumBudgetBytes,
                DeepSeekV41ProductMemoryBudget.minimumBudgetBytes)
            // The longest reply any budget this device can declare could hold;
            // a run is admitted by its own plan at its own budget.
            XCTAssertEqual(
                runtime.capabilities.maximumNewTokens,
                DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: DeepSeekV41ProductMemoryBudget.deviceMemoryBytes))
            XCTAssertFalse(
                runtime.capabilities.acceptsTextPrompts,
                "the runner takes ids from its own verified tokenizer")
            XCTAssertTrue(runtime.capabilities.requiresMLX)
        #else
            throw XCTSkip("the V4.1 runtime is registered only where MLX runs")
        #endif
    }

    // MARK: - Which containers the binding accepts (ADR 0024)

    private func v41Index(
        source: String, revision: String,
        configurationSource: String? = nil, tokenizerRevision: String? = nil
    ) -> ArtifactIndexIdentity {
        ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: source, revision: revision)],
            format: nil, relationship: "byte-preserving repack", declaredFileCount: 557,
            declaredBytes: 517_260_264_264,
            tokenizer: ArtifactTokenizerIdentity(
                file: "tokenizer.json", bytes: 7_850_000,
                sha256: String(repeating: "1", count: 64), sourceRepo: source,
                sourceRevision: tokenizerRevision ?? revision, license: "LICENSE"),
            configuration: ArtifactConfigurationIdentity(
                file: "config.json", bytes: 1_600,
                sha256: String(repeating: "2", count: 64),
                sourceRepo: configurationSource ?? source, sourceRevision: revision),
            topLevelKeys: [])
    }

    private func v41Index(_ release: DeepSeekV41Release) -> ArtifactIndexIdentity {
        v41Index(source: release.sourceRepository, revision: release.sourceRevision)
    }

    /// A container is accepted for the release its own index states: the
    /// original, 1017 or 1214.
    func testTheBindingAcceptsEveryReleaseByWhatItsIndexStates() {
        XCTAssertEqual(DeepSeekV41Release.known.map(\.name), ["original", "1017", "1214"])
        for release in DeepSeekV41Release.known {
            XCTAssertTrue(DeepSeekV41ProductArtifact.accepts(v41Index(release)), release.name)
            XCTAssertEqual(DeepSeekV41ProductArtifact.release(of: v41Index(release)), release)
        }
    }

    func testTheBindingRefusesAnUnknownOrCrossedSourceAndASplitIdentity() {
        let original = DeepSeekV41Release.original
        let release1017 = DeepSeekV41Release.release1017
        let release1214 = DeepSeekV41Release.release1214
        let refused = [
            v41Index(
                source: release1214.sourceRepository, revision: String(repeating: "b", count: 40)),
            v41Index(source: release1214.sourceRepository, revision: release1017.sourceRevision),
            v41Index(source: release1017.sourceRepository, revision: release1214.sourceRevision),
            // 1214 weights whose configuration claims 1017's repository.
            v41Index(
                source: release1214.sourceRepository, revision: release1214.sourceRevision,
                configurationSource: release1017.sourceRepository),
            v41Index(source: original.sourceRepository, revision: String(repeating: "b", count: 40)),
            v41Index(source: release1017.sourceRepository, revision: original.sourceRevision),
            v41Index(source: "deepseek-ai/DeepSeek-V4.1-Flash-1018", revision: release1017.sourceRevision),
            // 1017 weights whose configuration claims the original repository.
            v41Index(
                source: release1017.sourceRepository, revision: release1017.sourceRevision,
                configurationSource: original.sourceRepository),
            v41Index(
                source: release1017.sourceRepository, revision: release1017.sourceRevision,
                tokenizerRevision: original.sourceRevision),
        ]
        for index in refused {
            XCTAssertFalse(DeepSeekV41ProductArtifact.accepts(index), "\(index.repositories)")
        }
    }

    /// Each release runs only from its own publication, at an immutable commit.
    func testAPublicationMustBeItsOwnReleasesRepository() {
        let commit = String(repeating: "c", count: 40)
        for release in DeepSeekV41Release.known {
            XCTAssertEqual(
                DeepSeekV41ProductArtifact.release(
                    publishedBy: HuggingFaceRepoRef(
                        repoID: release.publicationRepository, revision: commit),
                    index: v41Index(release)),
                release)
            XCTAssertNil(
                DeepSeekV41ProductArtifact.release(
                    publishedBy: HuggingFaceRepoRef(
                        repoID: release.publicationRepository, revision: "main"),
                    index: v41Index(release)))
        }
        // A container of one release under another's name, every pair both
        // ways: a 1017 container named 1214 among them.
        for held in DeepSeekV41Release.known {
            for named in DeepSeekV41Release.known where named != held {
                XCTAssertNil(
                    DeepSeekV41ProductArtifact.release(
                        publishedBy: HuggingFaceRepoRef(
                            repoID: named.publicationRepository, revision: commit),
                        index: v41Index(held)), "\(held.name) named \(named.name)")
            }
        }
        // Nor the 2-bit container's repository, whose name also says 1214.
        XCTAssertNil(
            DeepSeekV41ProductArtifact.release(
                publishedBy: HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun",
                    revision: commit),
                index: v41Index(.release1214)))
        XCTAssertNil(
            DeepSeekV41ProductArtifact.release(
                publishedBy: HuggingFaceRepoRef(
                    repoID: PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository,
                    revision: commit),
                index: v41Index(.release1017)),
            "the App never runs an unpublished container")
    }

    /// The knobs the V4.1 pool consumes, and the two V4 ones it deliberately
    /// does not: a V4.1 prefetch names all three projections at once, so
    /// projection prefetch is not a switch, and the pool is already run-scoped,
    /// so a cross-block window has no per-block backend to be scoped against.
    ///
    /// `expertTileAdoption` is on the consumed side: the retained adoption mode
    /// reaches the engine as `adoptsExpertOperands`, so the runner advertises
    /// the knob it actually reads.
    func testTheAdvertisedKnobsAreTheOnesTheV41PoolConsumes() {
        let knobs = DeepSeekV41DecodeRunner.knobs
        XCTAssertTrue(knobs.contains("expertPoolSlots"))
        XCTAssertTrue(knobs.contains("expertReadAhead"))
        XCTAssertTrue(knobs.contains("queueDepth"))
        XCTAssertTrue(knobs.contains("expertTileAdoption"))
        XCTAssertFalse(knobs.contains("expertProjectionPrefetch"))
        XCTAssertFalse(knobs.contains("expertCrossLayerPrefetch"))
    }

    // MARK: The memory dial

    /// The catalog entry carries the ladder, so the dial has rungs to offer
    /// before any copy has been verified on this machine.
    ///
    /// It carried none until the dial reached V4.1, and "no ladder" is not a
    /// neutral state: a plan with no ladder and the streaming strategy has one
    /// rung, so Floor, Balanced and Generous were all the same 3.4 GB budget.
    func testTheCatalogEntryCarriesTheLadderAndTheProductFloor() throws {
        let memory = CatalogFixtures.deepseekV41Flash.memory
        let ladder = try XCTUnwrap(memory.deepSeekLadder)
        let policy = DeepSeekV41ProductMemoryBudget.currentPolicy

        XCTAssertEqual(ladder.layerCount, 40)
        XCTAssertEqual(memory.layerCount, 40)
        // The floor is this platform's policy, which is the whole point of the
        // entry being a function of one: the Mac's 3.41 GB and the phone's
        // 1.9 GB are the same expression evaluated on two platforms.
        XCTAssertEqual(memory.requiredMinimumBudgetBytes, policy.minimumBudgetBytes)
        XCTAssertEqual(memory.refusalThresholdBytes, policy.minimumBudgetBytes)
        // Only an arm that ran may claim a record. Phase 3's floor arm ran on
        // the Mac at 3.4 GB, inside today's 3.41 GB floor; no V4.1 arm has ever run on a
        // phone, so the experimental policy claims none and the dial refuses at
        // the product boundary without calling it a measurement.
        XCTAssertEqual(
            memory.onRecordMinimumBudgetBytes,
            policy.isExperimental ? nil : policy.minimumBudgetBytes,
            "the floor arms ran inside this budget")
        if StatedDeviceCeiling.runningProcessLimitBytes != nil {
            XCTAssertEqual(memory.refusalThresholdBytes, 1_900_000_000)
            XCTAssertNil(memory.onRecordMinimumBudgetBytes)
        } else {
            XCTAssertEqual(memory.refusalThresholdBytes, 3_410_000_000)
        }
        // The ladder's steps are the same units on both policies: the same
        // 20-slot pool, the same blocks, head and expert parts. What differs
        // is where it starts, the pinned envelope's base (5.2 GB on the Mac,
        // 1.6 GB on a device with a process limit) and the host buffers a run
        // keeps between reads (five spare entries on the Mac, one on the
        // phone), and what each block costs on iOS beside its residency, the
        // per-block term (80 MB since 2026-12-05; none on the Mac). So the
        // j-th rung sits the starting difference apart, less one term for
        // each block it holds.
        XCTAssertEqual(
            ladder.census.globals.headResidentBytes, 1_323_827_200,
            "the [129280, 5120] BF16 output head")
        let mac = CatalogFixtures.deepSeekV41Memory(
            policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        ).snapPoints
        let shift =
            DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(
                policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
            - DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(policy: policy)
            + DeepSeekV41ProductMemoryBudget.macOSProductPolicy.pinnedTransientExecutionBytes
            - policy.pinnedTransientExecutionBytes
        let perBlock =
            policy.pinnedTransientBytesPerBlock
            - DeepSeekV41ProductMemoryBudget.macOSProductPolicy.pinnedTransientBytesPerBlock
        XCTAssertEqual(memory.snapPoints.count, mac.count)
        for (rung, (here, there)) in zip(memory.snapPoints, mac).enumerated() {
            let blocks = UInt64(min(rung, ladder.layerCount))
            XCTAssertEqual(Int64(there) - Int64(here), Int64(shift) - Int64(blocks * perBlock))
        }
    }

    /// **The dial's Balanced reaches the runner as a stated budget.**
    ///
    /// The runner has honoured a stated budget since phase 3; what was missing
    /// was a dial that ever stated anything other than the floor. These are the
    /// two ends of the same wire: the plan's Balanced, and the scale the
    /// provider builds a runner at when a conversation carries it.
    func testTheDialsBalancedBudgetIsTheScaleTheRunnerIsBuiltAt() {
        let entry = CatalogFixtures.deepseekV41Flash
        let plan = BudgetPlan(
            model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
            profile: entry.memory,
            budgetBytes: DeepSeekV41ProductMemoryBudget.minimumBudgetBytes,
            maximumNewTokens: DeepSeekV41ProductMemoryBudget.currentPolicy.floorNewTokens,
            deviceCeilingBytes: 34_400_000_000, readAheadDepth: 1)
        let balanced = plan.budget(for: .balanced)

        // The ladder's floor carries the host buffers a run keeps between
        // reads: 73,850,880 B on the Mac, 48,783,360 B on a phone. Every block
        // and the head are the deterministic top of the ladder, and Balanced
        // stops there: it takes no routed-expert rung.
        let deterministicTop = plan.snapPoints[41]
        XCTAssertEqual(
            deterministicTop,
            13_660_526_016
                + DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(
                    policy: DeepSeekV41ProductMemoryBudget.currentPolicy))
        XCTAssertEqual(balanced, deterministicTop)
        #if os(macOS)
            XCTAssertEqual(deterministicTop, 13_734_376_896)
        #endif
        XCTAssertEqual(plan.with(budgetBytes: balanced).pinnedLayerCount, 40)
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(statedBudgetBytes: balanced),
            .stated(
                minimumBudgetBytes: balanced,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: balanced)),
            "Balanced must reach the runner, not only the request")
        // The floor still resolves to the fully gated product path, unchanged.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: plan.budget(for: .floor)),
            .product)
    }

    // MARK: A budget the device cannot give at send time

    /// The reference Mac's dial (32 GiB, its GPU's own residency ceiling),
    /// priced with the Mac policy.
    private var referenceMacPlan: BudgetPlan {
        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        return BudgetPlan(
            model: .deepseekV41Flash, modelName: "DeepSeek V4.1 Flash",
            profile: CatalogFixtures.deepSeekV41Memory(policy: mac),
            budgetBytes: mac.minimumBudgetBytes, maximumNewTokens: mac.floorNewTokens,
            deviceCeilingBytes: 34_359_738_368,
            residencyCeilingBytes: AppModel.testHostResidencyCeilingBytes, readAheadDepth: 1)
    }

    /// Every block, the head and two expert parts: the rung two stops above
    /// Balanced on the reference Mac, where a dragged dial lands.
    private var twoExpertPartsBudget: UInt64 { 13_734_376_896 + 2 * 2_406_481_920 }

    /// **What happened before 0.7.** A budget that holds every block, the
    /// head and two expert parts, on a device that reports 18.70 GB
    /// available, 0.04 GB short of the budget and its stated overshoot: the
    /// runner was built at the product scale, the floor plan with nothing
    /// pinned. `runnerScale` itself keeps that answer for a budget the device
    /// cannot fund; the step down happens before it is asked.
    func testABudgetTheDeviceCannotGiveIsRunAtTheProductScale() {
        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let stated = twoExpertPartsBudget
        XCTAssertTrue(referenceMacPlan.snapPoints.contains(stated))
        XCTAssertEqual(mac.budgetOvershootAllowanceBytes, 192_000_000)
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: stated, policy: mac, availableMemoryBytes: 18_700_000_000),
            .product)
    }

    /// **The turn steps down one rung at a time** and runs at the largest rung
    /// under the stated budget that the device can give with its overshoot.
    func testATurnStepsDownToTheLargestRungTheDeviceCanGive() {
        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let plan = referenceMacPlan
        let rungs = plan.snapPoints
        let stated = twoExpertPartsBudget
        let oneExpertPart = stated - 2_406_481_920
        let everyBlockAndTheHead: UInt64 = 13_734_376_896
        XCTAssertTrue(rungs.contains(oneExpertPart))
        XCTAssertTrue(rungs.contains(everyBlockAndTheHead))

        func admitted(_ available: UInt64?) -> UInt64 {
            DeepSeekV41ProductRuntimeProvider.admittedBudgetBytes(
                statedBudgetBytes: stated, rungs: rungs, policy: mac,
                availableMemoryBytes: available)
        }
        // It fits: unchanged.
        XCTAssertEqual(admitted(stated + 192_000_000), stated)
        // 0.04 GB short: one expert part fewer, not the floor.
        XCTAssertEqual(admitted(18_700_000_000), oneExpertPart)
        // Short of that part too: every block and the head.
        XCTAssertEqual(admitted(15_800_000_000), everyBlockAndTheHead)
        // Short of the head: the largest block rung that fits.
        let available: UInt64 = 12_000_000_000
        let expected = rungs.filter { $0 + 192_000_000 <= available }.max()
        XCTAssertEqual(admitted(available), expected)
        XCTAssertLessThan(admitted(available), everyBlockAndTheHead)
        XCTAssertGreaterThan(
            plan.with(budgetBytes: admitted(available)).pinnedLayerCount, 0)
        // The stepped budget reaches the runner as a stated scale.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: oneExpertPart, policy: mac,
                availableMemoryBytes: 18_700_000_000),
            .stated(
                minimumBudgetBytes: oneExpertPart,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: oneExpertPart, policy: mac)))
        // No pinning rung fits: the stated budget, which the product scale
        // runs as before.
        XCTAssertEqual(admitted(5_000_000_000), stated)
        // No per-process limit reported (a Mac): nothing to step.
        XCTAssertEqual(admitted(nil), stated)
    }

    /// The chat keeps the budget it states; only the turn carries the rung,
    /// and only for V4.1. On the macOS host, whose dial is the reference Mac's.
    func testTheTurnCarriesTheRungAndTheChatKeepsItsBudget() throws {
        try XCTSkipIf(
            AppModel.testHostDeviceProfile == nil,
            "the rungs here are the reference Mac's; this host plans with its own")
        let app = AppModel.freshForTests(
            installedModels: [.deepseekV41Flash, .deepseekV4Flash])
        app.defaults.model = .deepseekV41Flash
        let id = try XCTUnwrap(app.newConversation())
        let stated = twoExpertPartsBudget
        app.setBudget(stated, in: id)
        let conversation = try XCTUnwrap(app.conversation(id))
        XCTAssertEqual(conversation.settings.memoryBudgetBytes, stated)

        let turn = app.admittedConversation(conversation, availableMemoryBytes: 18_700_000_000)
        XCTAssertEqual(turn.settings.memoryBudgetBytes, stated - 2_406_481_920)
        XCTAssertEqual(try XCTUnwrap(app.conversation(id)).settings.memoryBudgetBytes, stated)
        XCTAssertEqual(
            app.admittedConversation(conversation, availableMemoryBytes: nil)
                .settings.memoryBudgetBytes,
            stated)

        app.defaults.model = .deepseekV4Flash
        let v4 = try XCTUnwrap(app.conversation(try XCTUnwrap(app.newConversation())))
        XCTAssertEqual(
            app.admittedConversation(v4, availableMemoryBytes: 1_000_000).settings
                .memoryBudgetBytes,
            v4.settings.memoryBudgetBytes)
    }

    // MARK: A new chat on a device with a process limit

    /// An iOS-priced V4.1 dial at a device's stated ceiling, at its floor.
    private func iOSV41Plan(ceiling: UInt64) -> BudgetPlan {
        let policy = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        return BudgetPlan(
            model: .deepseekV41Flash, modelName: "DeepSeek V4.1 Flash",
            profile: CatalogFixtures.deepSeekV41Memory(policy: policy),
            budgetBytes: policy.minimumBudgetBytes, maximumNewTokens: policy.floorNewTokens,
            deviceCeilingBytes: ceiling, readAheadDepth: 1)
    }

    /// **A new chat starts at Balanced only where Balanced is a stop inside
    /// its share** (owner's rule, 2026-12-05). Where V4.1's first stop is
    /// above three fifths of the ceiling, Balanced is that stop, shown above
    /// the share, and a new chat starts at Floor, 1.90 GB, with Balanced
    /// selectable: under the flat 4.0 GB envelope that was the 8 GB iPhone
    /// (first stop 5.17 GB against a 3.48 GB share); since the envelope is
    /// priced per block it is a device of 4.5 GB (first stop 2.85 GB against
    /// 2.70 GB). The 8 GB iPhone's Balanced is now a stop inside its share,
    /// 3.39 GB with three blocks, and a new chat starts there. On the iPad
    /// mini Balanced is a stop under its 6.96 GB share. V4 on the 8 GB
    /// iPhone keeps its 3.47 GB with six layers, under 3.48 GB. K3 starts at
    /// Floor everywhere.
    func testANewChatStartsAtBalancedOnlyWhereBalancedIsAStopInsideItsShare() throws {
        XCTAssertTrue(AppModel.v41PinningRunMeasuredOnAProcessLimitedDevice)
        let iPhoneLimit: UInt64 = 6 << 30
        let iPadLimit: UInt64 = 12 << 30

        let small = iOSV41Plan(ceiling: 4_500_000_000)
        XCTAssertEqual(small.balancedShareBytes, 2_700_000_000)
        XCTAssertEqual(small.budget(for: .balanced), 2_850_739_416, "the first stop")
        XCTAssertGreaterThan(small.budget(for: .balanced), small.balancedShareBytes)
        XCTAssertNil(small.presetDeficit(.balanced), "Balanced stays selectable")
        XCTAssertEqual(
            AppModel.newChatPreset(
                for: .deepseekV41Flash, processLimitBytes: iPhoneLimit, plan: small),
            .floor)
        XCTAssertEqual(small.budget(for: .floor), 1_900_000_000)

        let phone = iOSV41Plan(ceiling: StatedDeviceCeiling.iPhone8GBBytes)
        XCTAssertEqual(phone.balancedShareBytes, 3_480_000_000)
        XCTAssertEqual(phone.budget(for: .balanced), 3_388_120_712)
        XCTAssertEqual(phone.with(budgetBytes: 3_388_120_712).pinnedLayerCount, 3)
        XCTAssertEqual(
            AppModel.newChatPreset(
                for: .deepseekV41Flash, processLimitBytes: iPhoneLimit, plan: phone),
            .balanced)

        let pad = iOSV41Plan(ceiling: StatedDeviceCeiling.iPadMiniBytes)
        XCTAssertLessThanOrEqual(pad.budget(for: .balanced), pad.balancedShareBytes)
        XCTAssertEqual(
            AppModel.newChatPreset(for: .deepseekV41Flash, processLimitBytes: iPadLimit, plan: pad),
            .balanced)
        XCTAssertGreaterThan(pad.with(budgetBytes: pad.budget(for: .balanced)).pinnedLayerCount, 0)

        let v4Entry = CatalogFixtures.deepseekV4Flash
        let v4Phone = BudgetPlan(
            model: .deepseekV4Flash, modelName: v4Entry.descriptor.displayName,
            profile: v4Entry.memory, budgetBytes: v4Entry.memory.refusalThresholdBytes,
            maximumNewTokens: 64, deviceCeilingBytes: StatedDeviceCeiling.iPhone8GBBytes,
            readAheadDepth: 1)
        XCTAssertEqual(
            AppModel.newChatPreset(
                for: .deepseekV4Flash, processLimitBytes: iPhoneLimit, plan: v4Phone),
            .balanced)
        XCTAssertEqual(
            v4Phone.with(budgetBytes: v4Phone.budget(for: .balanced)).pinnedLayerCount, 6)
        XCTAssertEqual(
            AppModel.newChatPreset(for: .kimiK3, processLimitBytes: iPhoneLimit, plan: phone),
            .floor)
        XCTAssertEqual(
            AppModel.newChatPreset(for: .kimiK3, processLimitBytes: iPadLimit, plan: pad), .floor)
        for (name, plan) in [
            ("4.5 GB device V4.1", small), ("8 GB iPhone V4.1", phone), ("iPad mini V4.1", pad),
            ("8 GB iPhone V4", v4Phone),
        ] {
            let balanced = plan.budget(for: .balanced)
            print(
                "[new-chat-rule] \(name): share \(plan.balancedShareBytes) B, Balanced "
                    + "\(balanced) B with "
                    + "\(plan.with(budgetBytes: balanced).pinnedLayerCount) pinned, floor "
                    + "\(plan.budget(for: .floor)) B")
        }

        // End to end through `AppModel` on an iPad mini profile. The ladder is
        // priced by the policy of the process running the test (the Mac's on
        // a Mac or in the Simulator), so the rule is what is held here.
        let app = AppModel.freshForTests(
            installedModels: [.deepseekV41Flash, .deepseekV4Flash],
            device: DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: StatedDeviceCeiling.iPadMiniBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: iPadLimit))
        func expected(_ plan: BudgetPlan) -> UInt64 {
            plan.budget(for: .balanced) <= plan.balancedShareBytes
                ? plan.budget(for: .balanced) : plan.budget(for: .floor)
        }
        let plan = try XCTUnwrap(app.defaultBudgetPlan(for: .deepseekV41Flash))
        XCTAssertEqual(plan.budgetBytes, expected(plan))
        print(
            "[v41-new-chat] iPad mini, host policy: new chat \(plan.budgetBytes) B, "
                + "\(plan.pinnedLayerCount) blocks pinned")
        XCTAssertNil(plan.presetDeficit(.balanced), "Balanced stays selectable")
        app.defaults.model = .deepseekV41Flash
        let id = try XCTUnwrap(app.newConversation())
        XCTAssertEqual(
            try XCTUnwrap(app.conversation(id)).settings.memoryBudgetBytes, expected(plan))

        let v4 = try XCTUnwrap(app.defaultBudgetPlan(for: .deepseekV4Flash))
        XCTAssertEqual(v4.budgetBytes, v4.budget(for: .balanced))
    }

    // MARK: The iPhone dial

    private var iOS: DeepSeekV41ProductMemoryBudget.Policy {
        DeepSeekV41ProductMemoryBudget.iOSProductPolicy
    }

    /// An iPhone-priced plan, at a ceiling of the shape a phone reports.
    ///
    /// 5.0 GB is about what `os_proc_available_memory()` gave the owner's
    /// iPhone 16 Pro on the launch that was killed; the exact number does not
    /// matter to these assertions, only that it is under the ladder's first
    /// rung, which every phone's is.
    private func iPhonePlan(budget: UInt64, ceiling: UInt64 = 5_000_000_000) -> BudgetPlan {
        BudgetPlan(
            model: .deepseekV41Flash, modelName: "DeepSeek V4.1 Flash",
            profile: CatalogFixtures.deepSeekV41Memory(policy: iOS),
            budgetBytes: budget,
            maximumNewTokens: iOS.floorNewTokens,
            deviceCeilingBytes: ceiling, readAheadDepth: 1)
    }

    /// **The dial's floor on a phone is the phone's floor.**
    ///
    /// It was the Mac's. A chat pulled off the owner's iPhone after the second
    /// Jetsam kill said `memoryBudgetBytes = 3400000000` — the macOS policy's
    /// number — on a build whose own runner floor was 1.9 GB, because every
    /// floor term the dial priced was a constant rather than the platform
    /// policy's. This is that, at the byte.
    func testTheIPhoneDialFloorIsTheIPhoneFloor() {
        let plan = iPhonePlan(budget: iOS.minimumBudgetBytes)
        XCTAssertEqual(iOS.minimumBudgetBytes, 1_900_000_000)
        XCTAssertEqual(plan.budget(for: .floor), 1_900_000_000)
        XCTAssertEqual(plan.profile.refusalThresholdBytes, 1_900_000_000)
        XCTAssertNil(plan.refusal)
        XCTAssertTrue(plan.isRunnable)
        XCTAssertTrue(plan.tiersAccountForBudget)
        // Nothing is pinned at the floor — that is what the floor is, on both
        // platforms — so the ladder's rungs are all still ahead of it.
        XCTAssertEqual(plan.pinnedLayerCount, 0)
        XCTAssertEqual(plan.pinnedBytes, 0)

        // And the Mac's floor is untouched by the same expression.
        let mac = BudgetPlan(
            model: .deepseekV41Flash, modelName: "DeepSeek V4.1 Flash",
            profile: CatalogFixtures.deepSeekV41Memory(
                policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy),
            budgetBytes: 3_410_000_000, maximumNewTokens: 64,
            deviceCeilingBytes: 34_400_000_000, readAheadDepth: 1)
        XCTAssertEqual(mac.budget(for: .floor), 3_410_000_000)
    }

    /// Balanced and Generous are priced with the phone's terms, block by
    /// block.
    ///
    /// The ladder's own floor is 2.58 GB before a single block is held: a run
    /// that **pins** is priced with 1.6 GB of transient plus 80 MB for each
    /// block it holds since 2026-12-05 (a flat 4.0 GB earlier that day, and
    /// 5.2 GB before), plus the 48,783,360 B of host buffers a phone's run
    /// keeps between reads. The first rung, block 2, costs its 191,312,088 B
    /// and one block's term. At the 5.0 GB a phone offered on the launch that
    /// was killed, Balanced is that rung, under three fifths of the ceiling;
    /// under the flat 4.0 GB envelope the first rung was 5.17 GB and out of
    /// reach.
    func testTheIPhoneDialPricesEachBlockItHolds() {
        let plan = iPhonePlan(budget: iOS.minimumBudgetBytes)
        let points = plan.profile.snapPoints
        XCTAssertEqual(points.first, 2_579_427_328, "the pinned ladder's own floor")
        XCTAssertEqual(
            points.dropFirst().first, 2_579_427_328 + 191_312_088 + 80_000_000,
            "floor + the first block + its transient")

        let balanced = plan.with(budgetBytes: plan.budget(for: .balanced))
        XCTAssertEqual(balanced.budgetBytes, 2_850_739_416)
        XCTAssertLessThanOrEqual(balanced.budgetBytes, plan.balancedShareBytes)
        XCTAssertEqual(balanced.pinnedLayerCount, 1)
        XCTAssertTrue(balanced.isRunnable)
        XCTAssertTrue(balanced.tiersAccountForBudget)
        XCTAssertEqual(plan.budget(for: .generous), 5_000_000_000)
        for preset in BudgetPlan.Preset.allCases {
            XCTAssertNil(plan.presetDeficit(preset), preset.rawValue)
        }
    }

    /// **A stated budget a phone cannot hold does not reach the runner.**
    ///
    /// `.stated` turns the product memory policy off: the engine then prices
    /// its requirement as the pool plus the MLX cache, stops enforcing the
    /// 512/64 limits, and lets the sentry's ceiling become the stated number.
    /// The killed run took exactly that path at 3.4 GB. Where the platform
    /// states a per-process limit, a stated budget now has to buy a rung *and*
    /// be a promise the device can keep.
    func testAStatedBudgetIsRefusedTheRunnerWhenTheDeviceCannotHoldAPinPlan() {
        let pinFloor = DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(policy: iOS)
        XCTAssertEqual(pinFloor, 1_680_000_000 + 536_870_912 + 268_435_456)

        // A budget above the iOS floor that buys no rung stays at the product
        // scale.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: pinFloor - 1, policy: iOS,
                availableMemoryBytes: 5_000_000_000),
            .product)
        // The budget the phone was killed at, 3.4 GB, buys blocks since the
        // pinned envelope is priced per block (1.6 GB plus 80 MB a block), and
        // a device that can fund it and the overshoot runs it stated: priced
        // by its pin plan, held by the sentry.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: 3_400_000_000, policy: iOS,
                availableMemoryBytes: 5_000_000_000),
            .stated(
                minimumBudgetBytes: 3_400_000_000,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: 3_400_000_000, policy: iOS)))
        // Not at the whole of what the device offers: the overshoot does not
        // fit beside it.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: 5_000_000_000, policy: iOS,
                availableMemoryBytes: 5_000_000_000),
            .product)
        // A budget that does buy a rung, on a device that says it cannot fund
        // it plus the stated overshoot, is still refused the stated scale.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: 6_400_000_000, policy: iOS,
                availableMemoryBytes: 6_500_000_000),
            .product)
        // And a device that can fund both gets the stated scale it asked for.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: 6_400_000_000, policy: iOS,
                availableMemoryBytes: 16_000_000_000),
            .stated(
                minimumBudgetBytes: 6_400_000_000,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: 6_400_000_000, policy: iOS)))
        // A platform that states no per-process limit — the Mac — is not gated
        // by either rule, which is why nothing about its behaviour moved.
        XCTAssertEqual(
            DeepSeekV41ProductRuntimeProvider.runnerScale(
                statedBudgetBytes: 12_300_000_000,
                policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy,
                availableMemoryBytes: nil),
            // The stated scale carries the reply its budget holds: since
            // 2026-12-05 a budget's own, here the checkpoint's 1,048,576.
            .stated(
                minimumBudgetBytes: 12_300_000_000,
                maximumNewTokens: DeepSeekV41ProductMemoryBudget.replyCeiling(
                    declaredBudgetBytes: 12_300_000_000,
                    policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy)))
    }

    /// Both policies state a pinned envelope in one form, a base and a term
    /// per pinned block. The iPhone's is 1.6 GB plus 80 MB a block since
    /// 2026-12-05, fitted to two pinning runs (the iPad mini's Balanced with
    /// four blocks held, the M1 Max's 15 GB arm with all forty); the Mac's is
    /// 5.2 GB with no per-block term.
    func testBothPoliciesPriceAPinnedEnvelopeAndNeitherInventsOne() {
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy.pinnedTransientExecutionBytes,
            4_000_000_000)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy.pinnedTransientBytesPerBlock, 0)
        XCTAssertEqual(iOS.pinnedTransientExecutionBytes, 1_600_000_000)
        XCTAssertEqual(iOS.pinnedTransientBytesPerBlock, 80_000_000)
        XCTAssertEqual(iOS.measuredPinnedTransientBytes, 1_000_000_000)
        XCTAssertGreaterThanOrEqual(
            iOS.pinnedTransientExecutionBytes, iOS.transientExecutionBytes,
            "a run that pins holds at least what a run that streams holds")
        XCTAssertEqual(
            DeepSeekV41MemoryDialInputs.pinnedTransientExecutionBytes,
            DeepSeekV41ProductMemoryBudget.currentPolicy.pinnedTransientExecutionBytes,
            "the dial's term is the platform policy's, not a second constant")
    }

    // MARK: The chat a phone actually opens

    #if os(iOS)
        /// **The whole chain, hosted on the phone: New chat → 1,900,000,000 B.**
        ///
        /// Every other assertion in this file names a policy and checks the
        /// arithmetic over it. This one names nothing on the way in: it builds
        /// the app on an iPhone profile, presses New chat, and reads the number
        /// the conversation was written with — which is exactly the field the
        /// killed chat was pulled out of the app container carrying, and it
        /// said `3400000000`.
        ///
        /// It runs only on iOS because that is the claim. A device whose
        /// ceiling reaches a pinning rung starts at Balanced instead:
        /// `BudgetPlanTests.testTheNewChatBudgetFollowsTheDeviceCeiling`.
        ///
        /// The device is stated rather than read: there is no test-host profile
        /// on iOS, so a plan computed against whatever simulator hosts the
        /// bundle would be a different assertion on every machine. 4.5 GB is
        /// a ceiling under which V4.1's first stop (2.85 GB since the pinned
        /// envelope is priced per block) is above three fifths; the owner's
        /// iPhone 16 Pro gave about 5.0 GB on the launch that was killed.
        ///
        /// The catalogue prices V4.1 with the running process's policy, which
        /// is the iOS one only where the system enforces a process limit: a
        /// simulator that reports none plans as a Mac, and the test skips.
        @MainActor
        func testANewV41ChatOnAPhoneIsOpenedAtThePhonesFloor() throws {
            try XCTSkipIf(
                StatedDeviceCeiling.runningProcessLimitBytes == nil,
                "this host enforces no process limit, so it plans with the Mac's terms")
            let app = AppModel.freshForTests(
                installedModels: [.deepseekV41Flash],
                device: DeviceProfile(
                    platform: .iOS, processMemoryBudgetBytes: 4_500_000_000,
                    hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                    processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
            app.defaults.model = .deepseekV41Flash

            let id = try XCTUnwrap(app.newConversation())
            let conversation = try XCTUnwrap(app.conversation(id))

            XCTAssertEqual(conversation.settings.model, .deepseekV41Flash)
            XCTAssertEqual(conversation.settings.memoryBudgetBytes, 1_900_000_000)
            XCTAssertEqual(
                conversation.settings.memoryBudgetBytes,
                DeepSeekV41ProductMemoryBudget.iOSProductPolicy.minimumBudgetBytes,
                "the chat is opened at the phone's floor, not the Mac's")

            // A chat that carries the phone's floor takes the fully gated
            // product path: the plan enforced, the 512/64 limits enforced, the
            // MLX cache at zero. `.stated` is the path the killed run took.
            XCTAssertEqual(
                DeepSeekV41ProductRuntimeProvider.runnerScale(
                    statedBudgetBytes: conversation.settings.memoryBudgetBytes),
                .product)

            // And the dial the chat opens onto says the same number out loud.
            let plan = try XCTUnwrap(app.budgetPlan(for: conversation))
            XCTAssertEqual(plan.budget(for: .floor), 1_900_000_000)
            XCTAssertEqual(MRFormat.bytesDecimal(plan.budget(for: .floor)), "1.90 GB")
            XCTAssertEqual(plan.profile.refusalThresholdBytes, 1_900_000_000)
            XCTAssertNil(plan.refusal)
            XCTAssertTrue(plan.isRunnable)
            // The preset is Balanced on every device; on this one Balanced is
            // the first stop, above three fifths of the ceiling, so the chat
            // starts at Floor (`AppModel.newChatPreset`).
            XCTAssertEqual(AppModel.defaultPreset(for: .deepseekV41Flash), .balanced)
            XCTAssertGreaterThan(plan.budget(for: .balanced), plan.balancedShareBytes)
        }
    #endif
}

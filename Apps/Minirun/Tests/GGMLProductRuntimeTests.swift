import Darwin
import Foundation
import MinirunRunners
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunApp
@testable import MinirunKit

/// App-level integration tests for published GSQ-RCO GGML product runtimes
/// (`Qwen4 35B-A3B (3-bit)` and `DeepSeek V4.1 Flash (2-bit)`):
/// 1. `ProductRuntimeProviders.all` registration, verified trust, zero-MLX capabilities.
/// 2. `acceptsArtifact` structural gate for valid and invalid indices.
/// 3. Fail-closed tokenizer loading without `runtimeAuthority` and rooted identity checks.
/// 4. `MemoryProfile.forGGML` and `BudgetPlan` exact agreement with `GGMLDialLadder`.
/// 5. `ModelPublisherIdentity.resolve`, `CatalogFixtures`, and `AppModel` ladder wiring.
final class GGMLProductRuntimeTests: XCTestCase {

    // MARK: - 1. Product Registry & Capabilities

    func testProductRuntimeProvidersRegisterBothGSQRCOModels() throws {
        #if arch(arm64)
            let registry = ModelRuntimeRegistry.product
            let qwen4 = try XCTUnwrap(registry.runtime(for: .qwen4_35BA3B_GSQRCO))
            XCTAssertEqual(qwen4.trust, .verified)
            XCTAssertEqual(qwen4.capabilities.model, .qwen4_35BA3B_GSQRCO)
            XCTAssertEqual(qwen4.capabilities.layout, .qwen4GGMLContainer)
            XCTAssertEqual(qwen4.capabilities.minimumBudgetBytes, 2_300_000_000)
            XCTAssertFalse(qwen4.capabilities.requiresMLX)
            XCTAssertTrue(qwen4.capabilities.hasDraftHead)
            XCTAssertFalse(qwen4.capabilities.supportsKVQuantization)
            XCTAssertEqual(qwen4.capabilities.thinkingLevels, ["off", "low", "high", "xhigh"])
            XCTAssertEqual(
                qwen4.capabilities.thinkingMarkers,
                ThinkingMarkers(open: "<think>", close: "</think>"))

            let v41 = try XCTUnwrap(registry.runtime(for: .deepseekV41Flash_GSQRCO))
            XCTAssertEqual(v41.trust, .verified)
            XCTAssertEqual(v41.capabilities.model, .deepseekV41Flash_GSQRCO)
            XCTAssertEqual(v41.capabilities.layout, .v41FlashGGMLContainer)
            XCTAssertEqual(v41.capabilities.minimumBudgetBytes, 3_410_000_000)
            XCTAssertFalse(v41.capabilities.requiresMLX)
            XCTAssertFalse(v41.capabilities.hasDraftHead)
            XCTAssertFalse(v41.capabilities.supportsKVQuantization)
            XCTAssertEqual(v41.capabilities.thinkingLevels, [])
        #else
            XCTAssertNil(ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B_GSQRCO))
            XCTAssertNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash_GSQRCO))
        #endif
    }

    // MARK: - 2. Artifact Acceptance Gates

    func testQwen4GGMLAcceptsValidIndexAndRejectsMismatches() throws {
        #if arch(arm64)
            let runtime = try XCTUnwrap(
                ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B_GSQRCO))
            let valid = makeQwen4GGMLIndex()
            XCTAssertTrue(runtime.accepts(makeDiscovered(model: .qwen4_35BA3B_GSQRCO, index: valid)))

            // Reject v2 (MLX container)
            let wrongVersion = makeQwen4GGMLIndex(containerFormatVersion: 2)
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .qwen4_35BA3B_GSQRCO, index: wrongVersion)))

            // Reject wrong format
            let wrongFormat = makeQwen4GGMLIndex(format: "deepseek_v41_ggml_container")
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .qwen4_35BA3B_GSQRCO, index: wrongFormat)))

            // Reject wrong source repository
            let wrongRepo = makeQwen4GGMLIndex(sourceRepo: "Qwen/Qwen4-35B-A3B")
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .qwen4_35BA3B_GSQRCO, index: wrongRepo)))

            // Reject wrong source revision
            let wrongRevision = makeQwen4GGMLIndex(sourceRevision: String(repeating: "f", count: 40))
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .qwen4_35BA3B_GSQRCO, index: wrongRevision)))

            // Reject wrong tokenizer SHA-256
            let wrongTokHash = makeQwen4GGMLIndex(tokenizerSHA256: String(repeating: "0", count: 64))
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .qwen4_35BA3B_GSQRCO, index: wrongTokHash)))
        #else
            throw XCTSkip("arm64 product runtimes only")
        #endif
    }

    func testDeepSeekV41GGMLAcceptsValidIndexAndRejectsMismatches() throws {
        #if arch(arm64)
            let runtime = try XCTUnwrap(
                ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash_GSQRCO))
            let valid = makeV41GGMLIndex()
            XCTAssertTrue(
                runtime.accepts(makeDiscovered(model: .deepseekV41Flash_GSQRCO, index: valid)))

            // Reject wrong container format version
            let wrongVersion = makeV41GGMLIndex(containerFormatVersion: 1)
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .deepseekV41Flash_GSQRCO, index: wrongVersion)))

            // Reject wrong format
            let wrongFormat = makeV41GGMLIndex(format: "qwen4_moe_container")
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .deepseekV41Flash_GSQRCO, index: wrongFormat)))

            // Reject wrong source repo, the 4-bit containers' among them:
            // 1214's holds the same weights as this container.
            for source in [
                "deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            ] {
                XCTAssertFalse(
                    runtime.accepts(
                        makeDiscovered(
                            model: .deepseekV41Flash_GSQRCO,
                            index: makeV41GGMLIndex(sourceRepo: source))), source)
            }
            // And the 4-bit runtime rejects this one.
            let fourBit = try XCTUnwrap(
                ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash))
            XCTAssertFalse(fourBit.accepts(makeDiscovered(model: .deepseekV41Flash, index: valid)))

            // Reject wrong source revision
            let wrongRevision = makeV41GGMLIndex(sourceRevision: String(repeating: "e", count: 40))
            XCTAssertFalse(
                runtime.accepts(makeDiscovered(model: .deepseekV41Flash_GSQRCO, index: wrongRevision)))

            // Reject wrong tokenizer file name
            let wrongTokenizer = makeV41GGMLIndex(tokenizerFile: "tiktoken.model")
            XCTAssertFalse(
                runtime.accepts(
                    makeDiscovered(model: .deepseekV41Flash_GSQRCO, index: wrongTokenizer)))
        #else
            throw XCTSkip("arm64 product runtimes only")
        #endif
    }

    // MARK: - 3. Fail-Closed Tokenizers & Rooted Identity Verification

    func testBothGGMLProductTokenizersFailClosedWithoutRuntimeAuthority() {
        let bare = ArtifactReference(root: URL(fileURLWithPath: "/tmp/nonexistent-ggml-artifact"))

        XCTAssertThrowsError(
            try Qwen4GGMLProductTokenizer(artifact: bare, reasoningEffort: .off)
        ) { (error: Error) -> Void in
            XCTAssertTrue(
                String(describing: error).contains("verification authority"),
                "unexpected error: \(error)")
        }

        XCTAssertThrowsError(
            try DeepSeekV41GGMLProductTokenizer(artifact: bare)
        ) { (error: Error) -> Void in
            XCTAssertTrue(
                String(describing: error).contains("verification authority"),
                "unexpected error: \(error)")
        }
    }

    func testDeepSeekV41GGMLProductTokenizerVerifiesRootedIdentityAndContinuation() throws {
        let fixture = try makeSyntheticV41GGMLAuthority()
        defer { try? FileManager.default.removeItem(at: fixture.location) }

        let tokenizer = try DeepSeekV41GGMLProductTokenizer(artifact: fixture.reference)
        XCTAssertEqual(tokenizer.verifiedIdentity.model, .deepseekV41Flash_GSQRCO)
        XCTAssertEqual(
            tokenizer.verifiedIdentity.artifactRepository,
            DeepSeekV41GGMLProductArtifact.publicationRepository)
        XCTAssertEqual(
            tokenizer.verifiedIdentity.artifactRevision,
            DeepSeekV41GGMLProductArtifact.pinnedRevision)
        XCTAssertEqual(
            tokenizer.verifiedIdentity.sourceRepository,
            DeepSeekV41GGMLProductArtifact.sourceRepository)
        XCTAssertEqual(
            tokenizer.verifiedIdentity.sourceRevision,
            DeepSeekV41GGMLProductArtifact.sourceRevision)
        XCTAssertEqual(tokenizer.verifiedIdentity.sha256, fixture.tokenizerSHA256)
        XCTAssertTrue(tokenizer.appliesChatTemplate)

        // Multi-turn continuation matches full prompt token-for-token after EOS.
        let turn1 = try tokenizer.encode(turns: [PromptTurn(role: .user, text: "hi")])
        let fullTwoTurn = try tokenizer.encode(turns: [
            PromptTurn(role: .user, text: "hi"),
            PromptTurn(role: .assistant, text: "ok"),
            PromptTurn(role: .user, text: "next"),
        ])
        let assistantTokens = try fixture.vocabulary.encode("ok")
        let eos = try fixture.vocabulary.id(for: DeepSeekV41ChatControl.endOfSentence.rawValue)
        let continuation = try tokenizer.continuation(user: "next")
        XCTAssertEqual(turn1 + assistantTokens + [eos] + continuation, fullTwoTurn)

        // Decode stops before any DeepSeek V4.1 control token.
        let decoded = tokenizer.decode(tokenIDs: assistantTokens + [eos] + continuation)
        XCTAssertEqual(decoded, "ok")

        // Chat context builds deterministic history keys and continuation tokens.
        var conversation = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash_GSQRCO,
                memoryBudgetBytes: 4_000_000_000))
        conversation.append(Message(role: .user, text: "hi"))
        conversation.append(Message(role: .assistant, text: "ok"))
        conversation.append(Message(role: .user, text: "next"))
        let chat = try XCTUnwrap(
            DeepSeekV41GGMLProductRuntimeProvider.chatContext(
                for: conversation, tokenizer: tokenizer))
        XCTAssertEqual(chat.conversationID, conversation.id.uuidString)
        XCTAssertEqual(chat.continuationTokenIDs, continuation)
        XCTAssertEqual(chat.decodeAnswer(assistantTokens + [eos]), "ok")
        XCTAssertNotEqual(chat.historyKeyBeforeUser, chat.historyKeyThroughUser)
    }

    // MARK: - 4. MemoryProfile.forGGML & BudgetPlan Exact Agreement with GGMLDialLadder

    func testMemoryProfileForGGMLMatchesQwen4LadderExactly() throws {
        let policy = Qwen4GGMLMemoryPolicy(
            name: "Mac",
            deviceCeilingBytes: 64_000_000_000,
            physicalMemoryBytes: 64_000_000_000,
            processLimitBytes: nil,
            residencyCeilingBytes: 48_000_000_000,
            maximumBufferBytes: 32_000_000_000)
        let ladder = GGMLDialLadder(census: makeQwen4Census(), policy: policy)
        let plannedPositions = 4_096
        let dialProfile = GGMLDialProfile(ladder: ladder, plannedPositions: plannedPositions)
        let memory = MemoryProfile.forGGML(dialProfile)

        let expectedFloor = ladder.floorBytes(plannedPositions: plannedPositions)
        let expectedSnaps = ladder.snapPoints(
            plannedPositions: plannedPositions, includingExpertRungs: true)
        XCTAssertGreaterThan(expectedFloor, 0)
        XCTAssertEqual(memory.refusalThresholdBytes, expectedFloor)
        XCTAssertEqual(memory.layerCount, 40)
        XCTAssertEqual(
            memory.snapPoints(residencyCeilingBytes: 48_000_000_000),
            expectedSnaps.map { (point: GGMLDialSnapPoint) -> UInt64 in point.bytes })

        // Below floor is refused.
        let refused = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: memory,
            budgetBytes: expectedFloor - 1,
            maximumNewTokens: 4_096,
            deviceCeilingBytes: 64_000_000_000,
            residencyCeilingBytes: 48_000_000_000,
            readAheadDepth: 0)
        XCTAssertNotNil(refused.refusal)
        XCTAssertFalse(refused.isRunnable)
        XCTAssertNil(refused.ggmlPlan)
        XCTAssertTrue(refused.tiersAccountForBudget)

        // At every snap point: runnable, tiers sum to budget, saved bytes & context match ladder.
        for point in expectedSnaps {
            let plan = BudgetPlan(
                model: .qwen4_35BA3B_GSQRCO,
                modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
                profile: memory,
                budgetBytes: point.bytes,
                maximumNewTokens: 4_096,
                deviceCeilingBytes: 64_000_000_000,
                residencyCeilingBytes: 48_000_000_000,
                readAheadDepth: 0)
            XCTAssertNil(plan.refusal, "snap point \(point.label) should not be refused")
            XCTAssertTrue(plan.isRunnable)
            XCTAssertTrue(plan.tiersAccountForBudget)
            let summary = try XCTUnwrap(plan.ggmlPlan)
            XCTAssertEqual(plan.bytesSavedPerToken, summary.savedBytesPerToken)
            XCTAssertEqual(
                plan.conversationTokenCeiling,
                ladder.largestContext(budgetBytes: point.bytes))
        }

        // Presets are monotonic and runnable on 64 GB Mac.
        let atFloor = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: memory,
            budgetBytes: expectedFloor,
            maximumNewTokens: 4_096,
            deviceCeilingBytes: 64_000_000_000,
            residencyCeilingBytes: 48_000_000_000,
            readAheadDepth: 0)
        let minPreset = atFloor.budget(for: .floor)
        let balancedPreset = atFloor.budget(for: .balanced)
        let maxPreset = atFloor.budget(for: .generous)
        XCTAssertEqual(minPreset, expectedFloor)
        XCTAssertGreaterThanOrEqual(balancedPreset, minPreset)
        XCTAssertLessThanOrEqual(balancedPreset, maxPreset)
        XCTAssertEqual(maxPreset, 64_000_000_000)
        XCTAssertEqual(atFloor.residentUnitsLabel, "All 40 layers")
        XCTAssertNotNil(atFloor.nextPinSentence)
    }

    func testMemoryProfileForGGMLMatchesDeepSeekV41LadderExactly() throws {
        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "Mac",
            deviceCeilingBytes: 64_000_000_000,
            physicalMemoryBytes: 64_000_000_000,
            processLimitBytes: nil,
            residencyCeilingBytes: 48_000_000_000,
            maximumBufferBytes: 32_000_000_000)
        let ladder = GGMLDialLadder(census: makeV41Census(), policy: policy)
        let plannedPositions = 4_096
        let dialProfile = GGMLDialProfile(ladder: ladder, plannedPositions: plannedPositions)
        let memory = MemoryProfile.forGGML(dialProfile)

        let expectedFloor = ladder.floorBytes(plannedPositions: plannedPositions)
        let expectedSnaps = ladder.snapPoints(
            plannedPositions: plannedPositions, includingExpertRungs: true)
        XCTAssertEqual(memory.refusalThresholdBytes, expectedFloor)
        XCTAssertEqual(memory.layerCount, 40)
        XCTAssertEqual(
            memory.snapPoints(residencyCeilingBytes: 48_000_000_000),
            expectedSnaps.map { (point: GGMLDialSnapPoint) -> UInt64 in point.bytes })

        // Floor streams dense weights and head (Rung 4), so Kept in memory is "Nothing".
        let floorPlan = BudgetPlan(
            model: .deepseekV41Flash_GSQRCO,
            modelName: "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)",
            profile: memory,
            budgetBytes: expectedFloor,
            maximumNewTokens: 4_096,
            deviceCeilingBytes: 64_000_000_000,
            residencyCeilingBytes: 48_000_000_000,
            readAheadDepth: 0)
        XCTAssertTrue(floorPlan.isRunnable)
        XCTAssertTrue(floorPlan.tiersAccountForBudget)
        XCTAssertEqual(floorPlan.residentUnitsLabel, "Nothing")
        XCTAssertEqual(floorPlan.pinnedLayerCount, 0)
        XCTAssertFalse(floorPlan.pinsOutputHead)

        // Balanced spends 3/5 of 64 GB (38.4 GB) on deterministic layers, output head, and SLRU experts.
        let balanced = floorPlan.budget(for: .balanced)
        XCTAssertEqual(balanced, floorPlan.balancedShareBytes)
        let balancedPlan = floorPlan.with(budgetBytes: balanced)
        XCTAssertTrue(balancedPlan.isRunnable)
        XCTAssertTrue(balancedPlan.tiersAccountForBudget)
        XCTAssertEqual(balancedPlan.pinnedLayerCount, 40)
        XCTAssertTrue(balancedPlan.pinsOutputHead)
        XCTAssertGreaterThan(balancedPlan.ggmlHeldExpertsPerLayer, 6)
        XCTAssertTrue(
            balancedPlan.residentUnitsLabel.hasPrefix("All 40 layers and ")
                && balancedPlan.residentUnitsLabel.hasSuffix(" percent of experts"),
            "unexpected label: \(balancedPlan.residentUnitsLabel)")
    }

    /// A1: Product fitness enforces the published GSQ-RCO minimum budgets
    /// (`2.30 GB` for Qwen4 3-bit, `3.41 GB` for DeepSeek V4.1 2-bit), never
    /// the raw 256 MiB non-weight GPU reserve.
    @MainActor
    func testEffectiveProductFitnessEnforcesPublishedGSQRCOFloors() throws {
        #if arch(arm64)
            let entries = [CatalogFixtures.qwen4GSQRCO, CatalogFixtures.deepseekV41FlashGSQRCO]
            let snapshot = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: entries.map(\.descriptor))

            let model3GB = AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                runtimes: .product,
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false,
                downloadServices: .preview(entries: entries),
                device: DeviceProfile(
                    platform: .iOS,
                    processMemoryBudgetBytes: 3_000_000_000,
                    hasMLXGPU: true,
                    hasIncreasedMemoryLimitEntitlement: true),
                seedRecordedRuns: false,
                startDiscovery: false)

            let v41On3GB = model3GB.effectiveProductFitness(
                for: CatalogFixtures.deepseekV41FlashGSQRCO)
            XCTAssertEqual(v41On3GB.verdict, .refused)
            XCTAssertEqual(v41On3GB.headroomBytes, -410_000_000)
            XCTAssertEqual(
                ModelRowLine.limit(v41On3GB, minimumBytes: 3_410_000_000),
                "needs \(MRFormat.size(3_410_000_000)) of memory")

            let qwen4On3GB = model3GB.effectiveProductFitness(for: CatalogFixtures.qwen4GSQRCO)
            XCTAssertEqual(qwen4On3GB.verdict, .runnable)

            let model2GB = AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                runtimes: .product,
                store: .ephemeral(),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                persistsDefaults: false,
                downloadServices: .preview(entries: entries),
                device: DeviceProfile(
                    platform: .iOS,
                    processMemoryBudgetBytes: 2_000_000_000,
                    hasMLXGPU: true,
                    hasIncreasedMemoryLimitEntitlement: true),
                seedRecordedRuns: false,
                startDiscovery: false)

            let qwen4On2GB = model2GB.effectiveProductFitness(for: CatalogFixtures.qwen4GSQRCO)
            XCTAssertEqual(qwen4On2GB.verdict, .refused)
            XCTAssertEqual(qwen4On2GB.headroomBytes, -300_000_000)
            XCTAssertEqual(
                ModelRowLine.limit(qwen4On2GB, minimumBytes: 2_300_000_000),
                "needs \(MRFormat.size(2_300_000_000)) of memory")
        #else
            throw XCTSkip("arm64 product runtimes only")
        #endif
    }

    /// A2: On DeepSeek V4.1 GSQ-RCO Rung 4 budgets above floor where dense
    /// layers still stream (`pinnedLayerCount == 0`) while extra routed-expert
    /// slabs are kept (`ggmlHeldExpertsPerLayer > 0`), `residentUnitsLabel`
    /// never emits `"0 of 40 layers"` and instead states the expert percentage.
    func testDeepSeekV41Rung4ResidentUnitsLabelNeverSaysZeroLayers() throws {
        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "Mac",
            deviceCeilingBytes: 64_000_000_000,
            physicalMemoryBytes: 64_000_000_000,
            processLimitBytes: nil,
            residencyCeilingBytes: 48_000_000_000,
            maximumBufferBytes: 32_000_000_000)
        let ladder = GGMLDialLadder(census: makeV41Census(), policy: policy)
        let dialProfile = GGMLDialProfile(ladder: ladder, plannedPositions: 4_096)
        let memory = MemoryProfile.forGGML(dialProfile)

        let rung4Expanded = BudgetPlan(
            model: .deepseekV41Flash_GSQRCO,
            modelName: "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)",
            profile: memory,
            budgetBytes: 5_000_000_000,
            maximumNewTokens: 4_096,
            deviceCeilingBytes: 64_000_000_000,
            residencyCeilingBytes: 48_000_000_000,
            readAheadDepth: 0)
        XCTAssertTrue(rung4Expanded.isRunnable)
        XCTAssertEqual(rung4Expanded.pinnedLayerCount, 0)
        XCTAssertFalse(rung4Expanded.pinsOutputHead)
        XCTAssertGreaterThan(rung4Expanded.ggmlHeldExpertsPerLayer, 0)
        XCTAssertFalse(
            rung4Expanded.residentUnitsLabel.contains("0 of"),
            "unexpected label: \(rung4Expanded.residentUnitsLabel)")
        XCTAssertTrue(
            rung4Expanded.residentUnitsLabel.hasSuffix("percent of experts"),
            "unexpected label: \(rung4Expanded.residentUnitsLabel)")
    }

    /// A3: When `GGMLDialLadder.planSummary` returns nil (for example because
    /// the GPU residency ceiling sits below the model's floor), `BudgetPlan`
    /// synthesizes an explicit refusal so Send is never silently disabled.
    func testGGMLPlanNilAlwaysProducesExplicitRefusal() throws {
        let basePolicy = Qwen4GGMLMemoryPolicy(
            name: "TightGPU",
            deviceCeilingBytes: 16_000_000_000,
            physicalMemoryBytes: 16_000_000_000,
            processLimitBytes: nil,
            residencyCeilingBytes: 1_000_000_000,
            maximumBufferBytes: 32_000_000_000)
        let ladder = GGMLDialLadder(
            census: makeQwen4Census(), policy: basePolicy, residencyCeilingBytes: 1_000_000_000)
        let dialProfile = GGMLDialProfile(ladder: ladder, plannedPositions: 4_096)
        let memory = MemoryProfile.forGGML(dialProfile)
        XCTAssertGreaterThan(dialProfile.floorBytes, 1_000_000_000)

        let plan = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: memory,
            budgetBytes: dialProfile.floorBytes,
            maximumNewTokens: 4_096,
            deviceCeilingBytes: 16_000_000_000,
            residencyCeilingBytes: 1_000_000_000,
            readAheadDepth: 0)
        XCTAssertNil(plan.ggmlPlan)
        XCTAssertFalse(plan.isRunnable)
        XCTAssertEqual(
            plan.refusal,
            .aboveDeviceCeiling(ceiling: 1_000_000_000, stated: dialProfile.floorBytes))
        XCTAssertTrue(plan.deviceCannotHostModel)
        XCTAssertTrue(plan.tiersAccountForBudget)
    }

    // MARK: - 5. Publisher Identity, Fixtures & AppModel Wiring

    func testPublisherIdentityAndCatalogFixturesMatchBundledCatalog() throws {
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .qwen4_35BA3B_GSQRCO, displayName: "other", repositoryID: nil),
            .qwen)
        XCTAssertEqual(
            ModelPublisherIdentity.resolve(
                modelID: .deepseekV41Flash_GSQRCO, displayName: "other", repositoryID: nil),
            .deepSeek)

        let bundledQwen4 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_GSQRCO))
        XCTAssertEqual(CatalogFixtures.qwen4GSQRCO.descriptor, bundledQwen4)
        XCTAssertEqual(CatalogFixtures.qwen4GSQRCO.memory.refusalThresholdBytes, 2_300_000_000)

        let bundledV41 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash_GSQRCO))
        XCTAssertEqual(CatalogFixtures.deepseekV41FlashGSQRCO.descriptor, bundledV41)
        XCTAssertEqual(
            CatalogFixtures.deepseekV41FlashGSQRCO.memory.refusalThresholdBytes, 3_410_000_000)
    }

    @MainActor
    func testAppModelWiresGGMLLadderIntoBudgetPlanAndReplyCeiling() throws {
        let app = AppModel.preview()
        let policy = Qwen4GGMLMemoryPolicy(
            name: "Mac",
            deviceCeilingBytes: 64_000_000_000,
            physicalMemoryBytes: 64_000_000_000,
            processLimitBytes: nil,
            residencyCeilingBytes: 48_000_000_000,
            maximumBufferBytes: 32_000_000_000)
        let ladder = GGMLDialLadder(census: makeQwen4Census(), policy: policy)
        app.previewGGMLLadder(ladder, for: .qwen4_35BA3B_GSQRCO)

        let defaultPlan = try XCTUnwrap(app.defaultBudgetPlan(for: .qwen4_35BA3B_GSQRCO))
        XCTAssertNotNil(defaultPlan.profile.ggml)
        XCTAssertTrue(defaultPlan.isRunnable)
        XCTAssertTrue(defaultPlan.tiersAccountForBudget)

        let conversation = Conversation(
            settings: ConversationSettings(
                model: .qwen4_35BA3B_GSQRCO,
                memoryBudgetBytes: defaultPlan.budgetBytes,
                maximumNewTokens: 4_096))
        let chatPlan = try XCTUnwrap(app.budgetPlan(for: conversation))
        XCTAssertEqual(chatPlan.ggmlPlan, defaultPlan.ggmlPlan)

        let ceiling = app.responseTokenCeiling(for: conversation)
        let expectedCeiling = ladder.replyCeiling(
            budgetBytes: defaultPlan.budgetBytes, promptTokens: 1)
        XCTAssertEqual(ceiling, min(Qwen4GGMLDecodeRunner.modelPositionLimit - 1, expectedCeiling))
    }

    // MARK: - Helpers

    private func makeDiscovered(model: ModelID, index: ArtifactIndexIdentity) -> DiscoveredArtifact {
        DiscoveredArtifact(
            rootPath: "/Volumes/Test/\(model.rawValue)",
            locationPath: "/Volumes/Test",
            index: index,
            model: model,
            displayName: model.rawValue,
            bytesOnDisk: 1024,
            fileCount: 93,
            expectedFileCount: 93,
            expectedBytes: 1024,
            verification: .fullyVerified,
            verifiedAt: Date(),
            scannedAt: Date())
    }

    private func makeQwen4GGMLIndex(
        format: String = Qwen4GGMLProductArtifact.format,
        containerFormatVersion: Int = Qwen4GGMLProductArtifact.containerFormatVersion,
        sourceRepo: String = Qwen4GGMLProductArtifact.sourceRepository,
        sourceRevision: String = Qwen4GGMLProductArtifact.sourceRevision,
        tokenizerSHA256: String = Qwen4Tokenizer.tiktokenModelSHA256
    ) -> ArtifactIndexIdentity {
        ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: sourceRepo, revision: sourceRevision)],
            format: format,
            relationship: Qwen4GGMLProductArtifact.relationship,
            declaredFileCount: 85,
            declaredBytes: 37_460_971_520,
            tokenizer: ArtifactTokenizerIdentity(
                file: Qwen4GGMLProductArtifact.tokenizerFile,
                bytes: UInt64(Qwen4Tokenizer.tiktokenModelBytes),
                sha256: tokenizerSHA256,
                sourceRepo: sourceRepo,
                sourceRevision: sourceRevision,
                license: Qwen4GGMLProductArtifact.licenseFile),
            configuration: ArtifactConfigurationIdentity(
                file: Qwen4GGMLProductArtifact.configurationFile,
                bytes: 2_048,
                sha256: String(repeating: "a", count: 64),
                sourceRepo: sourceRepo,
                sourceRevision: sourceRevision),
            topLevelKeys: ["files", "format", "format_version", "metadata_files", "source"],
            containerFormatVersion: containerFormatVersion)
    }

    private func makeV41GGMLIndex(
        format: String = DeepSeekV41GGMLProductArtifact.format,
        containerFormatVersion: Int = DeepSeekV41GGMLProductArtifact.containerFormatVersion,
        sourceRepo: String = DeepSeekV41GGMLProductArtifact.sourceRepository,
        sourceRevision: String = DeepSeekV41GGMLProductArtifact.sourceRevision,
        tokenizerFile: String = DeepSeekV41GGMLProductArtifact.tokenizerFile
    ) -> ArtifactIndexIdentity {
        ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: sourceRepo, revision: sourceRevision)],
            format: format,
            relationship: DeepSeekV41GGMLProductArtifact.relationship,
            declaredFileCount: 85,
            declaredBytes: 233_431_220_224,
            tokenizer: ArtifactTokenizerIdentity(
                file: tokenizerFile,
                bytes: 4_765_701,
                sha256: String(repeating: "b", count: 64),
                sourceRepo: sourceRepo,
                sourceRevision: sourceRevision,
                license: DeepSeekV41GGMLProductArtifact.licenseFile),
            configuration: ArtifactConfigurationIdentity(
                file: DeepSeekV41GGMLProductArtifact.configurationFile,
                bytes: 1_024,
                sha256: String(repeating: "c", count: 64),
                sourceRepo: sourceRepo,
                sourceRevision: sourceRevision),
            topLevelKeys: ["files", "format", "format_version", "metadata_files", "source"],
            containerFormatVersion: containerFormatVersion)
    }

    private struct SyntheticV41Fixture {
        let location: URL
        let reference: ArtifactReference
        let vocabulary: DeepSeekV4Vocabulary
        let tokenizerSHA256: String
    }

    private func makeSyntheticV41GGMLAuthority() throws -> SyntheticV41Fixture {
        let location = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-v41-ggml-tok-\(UUID().uuidString)", isDirectory: true)
        let containerDir = location.appendingPathComponent("v41-gsq", isDirectory: true)
        try FileManager.default.createDirectory(at: containerDir, withIntermediateDirectories: true)

        let tokenizerData = try JSONSerialization.data(
            withJSONObject: makeV41TokenizerObject(), options: [.sortedKeys])
        let vocabulary = try DeepSeekV4Vocabulary(data: tokenizerData)
        let bosID = try vocabulary.id(for: DeepSeekV41ChatControl.beginningOfSentence.rawValue)
        let eosID = try vocabulary.id(for: DeepSeekV41ChatControl.endOfSentence.rawValue)

        let configObj: [String: Any] = [
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "dtype": "bfloat16",
            "bos_token_id": bosID,
            "eos_token_id": eosID,
            "pad_token_id": 2,
            "quantization_config": [
                "quant_method": "gguf",
                "layout": "gguf",
                "file_type": 31,
                "quantization_version": 2,
                "quantized_by": "UnitTest",
            ],
            "text_config": [
                "model_type": "deepseek_v41_text",
                "vocab_size": vocabulary.vocabularySize,
                "hidden_size": 256,
                "moe_intermediate_size": 256,
                "num_hidden_layers": 15,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 256,
                "o_lora_rank": 256,
                "o_groups": 2,
                "hidden_act": "silu",
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "attention_bias": false,
                "attention_dropout": 0.0,
                "use_cache": true,
                "tie_word_embeddings": false,
                "max_position_embeddings": 4096,
                "rope_theta": 10_000.0,
                "rope_scaling": [
                    "rope_type": "yarn",
                    "factor": 16.0,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "original_max_position_embeddings": 2048,
                ],
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "scoring_func": "sqrtsoftplus",
                "topk_method": "noaux_tc",
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": 128,
                "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
                "compress_rope_theta": 160_000.0,
                "kv_source_layer_ids": [2, 14],
                "index_source_layer_ids": [2, 8, 14],
                "index_n_heads": 2,
                "index_head_dim": 32,
                "index_topk": 64,
                "candidate_source_layer_id": 14,
                "candidate_topk_blocks": 32,
                "candidate_block_size": 8,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "engram_layer_ids": [1, 14],
                "engram_num_embeddings": [61, 67],
                "engram_max_ngram_size": 3,
                "engram_n_heads": 2,
                "engram_head_dim": 256,
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": 191,
                "num_nextn_predict_layers": 0,
            ],
        ]
        let configData = try JSONSerialization.data(
            withJSONObject: configObj, options: [.sortedKeys])
        let manifestData = Data("{\"format\":\"deepseek_v41_ggml_container\",\"format_version\":2}".utf8)
        let engramMapData = Data("{\"version\":1}".utf8)
        let licenseData = Data("MIT License\n".utf8)

        let layerDir = containerDir.appendingPathComponent("layer00", isDirectory: true)
        try FileManager.default.createDirectory(at: layerDir, withIntermediateDirectories: true)
        let payloadData = Data([0x42])
        let payloadURL = layerDir.appendingPathComponent("layer00-experts.expb")
        try payloadData.write(to: payloadURL)

        let configURL = containerDir.appendingPathComponent("config.json")
        let manifestURL = containerDir.appendingPathComponent("manifest.json")
        let tokenizerURL = containerDir.appendingPathComponent("tokenizer.json")
        let engramMapURL = containerDir.appendingPathComponent("engram-token-map.json")
        let licenseURL = containerDir.appendingPathComponent("LICENSE")

        try configData.write(to: configURL)
        try manifestData.write(to: manifestURL)
        try tokenizerData.write(to: tokenizerURL)
        try engramMapData.write(to: engramMapURL)
        try licenseData.write(to: licenseURL)

        let configSHA = FileDigestComputer.sha256(of: configData)
        let tokSHA = FileDigestComputer.sha256(of: tokenizerData)

        let index = ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [
                ArtifactSourceRepo(
                    repoID: DeepSeekV41GGMLProductArtifact.sourceRepository,
                    revision: DeepSeekV41GGMLProductArtifact.sourceRevision)
            ],
            format: DeepSeekV41GGMLProductArtifact.format,
            relationship: DeepSeekV41GGMLProductArtifact.relationship,
            declaredFileCount: 1,
            declaredBytes: UInt64(payloadData.count),
            tokenizer: ArtifactTokenizerIdentity(
                file: DeepSeekV41GGMLProductArtifact.tokenizerFile,
                bytes: UInt64(tokenizerData.count),
                sha256: tokSHA,
                sourceRepo: DeepSeekV41GGMLProductArtifact.sourceRepository,
                sourceRevision: DeepSeekV41GGMLProductArtifact.sourceRevision,
                license: DeepSeekV41GGMLProductArtifact.licenseFile),
            configuration: ArtifactConfigurationIdentity(
                file: DeepSeekV41GGMLProductArtifact.configurationFile,
                bytes: UInt64(configData.count),
                sha256: configSHA,
                sourceRepo: DeepSeekV41GGMLProductArtifact.sourceRepository,
                sourceRevision: DeepSeekV41GGMLProductArtifact.sourceRevision),
            topLevelKeys: ["files", "format", "format_version", "metadata_files", "source"],
            containerFormatVersion: DeepSeekV41GGMLProductArtifact.containerFormatVersion)

        let root = try ArtifactVerificationRoot.open(
            relativeComponents: ["v41-gsq"], beneath: location)
        let verifiedFiles = try [
            makeVerifiedFile(path: "layer00/layer00-experts.expb", url: payloadURL, isPayload: true),
            makeVerifiedFile(path: "config.json", url: configURL, isPayload: false),
            makeVerifiedFile(path: "manifest.json", url: manifestURL, isPayload: false),
            makeVerifiedFile(path: "tokenizer.json", url: tokenizerURL, isPayload: false),
            makeVerifiedFile(path: "engram-token-map.json", url: engramMapURL, isPayload: false),
            makeVerifiedFile(path: "LICENSE", url: licenseURL, isPayload: false),
        ].sorted { (lhs: ArtifactVerifiedFile, rhs: ArtifactVerifiedFile) -> Bool in
            lhs.path < rhs.path
        }
        let repoFiles = verifiedFiles.map { (file: ArtifactVerifiedFile) -> RepoFile in
            RepoFile(
                path: file.path, sizeBytes: file.expectedSizeBytes,
                digest: file.digest, isPayload: file.isPayload)
        }
        let plan = ArtifactDigestPlanIdentity.compute(repoFiles)
        let payloadTotal = verifiedFiles
            .filter { (file: ArtifactVerifiedFile) -> Bool in file.isPayload }
            .reduce(UInt64(0)) { (acc: UInt64, file: ArtifactVerifiedFile) -> UInt64 in
                acc + file.expectedSizeBytes
            }
        let metadataTotal = verifiedFiles
            .filter { (file: ArtifactVerifiedFile) -> Bool in !file.isPayload }
            .reduce(UInt64(0)) { (acc: UInt64, file: ArtifactVerifiedFile) -> UInt64 in
                acc + file.expectedSizeBytes
            }
        let evidence = ArtifactVerificationEvidence(
            model: .deepseekV41Flash_GSQRCO,
            repository: DeepSeekV41GGMLProductArtifact.pinnedPublication,
            treeIdentity: plan,
            completenessAuthorityIdentity: plan,
            selectedPlanIdentity: plan,
            treeFileCount: verifiedFiles.count,
            treePayloadFileCount: 1,
            treeMetadataFileCount: verifiedFiles.count - 1,
            treeBytes: payloadTotal + metadataTotal,
            treePayloadBytes: payloadTotal,
            treeMetadataBytes: metadataTotal,
            selectedBytes: payloadTotal + metadataTotal,
            index: index,
            root: root.artifactIdentity,
            files: verifiedFiles)
        let authority = try ArtifactRuntimeAuthority(root: root, evidence: evidence)
        return SyntheticV41Fixture(
            location: location,
            reference: ArtifactReference(root: containerDir, runtimeAuthority: authority),
            vocabulary: vocabulary,
            tokenizerSHA256: tokSHA)
    }

    private func makeVerifiedFile(
        path: String, url: URL, isPayload: Bool
    ) throws -> ArtifactVerifiedFile {
        let fd = Darwin.open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { throw POSIXError(.EIO) }
        defer { _ = Darwin.close(fd) }
        let identity = try ArtifactFilesystemEvidence.identity(
            of: fd, path: path, expectedDirectory: false)
        let digest = try FileDigestComputer.sha256(ofFileAt: url)
        return ArtifactVerifiedFile(
            path: path,
            expectedSizeBytes: identity.sizeBytes,
            digest: .sha256(hex: digest),
            isPayload: isPayload,
            filesystem: identity)
    }

    private func makeV41TokenizerObject() -> [String: Any] {
        var direct = Array(33...126) + Array(161...172) + Array(174...255)
        var codepoints = direct
        var extra = 0
        for byte in 0...255 where !direct.contains(byte) {
            direct.append(byte)
            codepoints.append(256 + extra)
            extra += 1
        }
        var alphabet = Array(repeating: Unicode.Scalar(0)!, count: 256)
        for (byte, codepoint) in zip(direct, codepoints) {
            alphabet[byte] = Unicode.Scalar(codepoint)!
        }
        var vocab: [String: Int] = [:]
        for byte in 0..<256 { vocab[String(alphabet[byte])] = byte }

        let controls = DeepSeekV41ChatControl.allCases
        let added = controls.enumerated().map { (offset: Int, control: DeepSeekV41ChatControl) -> [String: Any] in
            [
                "id": 256 + offset,
                "content": control.rawValue,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": true,
                "special": false,
            ]
        }
        func split(_ regex: String) -> [String: Any] {
            [
                "type": "Split", "pattern": ["Regex": regex],
                "behavior": "Isolated", "invert": false,
            ]
        }
        return [
            "version": "1.0",
            "truncation": NSNull(),
            "padding": NSNull(),
            "added_tokens": added,
            "normalizer": ["type": "Sequence", "normalizers": []],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    split(#"\p{N}{1,3}"#),
                    split(#"[一-龥぀-ゟ゠-ヿ]+"#),
                    split(
                        ##"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##
                    ),
                    [
                        "type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": false,
                    ],
                ],
            ],
            "post_processor": [
                "type": "ByteLevel", "add_prefix_space": true,
                "trim_offsets": false, "use_regex": true,
            ],
            "decoder": [
                "type": "ByteLevel", "add_prefix_space": true,
                "trim_offsets": true, "use_regex": true,
            ],
            "model": [
                "type": "BPE", "dropout": NSNull(), "unk_token": NSNull(),
                "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "byte_fallback": false,
                "vocab": vocab, "merges": [],
            ],
        ]
    }

    private func makeQwen4Census() -> Qwen4GGMLMemoryCensus {
        var strides = Array(repeating: UInt64(1_179_648), count: 40)
        strides.append(1_769_472)
        return Qwen4GGMLMemoryCensus(
            numberOfLayers: 40,
            gdnLayerCount: 30,
            qsaLayerCount: 10,
            hiddenSize: 2_048,
            vocabularySize: 248_320,
            maximumPositionCount: 1_048_576,
            hyperConnectionCount: 4,
            hyperConnectionLowRank: 256,
            linearKeyHeadCount: 16,
            linearValueHeadCount: 32,
            linearKeyHeadDimension: 128,
            linearValueHeadDimension: 128,
            linearConvolutionKernel: 4,
            attentionHeadCount: 16,
            keyValueHeadCount: 2,
            attentionHeadDimension: 256,
            rotaryDimension: 64,
            indexerHeadCount: 4,
            indexerHeadDimension: 128,
            indexerCompressRatio: 16,
            routedExpertCount: 256,
            expertsPerToken: 8,
            expertIntermediateSize: 512,
            sharedExpertIntermediateSize: 512,
            pleEmbedDimension: 2_048,
            pleConvolutionKernel: 4,
            ngramSize: 3,
            ngramHeadCount: 16,
            layerDenseStreamBytes: 1_490_000_000,
            maxDenseStreamBufferBytes: 76_218_368,
            finalMixerBytes: 8_421_376,
            headBufferBytes: 417_177_600,
            headRowBytes: 1_680,
            embeddingRowBytes: 4_096,
            engramPageBytes: 4_096,
            engramFileBytes: 21_845_839_872,
            expertBundleStridesByLayer: strides,
            hasPLE: true,
            hasMTP: true,
            mtpDenseStreamBytes: 45_088_768)
    }

    private func makeV41Census() -> DeepSeekV41GGMLMemoryCensus {
        var layerStreams = Array(repeating: UInt64(122_896_384), count: 40)
        layerStreams[1] = 231_112_704
        layerStreams[2] = 144_359_424
        layerStreams[8] = 144_359_424
        layerStreams[14] = 252_575_744
        layerStreams[20] = 139_116_544
        let layerTotal = layerStreams.reduce(UInt64(0)) { (acc: UInt64, val: UInt64) -> UInt64 in
            acc + val
        }
        return DeepSeekV41GGMLMemoryCensus(
            numberOfLayers: 40,
            hiddenSize: 5_120,
            vocabularySize: 129_280,
            maximumPositionCount: 1_048_576,
            hyperConnectionMultiplicity: 4,
            numberOfAttentionHeads: 64,
            attentionHeadDimension: 512,
            ropeHeadDimension: 128,
            queryLowRank: 1_536,
            outputGroups: 8,
            outputLowRank: 1_024,
            slidingWindow: 128,
            kvSourceRatios: [2, 2, 2, 1],
            indexSourceRatios: [2, 2, 2, 1, 1, 1, 1, 1],
            indexHeadCount: 16,
            indexHeadDimension: 128,
            indexTopK: 2_048,
            routedExpertCount: 384,
            expertsPerToken: 6,
            expertIntermediateSize: 2_304,
            engramLayerCount: 2,
            engramMaximumNGramSize: 4,
            engramHeadCount: 8,
            engramHeadDimension: 256,
            layerDenseStreamBytes: layerTotal,
            maxLayerDenseStreamBytes: layerStreams.max() ?? 0,
            globalNormStreamBytes: 32_768,
            headBufferBytes: 455_065_600,
            headRowBytes: 3_520,
            embeddingRowBytes: 3_520,
            engramPageBytes: 4_096,
            engramFileBytes: 112_352_346_112,
            expertBundleStridesByLayer: Array(repeating: UInt64(7_481_344), count: 40))
    }
}

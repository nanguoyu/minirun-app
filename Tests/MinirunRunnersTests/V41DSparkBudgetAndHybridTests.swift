import Darwin
import Foundation
@testable import MinirunKit
@testable import ModelAdapters
@testable import StorageCore
import XCTest

@testable import MinirunRunners

/// Unit and integration tests for Stage 2B (`v41-full-residency-dspark-mtp`)
/// memory budget pricing, surplus gating, eviction-first order before Wave 3C-1
/// backbone slab shedding, and hybrid `SAMDrafter` (`defaultHybridMinMatchLength = 5`)
/// -> `DSpark` -> `verify` wiring in `DeepSeekV41RunEngine`.
final class V41DSparkBudgetAndHybridTests: XCTestCase {

    // MARK: - 1. Published V4.1 DSpark Pricing & Surplus / Streamed Negative Guards

    func testPublishedDSparkMemoryBreakdownAndSurplusGuards() throws {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()

        let clean = DeepSeekV41ProductMemoryBudget.dsparkMemoryBreakdown(
            config: config, mapsCleanDenseWeights: true)
        let anon = DeepSeekV41ProductMemoryBudget.dsparkMemoryBreakdown(
            config: config, mapsCleanDenseWeights: false)

        // Sanity bounds against published `staged-sizes.tsv` (~7.96 GB gross, ~7.40 GB dirty w/ mmap).
        let grossWeights = clean.densePackedBytes + clean.denseExpandedScaleBytes
            + clean.plainTensorBytes + clean.routedExpertSlabBytes
        let cleanChargedWeights = clean.chargedTotalBytes
            - (clean.windowKVBytes + clean.scratchBytes + clean.runtimeAllowanceBytes)
        let anonChargedWeights = anon.chargedTotalBytes
            - (anon.windowKVBytes + anon.scratchBytes + anon.runtimeAllowanceBytes)
        XCTAssertGreaterThan(grossWeights, 7_500_000_000)
        XCTAssertLessThan(grossWeights, 8_500_000_000)
        XCTAssertLessThan(
            cleanChargedWeights, grossWeights,
            "clean mmap must price FP8/plain dense draft weights at 0 dirty bytes while keeping MXFP4 dirty")
        XCTAssertEqual(
            anonChargedWeights, grossWeights,
            "anonymous (non-mmap) mode must charge full gross draft weight bytes")
        XCTAssertEqual(
            clean.windowKVBytes, DeepSeekV41NativeDSpark.windowKVBytes(config: config))
        XCTAssertEqual(
            clean.scratchBytes, DeepSeekV41NativeDSpark.scratchBytes(config: config))
        XCTAssertEqual(
            clean.runtimeAllowanceBytes, DeepSeekV41NativeDSpark.runtimeAllowanceBytes)
        XCTAssertEqual(
            clean.chargedTotalBytes,
            DeepSeekV41ProductMemoryBudget.dsparkResidentBytes(
                config: config, mapsCleanDenseWeights: true))
        XCTAssertEqual(
            clean.grossTotalBytes,
            DeepSeekV41ProductMemoryBudget.dsparkGrossResidentBytes(config: config))

        // Construct synthetic census & per-layer slab layouts for the 40-layer 384-expert published geometry.
        let (census, layouts) = try Self.syntheticPublishedCensusAndLayouts(config: config)
        let totalExperts = config.routedExpertCount // 384
        let promptTokens = 128
        let newTokens = 256
        let mlxCache: UInt64 = 128 << 20
        let retainedHost: UInt64 = 64 << 20

        // Compute exact backbone dirty baseline at `W = 384` so we can test exact boundary!
        let fullSlabBytes = layouts.reduce(UInt64(0)) { $0 &+ $1.reservedBytes(width: totalExperts) }
        let priced = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: .max,
            config: config,
            promptTokenCount: promptTokens,
            maximumNewTokens: newTokens,
            expertPoolBytes: fullSlabBytes,
            mlxCacheBytes: mlxCache,
            pinnedDeterministicBytes: 0,
            retainedHostBytes: retainedHost,
            policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy,
            gatherStacksOperands: false)
        let baseFloor = try XCTUnwrap(
            DeepSeekV41MemoryDialInputs.floor(
                pricing: priced, policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy))
        let pricedFloor = try XCTUnwrap(baseFloor.pricedForPinnedLayers(config.numberOfLayers))
        let backboneDirty = pricedFloor.totalBytes
            + census.chargedDeterministicLayerResidentBytes
            + census.globals.headResidentBytes
        let backboneGross = pricedFloor.totalBytes
            + census.layerResidentBytes.reduce(0, +)
            + census.globals.headResidentBytes

        let requiredSurplus = Swift.max(
            DeepSeekV41ProductMemoryBudget.dsparkMinimumSurplusBytes,
            clean.chargedTotalBytes)
        XCTAssertEqual(requiredSurplus, 10_000_000_000, "10 GB floor dominates ~7.4 GB dirty DSpark")

        // Negative guard A: streamed budgets (`W < totalExperts`) NEVER pin DSpark, even with huge surplus!
        for streamedWidth in [11, 36, 128, 383] {
            XCTAssertFalse(
                try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                    perLayerSlabWidth: streamedWidth,
                    totalExperts: totalExperts,
                    declaredBudgetBytes: backboneDirty + 100_000_000_000,
                    config: config, census: census, layerLayouts: layouts,
                    promptTokenCount: promptTokens, maximumNewTokens: newTokens,
                    mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                    mapsCleanDenseWeights: true,
                    policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy),
                "streamed W=\(streamedWidth) < \(totalExperts) must NEVER pin DSpark")
        }

        // Negative guard B: full-resident (`W = 384`) with surplus 1 byte below `max(10 GB, dsparkRequiredBytes)` -> false!
        XCTAssertFalse(
            try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                perLayerSlabWidth: totalExperts,
                totalExperts: totalExperts,
                declaredBudgetBytes: backboneDirty + requiredSurplus - 1,
                config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: newTokens,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                mapsCleanDenseWeights: true,
                policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy),
            "tight full-residency with surplus < 10 GB must NOT pin DSpark")

        // Positive guard: full-resident (`W = 384`) with surplus == `max(10 GB, dsparkRequiredBytes)` -> true!
        XCTAssertTrue(
            try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                perLayerSlabWidth: totalExperts,
                totalExperts: totalExperts,
                declaredBudgetBytes: backboneDirty + requiredSurplus,
                config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: newTokens,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                mapsCleanDenseWeights: true,
                policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy),
            "surplus full-residency (>= 10 GB) must qualify to pin DSpark")

        // Negative guard C: GPU residency ceiling leaving gross surplus < max(10 GB, grossTotal) -> false!
        let requiredGross = Swift.max(
            DeepSeekV41ProductMemoryBudget.dsparkMinimumSurplusBytes,
            clean.grossTotalBytes)
        XCTAssertFalse(
            try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                perLayerSlabWidth: totalExperts,
                totalExperts: totalExperts,
                declaredBudgetBytes: backboneDirty + 50_000_000_000,
                config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: newTokens,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                mapsCleanDenseWeights: true,
                policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy,
                residencyCeilingBytes: backboneGross + requiredGross - 1),
            "tight GPU residency ceiling must block DSpark pinning")
    }

    // MARK: - 2. Stepped KV Growth Evicts DSpark First Before Wave 3C-1 Slab Shedding

    func testSteppedKVGrowthEvictsDSparkFirstBeforeWave3C1BackboneSlabShedding() throws {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()
        let (census, layouts) = try Self.syntheticPublishedCensusAndLayouts(config: config)
        let totalExperts = config.routedExpertCount
        let promptTokens = 128
        let mlxCache: UInt64 = 128 << 20
        let retainedHost: UInt64 = 64 << 20
        let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy

        let fullSlabBytes = layouts.reduce(UInt64(0)) { $0 &+ $1.reservedBytes(width: totalExperts) }
        func backboneDirty(positions: Int) throws -> UInt64 {
            let newToks = Swift.max(1, positions - promptTokens + 1)
            let priced = try DeepSeekV41ProductMemoryBudget.plan(
                declaredBudgetBytes: .max,
                config: config,
                promptTokenCount: promptTokens,
                maximumNewTokens: newToks,
                expertPoolBytes: fullSlabBytes,
                mlxCacheBytes: mlxCache,
                pinnedDeterministicBytes: 0,
                retainedHostBytes: retainedHost,
                policy: policy,
                gatherStacksOperands: false)
            let base = try XCTUnwrap(DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: policy))
            let fl = try XCTUnwrap(base.pricedForPinnedLayers(config.numberOfLayers))
            return fl.totalBytes + census.chargedDeterministicLayerResidentBytes + census.globals.headResidentBytes
        }

        // Choose a budget that starts at 8K KV tier with exact 10.5 GB post-backbone surplus:
        // - At 8K KV: `shouldPinDSpark == true` AND backbone `W = 384` fits!
        // - At a larger KV tier (e.g. 262,144 positions where KV + context transient grows > 0.5 GB
        //   but < 10.5 GB): `shouldPinDSpark == false` (so DSpark MUST be evicted FIRST!), while
        //   `selectPerLayerExpertSlabAndStaging` STILL selects `W = 384` (0 backbone slab shedding!).
        let dirty8K = try backboneDirty(positions: 8_192)
        let dirty256K = try backboneDirty(positions: 262_144)
        let kvGrowthDelta = dirty256K - dirty8K
        XCTAssertGreaterThan(kvGrowthDelta, 100_000_000, "KV growth from 8K to 256K must consume >100 MB")

        let dsparkDirty = DeepSeekV41ProductMemoryBudget.dsparkResidentBytes(
            config: config, mapsCleanDenseWeights: true)
        let requiredSurplus = Swift.max(
            DeepSeekV41ProductMemoryBudget.dsparkMinimumSurplusBytes, dsparkDirty)
        // Give `requiredSurplus + kvGrowthDelta / 2` at 8K so growing to 256K drops surplus below
        // `requiredSurplus` while keeping plenty of room (> 9 GB!) for full-resident `W = 384`!
        let budget = dirty8K + requiredSurplus + kvGrowthDelta / 2

        // At 8K: DSpark qualifies AND backbone selects `W = 384`.
        XCTAssertTrue(
            try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                perLayerSlabWidth: totalExperts, totalExperts: totalExperts,
                declaredBudgetBytes: budget, config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: 8_192 - promptTokens + 1,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                mapsCleanDenseWeights: true, policy: policy))
        let tier8K = try XCTUnwrap(
            try DeepSeekV41ProductMemoryBudget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: budget, config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: 8_192 - promptTokens + 1,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                minimumWidth: 11, maximumWidth: totalExperts, stageTopK: 0, policy: policy))
        XCTAssertEqual(tier8K.width, totalExperts)

        // At 256K: DSpark no longer qualifies (evicted FIRST!), while backbone STILL stays at `W = 384`!
        XCTAssertFalse(
            try DeepSeekV41ProductMemoryBudget.shouldPinDSpark(
                perLayerSlabWidth: totalExperts, totalExperts: totalExperts,
                declaredBudgetBytes: budget, config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: 262_144 - promptTokens + 1,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                mapsCleanDenseWeights: true, policy: policy),
            "KV growth must evict DSpark first once surplus drops below max(10 GB, dsparkRequiredBytes)")
        let tier256K = try XCTUnwrap(
            try DeepSeekV41ProductMemoryBudget.selectPerLayerExpertSlabAndStaging(
                declaredBudgetBytes: budget, config: config, census: census, layerLayouts: layouts,
                promptTokenCount: promptTokens, maximumNewTokens: 262_144 - promptTokens + 1,
                mlxCacheBytes: mlxCache, retainedHostBytes: retainedHost,
                minimumWidth: 11, maximumWidth: totalExperts, stageTopK: 0, policy: policy))
        XCTAssertEqual(
            tier256K.width, totalExperts,
            "after DSpark eviction, backbone slab MUST stay at W=384 with 0 Wave 3C-1 slab shedding!")
    }

    // MARK: - 3. Hybrid SAM (minMatch = 5) -> DSpark -> Verify Priority & 0 Token Diffs

    func testHybridSAMAndDSparkPriorityZeroTokenDiffsAndStreamedZeroBytesGuard() async throws {
        // Construct a prompt + greedy stream that explicitly exercises ALL THREE regimes:
        // 1. Weak SAM match (length 3, `< defaultHybridMinMatchLength = 5`):
        //    prompt ends with [10, 11, 12] which appeared earlier as [10, 11, 12, 99],
        //    so standalone SAM (minMatch = 2) would draft, but hybrid SAM (minMatch = 5)
        //    MUST yield to DSpark!
        // 2. DSpark proposes 5 drafts (`K = 6`): first 3 match, 4th rejects -> partial reject!
        // 3. Strong SAM match (length 5, `>= defaultHybridMinMatchLength = 5`):
        //    sequence hits [20, 21, 22, 23, 24] from the prompt -> SAM preempts DSpark and
        //    drafts [25, 26, 27, 28, 29]!
        let prompt = [10, 11, 12, 99, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 10, 11]
        let greedyStream = [
            12, // prefill emits 12 -> suffix is [10, 11, 12] (SAM len 3 < 5 -> DSpark runs!)
            31, 32, 33, 20, 21, // DSpark drafts [31, 32, 33, 88, 89] -> kept = 4 (31, 32, 33, 20)
            22, 23, 24, // next DSpark drafts [22, 23, 24, 25, 26] -> reaches [20,21,22,23,24] (SAM len 5!)
            25, 26, 27, 28, 29, // strong SAM (len >= 5) preempts DSpark and drafts [25, 26, 27, 28, 29]!
            40,
        ]

        func runMode(supportsVerify: Bool, supportsDSpark: Bool) async throws -> (
            tokens: [Int], digest: String?, decodeCalls: Int, verifyCalls: Int,
            dsparkDraftCalls: Int, dsparkBytes: UInt64, logs: [String]
        ) {
            let workDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("v41-hybrid-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: workDir) }

            let workload = HybridFakeWorkload(
                greedyStream: greedyStream,
                supportsSingleCBVerify: supportsVerify,
                supportsDSpark: supportsDSpark)
            let runner = DeepSeekV41DecodeRunner(
                scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: greedyStream.count),
                factory: HybridFakeFactory(workload: workload))
            let request = RunRequest(
                model: .deepseekV41Flash,
                artifact: ArtifactReference(root: workDir),
                prompt: .tokenIDs(prompt),
                memoryBudgetBytes: 2 << 30,
                maximumNewTokens: greedyStream.count,
                workingDirectory: workDir)
            let session = try runner.start(request)
            var finished: RunSummary?
            var logs = [String]()
            for try await event in session.events {
                switch event {
                case .finished(let s): finished = s
                case .log(let line): logs.append(line)
                default: break
                }
            }
            let summary = try XCTUnwrap(finished)
            let json = try XCTUnwrap(
                JSONSerialization.jsonObject(with: try XCTUnwrap(summary.resultJSON)) as? [String: Any])
            return (
                try XCTUnwrap(json["generatedTokenIDs"] as? [Int]),
                json["logitsSHA256"] as? String,
                workload.decodeCalls,
                workload.verifyCalls,
                workload.dsparkDraftCalls,
                workload.dsparkResidentBytes,
                logs
            )
        }

        let k1 = try await runMode(supportsVerify: false, supportsDSpark: false)
        let hybrid = try await runMode(supportsVerify: true, supportsDSpark: true)

        // Exactness: strictly 0 token ID diffs and identical terminal logits digest!
        XCTAssertEqual(k1.tokens, greedyStream)
        XCTAssertEqual(hybrid.tokens, greedyStream, "hybrid SAM+DSpark must have 0 token ID diffs vs K=1")
        XCTAssertEqual(hybrid.digest, k1.digest, "terminal logits SHA256 must match K=1")

        // Negative guard on streamed (`supportsVerify == false`): 0 verify, 0 DSpark calls, 0 B!
        XCTAssertEqual(k1.verifyCalls, 0)
        XCTAssertEqual(k1.dsparkDraftCalls, 0)
        XCTAssertEqual(k1.dsparkBytes, 0)

        // Hybrid executed BOTH DSpark verify cycles AND SAM (minMatch >= 5) verify cycles!
        XCTAssertGreaterThan(hybrid.dsparkDraftCalls, 0, "weak SAM match (< 5) must yield to DSpark")
        XCTAssertTrue(
            hybrid.logs.contains { $0.contains("V4.1 DSpark verify:") },
            "must log DSpark verify telemetry")
        XCTAssertTrue(
            hybrid.logs.contains { $0.contains("V4.1 SAM verify:") },
            "strong SAM match (>= 5) must preempt DSpark and log SAM verify telemetry")
        XCTAssertLessThan(
            hybrid.verifyCalls + hybrid.decodeCalls, k1.decodeCalls,
            "hybrid SAM+DSpark must strictly reduce backbone passes")
    }

    // MARK: - 4. Environment Opt-Out Flag

    func testDSparkEnvironmentOptOutFlag() {
        XCTAssertNil(DeepSeekV41NativeDSpark.statedSetting([:]))
        XCTAssertEqual(DeepSeekV41NativeDSpark.statedSetting(["MINIRUN_V41_DSPARK": "0"]), false)
        XCTAssertEqual(DeepSeekV41NativeDSpark.statedSetting(["MINIRUN_V41_DSPARK": "false"]), false)
        XCTAssertEqual(DeepSeekV41NativeDSpark.statedSetting(["MINIRUN_V41_DSPARK": "no"]), false)
        XCTAssertEqual(DeepSeekV41NativeDSpark.statedSetting(["MINIRUN_V41_DSPARK": "1"]), true)
        XCTAssertEqual(DeepSeekV41NativeDSpark.statedSetting(["MINIRUN_V41_DSPARK": "true"]), true)
    }

    // MARK: - 5. Rework A1: maybePinDSpark() must NOT pin when chain/verify disabled or tight envelope

    /// Verifies on a real `DeepSeekV41ModelArtifact` + `DeepSeekV41ArtifactWorkload`
    /// with qualifying surplus full residency (`perLayerSlab == totalExperts`,
    /// `surplus >> max(10 GB, dsparkRequiredBytes)`) that:
    /// 1. `installPinnedTier` never prematurely opens `mtp00..02` before `lendNativePass`.
    /// 2. `MINIRUN_V41_NATIVE_CHAIN=0`, `MINIRUN_V41_SINGLE_CB_MOE=0`,
    ///    `MINIRUN_V41_SINGLE_CB_VERIFY=0`, and tight envelope headroom (`singleCBVerifyLent == false`)
    ///    all open `0` draft manifests/files, allocate `0 B` of `DSpark` residency, and keep
    ///    `model.onDSparkMainHiddens == nil`.
    /// 3. When native chain + single-CB verify ARE enabled and lent by the envelope,
    ///    `maybePinDSpark()` pins `DSpark` (`hasOpenedDraftBlocks == true`,
    ///    `dsparkResidentBytes > 0`, `supportsDSpark == true`, `hasDSparkMainHiddensObserver == true`).
    func testDSparkNeverPinsWhenChainOrVerifyDisabledOrEnvelopeTight() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("v41-dspark-a1-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let built = try A1MiniContainer.build(in: tmpRoot)

        func runCase(
            envVars: [String: String],
            tightEnvelope: Bool
        ) throws -> (
            openedAfterInstall: Bool,
            openedAfterMaybePin: Bool,
            mtpManifestsLoaded: Int,
            mtpFilesOpened: Int,
            dsparkBytes: UInt64,
            supportsDSpark: Bool,
            hasObserver: Bool
        ) {
            var previous = [String: String?]()
            for (k, v) in envVars {
                previous[k] = ProcessInfo.processInfo.environment[k]
                setenv(k, v, 1)
            }
            defer {
                for (k, old) in previous {
                    if let old { setenv(k, old, 1) } else { unsetenv(k) }
                }
            }

            var mtpManifests = 0
            var mtpFiles = 0
            let access = ModelFileAccess { relPath in
                if relPath.hasPrefix("mtp") { mtpFiles += 1 }
                let path = tmpRoot.appendingPathComponent(relPath).path
                let fd = Darwin.open(path, O_RDONLY)
                guard fd >= 0 else {
                    throw DeepSeekV41Error.artifact("cannot open \(path): errno \(errno)")
                }
                return fd
            }
            var capturedLayouts: [ExpertLayerLayout] = []
            var capturedCensus: DeepSeekV4MemoryDial.Census?
            let artifact = try DeepSeekV41ModelArtifact(
                config: built.config,
                indexData: built.indexData,
                fileAccess: access,
                expertPoolSlots: 4,
                expertQueueDepth: 1,
                verifiesTileDigests: false,
                perLayerExpertSlabWidthSelector: { layouts, census, _, maxW, _ in
                    capturedLayouts = layouts
                    capturedCensus = census
                    return (width: maxW, stagingSlots: 0)
                },
                mapsCleanDenseWeights: false,
                loadManifest: { unitID in
                    if unitID.hasPrefix("mtp") { mtpManifests += 1 }
                    return try Data(
                        contentsOf: tmpRoot.appendingPathComponent(unitID)
                            .appendingPathComponent("manifest.json"))
                })
            defer { artifact.release() }

            let layerLayouts = capturedLayouts
            let census = try XCTUnwrap(capturedCensus ?? artifact.census)
            let budget: UInt64 = 50_000_000_000 // 50 GB >> ~10 MB mini backbone + 10 GB surplus
            let basePolicy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
            let policy: DeepSeekV41ProductMemoryBudget.Policy
            if tightEnvelope {
                // Allow chain + pass, deny verify + SAMDrafter (`singleCBVerifyLent == false`).
                let chainHeld = DeepSeekV41NativeChain.heldBytes(config: built.config, positions: 64)
                let passHeld = artifact.usesExpertSlab
                    ? 0
                    : DeepSeekV41ProductMemoryBudget.nativePassHeldBytes(config: built.config)
                let verifyHeld = DeepSeekV41NativeChain.verifyScratchBytes(
                    config: built.config, maxRows: DeepSeekV41NativeChain.maxVerifyRows, kvCapacity: 64)
                let lendable = chainHeld + passHeld + verifyHeld + SAMDrafter.estimatedMaxMemoryBytes - 1
                policy = DeepSeekV41ProductMemoryBudget.Policy(
                    name: "a1-tight",
                    transientExecutionBytes: basePolicy.transientExecutionBytes,
                    pinnedTransientExecutionBytes: basePolicy.pinnedTransientExecutionBytes,
                    pinnedTransientBytesPerBlock: basePolicy.pinnedTransientBytesPerBlock,
                    minimumBudgetBytes: basePolicy.minimumBudgetBytes,
                    floorPromptTokens: basePolicy.floorPromptTokens,
                    floorNewTokens: basePolicy.floorNewTokens,
                    envelopePassTokens: basePolicy.envelopePassTokens,
                    maximumPassTokens: basePolicy.maximumPassTokens,
                    boundsLiveOperands: basePolicy.boundsLiveOperands,
                    liveGatherOperandTokens: basePolicy.liveGatherOperandTokens,
                    expertReadAhead: basePolicy.expertReadAhead,
                    expertPoolSlots: basePolicy.expertPoolSlots,
                    headWindowRows: basePolicy.headWindowRows,
                    budgetOvershootAllowanceBytes: basePolicy.budgetOvershootAllowanceBytes,
                    isExperimental: basePolicy.isExperimental,
                    expertSlabSlotsPerProjection: basePolicy.expertSlabSlotsPerProjection,
                    expertSpareEntryBuffers: basePolicy.expertSpareEntryBuffers,
                    measuredTransientBytes: basePolicy.measuredTransientBytes,
                    measuredPinnedTransientBytes: basePolicy.pinnedTransientExecutionBytes - lendable)
            } else {
                policy = basePolicy
            }

            let sheddingCtx = DeepSeekV41PerLayerSlabSheddingContext(
                declaredBudgetBytes: budget,
                config: built.config,
                census: census,
                layerLayouts: layerLayouts,
                promptTokenCount: 8,
                mlxCacheBytes: 64 << 20,
                retainedHostBytes: artifact.hostRetainedMemory.totalBytes,
                minimumWidth: 2,
                maximumWidth: built.config.routedExpertCount,
                stageTopK: 0,
                policy: policy,
                residencyCeilingBytes: nil,
                maximumBufferBytes: nil,
                firstBlockTokenCount: 8,
                prefillPassTokens: 8,
                laterBlockTokenCount: 0)
            let tokenMap = try DeepSeekV41EngramTokenMap.Map(
                compressedIDs: Array(0..<Int32(built.config.vocabularySize)),
                classCount: built.config.engramCompressedVocabularySize)
            let cancellation = DeepSeekV4RunCancellation()
            let sentry = DeepSeekV41BudgetSentry(
                declaredBudgetBytes: budget,
                cancellationCheck: cancellation.check,
                exceeded: { _ in })
            let knobs = try DeepSeekV41EffectiveKnobs.resolve(
                RunKnobs(),
                scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: 32),
                declaredBudgetBytes: budget)
            let workload = try DeepSeekV41ArtifactWorkload(
                artifact: artifact,
                authority: built.authority,
                tokenMap: tokenMap,
                knobs: knobs,
                cancellation: cancellation,
                sentry: sentry,
                endOfSentenceIDs: [1],
                positionCount: 64,
                initialKVCapacity: 64,
                slabSheddingContext: sheddingCtx,
                instruments: .fromEnvironment)
            defer { workload.shutdown() }

            // 1. installPinnedTier MUST NOT prematurely open or pin DSpark before lendNativePass!
            try workload.installPinnedTier(
                blocks: Set(0..<built.config.numberOfLayers),
                outputHead: true,
                residentExperts: [:])
            let openedAfterInstall = artifact.hasOpenedDraftBlocks

            // 2. lendNativePass establishes `singleCBVerifyLent`, THEN maybePinDSpark() runs.
            let lendNote = workload.lendNativePass(
                denseReadAheadBytes: 0, pinning: true, policy: policy)
            if tightEnvelope {
                XCTAssertTrue(
                    lendNote?.contains("V4.1 native chain: on") == true,
                    "tight envelope must keep native chain on; got: \(lendNote ?? "nil")")
                XCTAssertTrue(
                    lendNote?.contains("V4.1 single-CB verify: off") == true,
                    "tight envelope must disable single-CB verify; got: \(lendNote ?? "nil")")
            }
            try workload.maybePinDSpark()

            return (
                openedAfterInstall: openedAfterInstall,
                openedAfterMaybePin: artifact.hasOpenedDraftBlocks,
                mtpManifestsLoaded: mtpManifests,
                mtpFilesOpened: mtpFiles,
                dsparkBytes: workload.dsparkResidentBytes,
                supportsDSpark: workload.supportsDSpark,
                hasObserver: workload.hasDSparkMainHiddensObserver
            )
        }

        // Disabled native chain / single-CB MoE / single-CB verify / tight envelope:
        // 0 draft files opened, 0 B DSpark residency, no hidden observer!
        let disabledCases: [(label: String, env: [String: String], tight: Bool)] = [
            ("MINIRUN_V41_NATIVE_CHAIN=0", ["MINIRUN_V41_NATIVE_CHAIN": "0"], false),
            ("MINIRUN_V41_SINGLE_CB_MOE=0", ["MINIRUN_V41_SINGLE_CB_MOE": "0"], false),
            ("MINIRUN_V41_SINGLE_CB_VERIFY=0", ["MINIRUN_V41_SINGLE_CB_VERIFY": "0"], false),
            ("tightEnvelope(singleCBVerifyLent=false)", [:], true),
        ]
        for c in disabledCases {
            let r = try runCase(envVars: c.env, tightEnvelope: c.tight)
            XCTAssertFalse(r.openedAfterInstall, "\(c.label): installPinnedTier must not open mtp")
            XCTAssertFalse(r.openedAfterMaybePin, "\(c.label): maybePinDSpark must not open mtp")
            XCTAssertEqual(r.mtpManifestsLoaded, 0, "\(c.label): 0 mtp manifests loaded")
            XCTAssertEqual(r.mtpFilesOpened, 0, "\(c.label): 0 mtp files opened")
            XCTAssertEqual(r.dsparkBytes, 0, "\(c.label): 0 B DSpark resident")
            XCTAssertFalse(r.supportsDSpark, "\(c.label): supportsDSpark must be false")
            XCTAssertFalse(r.hasObserver, "\(c.label): onDSparkMainHiddens must stay nil")
        }

        // Healthy surplus full-residency control: stays closed after installPinnedTier,
        // then pins cleanly after lendNativePass + maybePinDSpark()!
        let healthy = try runCase(envVars: [:], tightEnvelope: false)
        XCTAssertFalse(healthy.openedAfterInstall, "installPinnedTier must defer DSpark until after lendNativePass")
        XCTAssertTrue(healthy.openedAfterMaybePin, "healthy surplus full-residency must open mtp in maybePinDSpark")
        XCTAssertGreaterThan(healthy.dsparkBytes, 0)
        XCTAssertTrue(healthy.supportsDSpark)
        XCTAssertTrue(healthy.hasObserver)
    }

    // MARK: - Helpers

    private static func syntheticPublishedCensusAndLayouts(
        config: DeepSeekV41Config
    ) throws -> (DeepSeekV4MemoryDial.Census, [ExpertLayerLayout]) {
        let layers = config.numberOfLayers
        let perLayerGross: UInt64 = 165_000_000
        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: Array(repeating: perLayerGross, count: layers),
            layerResidentBytes: Array(repeating: perLayerGross, count: layers),
            layerCleanMappableDenseBytes: Array(repeating: perLayerGross, count: layers),
            globals: DeepSeekV4MemoryDial.Globals(
                headResidentBytes: 1_323_827_200,
                headReadBytesPerToken: 1_323_827_200,
                embeddingResidentBytes: 1_323_827_200,
                embeddingReadBytesPerToken: 10_240),
            expertBytesPerToken: 4_512_153_600)
        let d = config.hiddenSize
        let inter = config.expertIntermediateSize
        let experts = config.routedExpertCount
        let gateGeo = TileGeometry(
            rows: inter, cols: d, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let downGeo = TileGeometry(
            rows: d, cols: inter, groupSize: 32, bits: 4,
            quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
        let specs: [ExpertProjectionRole: ExpertProjectionSpec] = [
            .gate: ExpertProjectionSpec(role: .gate, geometry: gateGeo),
            .up: ExpertProjectionSpec(role: .up, geometry: gateGeo),
            .down: ExpertProjectionSpec(role: .down, geometry: downGeo),
        ]
        let layouts = (0..<layers).map { block in
            ExpertLayerLayout(
                layer: block,
                unitID: String(format: "layers%02d", block),
                expertCount: experts,
                projections: specs,
                source: .custom)
        }
        return (census, layouts)
    }
}

private struct HybridFakeFactory: DeepSeekV41RunWorkloadFactory {
    let requiresRuntimeAuthority = false
    let workload: HybridFakeWorkload

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation, sentry: DeepSeekV41BudgetSentry,
        preparation: DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        workload
    }
}

private final class HybridFakeWorkload: DeepSeekV41RunWorkload, @unchecked Sendable {
    let blockCount = 4
    let vocabularySize = 128
    let eosTokenIDs: Set<Int> = [0]
    let maximumPositionCount = 256
    let sourceRepository = "test/v41-hybrid"
    let sourceRevision = "fake"
    let expertPoolBudgetBytes: UInt64 = 1 << 20
    let readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? = nil
    let supportsSingleCBVerify: Bool
    let supportsDSpark: Bool
    var dsparkResidentBytes: UInt64 { supportsDSpark ? 7_400_000_000 : 0 }

    private let greedyStream: [Int]
    private var cursor = 0
    private(set) var decodeCalls = 0
    private(set) var verifyCalls = 0
    private(set) var dsparkDraftCalls = 0

    init(greedyStream: [Int], supportsSingleCBVerify: Bool, supportsDSpark: Bool) {
        self.greedyStream = greedyStream
        self.supportsSingleCBVerify = supportsSingleCBVerify
        self.supportsDSpark = supportsDSpark
    }

    private func makeStep(for idx: Int) -> DeepSeekV41WorkloadStep {
        let tok = greedyStream[idx]
        var logits = [Float](repeating: -1.0, count: vocabularySize)
        logits[tok] = 6.0 + Float(idx) * 0.25
        return DeepSeekV41WorkloadStep(tokenID: tok, logits: logits, completedBlocks: blockCount)
    }

    func productMemoryPlan(
        declaredBudgetBytes: UInt64, promptTokenCount: Int, maximumNewTokens: Int,
        mlxCacheBytes: UInt64, pinnedDeterministicBytes: UInt64,
        firstBlockTokenCount: Int, prefillPassTokens: Int?, laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        fatalError("unused in stated scale")
    }

    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        onBlockCompleted(blockCount, blockCount)
        let step = makeStep(for: 0)
        cursor = 1
        return step
    }

    func draftDSpark(after tokenID: Int, maxDrafts: Int) throws -> [Int]? {
        guard supportsDSpark else { return nil }
        dsparkDraftCalls += 1
        // Propose 3 good drafts followed by 2 wrong drafts on first call (tests partial reject),
        // then good drafts up to token 24 so SAM's 5-token match triggers right after!
        var drafts = [Int]()
        for i in 0..<maxDrafts {
            let targetIdx = cursor + i
            guard targetIdx < greedyStream.count else { break }
            if dsparkDraftCalls == 1 && i >= 3 {
                drafts.append(88 + i)
            } else {
                drafts.append(greedyStream[targetIdx])
            }
        }
        return drafts
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        decodeCalls += 1
        onBlockCompleted(blockCount, blockCount)
        let step = makeStep(for: cursor)
        cursor += 1
        return step
    }

    func verify(
        candidateTokens: [Int], maxEmit: Int, eosTokenIDs: Set<Int>,
        cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> [DeepSeekV41WorkloadStep]? {
        guard supportsSingleCBVerify else { return nil }
        verifyCalls += 1
        onBlockCompleted(blockCount, blockCount)
        let limit = Swift.min(candidateTokens.count, Swift.min(maxEmit, greedyStream.count - cursor))
        var steps = [DeepSeekV41WorkloadStep]()
        for r in 0..<limit {
            let step = makeStep(for: cursor + r)
            steps.append(step)
            if r + 1 >= limit || eosTokenIDs.contains(step.tokenID)
                || r + 1 >= candidateTokens.count || step.tokenID != candidateTokens[r + 1]
            {
                break
            }
        }
        cursor += steps.count
        return steps
    }

    func validateTerminalBinding() throws {}
    func shutdown() {}
}

// MARK: - Minimal On-Disk V4.1 + DSpark Container for Rework A1 Test

private enum A1MiniContainer {
    struct Built {
        let config: DeepSeekV41Config
        let indexData: Data
        let authority: ArtifactRuntimeAuthority
    }

    static func build(in root: URL) throws -> Built {
        let fixtureDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v41")
            .standardizedFileURL
        var inference = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(contentsOf: fixtureDir.appendingPathComponent("inference-config.json"))
            ) as? [String: Any])
        var hugging = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
            ) as? [String: Any])
        var text = try XCTUnwrap(hugging["text_config"] as? [String: Any])

        let hidden = 1024, heads = 4, hd = 64, rope = 32, qRank = 256
        let oGroups = 2, oRank = 128, inter = 4096, vocab = 64, markovRank = 32
        let backboneLayers = 3, draftLayers = 3
        let routedExperts = 2, draftExperts = 2, expertsPerTok = 2, draftPerTok = 2

        let engramDir = fixtureDir.appendingPathComponent("engram", isDirectory: true)
        let engramPart0 = try EngramRowPageContainer.open(
            path: engramDir.appendingPathComponent("engram-fixture-p000.engrampage").path)
        let engramTableRows = Int(engramPart0.tableRows)
        let engramHeadDim = engramPart0.rowValueBytes

        let updates: [(String, String, Any)] = [
            ("vocab_size", "vocab_size", vocab),
            ("dim", "hidden_size", hidden),
            ("n_layers", "num_hidden_layers", backboneLayers),
            ("n_mtp_layers", "num_nextn_predict_layers", draftLayers),
            ("n_heads", "num_attention_heads", heads),
            ("head_dim", "head_dim", hd),
            ("rope_head_dim", "qk_rope_head_dim", rope),
            ("q_lora_rank", "q_lora_rank", qRank),
            ("o_groups", "o_groups", oGroups),
            ("o_lora_rank", "o_lora_rank", oRank),
            ("index_n_heads", "index_n_heads", 4),
            ("index_head_dim", "index_head_dim", 32),
            ("moe_inter_dim", "moe_intermediate_size", inter),
            ("n_routed_experts", "n_routed_experts", routedExperts),
            ("n_activated_experts", "num_experts_per_tok", expertsPerTok),
            ("dspark_block_size", "dspark_block_size", 5),
            ("dspark_noise_token_id", "dspark_noise_token_id", vocab - 1),
            ("image_token_id", "image_token_id", vocab - 2),
            ("bos_token_id", "bos_token_id", 0),
            ("eos_token_id", "eos_token_id", 1),
            ("dspark_target_layer_ids", "dspark_target_layer_ids", [0, 1, 2]),
            ("dspark_markov_rank", "dspark_markov_rank", markovRank),
            ("dspark_n_routed_experts", "dspark_n_routed_experts", draftExperts),
            ("dspark_n_activated_experts", "dspark_num_experts_per_tok", draftPerTok),
            ("engram_layer_ids", "engram_layer_ids", [2]),
            ("engram_max_ngram_size", "engram_max_ngram_size", 2),
            ("engram_num_embeddings", "engram_num_embeddings", [engramTableRows]),
            ("engram_head_dim", "engram_head_dim", engramHeadDim),
            ("engram_vocab_size", "engram_vocab_size", vocab),
            ("engram_compressed_vocab_size", "engram_compressed_vocab_size", vocab),
            ("engram_pad_id", "engram_pad_token_id", 2),
            ("compress_ratios", "compress_ratios", [2, 1, 1, 0, 0, 0]),
            ("kv_source_layers", "kv_source_layer_ids", [0, 1]),
            ("index_source_layers", "index_source_layer_ids", [0, 1]),
            ("candidate_source_layer", "candidate_source_layer_id", 1),
        ]
        for (infK, hfK, val) in updates {
            inference[infK] = val
            text[hfK] = val
        }
        hugging["image_token_id"] = vocab - 2
        hugging["pad_token_id"] = 2
        hugging["text_config"] = text
        let infData = try JSONSerialization.data(withJSONObject: inference)
        let hfData = try JSONSerialization.data(withJSONObject: hugging)
        try infData.write(to: root.appendingPathComponent("inference-config.json"))
        try hfData.write(to: root.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: root.appendingPathComponent("tokenizer.json"))
        let config = try DeepSeekV41Config(inferenceJSON: infData, huggingFaceJSON: hfData)

        let gInfo = try writeGlobals(in: root, vocab: vocab, hidden: hidden)
        var unitEntries: [[String: Any]] = [gInfo]
        var totalBytes: UInt64 = (gInfo["bytes"] as? NSNumber)?.uint64Value ?? 0
        for b in 0..<backboneLayers {
            let lInfo = try writeBlockUnit(
                in: root, unit: String(format: "layers%02d", b), tensorPrefix: "layers.\(b).",
                isDraft: false, stageIndex: b, draftLayers: draftLayers,
                config: config, engramSrcDir: engramDir)
            unitEntries.append(lInfo)
            totalBytes += (lInfo["bytes"] as? NSNumber)?.uint64Value ?? 0
        }
        for s in 0..<draftLayers {
            let mInfo = try writeBlockUnit(
                in: root, unit: String(format: "mtp%02d", s), tensorPrefix: "mtp.\(s).",
                isDraft: true, stageIndex: s, draftLayers: draftLayers,
                config: config, engramSrcDir: engramDir)
            unitEntries.append(mInfo)
            totalBytes += (mInfo["bytes"] as? NSNumber)?.uint64Value ?? 0
        }

        let indexObj: [String: Any] = [
            "source_repo": "test/v41-dspark-a1",
            "source_revision": "unit-rev",
            "relationship": "test",
            "units": unitEntries,
            "total_bytes": NSNumber(value: totalBytes),
            "configuration": ["file": "config.json"],
            "arguments": ["file": "inference-config.json"],
            "tokenizer": ["file": "tokenizer.json"],
        ]
        let indexData = try JSONSerialization.data(withJSONObject: indexObj)
        try indexData.write(to: root.appendingPathComponent("index.json"))

        // Build minimal rooted authority over a clean sibling directory containing `index.json` + 1 payload file.
        let authDir = root.appendingPathComponent("_auth", isDirectory: true)
        try FileManager.default.createDirectory(at: authDir, withIntermediateDirectories: true)
        let authFiles: [(String, Data, Bool)] = [
            ("index.json", indexData, false),
            ("payload.bin", Data([1, 2, 3, 4]), true),
        ]
        var verifiedFiles = [ArtifactVerifiedFile]()
        for (name, data, isPayload) in authFiles {
            let url = authDir.appendingPathComponent(name)
            try data.write(to: url)
            let fd = Darwin.open(url.path, O_RDONLY)
            defer { _ = Darwin.close(fd) }
            let fs = try ArtifactFilesystemEvidence.identity(
                of: fd, path: name, expectedDirectory: false)
            verifiedFiles.append(
                ArtifactVerifiedFile(
                    path: name, expectedSizeBytes: fs.sizeBytes,
                    digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                    isPayload: isPayload, filesystem: fs))
        }
        let rooted = try ArtifactVerificationRoot.open(
            relativeComponents: ["_auth"], beneath: root)
        let identity = ArtifactDigestPlanIdentity.compute(
            verifiedFiles.map {
                RepoFile(
                    path: $0.path, sizeBytes: $0.expectedSizeBytes,
                    digest: $0.digest, isPayload: $0.isPayload)
            })
        let payloadBytes = verifiedFiles.filter(\.isPayload).reduce(UInt64(0)) { $0 + $1.expectedSizeBytes }
        let metaBytes = verifiedFiles.filter { !$0.isPayload }.reduce(UInt64(0)) { $0 + $1.expectedSizeBytes }
        let evidence = ArtifactVerificationEvidence(
            model: .deepseekV41Flash,
            repository: HuggingFaceRepoRef(
                repoID: "test/v41-dspark-a1", revision: String(repeating: "a", count: 40)),
            treeIdentity: identity, completenessAuthorityIdentity: identity,
            selectedPlanIdentity: identity,
            treeFileCount: verifiedFiles.count,
            treePayloadFileCount: verifiedFiles.filter(\.isPayload).count,
            treeMetadataFileCount: verifiedFiles.filter { !$0.isPayload }.count,
            treeBytes: payloadBytes + metaBytes,
            treePayloadBytes: payloadBytes, treeMetadataBytes: metaBytes,
            selectedBytes: payloadBytes + metaBytes,
            index: ArtifactIndexIdentity.parse(indexData),
            root: rooted.artifactIdentity, files: verifiedFiles)
        let authority = try ArtifactRuntimeAuthority(root: rooted, evidence: evidence)
        return Built(config: config, indexData: indexData, authority: authority)
    }

    private static func writeGlobals(
        in root: URL, vocab: Int, hidden: Int
    ) throws -> [String: Any] {
        let dir = root.appendingPathComponent("global00", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        func makeBF16Blob(count: Int, bits: UInt16) -> Data {
            var d = Data(count: count * 2)
            d.withUnsafeMutableBytes { raw in
                let p = raw.bindMemory(to: UInt16.self)
                for i in 0..<count { p[i] = bits }
            }
            return d
        }
        let embName = "global00-embed_weight.bin"
        let embData = makeBF16Blob(count: vocab * hidden, bits: 0x3C00)
        try embData.write(to: dir.appendingPathComponent(embName))
        let headName = "global00-head_weight.bin"
        let headData = makeBF16Blob(count: vocab * hidden, bits: 0x3B00)
        try headData.write(to: dir.appendingPathComponent(headName))

        let plainName = "global00-plain.bin"
        var plain = Data()
        var members = [[String: Any]]()
        for (tensor, shape) in [
            ("norm.weight", [hidden]), ("image_start", [hidden]),
            ("image_end", [hidden]), ("image_newline", [hidden]),
        ] {
            let chunk = makeBF16Blob(count: hidden, bits: 0x3F80)
            members.append([
                "source_tensor": tensor, "dtype": "BF16", "shape": shape,
                "offset": NSNumber(value: UInt64(plain.count)),
                "bytes": NSNumber(value: UInt64(chunk.count)),
            ])
            plain.append(chunk)
        }
        for vBlock in 0..<32 {
            let chunk = makeBF16Blob(count: 1, bits: 0x3F80)
            members.append([
                "source_tensor": "vision.blocks.\(vBlock).norm1.weight",
                "dtype": "BF16", "shape": [1],
                "offset": NSNumber(value: UInt64(plain.count)),
                "bytes": NSNumber(value: UInt64(chunk.count)),
            ])
            plain.append(chunk)
        }
        try plain.write(to: dir.appendingPathComponent(plainName))
        let files: [[String: Any]] = [
            [
                "name": embName, "kind": "blob", "bytes": NSNumber(value: UInt64(embData.count)),
                "sha256": SHA256.hash(embData).map { String(format: "%02x", $0) }.joined(),
                "source_tensor": "embed.weight", "dtype": "BF16", "shape": [vocab, hidden],
            ],
            [
                "name": headName, "kind": "blob", "bytes": NSNumber(value: UInt64(headData.count)),
                "sha256": SHA256.hash(headData).map { String(format: "%02x", $0) }.joined(),
                "source_tensor": "head.weight", "dtype": "BF16", "shape": [vocab, hidden],
            ],
            [
                "name": plainName, "kind": "blob", "bytes": NSNumber(value: UInt64(plain.count)),
                "sha256": SHA256.hash(plain).map { String(format: "%02x", $0) }.joined(),
                "members": members,
            ],
        ]
        let manifest: [String: Any] = [
            "unit": "global00",
            "source_repo": "test/v41-dspark-a1",
            "source_revision": "unit-rev",
            "files": files,
        ]
        try JSONSerialization.data(withJSONObject: manifest)
            .write(to: dir.appendingPathComponent("manifest.json"))
        let total = UInt64(embData.count + headData.count + plain.count)
        return ["unit": "global00", "files": files.count, "bytes": NSNumber(value: total)]
    }

    private static func writeBlockUnit(
        in root: URL, unit: String, tensorPrefix: String,
        isDraft: Bool, stageIndex: Int, draftLayers: Int,
        config c: DeepSeekV41Config, engramSrcDir: URL
    ) throws -> [String: Any] {
        let dir = root.appendingPathComponent(unit, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let d = c.hiddenSize, heads = c.numberOfAttentionHeads, hd = c.attentionHeadDimension
        let q = c.queryLowRank, groups = c.outputGroups, oRank = c.outputLowRank
        let inter = c.expertIntermediateSize, hc = c.hyperConnectionMultiplicity
        let mixed = hc * (hc + 2)
        let experts = isDraft ? c.draftRoutedExpertCount : c.routedExpertCount
        var files = [[String: Any]]()
        var totalBytes: UInt64 = 0

        let tilesPerProj = experts / 2
        for (proj, rowsPerMember, cols) in [
            ("w1", inter, d), ("w2", d, inter), ("w3", inter, d),
        ] {
            let name = "\(unit)-\(proj).mxfp4tile"
            let geom = TileGeometry(
                rows: rowsPerMember * 2, cols: cols, groupSize: 32, bits: 4,
                quantMode: .mxfp4, scaleDType: .uint8E8M0, scaleBlockRows: 1)
            let layout = try writeTileContainer(
                at: dir.appendingPathComponent(name), geometry: geom, tileCount: tilesPerProj)
            totalBytes += layout.totalBytes
            files.append([
                "name": name, "kind": "tile-container", "bytes": NSNumber(value: layout.totalBytes),
                "rows": geom.rows, "cols": geom.cols, "count": tilesPerProj,
                "element_bits": 4, "group": 32, "layout": "mxfp4",
                "rows_per_member": rowsPerMember, "members_per_tile": 2, "members": experts,
            ])
        }

        var fp8Specs: [(matrix: DeepSeekV41BlockMatrix, rows: Int, cols: Int)] = [
            (.attentionQueryDown, q, d),
            (.attentionQueryUp, heads * hd, q),
            (.attentionKeyValue, hd, d),
            (.attentionOutputDown, groups * oRank, (heads * hd) / groups),
            (.attentionOutputUp, d, groups * oRank),
            (.sharedExpertGate, inter, d),
            (.sharedExpertDown, d, inter),
            (.sharedExpertUp, inter, d),
        ]
        if !isDraft && (stageIndex == 0 || stageIndex == 1) {
            fp8Specs.append((.indexerQueryUp, c.indexHeadCount * c.indexHeadDimension, q))
        }
        if !isDraft && c.engramLayerIDs.contains(stageIndex) {
            fp8Specs.append((
                .engramKeyValue, d * (hc + 1), c.engramRowsPerToken * c.engramHeadDimension))
        }
        if isDraft && stageIndex == 0 {
            fp8Specs.append((.draftMainProjection, d, c.draftTargetLayerIDs.count * d))
        }
        for spec in fp8Specs {
            let name = "\(unit)-\(spec.matrix.rawValue.replacingOccurrences(of: ".", with: "_")).fp8tile"
            let geom = TileGeometry(
                rows: spec.rows, cols: spec.cols, groupSize: 32, bits: 8,
                quantMode: .fp8E4M3Block, scaleDType: .uint8E8M0, scaleBlockRows: 32)
            let layout = try writeTileContainer(
                at: dir.appendingPathComponent(name), geometry: geom, tileCount: 1)
            totalBytes += layout.totalBytes
            files.append([
                "name": name, "kind": "tile-container", "bytes": NSNumber(value: layout.totalBytes),
                "rows": spec.rows, "cols": spec.cols, "count": 1,
                "element_bits": 8, "group": 32, "block_rows": 32,
                "layout": "fp8-e4m3-block",
                "source_tensor": "\(tensorPrefix)\(spec.matrix.rawValue)",
            ])
        }

        var plainBlob = Data()
        var members = [[String: Any]]()
        func addPlain(_ vec: DeepSeekV41BlockVector, _ dtype: DeepSeekV41PlainDType, _ shape: [Int]) {
            let count = shape.reduce(1, *)
            let byteCount = count * dtype.byteWidth
            members.append([
                "source_tensor": "\(tensorPrefix)\(vec.rawValue)",
                "dtype": dtype.rawValue, "shape": shape,
                "offset": NSNumber(value: UInt64(plainBlob.count)),
                "bytes": NSNumber(value: UInt64(byteCount)),
            ])
            var chunk = Data(count: byteCount)
            chunk.withUnsafeMutableBytes { raw in
                if dtype == .bfloat16 {
                    let p = raw.bindMemory(to: UInt16.self)
                    for i in 0..<count { p[i] = 0x3F80 }
                } else {
                    let p = raw.bindMemory(to: Float.self)
                    for i in 0..<count { p[i] = 1.0 }
                }
            }
            plainBlob.append(chunk)
        }
        addPlain(.attentionSink, .float32, [heads])
        addPlain(.attentionKeyValueNorm, .bfloat16, [hd])
        addPlain(.attentionQueryNorm, .bfloat16, [q])
        addPlain(.attentionNorm, .bfloat16, [d])
        addPlain(.gateBias, .float32, [experts])
        addPlain(.gateBiasVisionLanguage, .float32, [experts])
        addPlain(.gateWeight, .bfloat16, [experts, d])
        addPlain(.feedForwardNorm, .bfloat16, [d])
        addPlain(.hyperAttentionBase, .float32, [mixed])
        addPlain(.hyperAttentionFunction, .float32, [mixed, hc * d])
        addPlain(.hyperAttentionScale, .float32, [3])
        addPlain(.hyperFeedForwardBase, .float32, [mixed])
        addPlain(.hyperFeedForwardFunction, .float32, [mixed, hc * d])
        addPlain(.hyperFeedForwardScale, .float32, [3])
        if !isDraft && (stageIndex == 0 || stageIndex == 1) {
            addPlain(.compressorNorm, .bfloat16, [hd])
            addPlain(.compressorKeyValue, .bfloat16, [hd, hd])
            if stageIndex == 0 { addPlain(.compressorGate, .bfloat16, [hd, hd]) }
            addPlain(.indexerKey, .bfloat16, [c.indexHeadDimension, hd])
            addPlain(.indexerKeyNorm, .bfloat16, [c.indexHeadDimension])
            addPlain(.indexerWeights, .bfloat16, [c.indexHeadCount, d])
        }
        if !isDraft && c.engramLayerIDs.contains(stageIndex) {
            addPlain(.engramQuery, .bfloat16, [hc, d])
            addPlain(.engramKey, .bfloat16, [hc, d])
        }
        if isDraft && stageIndex == 0 {
            addPlain(.draftMainNorm, .bfloat16, [d])
        }
        if isDraft && stageIndex == draftLayers - 1 {
            addPlain(.draftNorm, .bfloat16, [d])
            addPlain(.draftMarkovEmbed, .bfloat16, [c.vocabularySize, c.draftMarkovRank])
            addPlain(.draftMarkovHead, .bfloat16, [c.vocabularySize, c.draftMarkovRank])
            addPlain(.draftConfidence, .bfloat16, [1, d + c.draftMarkovRank])
        }
        let plainName = "\(unit)-plain.bin"
        try plainBlob.write(to: dir.appendingPathComponent(plainName))
        totalBytes += UInt64(plainBlob.count)
        files.append([
            "name": plainName, "kind": "blob",
            "bytes": NSNumber(value: UInt64(plainBlob.count)),
            "sha256": SHA256.hash(plainBlob).map { String(format: "%02x", $0) }.joined(),
            "members": members,
        ])
        if !isDraft && c.engramLayerIDs.contains(stageIndex) {
            for part in 0...1 {
                let src = engramSrcDir.appendingPathComponent(
                    "engram-fixture-p\(String(format: "%03d", part)).engrampage")
                let name = "\(unit)-engram_embed_weight-p\(String(format: "%03d", part)).engrampage"
                let dst = dir.appendingPathComponent(name)
                try Data(contentsOf: src).write(to: dst)
                let layout = try EngramRowPageContainer.open(path: dst.path)
                totalBytes += layout.totalBytes
                files.append([
                    "name": name, "kind": "engram-part",
                    "bytes": NSNumber(value: layout.totalBytes),
                    "source_tensor": "\(tensorPrefix)engram.embed.weight",
                    "source_scale_tensor": "\(tensorPrefix)engram.embed.scale",
                    "table_rows": NSNumber(value: layout.tableRows),
                    "row_base": NSNumber(value: layout.rowBase),
                    "rows": NSNumber(value: layout.partRows),
                    "pages": NSNumber(value: layout.pageCount),
                    "part_index": layout.partIndex,
                    "page_bytes": layout.pageBytes,
                    "rows_per_page": layout.rowsPerPage,
                    "row_weight_bytes": layout.rowValueBytes,
                    "row_scale_bytes": layout.rowScaleBytes,
                    "scale_offset_in_page": layout.scaleOffsetInPage,
                    "pad_bytes_per_page": layout.padBytesPerPage,
                    "first_page_offset": NSNumber(value: layout.firstPageOffset),
                    "group": layout.scaleGroupSize,
                ])
            }
        }
        let manifest: [String: Any] = [
            "unit": unit,
            "source_repo": "test/v41-dspark-a1",
            "source_revision": "unit-rev",
            "expert_order": Array(0..<experts),
            "files": files,
        ]
        try JSONSerialization.data(withJSONObject: manifest)
            .write(to: dir.appendingPathComponent("manifest.json"))
        return ["unit": unit, "files": files.count, "bytes": NSNumber(value: totalBytes)]
    }

    private static func writeTileContainer(
        at url: URL, geometry: TileGeometry, tileCount: Int
    ) throws -> QuantizedTileContainer.Layout {
        let provisional = try QuantizedTileContainer.layout(
            geometry: geometry, tileCount: tileCount, seed: 0,
            contentKind: .checkpointDerived,
            tileDigests: Array(repeating: Data(repeating: 0, count: 32), count: tileCount))
        var tiles = [Data]()
        for _ in 0..<tileCount {
            var tile = Data(count: provisional.tileStride)
            tile.withUnsafeMutableBytes { bytes in
                bytes.initializeMemory(as: UInt8.self, repeating: 0x20)
                for index in 0..<provisional.geometry.scaleBytes {
                    bytes[provisional.scaleOffsetInTile + index] = 121
                }
            }
            tiles.append(tile)
        }
        let layout = provisional
        var file = Data(QuantizedTileContainer.encodedHeader(layout))
        for tile in tiles { file.append(tile) }
        try file.write(to: url)
        return layout
    }
}

import Foundation
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// Integration tests for:
/// 1. Promoted shared `SAMDrafter` and compatibility `Qwen4SAMDrafter` typealias.
/// 2. Full-resident greedy decode loop in `DeepSeekV41RunEngine` wiring `SAMDrafter`
///    (`defaultStandaloneMinMatchLength = 2`, up to `K - 1 = 3` drafts) strictly when
///    `supportsSingleCBVerify` is true, producing identical token IDs & logits digest
///    against `K = 1` decode, while streamed runs never invoke verify.
/// 3. Opt-in `MINIRUN_V41_DSPARK_TRACE` instrument gating (`off` ignores, `fromEnvironment`
///    claims and writes valid binary trace header).
final class V41SAMVerifyIntegrationTests: XCTestCase {

    func testSharedSAMDrafterAndQwen4CompatibilityAlias() {
        var shared = SAMDrafter(maxTokens: 64)
        var alias: Qwen4SAMDrafter = SAMDrafter(maxTokens: 64)
        XCTAssertEqual(SAMDrafter.defaultStandaloneMinMatchLength, 2)
        XCTAssertEqual(Qwen4SAMDrafter.defaultStandaloneMinMatchLength, 2)
        XCTAssertEqual(SAMDrafter.defaultHybridMinMatchLength, 5)

        let history = [10, 20, 30, 40, 50, 10, 20]
        shared.extend(contentsOf: history)
        alias.extend(contentsOf: history)
        XCTAssertEqual(shared, alias)

        let match = shared.draft(
            after: 30, maxDrafts: 3,
            minMatchLength: SAMDrafter.defaultStandaloneMinMatchLength)
        XCTAssertEqual(match?.drafts, [40, 50, 10])
        XCTAssertEqual(match?.matchLength, 3)
        XCTAssertEqual(
            match,
            alias.draft(
                after: 30, maxDrafts: 3,
                minMatchLength: Qwen4SAMDrafter.defaultStandaloneMinMatchLength))
    }

    func testRunEngineWiresSAMDrafterStrictlyWhenFullResidentVerifySupported() async throws {
        // Periodic target sequence so SAMDrafter (minMatchLength = 2) triggers multiple
        // K = 2..4 verify cycles (with both full accept and partial rejection!).
        // Prompt: [1, 2, 3, 4, 5, 1, 2]
        // Expected greedy stream (12 tokens):
        //   prefill emits 3 (matching [1,2,3] -> SAM drafts [4, 5, 1]!)
        //   then [4, 5, 9, 1, 2, 3, 4, 5, 1, 2, 3]
        // Notice token `9` causes a forced partial rejection (`kept = 3` out of `K = 4`),
        // then `[1, 2]` matches again and drafts `[3, 4, 5]` (full accept `kept = 4`)!
        let prompt = [1, 2, 3, 4, 5, 1, 2]
        let greedyStream = [3, 4, 5, 9, 1, 2, 3, 4, 5, 1, 2, 3]

        func runEngine(supportsVerify: Bool) async throws -> (
            tokens: [Int], logitsDigest: String?, verifyCalls: Int, decodeCalls: Int, logs: [String]
        ) {
            let workDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("v41-sam-engine-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: workDir) }

            let workload = SAMVerifyFakeWorkload(
                greedyStream: greedyStream, supportsSingleCBVerify: supportsVerify)
            let factory = SAMVerifyFakeFactory(workload: workload)
            let runner = DeepSeekV41DecodeRunner(
                scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: greedyStream.count),
                factory: factory)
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
                case .finished(let summary): finished = summary
                case .log(let line): logs.append(line)
                default: break
                }
            }
            let summary = try XCTUnwrap(finished)
            let json = try XCTUnwrap(
                JSONSerialization.jsonObject(with: try XCTUnwrap(summary.resultJSON)) as? [String: Any])
            let tokens = try XCTUnwrap(json["generatedTokenIDs"] as? [Int])
            let digest = json["logitsSHA256"] as? String
            return (tokens, digest, workload.verifyCalls, workload.decodeCalls, logs)
        }

        let streamed = try await runEngine(supportsVerify: false)
        let fullRes = try await runEngine(supportsVerify: true)

        XCTAssertEqual(streamed.tokens, greedyStream)
        XCTAssertEqual(fullRes.tokens, greedyStream, "SAM verify must not alter a single token")
        XCTAssertEqual(fullRes.logitsDigest, streamed.logitsDigest, "terminal logits digest must match")
        XCTAssertEqual(streamed.verifyCalls, 0, "streamed run must never call verify")
        XCTAssertEqual(streamed.decodeCalls, greedyStream.count - 1)
        XCTAssertGreaterThan(fullRes.verifyCalls, 0, "full-resident run must execute SAM verify cycles")
        XCTAssertLessThan(
            fullRes.verifyCalls + fullRes.decodeCalls, streamed.decodeCalls,
            "SAM verify must reduce total main-model passes")
        XCTAssertTrue(fullRes.logs.contains { $0.contains("V4.1 SAM verify:") })
        XCTAssertFalse(streamed.logs.contains { $0.contains("V4.1 SAM verify:") })
    }

    func testDSparkTraceInstrumentGatingOffVsFromEnvironment() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("v41-dspark-gate-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let config = try loadMiniConfig()
        let tracePath = tmpDir.appendingPathComponent("trace.bin").path
        let env = [DeepSeekV41Instruments.dsparkTraceKey: tracePath]

        // `.off` (product App runs) must ignore `MINIRUN_V41_DSPARK_TRACE` and create no file.
        let offWriter = try DeepSeekV41Instruments.off.dsparkTrace(config: config, environment: env)
        XCTAssertNil(offWriter)
        XCTAssertFalse(FileManager.default.fileExists(atPath: tracePath))

        // `.fromEnvironment` (measurement arms) must create and initialize the binary trace header.
        let onWriter = try XCTUnwrap(
            try DeepSeekV41Instruments.fromEnvironment.dsparkTrace(config: config, environment: env))
        onWriter.close()
        let parsed = try DeepSeekV41DSparkTraceWriter.read(from: URL(fileURLWithPath: tracePath))
        XCTAssertEqual(parsed.header.layerCount, config.numberOfLayers)
        XCTAssertEqual(parsed.header.targetLayerIDs, config.draftTargetLayerIDs)
        XCTAssertTrue(parsed.records.isEmpty)
    }

    /// Audit A2(ii): Tight envelope headroom keeps `canLendSingleCBVerify == false`
    /// (and disables verify upon KV tier growth when headroom shrinks below
    /// `verifyScratchBytes(kvCapacity:) + SAMDrafter.estimatedMaxMemoryBytes`),
    /// leaving `0 B` of verify scratch allocated (`DECISIONS.md` entry 1).
    func testTightEnvelopeHeadroomDisablesSingleCBVerifyWithZeroVerifyScratchAllocated() throws {
        let published = try DeepSeekV41SlabWidthTests.publishedConfig()
        let passHeld = DeepSeekV41ProductMemoryBudget.nativePassHeldBytes(config: published)
        let kvTier1 = 8_192
        let kvTier2 = 262_144
        let chainAt1 = DeepSeekV41NativeChain.heldBytes(config: published, positions: kvTier1)
        let verifyAt1 = DeepSeekV41NativeChain.verifyScratchBytes(
            config: published, maxRows: DeepSeekV41NativeChain.maxVerifyRows, kvCapacity: kvTier1)
        let verifyAt2 = DeepSeekV41NativeChain.verifyScratchBytes(
            config: published, maxRows: DeepSeekV41NativeChain.maxVerifyRows, kvCapacity: kvTier2)
        let samBytes = SAMDrafter.estimatedMaxMemoryBytes
        XCTAssertGreaterThan(verifyAt2, verifyAt1, "larger KV capacity increases candidateMasks bytes")

        let base = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        func policyWithPinnedLendable(_ lendable: UInt64) -> DeepSeekV41ProductMemoryBudget.Policy {
            DeepSeekV41ProductMemoryBudget.Policy(
                name: "test-tight-\(lendable)",
                transientExecutionBytes: base.transientExecutionBytes,
                pinnedTransientExecutionBytes: base.pinnedTransientExecutionBytes,
                pinnedTransientBytesPerBlock: base.pinnedTransientBytesPerBlock,
                minimumBudgetBytes: base.minimumBudgetBytes,
                floorPromptTokens: base.floorPromptTokens,
                floorNewTokens: base.floorNewTokens,
                envelopePassTokens: base.envelopePassTokens,
                maximumPassTokens: base.maximumPassTokens,
                boundsLiveOperands: base.boundsLiveOperands,
                liveGatherOperandTokens: base.liveGatherOperandTokens,
                expertReadAhead: base.expertReadAhead,
                expertPoolSlots: base.expertPoolSlots,
                headWindowRows: base.headWindowRows,
                budgetOvershootAllowanceBytes: base.budgetOvershootAllowanceBytes,
                isExperimental: base.isExperimental,
                expertSlabSlotsPerProjection: base.expertSlabSlotsPerProjection,
                expertSpareEntryBuffers: base.expertSpareEntryBuffers,
                measuredTransientBytes: base.measuredTransientBytes,
                measuredPinnedTransientBytes: base.pinnedTransientExecutionBytes - lendable)
        }

        // 1. Tight envelope: enough for chain + pass, NOT enough for verify + SAMDrafter.
        let tightLendable = chainAt1 + passHeld + verifyAt1 + samBytes - 1
        let tightPolicy = policyWithPinnedLendable(tightLendable)
        XCTAssertTrue(
            DeepSeekV41ProductMemoryBudget.lendsNativePass(
                heldBytes: chainAt1 + passHeld, denseReadAheadBytes: 0,
                policy: tightPolicy, pinning: true),
            "tight policy still lends chain + pass")
        XCTAssertFalse(
            DeepSeekV41ArtifactWorkload.canLendSingleCBVerify(
                config: published, kvCapacity: kvTier1, nativePassHeldBytes: passHeld,
                denseReadAheadBytes: 0, pinning: true, policy: tightPolicy),
            "tight policy must refuse single-CB verify so 0 unpriced bytes are allocated")

        // 2. Exact-fit at kvTier1: verify allowed at 8K, disabled upon growing to 262K!
        let exactTier1Lendable = chainAt1 + passHeld + verifyAt1 + samBytes
        let tier1Policy = policyWithPinnedLendable(exactTier1Lendable)
        XCTAssertTrue(
            DeepSeekV41ArtifactWorkload.canLendSingleCBVerify(
                config: published, kvCapacity: kvTier1, nativePassHeldBytes: passHeld,
                denseReadAheadBytes: 0, pinning: true, policy: tier1Policy))
        XCTAssertFalse(
            DeepSeekV41ArtifactWorkload.canLendSingleCBVerify(
                config: published, kvCapacity: kvTier2, nativePassHeldBytes: passHeld,
                denseReadAheadBytes: 0, pinning: true, policy: tier1Policy),
            "growing KV tier must disable verify once headroom shrinks below verifyScratchBytes(kvTier2)")

        // 3. Shipped macOS product policy easily lends full-residency verify at 8K & 262K.
        XCTAssertTrue(
            DeepSeekV41ArtifactWorkload.canLendSingleCBVerify(
                config: published, kvCapacity: kvTier1, nativePassHeldBytes: passHeld,
                denseReadAheadBytes: 0, pinning: true, policy: base))
        XCTAssertTrue(
            DeepSeekV41ArtifactWorkload.canLendSingleCBVerify(
                config: published, kvCapacity: kvTier2, nativePassHeldBytes: passHeld,
                denseReadAheadBytes: 0, pinning: true, policy: base))
    }

    private func loadMiniConfig() throws -> DeepSeekV41Config {
        let jsonURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v41/model/model.json")
            .standardizedFileURL
        let root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: jsonURL)) as? [String: Any])
        let cfg = try XCTUnwrap(root["config"] as? [String: Any])
        return try DeepSeekV41Config(
            inferenceJSON: try JSONSerialization.data(withJSONObject: cfg["inference"]!),
            huggingFaceJSON: try JSONSerialization.data(withJSONObject: cfg["hugging_face"]!))
    }
}

// MARK: - Fake Workload for RunEngine SAM Verify Integration Test

private struct SAMVerifyFakeFactory: DeepSeekV41RunWorkloadFactory {
    let requiresRuntimeAuthority = false
    let workload: SAMVerifyFakeWorkload

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation, sentry: DeepSeekV41BudgetSentry,
        preparation: DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        workload
    }
}

private final class SAMVerifyFakeWorkload: DeepSeekV41RunWorkload, @unchecked Sendable {
    let blockCount = 4
    let vocabularySize = 32
    let eosTokenIDs: Set<Int> = [0]
    let maximumPositionCount = 256
    let sourceRepository = "test/v41"
    let sourceRevision = "fake"
    let expertPoolBudgetBytes: UInt64 = 1 << 20
    let readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? = nil
    let supportsSingleCBVerify: Bool

    private let greedyStream: [Int]
    private var cursor = 0
    private(set) var decodeCalls = 0
    private(set) var verifyCalls = 0

    init(greedyStream: [Int], supportsSingleCBVerify: Bool) {
        self.greedyStream = greedyStream
        self.supportsSingleCBVerify = supportsSingleCBVerify
    }

    private func makeStep(for emitIndex: Int) -> DeepSeekV41WorkloadStep {
        let tok = greedyStream[emitIndex]
        var logits = [Float](repeating: -1.0, count: vocabularySize)
        logits[tok] = 5.0 + Float(emitIndex) * 0.125
        return DeepSeekV41WorkloadStep(
            tokenID: tok, logits: logits, completedBlocks: blockCount)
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
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        onBlockCompleted(blockCount, blockCount)
        let step = makeStep(for: 0)
        cursor = 1
        return step
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        decodeCalls += 1
        onBlockCompleted(blockCount, blockCount)
        let step = makeStep(for: cursor)
        cursor += 1
        return step
    }

    func verify(
        candidateTokens: [Int], maxEmit: Int, eosTokenIDs: Set<Int>,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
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

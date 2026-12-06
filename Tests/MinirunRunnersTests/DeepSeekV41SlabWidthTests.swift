import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The slab width a run gets when it states none, the width it gets when it
/// states one, and the run record's reads and hits by phase.
///
/// The ladder is held by arithmetic at the published geometry: a slot costs
/// 3 x 6,266,880 B, so twelve slots cost 75,202,560 B more than eight and
/// twenty cost 225,607,680 B more. A wider rung is paid for out of the headroom
/// the eight-slot plan leaves at the policy's ceilings, so each step is the
/// policy floor plus that difference, and both floors keep eight.
final class DeepSeekV41SlabWidthTests: XCTestCase {
    private typealias Budget = DeepSeekV41ProductMemoryBudget

    private static func slabBytes(_ slots: Int) -> UInt64? {
        Budget.slabExpertPoolBytes(slotsPerProjection: slots)
    }

    static func publishedConfig() throws -> DeepSeekV41Config {
        let directory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v41")
            .standardizedFileURL
        return try DeepSeekV41Config(
            inferenceJSON: try Data(
                contentsOf: directory.appendingPathComponent("inference-config.json")),
            huggingFaceJSON: try Data(
                contentsOf: directory.appendingPathComponent("config.json")))
    }

    private func width(
        _ budget: UInt64, _ policy: Budget.Policy, cache: UInt64 = 0
    ) throws -> Int {
        try Budget.budgetExpertSlabSlotsPerProjection(
            declaredBudgetBytes: budget, config: Self.publishedConfig(), mlxCacheBytes: cache,
            slabBytes: Self.slabBytes(_:), policy: policy)
    }

    // MARK: - The ladder

    func testBothPoliciesClimbEightTwelveTwenty() {
        for policy in [Budget.macOSProductPolicy, Budget.iOSProductPolicy] {
            XCTAssertEqual(policy.expertSlabSlotLadder, [8, 12, 20], policy.name)
        }
        XCTAssertEqual(Self.slabBytes(8), 150_405_120)
        XCTAssertEqual(Self.slabBytes(12), 225_607_680)
        XCTAssertEqual(Self.slabBytes(20), 376_012_800)
    }

    /// macOS: eight at and below the 3.41 GB floor, twelve from 3,485,202,560 B,
    /// twenty from 3,635,607,680 B.
    func testTheMacLadderAtTheFloorAndEitherSideOfEachStep() throws {
        let policy = Budget.macOSProductPolicy
        XCTAssertEqual(
            policy.minimumBudgetBytes, 3_410_000_000,
            "3.41 GB since 2026-12-04, for the retained host term")
        XCTAssertEqual(3_410_000_000 + 75_202_560, 3_485_202_560)
        XCTAssertEqual(3_410_000_000 + 225_607_680, 3_635_607_680)
        let expected: [(UInt64, Int)] = [
            (3_409_999_999, 8),
            (3_410_000_000, 8),
            (3_435_591_168, 8),  // twelve's own requirement: the floor's padding is not headroom
            (3_485_202_559, 8),
            (3_485_202_560, 12),
            (3_635_607_679, 12),
            (3_635_607_680, 20),
            (15_000_000_000, 20),
        ]
        for (budget, slots) in expected {
            XCTAssertEqual(try width(budget, policy), slots, "macOS at \(budget)")
        }
    }

    /// iOS: eight at the 1.9 GB floor even though twelve's own requirement,
    /// 1,833,584,128 B, is below it; twelve from 1,975,202,560 B, twenty from
    /// 2,125,607,680 B.
    func testTheIPhoneLadderAtTheFloorAndEitherSideOfEachStep() throws {
        let policy = Budget.iOSProductPolicy
        XCTAssertEqual(policy.minimumBudgetBytes, 1_900_000_000, "the floor did not move")
        let expected: [(UInt64, Int)] = [
            (1_899_999_999, 8),
            (1_900_000_000, 8),
            (1_975_202_559, 8),
            (1_975_202_560, 12),
            (2_125_607_679, 12),
            (2_125_607_680, 20),
            (8_000_000_000, 20),
        ]
        for (budget, slots) in expected {
            XCTAssertEqual(try width(budget, policy), slots, "iOS at \(budget)")
        }
    }

    /// Whatever width the ladder picks, the plan at that width is admitted at
    /// the policy's ceilings and partitions the declared budget, and at the
    /// floors it is the eight-slot plan with its padding unchanged.
    func testTheChosenWidthsPlanIsAdmittedAndTheFloorsAreUnchanged() throws {
        let config = try Self.publishedConfig()
        let cases: [(Budget.Policy, [UInt64], UInt64)] = [
            (
                Budget.macOSProductPolicy,
                [3_410_000_000, 3_485_202_560, 3_500_000_000, 3_635_607_680, 15_000_000_000],
                49_187_614
            ),
            (
                Budget.iOSProductPolicy,
                [1_900_000_000, 1_975_202_560, 2_000_000_000, 2_125_607_680, 8_000_000_000],
                141_265_438
            ),
        ]
        for (policy, budgets, floorPadding) in cases {
            for budget in budgets {
                let slots = try width(budget, policy)
                let plan = try Budget.plan(
                    declaredBudgetBytes: budget, config: config,
                    promptTokenCount: policy.floorPromptTokens,
                    maximumNewTokens: policy.floorNewTokens,
                    expertPoolBytes: try XCTUnwrap(Self.slabBytes(slots)), mlxCacheBytes: 0,
                    policy: policy, gatherStacksOperands: false)
                XCTAssertTrue(plan.isAdmitted, "\(policy.name) \(slots) slots at \(budget)")
                XCTAssertTrue(plan.accountsForDeclaredBudget, "\(policy.name) at \(budget)")
                if budget == policy.minimumBudgetBytes {
                    XCTAssertEqual(slots, 8)
                    XCTAssertEqual(plan.requiredBudgetBytes, policy.minimumBudgetBytes)
                    XCTAssertEqual(plan.productFloorPaddingBytes, floorPadding, policy.name)
                }
            }
        }
    }

    /// The MLX cache a stated run reserves is a term of the same plan, so it
    /// moves each step by its size once it no longer fits in the padding.
    func testACacheInThePlanMovesTheSteps() throws {
        let policy = Budget.macOSProductPolicy
        // 3,360,812,386 + 100,000,000 = 3,460,812,386 required at eight slots
        // (the context transient priced since 2026-12-05).
        XCTAssertEqual(try width(3_536_014_945, policy, cache: 100_000_000), 8)
        XCTAssertEqual(try width(3_536_014_946, policy, cache: 100_000_000), 12)
    }

    // MARK: - Explicit against budget-derived

    private func resolve(
        _ knobs: RunKnobs, budget: UInt64 = 3_410_000_000
    ) throws -> DeepSeekV41EffectiveKnobs {
        try DeepSeekV41EffectiveKnobs.resolve(
            knobs, scale: .product, declaredBudgetBytes: budget)
    }

    func testAWidthTheRunDidNotStateIsBudgetDerivedAndTheRecordSaysSo() throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        let derived = try resolve(knobs)
        XCTAssertEqual(derived.expertSlabSlotsSource, .budget)
        XCTAssertEqual(derived.asStrings["expertSlabSlotsSource"], "budget")

        knobs.expertSlabSlots = 12
        let stated = try resolve(knobs)
        XCTAssertEqual(stated.expertSlabSlotsSource, .explicit)
        XCTAssertEqual(stated.expertSlabSlotsPerProjection, 12)
        XCTAssertEqual(stated.asStrings["expertSlabSlotsSource"], "explicit")

        // A copying run records neither.
        XCTAssertNil(try resolve(RunKnobs()).asStrings["expertSlabSlotsSource"])
    }

    /// Twelve stated at the Mac floor does not fit an eleven-token chat and is
    /// refused before anything is read, by the plan's own number.
    func testAnExplicitWidthThatDoesNotFitIsRefused() async throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        knobs.expertSlabSlots = 12
        let prompt = Array(1...11)
        let expected = try Budget.plan(
            declaredBudgetBytes: 3_410_000_000, config: Self.publishedConfig(),
            promptTokenCount: prompt.count, maximumNewTokens: 2,
            expertPoolBytes: 225_607_680, mlxCacheBytes: 0, gatherStacksOperands: false)
        XCTAssertFalse(expected.isAdmitted)
        do {
            _ = try await run(knobs: knobs, prompt: prompt, budget: 3_410_000_000)
            XCTFail("twelve slab slots at the Mac floor were accepted")
        } catch let error as RunError {
            XCTAssertEqual(
                error,
                .budgetBelowMinimum(
                    declared: 3_410_000_000, minimum: expected.requiredBudgetBytes,
                    model: .deepseekV41Flash))
        } catch {
            XCTFail("refused with \(error), not by the plan")
        }

        // The same width at a budget that holds it runs, and is recorded as stated.
        let record = try await run(knobs: knobs, prompt: prompt, budget: 3_475_202_560)
        XCTAssertEqual(record.configuration["expertSlabSlotsPerProjection"], "12")
        XCTAssertEqual(record.configuration["expertSlabSlotsSource"], "explicit")
    }

    /// The width the artifact was opened with is the one the record and the
    /// acceptance state, not the floor width the knobs held before it opened.
    func testTheRecordStatesTheWidthTheBudgetChose() async throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        let atFloor = try await run(knobs: knobs, prompt: [1, 2, 3], budget: 3_410_000_000)
        XCTAssertEqual(atFloor.configuration["expertSlabSlotsPerProjection"], "8")
        XCTAssertEqual(atFloor.configuration["expertSlabSlotsSource"], "budget")
        XCTAssertEqual(atFloor.acceptedSlabSlots, 8)

        let wider = try await run(knobs: knobs, prompt: [1, 2, 3], budget: 3_635_607_680)
        XCTAssertEqual(wider.configuration["expertSlabSlotsPerProjection"], "20")
        XCTAssertEqual(wider.configuration["expertSlabSlotsSource"], "budget")
        XCTAssertEqual(wider.acceptedSlabSlots, 20)
        XCTAssertEqual(wider.expertPoolBytes, 376_012_800)
    }

    // MARK: - Reads and hits by phase

    /// Every pass before the first token is prefill, replayed ids included,
    /// and the record's four counts sum to its two totals. The fake counts
    /// three reads and two hits a pass against whatever phase the engine set.
    func testTheRecordSplitsReadsAndHitsAtTheFirstToken() async throws {
        // A seven-id prompt replayed as a three-id block and four passes, then
        // two decode passes: five prefill passes and two decode passes.
        let record = try await run(
            knobs: RunKnobs(), prompt: Array(1...7), budget: 3_410_000_000,
            firstBlockTokens: 3, newTokens: 3)
        XCTAssertEqual(record.prefill, DeepSeekV41ExpertTileCounts(reads: 15, hits: 10))
        XCTAssertEqual(record.decode, DeepSeekV41ExpertTileCounts(reads: 6, hits: 4))
        XCTAssertEqual(record.prefill.reads + record.decode.reads, record.totals.reads)
        XCTAssertEqual(record.prefill.hits + record.decode.hits, record.totals.hits)
        XCTAssertEqual(record.totals, DeepSeekV41ExpertTileCounts(reads: 21, hits: 14))
    }

    // MARK: - Driving the engine

    private struct Record {
        let configuration: [String: String]
        let prefill: DeepSeekV41ExpertTileCounts
        let decode: DeepSeekV41ExpertTileCounts
        let totals: DeepSeekV41ExpertTileCounts
        let acceptedSlabSlots: Int?
        let expertPoolBytes: UInt64?
    }

    private func run(
        knobs: RunKnobs, prompt: [Int], budget: UInt64,
        firstBlockTokens: Int? = nil, newTokens: Int = 2
    ) async throws -> Record {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "v41-slab-width-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let runner = DeepSeekV41DecodeRunner(
            scale: .product,
            factory: SlabWidthFakeFactory(
                config: try Self.publishedConfig(), firstBlockTokens: firstBlockTokens),
            logitsDump: nil)
        let session = try runner.start(
            RunRequest(
                model: .deepseekV41Flash,
                artifact: ArtifactReference(root: root),
                prompt: .tokenIDs(prompt),
                memoryBudgetBytes: budget,
                maximumNewTokens: newTokens,
                knobs: knobs,
                workingDirectory: root))
        var accepted: RunAcceptance?
        var summary: RunSummary?
        for try await event in session.events {
            switch event {
            case .accepted(let acceptance): accepted = acceptance
            case .finished(let finished): summary = finished
            default: break
            }
        }
        let json = try XCTUnwrap(summary?.resultJSON)
        let document = try XCTUnwrap(
            JSONSerialization.jsonObject(with: json) as? [String: Any])
        func int(_ key: String) throws -> Int { try XCTUnwrap(document[key] as? Int, key) }
        let plan = document["productMemoryPlan"] as? [String: Any]
        return Record(
            configuration: try XCTUnwrap(document["configuration"] as? [String: String]),
            prefill: DeepSeekV41ExpertTileCounts(
                reads: try int("prefillExpertTileReads"), hits: try int("prefillExpertTileHits")),
            decode: DeepSeekV41ExpertTileCounts(
                reads: try int("decodeExpertTileReads"), hits: try int("decodeExpertTileHits")),
            totals: DeepSeekV41ExpertTileCounts(
                reads: try int("expertTileReads"), hits: try int("expertTileHits")),
            acceptedSlabSlots: accepted?.effectiveKnobs.expertSlabSlots,
            expertPoolBytes: (plan?["expertPoolBytes"] as? NSNumber)?.uint64Value)
    }
}

// MARK: - A workload priced like the product and counted like a pool

/// Opens no artifact. It chooses its slab width the way the artifact factory
/// does, prices its plan with the product plan over the published
/// configuration, and counts three reads and two hits a pass against the phase
/// the engine last set.
private struct SlabWidthFakeFactory: DeepSeekV41RunWorkloadFactory {
    let config: DeepSeekV41Config
    let firstBlockTokens: Int?
    let requiresRuntimeAuthority = false

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        preparation: @escaping DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        try cancellation.check()
        var slots: Int?
        if knobs.expertSlabPool, knobs.expertSlabSlotsSource == .explicit {
            slots = knobs.expertSlabSlotsPerProjection
        } else if knobs.expertSlabPool {
            slots = try DeepSeekV41ProductMemoryBudget.budgetExpertSlabSlotsPerProjection(
                declaredBudgetBytes: request.memoryBudgetBytes, config: config,
                mlxCacheBytes: 0,
                slabBytes: { DeepSeekV41ProductMemoryBudget.slabExpertPoolBytes(slotsPerProjection: $0) })
        }
        return SlabWidthFakeWorkload(
            config: config, slabSlots: slots, firstBlockTokens: firstBlockTokens)
    }
}

private final class SlabWidthFakeWorkload: DeepSeekV41RunWorkload {
    private let config: DeepSeekV41Config
    private let firstBlockTokens: Int?
    private var phase = DeepSeekV41ExpertCountingPhase.prefill
    private var counts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    let expertSlabSlotsPerProjection: Int?
    let expertPoolBudgetBytes: UInt64

    init(config: DeepSeekV41Config, slabSlots: Int?, firstBlockTokens: Int?) {
        self.config = config
        self.firstBlockTokens = firstBlockTokens
        self.expertSlabSlotsPerProjection = slabSlots
        self.expertPoolBudgetBytes =
            slabSlots.flatMap {
                DeepSeekV41ProductMemoryBudget.slabExpertPoolBytes(slotsPerProjection: $0)
            } ?? 125_337_600
    }

    let blockCount = 1
    let vocabularySize = 32
    let eosTokenIDs: Set<Int> = [31]
    let maximumPositionCount = 64
    let sourceRepository = "deepseek-ai/DeepSeek-V4.1-Flash"
    let sourceRevision = "df42c109f1defefcbfcedbe7d905718a12266e40"
    var readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? { nil }

    var expertTileReads: Int { counts.reduce(0) { $0 + $1.reads } }
    var expertTileHits: Int { counts.reduce(0) { $0 + $1.hits } }
    func countExpertTiles(as phase: DeepSeekV41ExpertCountingPhase) { self.phase = phase }
    func expertTileCounts(
        _ phase: DeepSeekV41ExpertCountingPhase
    ) -> DeepSeekV41ExpertTileCounts { counts[phase.rawValue] }

    func productMemoryPlan(
        declaredBudgetBytes: UInt64,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64,
        firstBlockTokenCount: Int,
        prefillPassTokens: Int?,
        laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: declaredBudgetBytes, config: config,
            promptTokenCount: promptTokenCount, maximumNewTokens: maximumNewTokens,
            expertPoolBytes: expertPoolBudgetBytes, mlxCacheBytes: mlxCacheBytes,
            pinnedDeterministicBytes: pinnedDeterministicBytes,
            gatherStacksOperands: expertSlabSlotsPerProjection == nil,
            firstBlockTokenCount: firstBlockTokenCount,
            prefillPassTokens: prefillPassTokens,
            laterBlockTokenCount: laterBlockTokenCount)
    }

    func schedulePrompt(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int
    ) throws -> DeepSeekV41PromptSchedule {
        try DeepSeekV41PromptSchedule.make(
            prompt: tokenIDs, firstBlockTokens: firstBlockTokens ?? tokenIDs.count,
            restored: nil,
            unusableReason: firstBlockTokens == nil ? nil : "no session state was found")
    }

    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
    }

    private func pass(
        cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        try cancellationCheck()
        counts[phase.rawValue].reads += 3
        counts[phase.rawValue].hits += 2
        onBlockCompleted(1, 1)
        var logits = [Float](repeating: 0, count: vocabularySize)
        logits[9] = 1
        return DeepSeekV41WorkloadStep(tokenID: 9, logits: logits, completedBlocks: 1)
    }

    func validateTerminalBinding() throws {}
    func shutdown() {}
}

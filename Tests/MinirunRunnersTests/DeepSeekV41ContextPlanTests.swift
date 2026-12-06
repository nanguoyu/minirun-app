import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// How long a V4.1 conversation a budget holds, from the configuration.
///
/// Since 2026-12-05 the length of a conversation is not a platform constant:
/// it is the largest context whose plan is admitted at the budget the run
/// declares (`DeepSeekV41ProductMemoryBudget.maximumContextPositions`). These
/// pin the per-position term, the floors' contexts and the device table in
/// `docs/experiments/2026-12-05-v41-context-transient.md`.
final class DeepSeekV41ContextPlanTests: XCTestCase {
    private typealias Budget = DeepSeekV41ProductMemoryBudget
    private static let halfTile: UInt64 = 6_266_880
    private static let pool: UInt64 = 20 * halfTile

    private static func publishedConfig() throws -> DeepSeekV41Config {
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

    private static func retainedHost(_ policy: Budget.Policy) -> UInt64 {
        policy.expertSpareEntryBuffers == 5 ? 73_850_880 : 48_783_360
    }

    private static func context(
        _ policy: Budget.Policy, budget: UInt64, pinned: UInt64 = 0, cache: UInt64 = 0
    ) throws -> Int {
        try Budget.maximumContextPositions(
            declaredBudgetBytes: budget, config: publishedConfig(),
            expertPoolBytes: pool, mlxCacheBytes: cache, pinnedDeterministicBytes: pinned,
            expertTileStrideBytes: halfTile, retainedHostBytes: retainedHost(policy),
            policy: policy)
    }

    /// **4,638 B a position at the published geometry**: 3,200 B of retained
    /// state, 256 B of index keys the ratio-1 source copies when it appends,
    /// and 1,182 B of scoring transient over its keys. The constant a
    /// settings field reads is this number.
    func testThePerPositionTermIsTheConfigsAndTheConstantAgrees() throws {
        let config = try Self.publishedConfig()
        XCTAssertEqual(try Budget.contextBytesPerPosition(config: config), 4_638)
        XCTAssertEqual(Budget.publishedContextBytesPerPosition, 4_638)
        XCTAssertEqual(Budget.publishedPositionCount, config.maximumPositionCount)
        XCTAssertEqual(
            try Budget.contextTransientBytes(
                config: config, positions: 4_096, transientExecutionBytes: .max),
            4_096 * 1_182)
    }

    /// The per-pass concatenation the decode path no longer makes, from the
    /// geometry: the ring and `positions / ratio` compressed rows of 1,024 B
    /// on each of the 38 blocks with a compression ratio. Stated here so the
    /// numbers in the record are arithmetic someone can rerun.
    func testTheRemovedConcatenationWasThisManyBytesAPass() throws {
        let config = try Self.publishedConfig()
        func joined(_ positions: Int) throws -> (total: Int, widest: Int) {
            var total = 0
            var widest = 0
            for block in 0..<config.numberOfLayers {
                let ratio = try config.compressionRatio(block: block)
                guard ratio > 0 else { continue }
                let bytes =
                    (config.slidingWindow + positions / ratio) * config.attentionHeadDimension * 2
                total += bytes
                widest = max(widest, bytes)
            }
            return (total, widest)
        }
        XCTAssertEqual(try joined(1_023).total, 35_350_528)
        XCTAssertEqual(try joined(4_096).total, 126_615_552)
        XCTAssertEqual(try joined(32_768).total, 978_059_264)
        XCTAssertEqual(try joined(32_768).widest, 33_685_504)
        // What replaces it on each block: the ring and the Top-K's rows.
        XCTAssertEqual(
            (config.slidingWindow + config.indexTopK) * config.attentionHeadDimension * 2,
            655_360)
    }

    /// **Each floor holds a little more than the conversation it is priced
    /// at**, because its padding buys positions: 1,110 on the Mac (the floor
    /// is priced at 1,023) and 1,598 on the iPhone (575).
    func testEachFloorHoldsItsOwnConversationAndItsPaddingsWorth() throws {
        for (policy, expected) in [
            (Budget.macOSProductPolicy, 1_110), (Budget.iOSProductPolicy, 1_598),
        ] {
            let positions = try Self.context(policy, budget: policy.minimumBudgetBytes)
            XCTAssertEqual(positions, expected, policy.name)
            XCTAssertGreaterThanOrEqual(
                positions, policy.floorPromptTokens + policy.floorNewTokens - 1, policy.name)
            let at = try Budget.plan(
                declaredBudgetBytes: policy.minimumBudgetBytes, config: Self.publishedConfig(),
                promptTokenCount: 1, maximumNewTokens: positions, expertPoolBytes: Self.pool,
                mlxCacheBytes: 0, expertTileStrideBytes: Self.halfTile,
                retainedHostBytes: Self.retainedHost(policy), policy: policy)
            XCTAssertTrue(at.isAdmitted && at.accountsForDeclaredBudget, policy.name)
            let past = try Budget.plan(
                declaredBudgetBytes: policy.minimumBudgetBytes, config: Self.publishedConfig(),
                promptTokenCount: 1, maximumNewTokens: positions + 1, expertPoolBytes: Self.pool,
                mlxCacheBytes: 0, expertTileStrideBytes: Self.halfTile,
                retainedHostBytes: Self.retainedHost(policy), policy: policy)
            XCTAssertFalse(past.isAdmitted, policy.name)
        }
    }

    /// **The device table.** Nothing in the function knows a device: an 8 GB
    /// iPhone (about 5.0 GB for one app), the iPad mini's 11.60 GB, and 32, 64
    /// and 512 GB Macs differ only in the budget and the policy. Every budget
    /// from about 8.5 GB holds the checkpoint's whole 1,048,576 positions with
    /// nothing pinned; the iPhone's 5.0 GB holds 599,916.
    func testTheContextScalesWithTheBudgetUpToTheCheckpoint() throws {
        let rows: [(Budget.Policy, UInt64, Int)] = [
            (Budget.iOSProductPolicy, 5_000_000_000, 599_916),
            (Budget.iOSProductPolicy, 11_600_000_000, 1_048_576),
            (Budget.macOSProductPolicy, 34_359_738_368, 1_048_576),
            (Budget.macOSProductPolicy, 68_719_476_736, 1_048_576),
            (Budget.macOSProductPolicy, 549_755_813_888, 1_048_576),
        ]
        for (policy, budget, expected) in rows {
            XCTAssertEqual(
                try Self.context(policy, budget: budget), expected, "\(policy.name) at \(budget)")
        }
        // Monotone in the budget.
        var previous = 0
        for budget in stride(from: UInt64(3_410_000_000), through: 9_000_000_000, by: 250_000_000) {
            let positions = try Self.context(Budget.macOSProductPolicy, budget: budget)
            XCTAssertGreaterThanOrEqual(positions, previous)
            previous = positions
        }
        XCTAssertEqual(previous, 1_048_576)
    }

    /// **Pinning and context share the budget.** A Mac that pins every dense
    /// block and the output head (8,729,882,048 B) prices the pinning run's
    /// 5.2 GB envelope, the 512 MiB MLX cache and the 256 MiB pin margin, and
    /// still holds the whole checkpoint at 32 GB and above.
    func testAWholeDensePinLeavesTheMacsTheWholeCheckpoint() throws {
        let pinning = Budget.Policy(
            name: "macOS pinning",
            transientExecutionBytes: 5_200_000_000,
            pinnedTransientExecutionBytes: 5_200_000_000,
            minimumBudgetBytes: Budget.macOSProductPolicy.minimumBudgetBytes,
            floorPromptTokens: 768, floorNewTokens: 256, envelopePassTokens: 768,
            boundsLiveOperands: true, liveGatherOperandTokens: nil, expertReadAhead: 6,
            expertPoolSlots: 20, headWindowRows: 4_096,
            budgetOvershootAllowanceBytes: 192_000_000, isExperimental: false)
        let pinned: UInt64 = 8_729_882_048 + 268_435_456
        XCTAssertEqual(
            try Self.context(pinning, budget: 34_359_738_368, pinned: pinned, cache: 536_870_912),
            1_048_576)
        XCTAssertEqual(
            try Self.context(pinning, budget: 11_600_000_000, pinned: pinned, cache: 536_870_912),
            0, "the iPad mini cannot pin everything at any context")
    }

    /// The reply a settings field offers is an upper bound from the budget,
    /// and a new chat asks for the floor's reply.
    func testTheReplyCeilingIsTheFloorsConversationAndTheBudgetAboveIt() {
        let mac = Budget.macOSProductPolicy
        XCTAssertEqual(Budget.replyCeiling(declaredBudgetBytes: mac.minimumBudgetBytes, policy: mac), 1_023)
        XCTAssertEqual(
            Budget.replyCeiling(declaredBudgetBytes: mac.minimumBudgetBytes + 4_638_000, policy: mac),
            2_023)
        XCTAssertEqual(
            Budget.replyCeiling(declaredBudgetBytes: 549_755_813_888, policy: mac), 1_048_576)
        XCTAssertEqual(
            Budget.replyCeiling(declaredBudgetBytes: 1_000, policy: Budget.iOSProductPolicy), 575)
    }

    /// No length is held to a limit: a first block past the envelope's pass
    /// is priced by its pass, and a long conversation whose first turn is
    /// short is a question for the budget alone.
    func testNoBlockIsHeldToALength() throws {
        let policy = Budget.macOSProductPolicy
        let block = try Budget.plan(
            declaredBudgetBytes: .max, config: Self.publishedConfig(),
            promptTokenCount: 769, maximumNewTokens: 1, expertPoolBytes: Self.pool,
            mlxCacheBytes: 0, policy: policy)
        XCTAssertEqual(block.prefillPassTokens, 769, "an unbounded budget takes one pass")
        XCTAssertGreaterThan(block.prefillPassTransientBytes, 0)
        let long = try Budget.plan(
            declaredBudgetBytes: 34_359_738_368, config: Self.publishedConfig(),
            promptTokenCount: 30_000, maximumNewTokens: 2_769, expertPoolBytes: Self.pool,
            mlxCacheBytes: 0, policy: policy, firstBlockTokenCount: 19)
        XCTAssertTrue(long.isAdmitted)
        XCTAssertEqual(long.contextTransientBytes, 32_768 * 1_182)
    }

    /// Every run record says how far this build has been compared with the
    /// reference and whether the run went past it.
    func testTheRecordStatesTheComparedRange() throws {
        let inside = DeepSeekV41ReferenceCoverage(promptTokenCount: 19, generatedTokenCount: 700)
        XCTAssertEqual(inside.comparedThroughPosition, 717)
        XCTAssertEqual(inside.highestPositionReached, 717)
        XCTAssertFalse(inside.beyondComparedRange)
        let past = DeepSeekV41ReferenceCoverage(promptTokenCount: 19, generatedTokenCount: 701)
        XCTAssertTrue(past.beyondComparedRange)
        let none = DeepSeekV41ReferenceCoverage(promptTokenCount: 19, generatedTokenCount: 0)
        XCTAssertEqual(none.highestPositionReached, -1)
        let json = try JSONEncoder().encode(past)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: json) as? [String: Any])
        XCTAssertEqual(object["beyondComparedRange"] as? Bool, true)
    }
}

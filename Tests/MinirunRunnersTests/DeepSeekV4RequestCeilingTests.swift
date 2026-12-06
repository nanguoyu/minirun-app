import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// DeepSeek V4's prompt and reply ceilings are what the declared budget holds
/// under the complete product plan, not the 512 and 64 of the arm that
/// measured the transient envelope.
///
/// A request inside that arm (at most 512 prompt ids and 575 positions) adds
/// no length transient, so every plan the 2 GB floor was accepted against is
/// unchanged. Past it, the growth the code allocates is priced
/// (``DeepSeekV4LengthTransient``) and the request is admitted or refused,
/// with its shortfall, by the budget alone. The one unmeasured term, the
/// prefill's attention products, is recorded and never refuses.
final class DeepSeekV4RequestCeilingTests: XCTestCase {

    private static let gib: UInt64 = 1 << 30
    /// 20 slots of the published 4,456,448 B tile stride
    /// (`docs/experiments/2026-08-17-v4-backend-lifetime.md`).
    private static let pool: UInt64 = 89_128_960

    private static func officialConfig() throws -> DeepSeekV4Config {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Fixtures/deepseek-v4/current-official-config.json")
            .standardizedFileURL
        return try DeepSeekV4Config(contentsOf: url)
    }

    /// The scale the App builds for a budget, and its default MLX cache.
    private static func scale(_ budget: UInt64) -> DeepSeekV4DecodeRunner.Scale {
        budget > DeepSeekV4ProductMemoryBudget.minimumBudgetBytes
            ? .dial(budgetBytes: budget) : .product
    }

    private static func cache(_ budget: UInt64) -> UInt64 {
        UInt64(
            DeepSeekV4EffectiveKnobs.defaultMLXCacheLimitBytes(
                scale: scale(budget), declaredBudgetBytes: budget))
    }

    func testTheReferenceRequestAddsNothingAndKeepsTheTwoGigabyteFloor() throws {
        let config = try Self.officialConfig()
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.bytes(
                config: config, promptTokenCount: 512, maximumNewTokens: 64),
            0)
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.bytes(
                config: config, promptTokenCount: 1, maximumNewTokens: 64),
            0)
        XCTAssertGreaterThan(
            try DeepSeekV4LengthTransient.bytes(
                config: config, promptTokenCount: 513, maximumNewTokens: 1),
            0)
        XCTAssertGreaterThan(
            try DeepSeekV4LengthTransient.bytes(
                config: config, promptTokenCount: 512, maximumNewTokens: 65),
            0)
        let plan = try DeepSeekV4ProductMemoryBudget.plan(
            declaredBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            config: config, promptTokenCount: 512, maximumNewTokens: 64,
            expertPoolBytes: Self.pool, mlxCacheBytes: 0)
        XCTAssertEqual(plan.lengthTransientBytes, 0)
        XCTAssertTrue(plan.isAdmitted)
        XCTAssertTrue(plan.accountsForDeclaredBudget)
    }

    /// The per-token prefill sum and the host term, at the published geometry.
    func testTheLinearTermsAtThePublishedGeometry() throws {
        let config = try Self.officialConfig()
        XCTAssertEqual(try DeepSeekV4LengthTransient.linearBytesPerPromptToken(config), 2_075_280)
        XCTAssertGreaterThanOrEqual(
            DeepSeekV4LengthTransient.hostBytesPerReplyToken,
            UInt64(3 * MemoryLayout<Int>.stride + MemoryLayout<DeepSeekV4PhaseMetrics>.stride))
        // The priced prefill growth over the measured 512-id arm.
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.prefillBytes(config: config, promptTokenCount: 513),
            2_146_960)
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.prefillBytes(config: config, promptTokenCount: 4_096),
            9_634_444_800)
    }

    /// The attention products' unmeasured upper bound is stated, recorded in
    /// the plan, and never decides admission.
    func testTheUnmeasuredAttentionBoundIsRecordedButNotAdmittedAgainst() throws {
        let config = try Self.officialConfig()
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.unmeasuredPrefillAttentionBoundBytes(
                config: config, promptTokenCount: 512),
            0)
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.unmeasuredPrefillAttentionBoundBytes(
                config: config, promptTokenCount: 513),
            23_672_651_776)
        XCTAssertEqual(
            try DeepSeekV4LengthTransient.unmeasuredPrefillAttentionBoundBytes(
                config: config, promptTokenCount: 4_096),
            547_490_889_728)

        // 546 ids at the 2 GB floor: the exact terms fit, the bound is 25.9 GB,
        // and the plan admits the request and records the bound beside it.
        let plan = try DeepSeekV4ProductMemoryBudget.plan(
            declaredBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            config: config, promptTokenCount: 546, maximumNewTokens: 64,
            expertPoolBytes: Self.pool, mlxCacheBytes: 0)
        XCTAssertTrue(plan.isAdmitted)
        XCTAssertTrue(plan.accountsForDeclaredBudget)
        XCTAssertEqual(
            plan.unmeasuredPrefillAttentionBoundBytes,
            try DeepSeekV4LengthTransient.unmeasuredPrefillAttentionBoundBytes(
                config: config, promptTokenCount: 546))
        XCTAssertGreaterThan(
            plan.unmeasuredPrefillAttentionBoundBytes,
            DeepSeekV4ProductMemoryBudget.minimumBudgetBytes)

        // One id more needs more than the floor by the exact terms alone, and
        // the shortfall it names is theirs, not the bound's.
        let over = try DeepSeekV4ProductMemoryBudget.plan(
            declaredBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            config: config, promptTokenCount: 547, maximumNewTokens: 64,
            expertPoolBytes: Self.pool, mlxCacheBytes: 0)
        XCTAssertFalse(over.isAdmitted)
        XCTAssertLessThan(over.shortfallBytes, 10_000_000)
        XCTAssertEqual(
            over.requiredBudgetBytes,
            over.transientExecutionBytes + over.lengthTransientBytes + over.retainedStateBytes
                + over.replacementLayerStateBytes + over.expertPoolBytes + over.mlxCacheBytes)
    }

    /// The closed-form row sum is the sum it replaces.
    func testTheAttentionRowSumMatchesTheLoop() throws {
        let config = try Self.officialConfig()
        for ratio in [0, 4, 128] {
            for tokens in [0, 1, 3, 4, 127, 128, 129, 511, 512, 2_047, 2_048, 2_049, 5_000] {
                var loop: UInt64 = 0
                for position in stride(from: 1, through: tokens, by: 1) {
                    loop += UInt64(
                        try DeepSeekV4LengthTransient.attentionRows(
                            config: config, ratio: ratio, position: position))
                }
                XCTAssertEqual(
                    try DeepSeekV4LengthTransient.attentionRowSum(
                        config: config, ratio: ratio, tokens: tokens),
                    loop, "ratio \(ratio), \(tokens) tokens")
            }
        }
    }

    /// The table for the devices the product meets, at the 2 GB floor and at
    /// the top rung (the device ceiling): replies for a one-id and a 512-id
    /// prompt, and the longest prompt with the default 64-token reply.
    func testTheCeilingsScaleWithTheBudget() throws {
        let config = try Self.officialConfig()
        let floor = DeepSeekV4ProductMemoryBudget.minimumBudgetBytes
        let rows: [(name: String, budget: UInt64, replyAtOne: Int, replyAt512: Int,
            promptAt64: Int)] = [
            ("any device, 2 GB floor", floor, 1_503, 1_004, 546),
            ("iPhone 8 GB, top rung", 5_800_000_000, 180_735, 180_280, 1_860),
            ("iPad 11.60 GB, top rung", 11_600_000_000, 493_503, 493_056, 3_891),
            ("Mac 32 GB, top rung", 32 * Self.gib, 1_048_576, 1_048_065, 9_759),
            ("Mac 64 GB, top rung", 64 * Self.gib, 1_048_576, 1_048_065, 16_053),
            ("Mac 128 GB, top rung", 128 * Self.gib, 1_048_576, 1_048_065, 25_249),
            ("Mac 512 GB, top rung", 512 * Self.gib, 1_048_576, 1_048_065, 57_355),
        ]
        for row in rows {
            XCTAssertEqual(
                try DeepSeekV4DecodeRunner.replyCeiling(
                    scale: Self.scale(row.budget), declaredBudgetBytes: row.budget,
                    config: config, promptTokenCount: 1, expertPoolBytes: Self.pool),
                row.replyAtOne, row.name)
            XCTAssertEqual(
                try DeepSeekV4DecodeRunner.replyCeiling(
                    scale: Self.scale(row.budget), declaredBudgetBytes: row.budget,
                    config: config, promptTokenCount: 512, expertPoolBytes: Self.pool),
                row.replyAt512, row.name)
            XCTAssertEqual(
                try DeepSeekV4ProductMemoryBudget.maximumPromptTokens(
                    declaredBudgetBytes: row.budget, config: config, maximumNewTokens: 64,
                    expertPoolBytes: Self.pool, mlxCacheBytes: Self.cache(row.budget)),
                row.promptAt64, row.name)
        }
    }

    /// A request at a ceiling is admitted by the plan the run admits against;
    /// one more token or id is refused, and the plan names the shortfall.
    func testARequestAboveTheCeilingIsRefusedWithItsShortfall() throws {
        let config = try Self.officialConfig()
        for budget in [
            DeepSeekV4ProductMemoryBudget.minimumBudgetBytes, 5_800_000_000, 64 * Self.gib,
        ] {
            let cache = Self.cache(budget)
            for prompt in [1, 512, 600] {
                let ceiling = try DeepSeekV4ProductMemoryBudget.maximumNewTokens(
                    declaredBudgetBytes: budget, config: config, promptTokenCount: prompt,
                    expertPoolBytes: Self.pool, mlxCacheBytes: cache)
                guard ceiling > 0 else {
                    let refused = try DeepSeekV4ProductMemoryBudget.plan(
                        declaredBudgetBytes: budget, config: config, promptTokenCount: prompt,
                        maximumNewTokens: 1, expertPoolBytes: Self.pool, mlxCacheBytes: cache)
                    XCTAssertFalse(refused.isAdmitted)
                    XCTAssertGreaterThan(refused.shortfallBytes, 0)
                    continue
                }
                let admitted = try DeepSeekV4ProductMemoryBudget.plan(
                    declaredBudgetBytes: budget, config: config, promptTokenCount: prompt,
                    maximumNewTokens: ceiling, expertPoolBytes: Self.pool, mlxCacheBytes: cache)
                XCTAssertTrue(admitted.isAdmitted)
                XCTAssertTrue(admitted.accountsForDeclaredBudget)
                guard prompt + ceiling - 1 < config.maximumPositionCount else { continue }
                let refused = try DeepSeekV4ProductMemoryBudget.plan(
                    declaredBudgetBytes: budget, config: config, promptTokenCount: prompt,
                    maximumNewTokens: ceiling + 1, expertPoolBytes: Self.pool,
                    mlxCacheBytes: cache)
                XCTAssertFalse(refused.isAdmitted, "\(budget) B, \(prompt)-id prompt")
                XCTAssertEqual(refused.shortfallBytes, refused.requiredBudgetBytes - budget)
                XCTAssertGreaterThan(refused.shortfallBytes, 0)
            }
            let longest = try DeepSeekV4ProductMemoryBudget.maximumPromptTokens(
                declaredBudgetBytes: budget, config: config, maximumNewTokens: 64,
                expertPoolBytes: Self.pool, mlxCacheBytes: cache)
            let over = try DeepSeekV4ProductMemoryBudget.plan(
                declaredBudgetBytes: budget, config: config, promptTokenCount: longest + 1,
                maximumNewTokens: 64, expertPoolBytes: Self.pool, mlxCacheBytes: cache)
            XCTAssertFalse(over.isAdmitted)
            XCTAssertGreaterThan(over.shortfallBytes, 0)
        }
    }

    /// The dial scale's default cache never takes the budget's share below
    /// the product floor, so a budget just above the floor still runs a
    /// reference request instead of being refused for its own cache.
    func testTheDialCacheFitsJustAboveTheFloor() throws {
        let config = try Self.officialConfig()
        let floor = DeepSeekV4ProductMemoryBudget.minimumBudgetBytes
        XCTAssertEqual(Self.cache(floor), 0)
        XCTAssertEqual(Self.cache(floor + 100_000_000), 100_000_000)
        XCTAssertEqual(Self.cache(3_000_000_000), 300_000_000)
        XCTAssertEqual(Self.cache(8 * Self.gib), 512 << 20)
        for budget in [floor + 1, floor + 100_000_000, 2_300_000_000] as [UInt64] {
            let plan = try DeepSeekV4ProductMemoryBudget.plan(
                declaredBudgetBytes: budget, config: config, promptTokenCount: 512,
                maximumNewTokens: 64, expertPoolBytes: Self.pool,
                mlxCacheBytes: Self.cache(budget))
            XCTAssertTrue(plan.isAdmitted, "\(budget) B")
        }
    }

    /// An old run record without the length term still decodes, at zero.
    func testAPlanRecordedBeforeTheLengthTermDecodesWithItAtZero() throws {
        let json = """
            {"declaredBudgetBytes":2000000000,"transientExecutionBytes":1800000000,
             "retainedStateBytes":1,"replacementLayerStateBytes":1,"expertPoolBytes":1,
             "mlxCacheBytes":0,"pinnedDeterministicBytes":0,"productFloorPaddingBytes":0,
             "requiredBudgetBytes":1800000003,"headroomBytes":199999997}
            """
        let plan = try JSONDecoder().decode(
            DeepSeekV4ProductMemoryPlan.self, from: Data(json.utf8))
        XCTAssertEqual(plan.lengthTransientBytes, 0)
        let again = try JSONDecoder().decode(
            DeepSeekV4ProductMemoryPlan.self, from: JSONEncoder().encode(plan))
        XCTAssertEqual(again, plan)
    }
}

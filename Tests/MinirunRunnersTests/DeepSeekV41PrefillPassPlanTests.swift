import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The prefill pass in the plan: what a pass holds at the published geometry
/// (`DeepSeekV41PassTransient`), the pass a budget takes for a first block,
/// and the refusal when not even a one-id pass fits. Since 2026-12-05 no first
/// block is refused for its length; `docs/experiments/2026-12-05-v41-prefill-passes.md`
/// has the tables these print.
final class DeepSeekV41PrefillPassPlanTests: XCTestCase {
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

    private static func plan(
        _ policy: Budget.Policy, budget: UInt64, block: Int, newTokens: Int = 1,
        pass: Int? = nil
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try Budget.plan(
            declaredBudgetBytes: budget, config: publishedConfig(),
            promptTokenCount: block, maximumNewTokens: newTokens,
            expertPoolBytes: pool, mlxCacheBytes: 0, expertTileStrideBytes: halfTile,
            retainedHostBytes: retainedHost(policy), policy: policy,
            firstBlockTokenCount: block, prefillPassTokens: pass)
    }

    /// The pass transient at the published geometry, one pass at position 0
    /// over a block of its own length, part by part.
    func testThePassTransientAtThePublishedGeometry() throws {
        let config = try Self.publishedConfig()
        var lines = ["| T | streams | mix | expand | attention (scores, sparse) | MoE | Engram | host | total |",
                     "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for tokens in [768, 1_024, 2_048, 4_096] {
            let t = DeepSeekV41PassTransient(
                config: config, tokens: tokens, context: tokens, laterPosition: false)
            lines.append(
                "| \(tokens) | \(t.streamBytes) | \(t.mixBytes) | \(t.expandBytes) | "
                    + "\(t.attentionBytes) (\(t.indexScoreBytes), \(t.sparseAttentionBytes)) | "
                    + "\(t.feedForwardBytes) | \(t.engramBytes) | \(t.hostBytes) | "
                    + "\(t.totalBytes) |")
        }
        print(lines.joined(separator: "\n"))
        let covered = DeepSeekV41PassTransient(
            config: config, tokens: 768, context: 768, laterPosition: false)
        for tokens in [768, 1_024, 2_048, 4_096] {
            let excess = try Budget.prefillPassTransientBytes(
                config: config, passTokens: tokens, blockTokens: tokens,
                policy: Budget.macOSProductPolicy)
            print("V4.1 one pass of \(tokens): beyond the Mac envelope's 768-id pass \(excess) B")
            if tokens == 768 { XCTAssertEqual(excess, 0) }
        }
        // What the formula states for the envelope's own pass. The pass is
        // measured inside the envelope (the 759-id first turn added
        // 2,078,081,720 B above entry at the floor, pool, state, host buffers
        // and the streamed block included), so the formula, an upper bound,
        // states at least what that pass held of it.
        print("V4.1 the Mac envelope's 768-id pass, stated: \(covered.totalBytes) B")
    }

    /// The device table: at each budget, the pass the plan takes for a
    /// first block of 1,024, 4,096 and 32,768 ids (a one-id reply), the
    /// longest first block it admits, and what a 4,096-id block requires.
    func testTheDeviceTable() throws {
        let gib: UInt64 = 1 << 30
        var lines = [
            "| policy | budget | pass, 1,024 | pass, 4,096 | pass, 32,768 | longest block | 4,096 requires |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        let rows: [(Budget.Policy, UInt64)] =
            [(Budget.macOSProductPolicy, Budget.macOSProductPolicy.minimumBudgetBytes)]
            + [8, 16, 32, 64, 128, 512].map { (Budget.macOSProductPolicy, $0 * gib) }
            + [
                (Budget.iOSProductPolicy, Budget.iOSProductPolicy.minimumBudgetBytes),
                (Budget.iOSProductPolicy, 5_800_000_000),
                (Budget.iOSProductPolicy, 11_600_000_000),
            ]
        for (policy, budget) in rows {
            func pass(_ block: Int) throws -> String {
                let plan = try Self.plan(policy, budget: budget, block: block)
                return plan.isAdmitted ? "\(plan.prefillPassTokens)" : "refused"
            }
            let longest = try DeepSeekV4ProductMemoryBudget.largestAdmitted(upTo: 1_048_576) {
                try Self.plan(policy, budget: budget, block: $0).isAdmitted
            }
            let required = try Self.plan(policy, budget: .max, block: 4_096).requiredBudgetBytes
            lines.append(
                "| \(policy.name) | \(budget) | \(try pass(1_024)) | \(try pass(4_096)) | "
                    + "\(try pass(32_768)) | \(longest) | \(required) |")
        }
        print(lines.joined(separator: "\n"))
        // A 512 GB Mac takes a 16,384-id block in one pass.
        let large = try Self.plan(Budget.macOSProductPolicy, budget: 512 * gib, block: 16_384)
        XCTAssertTrue(large.isAdmitted)
        XCTAssertEqual(large.prefillPassTokens, 16_384)
        // The Mac floor takes the floor's own block in one pass, as before.
        let floor = try Self.plan(
            Budget.macOSProductPolicy, budget: Budget.macOSProductPolicy.minimumBudgetBytes,
            block: 768, newTokens: 256)
        XCTAssertTrue(floor.isAdmitted)
        XCTAssertEqual(floor.prefillPassTokens, 768)
        XCTAssertEqual(floor.prefillPassTransientBytes, 0)
        XCTAssertEqual(floor.requiredBudgetBytes, Budget.macOSProductPolicy.minimumBudgetBytes)
        // An iOS device never takes a pass past the envelope's, whatever it holds.
        let iPad = try Self.plan(Budget.iOSProductPolicy, budget: 11_600_000_000, block: 4_096)
        XCTAssertTrue(iPad.isAdmitted)
        XCTAssertLessThanOrEqual(iPad.prefillPassTokens, 512)
    }

    /// The long-context arms (`Tools/v41_flash/run_long_context_arm.sh`)
    /// prefill the reference's block in one pass: what each requires at the
    /// product scale, over the whole 4,096-position sequence.
    func testTheLongContextArmsInOnePass() throws {
        let policy = Budget.macOSProductPolicy
        for block in [983, 3_567] {
            let plan = try Budget.plan(
                declaredBudgetBytes: .max, config: Self.publishedConfig(),
                promptTokenCount: 4_096, maximumNewTokens: 1, expertPoolBytes: Self.pool,
                mlxCacheBytes: 0, expertTileStrideBytes: Self.halfTile,
                retainedHostBytes: Self.retainedHost(policy), policy: policy,
                firstBlockTokenCount: block, prefillPassTokens: block)
            print(
                "V4.1 long-context arm, a \(block)-id block in one pass over 4,096 positions: "
                    + "requires \(plan.requiredBudgetBytes) B, of which the pass "
                    + "\(plan.prefillPassTransientBytes) B")
            XCTAssertEqual(plan.prefillPassTokens, block)
            XCTAssertGreaterThan(plan.requiredBudgetBytes, policy.minimumBudgetBytes)
        }
    }

    /// The pass grows with the budget and never past the block; every plan
    /// it takes is admitted and partitions the budget.
    func testThePassIsTheLongestTheBudgetHolds() throws {
        let policy = Budget.macOSProductPolicy
        let block = 4_096
        var previous = 0
        for budget in stride(from: UInt64(3_500_000_000), through: 32_000_000_000, by: 500_000_000) {
            let plan = try Self.plan(policy, budget: budget, block: block)
            XCTAssertTrue(plan.isAdmitted, "\(budget)")
            XCTAssertTrue(plan.accountsForDeclaredBudget, "\(budget)")
            XCTAssertGreaterThanOrEqual(plan.prefillPassTokens, previous, "\(budget)")
            XCTAssertLessThanOrEqual(plan.prefillPassTokens, block)
            if plan.prefillPassTokens < block {
                let longer = try Self.plan(
                    policy, budget: budget, block: block, pass: plan.prefillPassTokens + 1)
                XCTAssertFalse(longer.isAdmitted, "\(budget): one id longer does not fit")
            }
            previous = plan.prefillPassTokens
        }
        XCTAssertEqual(previous, block)
    }

    /// A budget that cannot hold even a one-id pass is refused: the plan
    /// reports the one-id pass and what it needs.
    func testABudgetThatHoldsNoPassIsRefused() throws {
        let policy = Budget.macOSProductPolicy
        let block = 200_000
        let needs = try Self.plan(policy, budget: .max, block: block, pass: 1)
        let short = try Self.plan(policy, budget: needs.requiredBudgetBytes - 1, block: block)
        XCTAssertFalse(short.isAdmitted)
        XCTAssertEqual(short.prefillPassTokens, 1)
        XCTAssertEqual(short.requiredBudgetBytes, needs.requiredBudgetBytes)
        let exact = try Self.plan(policy, budget: needs.requiredBudgetBytes, block: block)
        XCTAssertTrue(exact.isAdmitted)
        XCTAssertGreaterThanOrEqual(exact.prefillPassTokens, 1)
        print(
            "V4.1 a \(block)-id first block needs at least \(needs.requiredBudgetBytes) B, "
                + "in passes of one id")
    }

    /// A record from before passes decodes with them at zero.
    func testAnOlderRecordDecodesWithoutThePass() throws {
        let plan = try Self.plan(Budget.macOSProductPolicy, budget: .max, block: 1_024)
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(plan)) as? [String: Any])
        object.removeValue(forKey: "prefillPassTokens")
        object.removeValue(forKey: "prefillPassTransientBytes")
        let decoded = try JSONDecoder().decode(
            DeepSeekV41ProductMemoryPlan.self,
            from: JSONSerialization.data(withJSONObject: object))
        XCTAssertEqual(decoded.prefillPassTokens, 0)
        XCTAssertEqual(decoded.prefillPassTransientBytes, 0)
    }
}

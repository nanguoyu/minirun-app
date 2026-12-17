import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// A V4.1 run with the native decode pass (``DeepSeekV41NativePass``) and its
/// memory plan, at the published geometry: the run is admitted against the
/// plan the floor and the App's reply ceiling price, and the pass's buffers
/// are lent from the envelope beside the dense read-ahead.
final class DeepSeekV41NativePassPlanTests: XCTestCase {
    private typealias Budget = DeepSeekV41ProductMemoryBudget

    /// One expert's half of a pair tile, and the twenty-entry copying pool.
    private static let halfTile: UInt64 = 6_266_880
    private static let pool: UInt64 = 20 * halfTile
    /// Block 14's dense read, the widest of the published checkpoint.
    private static let widestDenseRead: UInt64 = 344_010_968

    /// The plan a `.product` run on the copying pool is admitted against,
    /// with the pass on, as `DeepSeekV41ArtifactWorkload` prices it.
    private static func runPlan(
        _ policy: Budget.Policy, declared: UInt64, prompt: Int, reply: Int
    ) throws -> (plan: DeepSeekV41ProductMemoryPlan, nativePassLent: Bool) {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()
        let cache = DeepSeekV41EffectiveKnobs.defaultMLXCacheLimitBytes(
            scale: .product, declaredBudgetBytes: declared)
        return try DeepSeekV41ArtifactWorkload.runPlan(
            declaredBudgetBytes: declared, config: config,
            promptTokenCount: prompt, maximumNewTokens: reply,
            expertPoolBytes: pool, mlxCacheBytes: UInt64(max(0, cache)),
            pinnedDeterministicBytes: 0, expertTileStrideBytes: halfTile,
            hostRetainedBytes: DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(
                policy: policy),
            usesExpertSlab: false, firstBlockTokenCount: prompt, prefillPassTokens: nil,
            laterBlockTokenCount: 0, denseReadAheadBytes: widestDenseRead,
            nativePassHeldBytes: Budget.nativePassHeldBytes(config: config),
            policy: policy)
    }

    /// **Each floor holds its own conversation with the pass on.** The Mac's
    /// 3.41 GB floor holds 768 prompt ids and a 256-id reply, the iPhone's
    /// 1.9 GB floor 512 and 64, as they do without the pass, and the envelope
    /// lends the pass its 4,379,648 B beside the widest dense read-ahead.
    func testEachFloorHoldsItsConversationWithThePassOn() throws {
        XCTAssertTrue(DeepSeekV41NativePass.isEnabled(stated: nil, expertsUseSlab: false))
        XCTAssertEqual(
            Budget.nativePassHeldBytes(config: try DeepSeekV41SlabWidthTests.publishedConfig()),
            4_379_648)
        XCTAssertEqual(Budget.macOSProductPolicy.minimumBudgetBytes, 3_410_000_000)
        XCTAssertEqual(Budget.iOSProductPolicy.minimumBudgetBytes, 1_900_000_000)
        for policy in [Budget.macOSProductPolicy, Budget.iOSProductPolicy] {
            let run = try Self.runPlan(
                policy, declared: policy.minimumBudgetBytes,
                prompt: policy.floorPromptTokens, reply: policy.floorNewTokens)
            XCTAssertTrue(
                run.plan.isAdmitted,
                "\(policy.name) floor requires \(run.plan.requiredBudgetBytes) B")
            XCTAssertEqual(run.plan.requiredBudgetBytes, policy.minimumBudgetBytes, policy.name)
            XCTAssertTrue(run.nativePassLent, "\(policy.name) floor lends the pass its bytes")
        }
    }

    /// **The App's reply ceiling is the reply the engine admits with the pass
    /// on**, for the Mac's floor and two iPhone `.product` budgets: the
    /// ceiling's reply is admitted and one more id is not.
    func testTheAppsReplyCeilingIsWhatARunWithThePassIsAdmittedFor() throws {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()
        let budgets: [(Budget.Policy, UInt64)] = [
            (Budget.macOSProductPolicy, 3_410_000_000),
            (Budget.iOSProductPolicy, 1_900_000_000),
            (Budget.iOSProductPolicy, 3_000_000_000),
        ]
        for (policy, budget) in budgets {
            // What `DeepSeekV41ProductRuntime`'s `responseTokenCeiling` asks.
            let ceiling = try DeepSeekV41DecodeRunner.replyCeiling(
                scale: .product, declaredBudgetBytes: budget, config: config,
                promptTokenCount: 1, expertPoolBytes: Self.pool,
                expertTileStrideBytes: Self.halfTile,
                retainedHostBytes: DeepSeekV41MemoryDialInputs.publishedRetainedHostBytes(
                    policy: policy),
                policy: policy)
            XCTAssertGreaterThan(ceiling, 0, "\(policy.name) \(budget)")
            let admitted = try Self.runPlan(policy, declared: budget, prompt: 1, reply: ceiling)
            XCTAssertTrue(
                admitted.plan.isAdmitted,
                "\(policy.name) \(budget): a \(ceiling)-id reply needs "
                    + "\(admitted.plan.requiredBudgetBytes) B")
            XCTAssertTrue(admitted.nativePassLent, "\(policy.name) \(budget)")
            XCTAssertFalse(
                try Self.runPlan(policy, declared: budget, prompt: 1, reply: ceiling + 1)
                    .plan.isAdmitted,
                "\(policy.name) \(budget)")
        }
    }

    /// **The native layer chain is lent its bytes on each floor.** With the
    /// chain on (`MINIRUN_V41_NATIVE_CHAIN`), its scratch and caches for the
    /// floor's conversation and its own routed buffers, beside the pass's
    /// bytes and the widest dense read-ahead, fit what the envelope lends,
    /// pinning or not; the floor's plan is the plan without them.
    func testEachFloorLendsTheChainItsBytesBesideThePass() throws {
        let config = try DeepSeekV41SlabWidthTests.publishedConfig()
        for policy in [Budget.macOSProductPolicy, Budget.iOSProductPolicy] {
            let positions = policy.floorPromptTokens + policy.floorNewTokens
            let chain = DeepSeekV41NativeChain.heldBytes(config: config, positions: positions)
            XCTAssertLessThan(chain, 64 * 1_048_576, policy.name)
            let held = chain + Budget.nativePassHeldBytes(config: config)
            for pinning in [false, true] {
                XCTAssertTrue(
                    Budget.lendsNativePass(
                        heldBytes: held, denseReadAheadBytes: Self.widestDenseRead,
                        policy: policy, pinning: pinning),
                    "\(policy.name) pinning \(pinning): \(held) B")
            }
            let run = try Self.runPlan(
                policy, declared: policy.minimumBudgetBytes,
                prompt: policy.floorPromptTokens, reply: policy.floorNewTokens)
            XCTAssertEqual(run.plan.requiredBudgetBytes, policy.minimumBudgetBytes, policy.name)
        }
    }
}

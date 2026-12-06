import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// What a slab pool costs each platform's plan, and the switch that selects it.
///
/// A slab changes two terms of a plan: the pool is the slab's own allocation
/// instead of `expertPoolSlots x stride`, and the routed gather's live operands
/// are zero, because there are no stacks to price. The floors are held by
/// arithmetic here, at each policy's own ceilings, so that a slab width that
/// stops fitting fails a test before it fails a run.
final class DeepSeekV41SlabPoolPlanTests: XCTestCase {

    /// One expert's two runs at the published geometry: `w1` is `[2304, 5120]`
    /// FP4, so 2304 x 5120 / 2 packed and 2304 x 5120 / 32 scale bytes.
    private static let packedBytes = 5_898_240
    private static let scaleBytes = 368_640
    private static let halfTileBytes: UInt64 = 6_266_880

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

    private static func slabPlan(
        _ policy: DeepSeekV41ProductMemoryBudget.Policy, slotsPerProjection: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        let pool = try XCTUnwrap(
            DeepSeekV41ProductMemoryBudget.slabExpertPoolBytes(
                slotsPerProjection: slotsPerProjection))
        return try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: policy.minimumBudgetBytes, config: publishedConfig(),
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens,
            expertPoolBytes: pool, mlxCacheBytes: 0,
            expertTileStrideBytes: halfTileBytes, policy: policy,
            gatherStacksOperands: false)
    }

    // MARK: - The slab's own bytes

    /// Even slot counts have no page rounding at this geometry: the scale run
    /// is 22.5 pages of 16 KiB, so two of them are a whole number.
    func testTheSlabIsPricedAsMLXAllocatesIt() throws {
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.slabExpertPoolBytes(slotsPerProjection: 8),
            150_405_120)
        XCTAssertEqual(150_405_120, 24 * Self.halfTileBytes)
        XCTAssertEqual(
            DeepSeekV41ExpertSlabPool.reservedBytes(
                slotsPerProjection: 8, membersPerSlot: 1, packedBytes: Self.packedBytes,
                scaleBytes: Self.scaleBytes, pageSize: 16_384),
            50_135_040)
        // An odd count rounds each projection's scale array up half a page.
        XCTAssertEqual(
            DeepSeekV41ExpertSlabPool.reservedBytes(
                slotsPerProjection: 7, membersPerSlot: 1, packedBytes: Self.packedBytes,
                scaleBytes: Self.scaleBytes, pageSize: 16_384),
            7 * 6_266_880 + 8_192)
        // A pool that verifies digests holds pairs: twice the rows a slot.
        XCTAssertEqual(
            DeepSeekV41ExpertSlabPool.reservedBytes(
                slotsPerProjection: 8, membersPerSlot: 2, packedBytes: Self.packedBytes,
                scaleBytes: Self.scaleBytes, pageSize: 16_384),
            2 * 50_135_040)
        // Below a page MLX does not round, and neither does the price.
        XCTAssertEqual(
            DeepSeekV41ExpertSlabPool.reservedBytes(
                slotsPerProjection: 2, membersPerSlot: 1, packedBytes: 1_024,
                scaleBytes: 64, pageSize: 16_384),
            2_048 + 128)
    }

    func testBothPoliciesStateEightSlabSlotsAProjection() {
        for policy in [
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy,
            DeepSeekV41ProductMemoryBudget.iOSProductPolicy,
        ] {
            XCTAssertEqual(policy.expertSlabSlotsPerProjection, 8, policy.name)
            XCTAssertGreaterThanOrEqual(
                policy.expertSlabSlotsPerProjection, policy.expertReadAhead, policy.name)
        }
    }

    // MARK: - The floors, by arithmetic

    /// **The Mac floor holds the slab.** The envelope already contains the
    /// stacks it was measured with and the policy does not price them, so the
    /// slab only adds its 25,067,520 B over the copying pool: 3,359,603,200 B
    /// at 768 + 256 and 1,209,186 B of context transient, inside 3.41 GB with
    /// 49,187,614 B to spare.
    func testTheMacFloorHoldsTheSlabAtItsCeilings() throws {
        let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let plan = try Self.slabPlan(policy, slotsPerProjection: 8)
        XCTAssertEqual(plan.expertPoolBytes, 150_405_120)
        XCTAssertEqual(plan.liveGatherOperandBytes, 0)
        XCTAssertEqual(
            policy.transientExecutionBytes + plan.retainedStateBytes
                + plan.replacementBlockStateBytes + plan.expertPoolBytes,
            3_359_603_200)
        XCTAssertEqual(plan.contextTransientBytes, 1_209_186)
        XCTAssertEqual(plan.requiredBudgetBytes, 3_410_000_000)
        XCTAssertEqual(plan.productFloorPaddingBytes, 49_187_614)
        XCTAssertTrue(plan.isAdmitted)
        XCTAssertTrue(plan.accountsForDeclaredBudget)
    }

    /// **The iPhone floor holds the slab, with more to spare than before.** The
    /// policy prices one run's stacks, 112,803,840 B, and a slab has none:
    /// 1,758,054,912 B of the terms below and 679,650 B of context transient.
    func testTheIPhoneFloorHoldsTheSlabAtItsCeilings() throws {
        let policy = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let plan = try Self.slabPlan(policy, slotsPerProjection: 8)
        XCTAssertEqual(plan.expertPoolBytes, 150_405_120)
        XCTAssertEqual(plan.liveGatherOperandBytes, 0)
        XCTAssertEqual(
            policy.transientExecutionBytes + plan.retainedStateBytes
                + plan.replacementBlockStateBytes + plan.expertPoolBytes,
            1_758_054_912)
        XCTAssertEqual(plan.contextTransientBytes, 679_650)
        XCTAssertEqual(plan.requiredBudgetBytes, 1_900_000_000)
        XCTAssertEqual(plan.productFloorPaddingBytes, 141_265_438)
        XCTAssertTrue(plan.accountsForDeclaredBudget)

        // The copying plan at the same ceilings, for the comparison.
        let copying = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: policy.minimumBudgetBytes, config: Self.publishedConfig(),
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens,
            expertPoolBytes: UInt64(policy.expertPoolSlots) * Self.halfTileBytes,
            mlxCacheBytes: 0, expertTileStrideBytes: Self.halfTileBytes, policy: policy)
        XCTAssertEqual(copying.liveGatherOperandBytes, 112_803_840)
        XCTAssertEqual(
            copying.productFloorPaddingBytes + 112_803_840 - 25_067_520,
            plan.productFloorPaddingBytes)
    }

    /// Twelve slots a projection — enough for an expert-major run to read the
    /// whole next run ahead — is 225,607,680 B and does **not** fit the Mac
    /// floor. The floor width is eight for that reason; a budget with the
    /// headroom gets more (`DeepSeekV41SlabWidthTests`).
    func testTwelveSlabSlotsDoNotFitTheMacFloor() throws {
        let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let plan = try Self.slabPlan(policy, slotsPerProjection: 12)
        XCTAssertEqual(plan.expertPoolBytes, 225_607_680)
        XCTAssertEqual(plan.requiredBudgetBytes, 3_436_014_946)
        XCTAssertFalse(plan.isAdmitted)
    }

    /// The copying plan is unchanged by the new parameter's default.
    func testTheCopyingPlanStillPricesItsStacks() throws {
        let policy = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        XCTAssertEqual(
            try DeepSeekV41ProductMemoryBudget.liveGatherOperandBytes(
                config: Self.publishedConfig(), promptTokenCount: 512,
                expertTileStrideBytes: Self.halfTileBytes, policy: policy),
            112_803_840)
        XCTAssertEqual(
            try DeepSeekV41ProductMemoryBudget.liveGatherOperandBytes(
                config: Self.publishedConfig(), promptTokenCount: 512,
                expertTileStrideBytes: Self.halfTileBytes, policy: policy,
                gatherStacksOperands: false),
            0)
    }

    // MARK: - The switch

    private func resolve(
        _ knobs: RunKnobs = RunKnobs(),
        scale: DeepSeekV41DecodeRunner.Scale = .product,
        budget: UInt64 = 3_410_000_000
    ) throws -> DeepSeekV41EffectiveKnobs {
        try DeepSeekV41EffectiveKnobs.resolve(
            knobs, scale: scale, declaredBudgetBytes: budget)
    }

    func testTheCopyingPoolIsTheDefaultAndTheRecordSaysSo() throws {
        let resolved = try resolve()
        XCTAssertFalse(resolved.expertSlabPool)
        XCTAssertEqual(resolved.asStrings["expertPool"], "copy")
        XCTAssertNil(resolved.asStrings["expertSlabSlotsPerProjection"])
        XCTAssertNil(resolved.asRunKnobs.expertSlabPool)
        XCTAssertNil(resolved.asRunKnobs.expertSlabSlots)
    }

    func testAStatedSlabIsHonouredAndRecorded() throws {
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        let resolved = try resolve(knobs)
        XCTAssertTrue(resolved.expertSlabPool)
        XCTAssertEqual(resolved.expertSlabSlotsPerProjection, 8)
        XCTAssertEqual(resolved.asStrings["expertPool"], "slab")
        XCTAssertEqual(resolved.asStrings["expertSlabSlotsPerProjection"], "8")
        XCTAssertEqual(resolved.asRunKnobs.expertSlabPool, true)
        XCTAssertEqual(resolved.asRunKnobs.expertSlabSlots, 8)

        knobs.expertSlabSlots = 12
        let wide = try resolve(
            knobs, scale: .stated(minimumBudgetBytes: 3_400_000_000, maximumNewTokens: 64),
            budget: 15_000_000_000)
        XCTAssertEqual(wide.expertSlabSlotsPerProjection, 12)
        XCTAssertEqual(wide.asStrings["expertSlabSlotsPerProjection"], "12")
    }

    func testContradictoryOrTooNarrowSlabSettingsAreRefusedByName() {
        var widthAlone = RunKnobs()
        widthAlone.expertSlabSlots = 8
        XCTAssertThrowsError(try resolve(widthAlone))

        var adopting = RunKnobs()
        adopting.expertSlabPool = true
        adopting.expertTileAdoption = true
        XCTAssertThrowsError(try resolve(adopting))

        var narrow = RunKnobs()
        narrow.expertSlabPool = true
        narrow.expertSlabSlots = 5
        XCTAssertThrowsError(try resolve(narrow))
    }

    func testTheRunnerAdvertisesTheSlabKnobsAndV4DoesNot() {
        XCTAssertTrue(DeepSeekV41DecodeRunner.knobs.contains("expertSlabPool"))
        XCTAssertTrue(DeepSeekV41DecodeRunner.knobs.contains("expertSlabSlots"))
        var knobs = RunKnobs()
        knobs.expertSlabPool = true
        XCTAssertEqual(knobs.setKnobNames, ["expertSlabPool"])
        // V4's runner does not advertise it, so `validated(for:)` refuses it
        // by name there rather than running V4 under a pool it does not have.
        XCTAssertFalse(DeepSeekV4DecodeRunner.knobs.contains("expertSlabPool"))
        XCTAssertFalse(DeepSeekV4DecodeRunner.knobs.contains("expertSlabSlots"))
    }
}

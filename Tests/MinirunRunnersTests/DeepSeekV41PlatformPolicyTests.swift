import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The two V4.1 platform boundaries, checked from the Mac.
///
/// K3's reason, kept: a boundary is a contract, the policies are values, and a
/// macOS suite can hold the iPhone one to its own arithmetic without pretending
/// it ran on an iPhone.
final class DeepSeekV41PlatformPolicyTests: XCTestCase {

    // MARK: - What the published container's geometry costs

    /// One expert's half of a pair tile, from
    /// `docs/experiments/2026-09-10-v41-flash-container.md`: `w1` is
    /// `[2304, 5120]` FP4, so 2304 x 5120 x 17/32.
    private static let halfTileBytes: UInt64 = 6_266_880
    private static let expertsPerToken = 6
    private static let projections = 3

    func testTheMacPolicyIsThePhaseThreeArmsToTheByte() {
        let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        XCTAssertEqual(policy.transientExecutionBytes, 3_200_000_000)
        // 3.41 GB since 2026-12-04: it was 3.4 GB until the plan priced the
        // host buffers the pool keeps between reads, and five spares need
        // 3,409,171,968 B at the ceilings.
        XCTAssertEqual(policy.minimumBudgetBytes, 3_410_000_000)
        XCTAssertEqual(policy.expertSpareEntryBuffers, 5)
        // The conversation the floor is priced at: 768 and 256, 1,023
        // positions, the ceilings until 2026-12-05. Not a ceiling since: a
        // run's length is what its plan admits at its budget. 768 is also the
        // prefill pass the envelope covers, measured; not a limit since
        // 2026-12-05: a longer first block is prefilled in priced passes.
        XCTAssertEqual(policy.floorPromptTokens, 768)
        XCTAssertEqual(policy.floorNewTokens, 256)
        XCTAssertEqual(policy.envelopePassTokens, 768)
        XCTAssertNil(policy.maximumPassTokens, "the budget alone decides a Mac's pass")
        XCTAssertEqual(policy.expertPoolSlots, 20)
        XCTAssertEqual(policy.expertReadAhead, 6)
        XCTAssertEqual(policy.headWindowRows, 4_096)
        XCTAssertFalse(policy.isExperimental)
        // Bounded execution, unpriced term: the envelope was measured on an arm
        // that held the whole prompt's operands, so pricing them again would
        // count them twice and move a floor four recorded arms rest on.
        XCTAssertTrue(policy.boundsLiveOperands)
        XCTAssertNil(policy.liveGatherOperandTokens)
    }

    /// The recorded floor arm's plan, reproduced exactly.
    ///
    /// `docs/experiments/data/2026-09-11-v41-phase3-runner/floor-default-deepseek-v41-product-completion-product.json`
    /// published `transientExecutionBytes` 3,200,000,000, `retainedStateBytes`
    /// 5,427,456, `replacementBlockStateBytes` 195,072, `expertPoolBytes`
    /// 125,337,600 and `productFloorPaddingBytes` 69,039,872 inside a declared
    /// 3,400,000,000. This is the arithmetic that produces those five numbers,
    /// against the floor of the day; the floor has been 3,410,000,000 since
    /// 2026-12-04, which adds 10,000,000 B to that padding.
    func testTheMacPlansArithmeticStillPartitionsTheRecordedFloor() {
        let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let state: UInt64 = 5_427_456
        let widestBlock: UInt64 = 195_072
        let pool: UInt64 = 125_337_600
        let exact = policy.transientExecutionBytes + state + widestBlock + pool
        XCTAssertEqual(exact, 3_330_960_128)
        XCTAssertEqual(3_400_000_000 - exact, 69_039_872)
        XCTAssertEqual(policy.minimumBudgetBytes - exact, 79_039_872)
    }

    func testTheIPhonePolicyStatesASmallerFloorAndSaysItIsExperimental() {
        let policy = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        XCTAssertEqual(policy.transientExecutionBytes, 1_600_000_000)
        XCTAssertEqual(policy.minimumBudgetBytes, 1_900_000_000)
        XCTAssertEqual(policy.floorPromptTokens, 512)
        XCTAssertEqual(policy.floorNewTokens, 64)
        XCTAssertEqual(policy.envelopePassTokens, 512)
        XCTAssertEqual(
            policy.maximumPassTokens, 512,
            "the one iOS term kept: passes no longer than the envelope's, until a device arm")
        XCTAssertTrue(policy.isExperimental)
        XCTAssertTrue(policy.boundsLiveOperands)
        XCTAssertEqual(policy.liveGatherOperandTokens, 1)
        XCTAssertEqual(policy.headWindowRows, 1_024)
        // The most spare entries 1.9 GB holds at its ceilings: two would need
        // 1,901,168,128 B.
        XCTAssertEqual(policy.expertSpareEntryBuffers, 1)
        XCTAssertLessThan(
            policy.minimumBudgetBytes,
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes,
            "the iPhone floor exists because the Mac's did not fit on a phone")
    }

    /// The iPhone floor's arithmetic, term by term.
    ///
    /// The envelope is stated; everything else is derived, and the floor is
    /// their sum rounded up. Written out so the rounding is visible as rounding.
    func testTheIPhoneFloorIsItsTermsRoundedUp() {
        let policy = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let gather =
            UInt64(Self.projections * Self.expertsPerToken) * Self.halfTileBytes
        XCTAssertEqual(gather, 112_803_840)
        let stateAtProductCeilings: UInt64 = 7_109_376
        // Block 20's ring, one 256-row block of its main KV and its index
        // keys: 131,072 + 262,144 + 575 x 256. It was the whole block, 867,072,
        // until the main KV grew in blocks (2026-12-05).
        let widestBlockReplacement: UInt64 = 540_416
        // 575 keys on the ratio-1 source, 1,182 B a key.
        let contextTransient: UInt64 = 679_650
        let pool = UInt64(policy.expertPoolSlots) * Self.halfTileBytes
        XCTAssertEqual(pool, 125_337_600)
        let exact =
            policy.transientExecutionBytes + gather + stateAtProductCeilings
            + widestBlockReplacement + contextTransient + pool
        XCTAssertEqual(exact, 1_846_470_882)
        XCTAssertGreaterThanOrEqual(policy.minimumBudgetBytes, exact)
        XCTAssertEqual(policy.minimumBudgetBytes - exact, 53_529_118)
    }

    // MARK: - The plans at each platform's ceilings, from the published config

    /// The published container's geometry, from the committed fixture
    /// (`DeepSeekV41ArtifactTests` holds it equal to the container).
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

    private static func productPlan(
        _ policy: DeepSeekV41ProductMemoryBudget.Policy
    ) throws -> DeepSeekV41ProductMemoryPlan {
        try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: policy.minimumBudgetBytes, config: publishedConfig(),
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens,
            expertPoolBytes: UInt64(policy.expertPoolSlots) * halfTileBytes,
            mlxCacheBytes: 0, expertTileStrideBytes: halfTileBytes, policy: policy)
    }

    /// **The Mac floor holds 1,023 positions.** With native packed KV caches
    /// (528 B/row window, 288 B/row compressed KV, 68 B/row blocked index keys),
    /// at 768 + 256 the state is 3,638,940 B (down from 8,542,976 B), its
    /// one-block replacement 166,912 B (down from 655,104 B), and the context
    /// transient 1,278,750 B (1,023 x 1,250 B including the 68 B/key packed
    /// key join), so the padding inside 3.41 GB is 79,577,798 B without the
    /// retained host term.
    func testTheMacFloorHoldsTheStateAtItsCeilings() throws {
        let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let plan = try Self.productPlan(policy)
        XCTAssertEqual(plan.retainedStateBytes, 3_638_940)
        XCTAssertEqual(plan.replacementBlockStateBytes, 166_912)
        XCTAssertEqual(plan.contextTransientBytes, 1_278_750)
        XCTAssertEqual(plan.liveGatherOperandBytes, 0)
        XCTAssertEqual(
            policy.transientExecutionBytes + plan.retainedStateBytes
                + plan.replacementBlockStateBytes + plan.contextTransientBytes
                + plan.expertPoolBytes,
            3_330_422_202)
        XCTAssertEqual(plan.requiredBudgetBytes, 3_410_000_000)
        XCTAssertEqual(plan.productFloorPaddingBytes, 79_577_798)
        XCTAssertTrue(plan.isAdmitted)
        XCTAssertTrue(plan.accountsForDeclaredBudget)

        // A first block one id past the envelope's pass is a question for the
        // budget, like a reply one id past the floor's conversation: the floor
        // admits it, in passes its padding holds.
        let past = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: policy.minimumBudgetBytes, config: Self.publishedConfig(),
            promptTokenCount: policy.envelopePassTokens + 1,
            maximumNewTokens: policy.floorNewTokens, expertPoolBytes: plan.expertPoolBytes,
            mlxCacheBytes: 0, policy: policy)
        XCTAssertTrue(past.isAdmitted)
        XCTAssertTrue(past.accountsForDeclaredBudget)
        XCTAssertLessThanOrEqual(past.prefillPassTokens, policy.envelopePassTokens + 1)
        XCTAssertNoThrow(
            try DeepSeekV41ProductMemoryBudget.plan(
                declaredBudgetBytes: policy.minimumBudgetBytes, config: Self.publishedConfig(),
                promptTokenCount: 2_000, maximumNewTokens: 1,
                expertPoolBytes: plan.expertPoolBytes, mlxCacheBytes: 0, policy: policy,
                firstBlockTokenCount: 19))
        let longer = try DeepSeekV41ProductMemoryBudget.plan(
            declaredBudgetBytes: policy.minimumBudgetBytes, config: Self.publishedConfig(),
            promptTokenCount: policy.floorPromptTokens,
            maximumNewTokens: policy.floorNewTokens + 1,
            expertPoolBytes: plan.expertPoolBytes, mlxCacheBytes: 0, policy: policy)
        XCTAssertTrue(longer.isAdmitted, "the floor's padding holds a little more")
    }

    /// **The iPhone plan, from the config.** With native packed KV caches,
    /// state drops from 7,109,376 B to 3,240,220 B and replacement from
    /// 540,416 B to 166,912 B (and context transient is 718,750 B including
    /// the 68 B/key packed key join), lifting floor padding from 53,529,118 B
    /// to 57,732,678 B.
    func testTheIPhonePlanAtItsCeilingsIsUnchanged() throws {
        let policy = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let plan = try Self.productPlan(policy)
        XCTAssertEqual(plan.retainedStateBytes, 3_240_220)
        XCTAssertEqual(plan.replacementBlockStateBytes, 166_912)
        XCTAssertEqual(plan.contextTransientBytes, 718_750)
        XCTAssertEqual(plan.liveGatherOperandBytes, 112_803_840)
        XCTAssertEqual(plan.requiredBudgetBytes, 1_900_000_000)
        XCTAssertEqual(plan.productFloorPaddingBytes, 57_732_678)
        XCTAssertTrue(plan.accountsForDeclaredBudget)
    }

    /// The dial's floor is priced at the floor's conversation, its packed
    /// state, replacement and context transient: 4,935,728,570 B on the Mac
    /// (down 5,322,664 B from 4,941,051,234 B before packed KV) and
    /// 2,534,769,850 B on the phone (down 4,203,560 B from 2,538,973,410 B).
    func testTheDialFloorAtEachPlatformsCeilings() throws {
        for (policy, expected): (DeepSeekV41ProductMemoryBudget.Policy, UInt64) in [
            (DeepSeekV41ProductMemoryBudget.macOSProductPolicy, 4_935_728_570),
            (DeepSeekV41ProductMemoryBudget.iOSProductPolicy, 2_534_769_850),
        ] {
            let priced = try DeepSeekV41ProductMemoryBudget.plan(
                declaredBudgetBytes: .max, config: Self.publishedConfig(),
                promptTokenCount: policy.floorPromptTokens,
                maximumNewTokens: policy.floorNewTokens,
                expertPoolBytes: UInt64(policy.expertPoolSlots) * Self.halfTileBytes,
                mlxCacheBytes: DeepSeekV41EffectiveKnobs.maximumDefaultMLXCacheBytes,
                expertTileStrideBytes: Self.halfTileBytes, policy: policy)
            let floor = try XCTUnwrap(
                DeepSeekV41MemoryDialInputs.floor(pricing: priced, policy: policy))
            XCTAssertEqual(floor.totalBytes, expected, policy.name)
        }
    }

    /// The iPhone kill, arithmetically.
    ///
    /// The device was running at the Mac floor. What the run actually held at
    /// its widest was the eleven-token gather term plus the unbounded head
    /// walk, and a longer chat prompt scales the first of the two linearly —
    /// which is what puts a 3.4 GB budget past the ~5 GB one app gets.
    func testTheUnboundedGatherTermExplainsAPhoneSizedOvershoot() {
        let perToken = UInt64(Self.projections * Self.expertsPerToken) * Self.halfTileBytes
        XCTAssertEqual(perToken * 11, 1_240_842_240)
        // Twenty prompt tokens — a chat template plus a short turn — is already
        // a gigabyte more than the arm the floor was measured on.
        XCTAssertEqual(perToken * 20 - perToken * 11, 1_015_234_560)
        // And the product prompt limit the same floor claims to cover is not a
        // budget any device has.
        XCTAssertEqual(perToken * 512, 57_755_566_080)
    }

    /// Every policy this product ships must be self-consistent: a priced live
    /// set implies a bounded one, and a pool must hold the read-ahead window.
    func testBothPoliciesAreInternallyConsistent() {
        for policy in [
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy,
            DeepSeekV41ProductMemoryBudget.iOSProductPolicy,
        ] {
            XCTAssertGreaterThanOrEqual(
                policy.expertPoolSlots, 3 * policy.expertReadAhead + 1, policy.name)
            if policy.liveGatherOperandTokens != nil {
                XCTAssertTrue(policy.boundsLiveOperands, policy.name)
            }
            XCTAssertGreaterThan(
                policy.minimumBudgetBytes, policy.transientExecutionBytes, policy.name)
            XCTAssertGreaterThan(policy.budgetOvershootAllowanceBytes, 0, policy.name)
        }
    }

    /// The policy follows what the system reports, not the OS the build
    /// targets: the iOS terms where it enforces a per-process limit, the Mac's
    /// where it enforces none (a Mac, an iPhone or iPad app on a Mac). Not a
    /// device guess: a reading of the running process.
    func testTheCurrentPolicyFollowsTheProcessLimit() {
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.currentPolicy,
            StatedDeviceCeiling.runningProcessLimitBytes == nil
                ? DeepSeekV41ProductMemoryBudget.macOSProductPolicy
                : DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        #if os(macOS)
            XCTAssertNil(StatedDeviceCeiling.runningProcessLimitBytes)
            XCTAssertEqual(
                DeepSeekV41ProductMemoryBudget.currentPolicy,
                DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
        #endif
        for limit: UInt64 in [6 << 30, 12 << 30, 64 << 30] {
            XCTAssertEqual(
                DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: limit),
                DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        }
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.policy(processLimitBytes: nil),
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.minimumBudgetBytes,
            DeepSeekV41ProductMemoryBudget.currentPolicy.minimumBudgetBytes)
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.envelopePassTokens,
            DeepSeekV41ProductMemoryBudget.currentPolicy.envelopePassTokens)
    }

    /// The knob defaults follow the policy, which is how a phone gets a smaller
    /// head window without the app stating one.
    func testTheKnobDefaultsFollowThePolicy() throws {
        let policy = DeepSeekV41ProductMemoryBudget.currentPolicy
        let knobs = try DeepSeekV41EffectiveKnobs.resolve(
            RunKnobs(), scale: .product, declaredBudgetBytes: policy.minimumBudgetBytes)
        XCTAssertEqual(knobs.expertReadAhead, policy.expertReadAhead)
        XCTAssertEqual(knobs.expertPoolSlots, policy.expertPoolSlots)
        XCTAssertEqual(knobs.logitChunkRows, policy.headWindowRows)
        XCTAssertEqual(knobs.boundsLiveOperands, policy.boundsLiveOperands)
        XCTAssertEqual(knobs.mlxCacheLimitBytes, 0)
        XCTAssertEqual(knobs.asStrings["boundsLiveOperands"], "\(policy.boundsLiveOperands)")
    }

    // MARK: - The dial's terms are the policy's

    /// **The pinned envelope is a policy term, and the floor reads it from
    /// there.**
    ///
    /// It was a constant on `DeepSeekV41MemoryDialInputs`, which is how a dial
    /// comes to price one platform's ladder with another's numbers. The Mac's
    /// value is unchanged to the byte, phase 3's stated arm measured
    /// 5,161,820,992 B of transient with all forty blocks and the head
    /// resident before the live set was bounded.
    ///
    /// Since 2026-12-05 the iOS policy's is a base and a term per pinned
    /// block, fitted to the iPad mini's Balanced (four blocks, 1.13 GB above
    /// the pinned bytes) and the M1 Max's 15 GB arm (forty blocks and the
    /// head, 4.25 GB): 1.6 GB plus 80 MB a block, the base's 1.0 GB measured
    /// and 0.6 GB lent to the read-ahead. The Mac states the same form with
    /// no per-block term.
    func testThePinnedTransientEnvelopeIsAPolicyTermOnBothPlatforms() {
        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let iOS = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        XCTAssertEqual(mac.pinnedTransientExecutionBytes, 4_000_000_000)
        XCTAssertEqual(mac.pinnedTransientBytesPerBlock, 0)
        XCTAssertEqual(mac.measuredPinnedTransientBytes, 3_600_000_000)
        XCTAssertEqual(mac.pinnedTransientBytes(pinnedBlocks: 40), 4_000_000_000)
        XCTAssertEqual(iOS.pinnedTransientExecutionBytes, 1_600_000_000)
        XCTAssertEqual(iOS.pinnedTransientBytesPerBlock, 80_000_000)
        XCTAssertEqual(iOS.measuredPinnedTransientBytes, 1_000_000_000)
        XCTAssertEqual(iOS.pinnedTransientBytes(pinnedBlocks: 1), 1_680_000_000)
        XCTAssertEqual(iOS.pinnedTransientBytes(pinnedBlocks: 4), 1_920_000_000)
        XCTAssertEqual(iOS.pinnedTransientBytes(pinnedBlocks: 40), 4_800_000_000)

        // The fit covers both runs' whole peak above the pinned bytes, every
        // term included, from the base's measured part: the iPad mini's
        // 1.13 GB at four blocks and the M1 Max's 4.25 GB at forty (from the
        // Mac's own 1.1 GB measured base).
        XCTAssertGreaterThanOrEqual(
            iOS.measuredPinnedTransientBytes + 4 * iOS.pinnedTransientBytesPerBlock,
            1_130_000_000)
        XCTAssertGreaterThanOrEqual(
            mac.measuredTransientBytes + 40 * iOS.pinnedTransientBytesPerBlock, 4_250_000_000)

        for policy in [mac, iOS] {
            XCTAssertGreaterThanOrEqual(
                policy.pinnedTransientExecutionBytes, policy.transientExecutionBytes)
            XCTAssertGreaterThanOrEqual(
                DeepSeekV41ProductMemoryBudget.heldDenseReadAheadBytes(
                    344_000_000, policy: policy, pinning: true),
                344_000_000, "\(policy.name) lends the read-ahead to a pinning run")
        }
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.heldDenseReadAheadBytes(
                600_000_000, policy: iOS, pinning: true),
            600_000_000)
        XCTAssertEqual(
            DeepSeekV41MemoryDialInputs.pinnedTransientExecutionBytes,
            DeepSeekV41ProductMemoryBudget.currentPolicy.pinnedTransientExecutionBytes)
    }

    /// The ladder floor is built from the named policy, so the macOS suite can
    /// price the phone's ladder.
    ///
    /// 2,530,643,968 B before a single block is held: 1.6 GB of pinned
    /// transient (4.0 GB from 2026-12-05 until it was priced per block, and
    /// 5.2 GB before), the 20-slot pool, a saturated 512 MiB MLX cache and
    /// the 256 MiB pin margin; and 80 MB for each block the dial then holds.
    func testTheLadderFloorIsPricedByTheNamedPolicy() throws {
        let iOS = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let plan = DeepSeekV41ProductMemoryPlan(
            declaredBudgetBytes: .max,
            transientExecutionBytes: iOS.transientExecutionBytes,
            retainedStateBytes: 0, replacementBlockStateBytes: 0,
            expertPoolBytes: UInt64(iOS.expertPoolSlots) * Self.halfTileBytes,
            mlxCacheBytes: 536_870_912,
            pinnedDeterministicBytes: 0, liveGatherOperandBytes: 0,
            productFloorPaddingBytes: 0, requiredBudgetBytes: 0, headroomBytes: 0)
        let floor = try XCTUnwrap(
            DeepSeekV41MemoryDialInputs.floor(pricing: plan, policy: iOS))
        XCTAssertEqual(floor.widestResidentLayerBytes, 1_600_000_000)
        XCTAssertEqual(floor.transientBytesPerPinnedLayer, 80_000_000)
        XCTAssertEqual(floor.totalBytes, 2_530_643_968)
        XCTAssertEqual(
            floor.pricedForPinnedLayers(40)?.widestResidentLayerBytes, 4_800_000_000)
        XCTAssertGreaterThan(
            floor.totalBytes, iOS.minimumBudgetBytes,
            "the floor of a run that pins is above the floor of one that streams")

        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let macFloor = try XCTUnwrap(
            DeepSeekV41MemoryDialInputs.floor(pricing: plan, policy: mac))
        XCTAssertEqual(macFloor.widestResidentLayerBytes, 4_000_000_000)
        XCTAssertNil(macFloor.transientBytesPerPinnedLayer, "the Mac's ladder is unchanged")
    }

    /// The lower bound the app's scale decision consults. Below it nothing can
    /// be pinned at any census, so a stated budget below it would turn the
    /// product policy off and buy nothing with it.
    func testTheSmallestPinningBudgetIsALowerBoundOnTheLadderFloor() throws {
        let iOS = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let bound = DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(policy: iOS)
        XCTAssertEqual(bound, 1_680_000_000 + 536_870_912 + 268_435_456)
        XCTAssertLessThan(
            bound, 2_530_643_968 + 80_000_000,
            "it omits the pool, the bounded state and the block itself, which is what "
                + "makes it a bound")
        XCTAssertGreaterThan(bound, iOS.minimumBudgetBytes)
    }

    /// A run record published before the gather term existed still decodes.
    func testAnOlderPlanRecordDecodesWithTheGatherTermAtZero() throws {
        let json = Data(
            """
            {"declaredBudgetBytes":3400000000,"expertPoolBytes":125337600,
             "headroomBytes":0,"mlxCacheBytes":0,"pinnedDeterministicBytes":0,
             "productFloorPaddingBytes":69039872,"replacementBlockStateBytes":195072,
             "requiredBudgetBytes":3400000000,"retainedStateBytes":5427456,
             "transientExecutionBytes":3200000000}
            """.utf8)
        let plan = try JSONDecoder().decode(DeepSeekV41ProductMemoryPlan.self, from: json)
        XCTAssertEqual(plan.liveGatherOperandBytes, 0)
        XCTAssertTrue(plan.isAdmitted)
        XCTAssertTrue(plan.accountsForDeclaredBudget)
    }

    // MARK: - The dense read-ahead

    /// The read-ahead is lent the envelope's unmeasured part and nothing
    /// else: the widest published block (an Engram block, about 344 MB) is
    /// held at both floors, a term past the lendable part is not, and in
    /// either case the plan's requirement and partition are those of a plan
    /// without it, so no budget's admission moves and no floor changes.
    func testTheDenseReadAheadIsLentTheEnvelopesUnmeasuredPartAtBothFloors() throws {
        let widestBlock: UInt64 = 344_000_000
        for policy in [
            DeepSeekV41ProductMemoryBudget.macOSProductPolicy,
            DeepSeekV41ProductMemoryBudget.iOSProductPolicy,
        ] {
            let lendable = policy.transientExecutionBytes - policy.measuredTransientBytes
            XCTAssertGreaterThanOrEqual(lendable, widestBlock, policy.name)
            func plan(_ readAhead: UInt64) throws -> DeepSeekV41ProductMemoryPlan {
                try DeepSeekV41ProductMemoryBudget.plan(
                    declaredBudgetBytes: policy.minimumBudgetBytes,
                    config: Self.publishedConfig(),
                    promptTokenCount: policy.floorPromptTokens,
                    maximumNewTokens: policy.floorNewTokens,
                    expertPoolBytes: UInt64(policy.expertPoolSlots) * Self.halfTileBytes,
                    mlxCacheBytes: 0, expertTileStrideBytes: Self.halfTileBytes,
                    policy: policy, denseReadAheadBytes: readAhead)
            }
            let without = try plan(0)
            let with = try plan(widestBlock)
            let past = try plan(lendable + 1)
            XCTAssertEqual(without.denseReadAheadDepth, 0, policy.name)
            XCTAssertEqual(with.denseReadAheadBytes, widestBlock, policy.name)
            XCTAssertEqual(with.denseReadAheadDepth, 1, policy.name)
            XCTAssertEqual(past.denseReadAheadBytes, 0, "\(policy.name): never refused")
            for candidate in [with, past] {
                XCTAssertEqual(candidate.requiredBudgetBytes, without.requiredBudgetBytes)
                XCTAssertEqual(candidate.transientExecutionBytes, without.transientExecutionBytes)
                XCTAssertTrue(candidate.isAdmitted, policy.name)
                XCTAssertTrue(candidate.accountsForDeclaredBudget, policy.name)
            }
            XCTAssertLessThanOrEqual(
                policy.measuredTransientBytes + with.denseReadAheadBytes,
                policy.transientExecutionBytes, policy.name)
        }
        XCTAssertEqual(
            DeepSeekV41ProductMemoryBudget.iOSProductPolicy.measuredTransientBytes,
            1_000_000_000, "the iPhone 16 Pro's 992 MB, rounded up")
        XCTAssertEqual(DeepSeekV41ProductMemoryBudget.iOSProductPolicy.minimumBudgetBytes, 1_900_000_000)
        XCTAssertEqual(DeepSeekV41ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes, 3_410_000_000)
    }
}

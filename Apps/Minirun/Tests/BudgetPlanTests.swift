import MinirunKit
import MinirunRunners
import ModelAdapters
import XCTest

@testable import MinirunApp

/// The dial's arithmetic, checked against the numbers the record actually
/// carries. Every assertion here is a sentence the refusal card will say out
/// loud to an operator, so it had better be true.
final class BudgetPlanTests: XCTestCase {

    /// **The Mac's K3 profile, named rather than inherited.**
    ///
    /// This used to be `CatalogFixtures.kimiK3.memory`, which is priced by
    /// whichever platform the suite is *hosted* on. Every number below — the
    /// 2.58 GB working reserve, the 7.31 GB arithmetic floor, the 8.00 GB
    /// product boundary, the preset ladder — is the Mac's, so on the iPhone
    /// simulator the whole file asserted one platform's arithmetic against the
    /// other's policy and thirteen of its K3 tests failed for being hosted
    /// somewhere else.
    ///
    /// Naming the policy is the same move the fixtures already made for V4.1:
    /// a suite that means the Mac's numbers says so, and is byte-identical
    /// wherever it runs. That the profile the dial *actually* draws follows
    /// this platform's policy is the separate claim, asserted on purpose at the
    /// end of
    /// ``testRefusalThresholdKeepsProductSafetySeparateFromTheOneTokenRecord``.
    private var profile: MemoryProfile {
        CatalogFixtures.k3Memory(policy: K3ProductMemoryBudget.macOSProductPolicy)
    }

    private func plan(
        budget: UInt64, ceiling: UInt64 = 16 << 30, readAhead: Int = 0,
        maximumNewTokens: Int = 64
    )
        -> BudgetPlan
    {
        BudgetPlan(
            model: .kimiK3, modelName: "Kimi K3", profile: profile,
            budgetBytes: budget, maximumNewTokens: maximumNewTokens,
            deviceCeilingBytes: ceiling, readAheadDepth: readAhead)
    }

    private func v4Plan(budget: UInt64, ceiling: UInt64 = 16_000_000_000) -> BudgetPlan {
        let entry = CatalogFixtures.deepseekV4Flash
        return BudgetPlan(
            model: .deepseekV4Flash, modelName: entry.descriptor.displayName,
            profile: entry.memory, budgetBytes: budget, maximumNewTokens: 64,
            deviceCeilingBytes: ceiling, readAheadDepth: 1)
    }

    // MARK: The floor

    func testWideningDoublesTheStoredLayer() {
        XCTAssertEqual(profile.widestDeterministicLayerStoredBytes, 2_341_257_216)
        XCTAssertEqual(profile.widenedResidentBytes, 4_682_514_432)
    }

    /// The product-chat floor includes the complete second-pass rolling state
    /// and allocator/process headroom, not the one-token harness reserve.
    func testArithmeticFloorIsWidenedPlusPoolPlusReserve() {
        XCTAssertEqual(profile.workingSetReserveBytes, 2_581_886_208)
        XCTAssertEqual(profile.expertPoolBytes, 46_792_704)
        XCTAssertEqual(profile.arithmeticFloorBytes, 7_311_193_344)
        XCTAssertEqual(
            profile.arithmeticFloorBytes,
            profile.widenedResidentBytes + profile.expertPoolBytes
                + profile.workingSetReserveBytes)
    }

    /// The notice says the one value that fixes the refusal, and its button
    /// states it. Planner operand identities are tested above rather than
    /// repeated on the screen.
    func testRefusalNamesTheMinimumAndUsesIt() throws {
        let candidate = plan(budget: 4_000_000_000)
        let refusal = try XCTUnwrap(candidate.refusal)
        let notice = refusal.dialNotice(device: "Mac")
        let copy = notice.text

        XCTAssertEqual(
            copy, "This model needs at least \(MRFormat.size(profile.refusalThresholdBytes)).")
        XCTAssertEqual(notice.action, .useMemory(profile.refusalThresholdBytes))
        XCTAssertFalse(copy.localizedCaseInsensitiveContains("float32"))
        XCTAssertFalse(copy.localizedCaseInsensitiveContains("expert pool"))
        XCTAssertFalse(copy.localizedCaseInsensitiveContains("refus"))
    }

    /// 5.8 GB remains the historical one-token record. Product chat uses a
    /// distinct conservative boundary above its exact second-pass floor, and
    /// the UI must not relabel that safety margin as another completed run.
    ///
    /// The last three assertions are the platform half, and they are the ones
    /// that would have caught a fixture stating one platform's floor on the
    /// other: whatever this build is, the K3 row the dial draws is priced by
    /// *this* build's policy, and its refusal threshold is that policy's
    /// boundary — 8.00 GB on the Mac, the bounded tier's 5.80 GB on a phone.
    func testRefusalThresholdKeepsProductSafetySeparateFromTheOneTokenRecord() {
        XCTAssertEqual(profile.onRecordMinimumBudgetBytes, 5_800_000_000)
        XCTAssertEqual(profile.requiredMinimumBudgetBytes, 8_000_000_000)
        XCTAssertGreaterThan(profile.refusalThresholdBytes, profile.arithmeticFloorBytes)
        XCTAssertEqual(profile.refusalThresholdBytes, 8_000_000_000)

        let drawn = CatalogFixtures.kimiK3.memory
        let policy = K3ProductMemoryBudget.currentPolicy
        XCTAssertEqual(drawn.requiredMinimumBudgetBytes, policy.minimumBudgetBytes)
        XCTAssertEqual(
            drawn.workingSetReserveBytes,
            K3ProductMemoryBudget.defaultWorkingReserveBytes(for: policy))
        XCTAssertEqual(
            drawn.refusalThresholdBytes,
            max(policy.minimumBudgetBytes, 5_800_000_000),
            "the dial refuses at this platform's boundary, never at the other's")
    }

    // MARK: Refusals

    func testBudgetBelowSeveralGatesIsOfferedTheFinalRunnableBoundaryOnce() {
        let refused = plan(budget: 4_000_000_000)
        guard case .belowRequiredMinimum(let required, let stated)? = refused.refusal else {
            return XCTFail("expected the highest refusal, got \(String(describing: refused.refusal))")
        }
        XCTAssertEqual(required, 8_000_000_000)
        XCTAssertEqual(stated, 4_000_000_000)
        XCTAssertEqual(refused.refusal?.deficitBytes, 4_000_000_000)
        XCTAssertEqual(refused.refusal?.suggestedBudgetBytes, 8_000_000_000)
        XCTAssertFalse(refused.isRunnable)
    }

    func testPureArithmeticProfileStillNamesItsExactFloor() {
        let arithmeticOnly = MemoryProfile(
            census: profile.census,
            expertPoolBytes: profile.expertPoolBytes,
            workingSetReserveBytes: profile.workingSetReserveBytes,
            requiredMinimumBudgetBytes: nil,
            onRecordMinimumBudgetBytes: nil,
            provenance: profile.provenance)
        let refused = BudgetPlan(
            model: .kimiK3, modelName: "Kimi K3", profile: arithmeticOnly,
            budgetBytes: 4_000_000_000, maximumNewTokens: 64,
            deviceCeilingBytes: 16 << 30,
            readAheadDepth: 0)

        guard case .belowArithmeticFloor(let required, let stated)? = refused.refusal else {
            return XCTFail("expected an arithmetic refusal")
        }
        XCTAssertEqual(required, 7_311_193_344)
        XCTAssertEqual(stated, 4_000_000_000)
    }

    func testBudgetAboveTheFloorButBelowProductSafetyIsStillRefused() {
        let refused = plan(budget: 7_995_000_000)
        guard case .belowRequiredMinimum(let minimum, _)? = refused.refusal else {
            return XCTFail("expected a product safety refusal")
        }
        XCTAssertEqual(minimum, 8_000_000_000)
        XCTAssertEqual(refused.refusal?.deficitBytes, 5_000_000)
    }

    /// Nothing clamps. A budget over the device ceiling is refused, not reduced
    /// to what fits.
    func testBudgetOverTheDeviceCeilingIsRefusedRatherThanClamped() {
        let refused = plan(budget: 8_000_000_000, ceiling: 6_442_450_944)
        guard case .aboveDeviceCeiling(let ceiling, let stated)? = refused.refusal else {
            return XCTFail("expected a ceiling refusal")
        }
        XCTAssertEqual(ceiling, 6_442_450_944)
        XCTAssertEqual(stated, 8_000_000_000)
        XCTAssertEqual(refused.budgetBytes, 8_000_000_000, "the stated budget is never rewritten")
    }

    func testTheProductSafetyBoundaryIsAccepted() {
        XCTAssertNil(plan(budget: 8_000_000_000, ceiling: 16 << 30).refusal)
        XCTAssertTrue(
            plan(budget: 8_000_000_000, ceiling: 6_442_450_944).deviceCannotHostModel)
    }

    // MARK: Tiers

    func testTiersSumToTheStatedBudgetAtEveryBudget() {
        for budget in stride(from: UInt64(0), through: 12_000_000_000, by: 97_000_000) {
            let candidate = plan(budget: budget, ceiling: 16 << 30, readAhead: 1)
            XCTAssertTrue(
                candidate.tiersAccountForBudget,
                "floor + staged + pinned + hot + free ≠ budget at \(budget)")
        }
    }

    // MARK: V4's ladder

    /// The dial's floor, from `docs/design/v4-memory-dial.md` §4's own terms:
    /// the 1.8 GB measured transient execution envelope, the routed-expert
    /// pool, the saturated MLX cache and the stated pin margin.
    private let v4LadderFloor: UInt64 = 2_623_132_416
    /// 43 layers at 136,495,488 B read and 33/32 of that resident.
    private let v4LayerResidentBytes: UInt64 = 140_760_972
    /// The ladder's last rung: the `[129280, 4096]` BF16 output head, held in
    /// its stored form because the walk keeps widening per window.
    private let v4OutputHeadBytes: UInt64 = 1_059_061_760
    private var v4EveryLayerBudget: UInt64 { v4LadderFloor + 43 * v4LayerResidentBytes }
    private var v4FullResidencyBudget: UInt64 { v4EveryLayerBudget + v4OutputHeadBytes }

    /// The dial's ladder is the kit's, not a second implementation of it.
    ///
    /// This is the same agreement `testTheAppsTiersAreThePlannersFieldsAtEvery‌InterestingBudget`
    /// asserts for K3, and it is why the V4 branch could be given real presets
    /// at all: `BudgetPlan` reads a `PinPlan` off `DeepSeekV4MemoryDial` rather
    /// than computing a composition of its own.
    func testTheV4TiersAreTheKitPlannersFields() throws {
        let ladder = try XCTUnwrap(CatalogFixtures.deepseekV4Flash.memory.deepSeekLadder)
        for budget: UInt64 in [
            3_000_000_000, 4_000_000_000, 8_000_000_000, v4EveryLayerBudget,
            v4FullResidencyBudget, 12_000_000_000,
        ] {
            let candidate = v4Plan(budget: budget, ceiling: 34_400_000_000)
            let reference = try DeepSeekV4MemoryDial.plan(
                budgetBytes: budget, census: ladder.census, floor: ladder.floor,
                maximumNewTokens: candidate.maximumNewTokens)

            XCTAssertEqual(candidate.pinnedBytes, reference.pinnedBytes, "pinned at \(budget)")
            XCTAssertEqual(
                candidate.pinnedLayerCount, reference.pinnedLayers.count, "layers at \(budget)")
            XCTAssertEqual(candidate.floorBytes, reference.workingFloorBytes, "floor at \(budget)")
            XCTAssertEqual(candidate.freeBytes, reference.unusedBudgetBytes, "free at \(budget)")
            XCTAssertEqual(
                candidate.bytesSavedPerToken, reference.projectedBytesPerTokenSaved,
                "saved at \(budget)")
            XCTAssertEqual(candidate.stagedBytes, 0, "V4's read-ahead is named, not built")
            XCTAssertEqual(candidate.hotSetBytes, 0)
            XCTAssertTrue(candidate.tiersAccountForBudget, "tiers ≠ budget at \(budget)")
        }
    }

    /// Between the product floor and the dial's floor a V4 chat runs and pins
    /// nothing. That is not a refusal, and the bar draws the admitted envelope.
    func testAV4BudgetBelowTheDialFloorRunsAndPinsNothing() {
        let candidate = v4Plan(budget: 2_100_000_000)

        XCTAssertEqual(candidate.strategy, .boundedLayerStreaming)
        XCTAssertTrue(candidate.isRunnable)
        XCTAssertNil(candidate.pinPlan)
        XCTAssertEqual(
            candidate.floorBytes, DeepSeekV4ProductMemoryBudget.minimumBudgetBytes)
        XCTAssertEqual(
            candidate.freeBytes,
            2_100_000_000 - DeepSeekV4ProductMemoryBudget.minimumBudgetBytes)
        XCTAssertEqual(candidate.pinnedBytes, 0)
        XCTAssertTrue(candidate.tiersAccountForBudget)
        // It pins nothing, so it reads everything — which is the number the
        // panel showed as "0 MB" before this branch existed. Everything is the
        // 43 layers, the whole output-head walk, and one embedding row.
        XCTAssertEqual(
            candidate.bytesReadPerToken, 5_869_305_984 + 1_059_061_760 + 8_192)
        XCTAssertEqual(candidate.bytesSavedPerToken, 0)
    }

    /// Dragging a V4 budget up must buy resident layers, not empty space —
    /// the same property the K3 dial was rewritten for.
    func testRaisingAV4BudgetPinsStrictlyMoreLayers() {
        var previous: UInt64 = 0
        var sawAnIncrease = false
        for budget in stride(
            from: UInt64(2_000_000_000), through: 12_000_000_000, by: 211_000_000)
        {
            let candidate = v4Plan(budget: budget, ceiling: 34_400_000_000)
            XCTAssertGreaterThanOrEqual(
                candidate.pinnedBytes, previous, "the pinned tier shrank at \(budget)")
            if candidate.pinnedBytes > previous { sawAnIncrease = true }
            previous = candidate.pinnedBytes
            XCTAssertTrue(candidate.tiersAccountForBudget, "tiers ≠ budget at \(budget)")
        }
        XCTAssertTrue(sawAnIncrease)
    }

    /// **Balanced is the point at which the whole ladder is resident: every
    /// deterministic layer *and* the output head.**
    ///
    /// The preset it replaces was a flat three-fifths of the device ceiling —
    /// 20.6 GB on this 34.4 GB Mac — and there is nothing on the ladder after
    /// the head to spend the remaining ~11 GB on.
    func testV4BalancedHoldsEveryLayerAndTheHeadOnAMacThatCanReachIt() {
        let candidate = v4Plan(budget: 2_000_000_000, ceiling: 34_400_000_000)

        XCTAssertEqual(candidate.budget(for: .floor), 2_000_000_000)
        XCTAssertEqual(candidate.budget(for: .balanced), v4FullResidencyBudget)
        XCTAssertEqual(candidate.budget(for: .generous), 34_400_000_000)
        XCTAssertLessThanOrEqual(
            candidate.budget(for: .balanced), 34_400_000_000 * 3 / 5,
            "full residency has to be inside the 60 % rule to be chosen by it")

        let balanced = candidate.with(budgetBytes: candidate.budget(for: .balanced))
        XCTAssertEqual(balanced.pinnedLayerCount, 43)
        XCTAssertTrue(balanced.pinsOutputHead)
        XCTAssertEqual(balanced.residentUnitsLabel, "All 43 layers")
        XCTAssertEqual(
            balanced.pinnedBytes, 43 * v4LayerResidentBytes + v4OutputHeadBytes)
        // What a token still reads at the top of the ladder is one embedding
        // row: the table it comes from is the same size as the head and is
        // never a rung.
        XCTAssertEqual(balanced.bytesReadPerToken, 8_192)
        XCTAssertEqual(balanced.freeBytes, 0, "the last snap point spends the whole ladder")
        XCTAssertEqual(MRFormat.bytesDecimal(balanced.bytesSavedPerToken), "6.93 GB")
    }

    /// One rung below Balanced: every layer is held and the head is not, and
    /// the panel says what the next 1.06 GB would buy.
    ///
    /// This is the ordering rule made visible in the product — the head is
    /// behind every layer on the ladder, so a budget that can fund the layers
    /// but not the head funds the layers.
    func testV4HoldsEveryLayerBeforeItHoldsTheHead() {
        let candidate = v4Plan(budget: v4EveryLayerBudget, ceiling: 34_400_000_000)

        XCTAssertEqual(candidate.pinnedLayerCount, 43)
        XCTAssertFalse(candidate.pinsOutputHead)
        XCTAssertEqual(candidate.residentUnitsLabel, "All 43 layers")
        XCTAssertEqual(candidate.pinnedBytes, 43 * v4LayerResidentBytes)
        // The whole head walk and the embedding row are still read.
        XCTAssertEqual(candidate.bytesReadPerToken, 1_059_061_760 + 8_192)
        XCTAssertEqual(
            candidate.nextPinSentence, "1.06 GB more keeps the output head")
        XCTAssertTrue(candidate.tiersAccountForBudget)

        // One byte short of the head is the same plan; the head's own budget
        // pins it and nothing else changes.
        let short = candidate.with(budgetBytes: v4FullResidencyBudget - 1)
        XCTAssertFalse(short.pinsOutputHead)
        XCTAssertEqual(short.pinnedLayerCount, 43)
    }

    /// A 6 GB phone cannot reach full residency, so Balanced falls back to the
    /// largest boundary under three-fifths of its ceiling — K3's rule, applied
    /// to V4's ladder.
    func testV4BalancedFallsBackToTheLargestBoundaryASmallDeviceCanReach() {
        let candidate = v4Plan(budget: 2_000_000_000, ceiling: 6_000_000_000)
        let balanced = candidate.budget(for: .balanced)

        XCTAssertLessThan(balanced, v4FullResidencyBudget)
        XCTAssertLessThanOrEqual(balanced, 6_000_000_000 * 3 / 5)
        XCTAssertGreaterThan(balanced + v4LayerResidentBytes, 6_000_000_000 * 3 / 5)
        XCTAssertEqual(balanced, v4LadderFloor + 6 * v4LayerResidentBytes)
        XCTAssertEqual(candidate.with(budgetBytes: balanced).pinnedLayerCount, 6)
        XCTAssertEqual(
            MRFormat.bytesDecimal(candidate.with(budgetBytes: balanced).bytesSavedPerToken),
            "819 MB")
        XCTAssertNil(candidate.presetDeficit(.balanced))
    }

    /// When not even the first pin fits, the preset states the first pin
    /// boundary anyway — over the ceiling, disabled, with its deficit. It never
    /// quietly becomes the floor and tells the operator this device can do
    /// something it cannot.
    func testV4BalancedIsShownWithItsDeficitWhenTheFirstPinIsOutOfReach() throws {
        let candidate = v4Plan(budget: 2_000_000_000, ceiling: 2_700_000_000)
        let balanced = candidate.budget(for: .balanced)

        XCTAssertEqual(balanced, v4LadderFloor + v4LayerResidentBytes)
        XCTAssertGreaterThan(balanced, candidate.budget(for: .floor))
        XCTAssertEqual(try XCTUnwrap(candidate.presetDeficit(.balanced)), balanced - 2_700_000_000)
    }

    /// The floor keeps no layer in memory, and the dial's row says so.
    func testV4FloorPinsNothing() {
        let candidate = v4Plan(budget: 2_000_000_000, ceiling: 34_400_000_000)
        XCTAssertEqual(candidate.pinnedLayerCount, 0)
        let floor = candidate.with(budgetBytes: candidate.budget(for: .floor))
        XCTAssertEqual(floor.pinnedLayerCount, 0)
        XCTAssertEqual(floor.residentUnitsLabel, "Nothing")
    }

    func testRefusedV4BudgetAllocatesNoDisplayedTier() {
        let refused = v4Plan(
            budget: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes - 1)

        XCTAssertFalse(refused.isRunnable)
        XCTAssertEqual(refused.floorBytes, 0)
        XCTAssertEqual(refused.freeBytes, 0)
        XCTAssertTrue(refused.tiersAccountForBudget)
    }

    // MARK: V4.1's ladder

    /// V4.1's dial floor: the 4.0 GB transient envelope of a run that **pins**
    /// (recalibrated 2026-12-16 from bounded macOS pinning runs, down from
    /// phase 3's pre-bounded 5.2 GB), the 20-slot routed-expert pool at one
    /// expert's half-tile, the saturated 512 MiB MLX cache, the stated 256 MiB
    /// pin margin, and since 2026-12-04 the 73,850,880 B of host buffers a run
    /// keeps between reads (five spare entries, the stack scratch and the scale
    /// scratch).
    private let v41LadderFloor: UInt64 =
        4_000_000_000 + 20 * 6_266_880 + 536_870_912 + 268_435_456 + 73_850_880
    /// Every dense block, as the loaded `BlockFP8Weights` form — the column the
    /// dial spends budget on. The phase 3 record's 8,729,882,048 B of resident
    /// weights at 15 GB is this plus the head below.
    private let v41EveryBlockResidentBytes: UInt64 = 7_406_054_848
    /// The ladder's last rung: the `[129280, 5120]` BF16 output head.
    private let v41OutputHeadBytes: UInt64 = 1_323_827_200
    /// What a pass re-reads when nothing is pinned, blocks only.
    private let v41EveryBlockReadBytes: UInt64 = 7_206_792_640
    private var v41EveryBlockBudget: UInt64 { v41LadderFloor + v41EveryBlockResidentBytes }
    private var v41FullResidencyBudget: UInt64 { v41EveryBlockBudget + v41OutputHeadBytes }
    /// One projection of one block's routed experts, held whole: 384 experts
    /// of 6,266,880 B. A decode pass reads six of them, 37,601,280 B.
    private let v41ExpertPartBytes: UInt64 = 2_406_481_920
    private let v41ExpertPartReadBytes: UInt64 = 37_601_280
    /// Every routed expert a decode pass reads when none is held.
    private let v41ExpertReadBytes: UInt64 = 4_512_153_600

    /// The Mac's V4.1 profile, named for the reason ``profile`` is: the floor
    /// these tests assert is 3.41 GB, which is the macOS policy's and not the
    /// iPhone's 1.9 GB. The phone's own dial is asserted at the byte in
    /// `DeepSeekV41ProductRuntimeTests`.
    private var v41Profile: MemoryProfile {
        CatalogFixtures.deepSeekV41Memory(
            policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
    }

    private func v41Plan(budget: UInt64, ceiling: UInt64 = 34_400_000_000) -> BudgetPlan {
        let entry = CatalogFixtures.deepseekV41Flash
        return BudgetPlan(
            model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
            profile: v41Profile, budgetBytes: budget, maximumNewTokens: 64,
            deviceCeilingBytes: ceiling,
            residencyCeilingBytes: AppModel.testHostResidencyCeilingBytes, readAheadDepth: 1)
    }

    /// **V4.1 plans like V4 and not like K3.**
    ///
    /// This is the whole defect in one assertion. The strategy used to be
    /// `.residency` for V4.1, so the plan went to `MemoryDialPlanner` over
    /// `unknownGeometryCensus` — one zero-sized layer — and every budget bought
    /// the same nothing.
    func testV41StreamsRatherThanPlanningResidencyOverAnEmptyCensus() {
        let candidate = v41Plan(budget: v41FullResidencyBudget)
        XCTAssertEqual(candidate.strategy, .boundedLayerStreaming)
        XCTAssertEqual(candidate.profile.layerCount, 40)
        XCTAssertGreaterThan(candidate.pinnedLayerCount, 0)
    }

    /// The snap points are V4.1's own rungs: the floor, then each of the forty
    /// blocks in schedule order, then the output head, then the hundred and
    /// twenty routed-expert parts. On the reference Mac, whose GPU keeps
    /// 26,800,603,136 B resident, four of the parts are reachable.
    func testV41SnapPointsAreFortyBlocksThenTheHeadThenTheExperts() throws {
        let ladder = try XCTUnwrap(v41Profile.deepSeekLadder)
        let points = v41Profile.snapPoints

        XCTAssertEqual(points.count, 42 + 120)
        XCTAssertEqual(points.first, v41LadderFloor)
        XCTAssertEqual(points[40], v41EveryBlockBudget)
        XCTAssertEqual(points[41], v41FullResidencyBudget)
        XCTAssertEqual(points.last, v41FullResidencyBudget + 120 * v41ExpertPartBytes)
        let reachable = v41Profile.snapPoints(
            residencyCeilingBytes: AppModel.testHostResidencyCeilingBytes)
        XCTAssertEqual(reachable.count, 42 + 5)
        XCTAssertEqual(reachable.last, v41FullResidencyBudget + 5 * v41ExpertPartBytes)
        XCTAssertEqual(
            points[41],
            DeepSeekV41MemoryDialInputs.budgetThatPinsEverything(
                census: ladder.census, floor: ladder.floor),
            "the dial's last rung and the kit's own answer must be one number")
        XCTAssertEqual(points, points.sorted(), "a ladder that is not monotone is not a ladder")
    }

    /// The dial's tiers are the kit planner's fields for V4.1 as they are for
    /// V4 — `BudgetPlan` reads a `PinPlan` rather than computing a composition
    /// of its own.
    func testTheV41TiersAreTheKitPlannersFields() throws {
        let ladder = try XCTUnwrap(v41Profile.deepSeekLadder)
        for budget: UInt64 in [
            7_000_000_000, 10_000_000_000, v41EveryBlockBudget, v41FullResidencyBudget,
            20_000_000_000,
        ] {
            let candidate = v41Plan(budget: budget)
            let reference = try DeepSeekV4MemoryDial.plan(
                budgetBytes: budget, census: ladder.census, floor: ladder.floor,
                maximumNewTokens: candidate.maximumNewTokens,
                residencyCeilingBytes: AppModel.testHostResidencyCeilingBytes)

            XCTAssertEqual(candidate.pinnedBytes, reference.pinnedBytes, "pinned at \(budget)")
            XCTAssertEqual(
                candidate.pinnedLayerCount, reference.pinnedLayers.count, "blocks at \(budget)")
            XCTAssertEqual(
                candidate.floorBytes, reference.workingFloorBytes, "floor at \(budget)")
            XCTAssertEqual(
                candidate.freeBytes, reference.unusedBudgetBytes, "free at \(budget)")
            XCTAssertEqual(
                candidate.stagedBytes, 0, "V4.1 replaces one block's state at a time")
            XCTAssertEqual(candidate.hotSetBytes, reference.expertHotSetBytes, "experts")
            XCTAssertTrue(candidate.tiersAccountForBudget, "tiers ≠ budget at \(budget)")
        }
    }

    /// **Balanced on this owner's Mac holds all forty blocks and the head, and
    /// no routed expert.**
    ///
    /// The arms the deterministic part is chosen against: at the 3.4 GB floor
    /// of the day a decode token reads 11.72 GB and takes 7.49 s; at 15 GB,
    /// with all forty blocks and the head pinned, it reads 4.51 GB and takes
    /// 3.40 s (`docs/experiments/2026-09-11-v41-phase3-runner.md` §3). Three
    /// fifths of this Mac's 34.4 GB would also buy two routed-expert parts,
    /// and Balanced takes neither: on the M1 Max, 19.8 GB with two parts held
    /// decoded slower than 15 GB with none, because held parts fill on first
    /// use. The parts stay on the dial, the next rung up.
    func testV41BalancedHoldsEveryBlockAndTheHeadAndNoExpertOnTheOwnersMac() {
        let candidate = v41Plan(budget: DeepSeekV41ProductMemoryBudget.minimumBudgetBytes)

        XCTAssertEqual(candidate.budget(for: .floor), 3_410_000_000)
        XCTAssertEqual(v41FullResidencyBudget, 13_734_376_896)
        XCTAssertEqual(candidate.budget(for: .balanced), v41FullResidencyBudget)
        XCTAssertEqual(candidate.budget(for: .generous), 34_400_000_000)
        XCTAssertLessThan(
            v41FullResidencyBudget + 2 * v41ExpertPartBytes, 34_400_000_000 * 3 / 5,
            "three fifths would reach two expert parts; Balanced stops before them")
        XCTAssertEqual(candidate.deterministicSnapPoints.last, v41FullResidencyBudget)

        let balanced = candidate.with(budgetBytes: candidate.budget(for: .balanced))
        XCTAssertEqual(balanced.pinnedLayerCount, 40)
        XCTAssertTrue(balanced.pinsOutputHead)
        XCTAssertEqual(balanced.residentUnitsLabel, "All 40 layers")
        XCTAssertEqual(
            balanced.pinnedBytes, v41EveryBlockResidentBytes + v41OutputHeadBytes)
        XCTAssertEqual(
            balanced.pinnedBytes, 8_729_882_048,
            "the resident weights the 15 GB arm actually held")
        XCTAssertEqual(balanced.hotSetBytes, 0)
        XCTAssertEqual(balanced.residentExpertPartCount, 0)
        // The routed experts and one embedding row are what a token still
        // reads. The embedding table is never a rung.
        XCTAssertEqual(balanced.bytesReadPerToken, v41ExpertReadBytes + 10_240)
        XCTAssertEqual(balanced.freeBytes, 0, "a snap point spends its whole budget")
        XCTAssertEqual(
            balanced.bytesSavedPerToken, v41EveryBlockReadBytes + v41OutputHeadBytes)
        XCTAssertEqual(MRFormat.bytesDecimal(balanced.bytesSavedPerToken), "8.53 GB")
        // The expert rungs are still the dial's next stops.
        XCTAssertEqual(
            balanced.nextPinSentence,
            "2.41 GB more keeps part 1 of 3 of layer 0's experts")
        let twoParts = candidate.with(budgetBytes: v41FullResidencyBudget + 2 * v41ExpertPartBytes)
        XCTAssertTrue(candidate.snapPoints.contains(twoParts.budgetBytes))
        XCTAssertEqual(twoParts.residentUnitsLabel, "All 40 layers and 2 percent of experts")
        XCTAssertEqual(twoParts.hotSetBytes, 2 * v41ExpertPartBytes)
        XCTAssertEqual(
            twoParts.bytesReadPerToken,
            v41ExpertReadBytes - 2 * v41ExpertPartReadBytes + 10_240)
    }

    /// **Budgets past a thousand gigabytes are written in terabytes.** A
    /// value that rounds up to the next unit or width is written in it:
    /// 999.6 GB was printed "1000 GB" and 99.97 GB "100.0 GB".
    func testBudgetsOfTerabytesFormatInTerabytes() {
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(303_712_207_296)), "304 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(999_000_000_000)), "999 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(999_600_000_000)), "1.00 TB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(1_200_000_000_000)), "1.20 TB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(1_099_511_627_776)), "1.10 TB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(17_592_186_044_416)), "17.6 TB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(99_970_000_000)), "100 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(9_996_000_000)), "10.0 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(14_934_376_896)), "14.9 GB")
        XCTAssertEqual(MRFormat.bytesDecimal(Int64(-999_600_000_000)), "-1.00 TB")
        XCTAssertEqual(MRFormat.bytesBinary(UInt64(1_048_570) << 20), "1.00 TiB")
    }

    /// The floor is the product floor, it pins nothing, and it reads the whole
    /// deterministic census every token — which is what makes Balanced worth
    /// stating.
    func testV41FloorIsTheProductFloorAndPinsNothing() {
        let candidate = v41Plan(budget: 3_410_000_000)

        XCTAssertEqual(candidate.budget(for: .floor), 3_410_000_000)
        XCTAssertTrue(candidate.isRunnable)
        XCTAssertNil(candidate.pinPlan, "3.41 GB is below the dial floor and pins nothing")
        XCTAssertEqual(candidate.pinnedLayerCount, 0)
        XCTAssertEqual(candidate.residentUnitsLabel, "Nothing")
        XCTAssertEqual(
            candidate.bytesReadPerToken,
            v41EveryBlockReadBytes + v41OutputHeadBytes + v41ExpertReadBytes + 10_240)
        XCTAssertTrue(candidate.tiersAccountForBudget)
    }

    /// A budget below the product floor is refused in the dial rather than
    /// inside the run. The entry used to state no minimum at all.
    func testV41BelowTheProductFloorIsRefusedByTheDial() throws {
        let refused = v41Plan(budget: 3_409_999_999)

        XCTAssertFalse(refused.isRunnable)
        let refusal = try XCTUnwrap(refused.refusal)
        XCTAssertEqual(refusal.suggestedBudgetBytes, 3_410_000_000)
        XCTAssertEqual(refused.floorBytes, 0)
        XCTAssertTrue(refused.tiersAccountForBudget)
    }

    /// Every block is held before the head is, so a budget that can fund the
    /// blocks but not the head funds the blocks — and the panel says what the
    /// next 1.32 GB buys.
    func testV41HoldsEveryBlockBeforeItHoldsTheHead() {
        let candidate = v41Plan(budget: v41EveryBlockBudget)

        XCTAssertEqual(candidate.pinnedLayerCount, 40)
        XCTAssertFalse(candidate.pinsOutputHead)
        XCTAssertEqual(candidate.residentUnitsLabel, "All 40 layers")
        XCTAssertEqual(
            candidate.bytesReadPerToken, v41OutputHeadBytes + v41ExpertReadBytes + 10_240)
        XCTAssertEqual(candidate.nextPinSentence, "1.32 GB more keeps the output head")
    }

    /// Dragging a V4.1 budget up buys resident blocks, not empty space.
    func testRaisingAV41BudgetPinsStrictlyMoreBlocks() {
        var previous: UInt64 = 0
        var sawAnIncrease = false
        for budget in stride(
            from: UInt64(3_410_000_000), through: 14_000_000_000, by: 199_000_000)
        {
            let candidate = v41Plan(budget: budget)
            XCTAssertGreaterThanOrEqual(
                candidate.pinnedBytes, previous, "the pinned tier shrank at \(budget)")
            if candidate.pinnedBytes > previous { sawAnIncrease = true }
            previous = candidate.pinnedBytes
            XCTAssertTrue(candidate.tiersAccountForBudget, "tiers ≠ budget at \(budget)")
        }
        XCTAssertTrue(sawAnIncrease)
    }

    /// **The phone.** A 4.50 GB process ceiling runs V4.1 at its floor and
    /// cannot pin a single block: the first rung is the 6.20 GB dial floor plus
    /// block 2, which is more than the whole device offers. Balanced is shown
    /// over the ceiling with its deficit rather than quietly becoming the floor,
    /// and the chat starts at Floor (`AppModel.defaultBudgetPlan` falls back
    /// when the preset is over the ceiling).
    @MainActor
    func testV41OnAPhoneRunsAtTheFloorAndIsToldWhatBalancedWouldCost() throws {
        let candidate = v41Plan(budget: 3_410_000_000, ceiling: 4_500_000_000)
        let balanced = candidate.budget(for: .balanced)

        XCTAssertEqual(candidate.budget(for: .floor), 3_410_000_000)
        XCTAssertTrue(candidate.isRunnable, "the product floor still runs on a phone")
        XCTAssertEqual(candidate.pinnedLayerCount, 0)
        XCTAssertFalse(candidate.deviceCannotHostModel)
        // Not block 0: inside the block rung the ladder ranks by bytes saved per
        // resident byte, and block 2's KV-source geometry scores 0.9747 against
        // a plain block's 0.9730.
        XCTAssertEqual(balanced, v41LadderFloor + 191_312_088, "block 2's residency")
        XCTAssertLessThan(balanced, v41FullResidencyBudget)
        XCTAssertEqual(
            try XCTUnwrap(candidate.presetDeficit(.balanced)), balanced - 4_500_000_000)
        XCTAssertEqual(AppModel.defaultPreset(for: .deepseekV41Flash), .balanced)
        XCTAssertGreaterThan(balanced, candidate.deviceCeilingBytes)
    }

    /// **Generous on a phone is the first rung, not the ceiling.**
    ///
    /// It used to be the ceiling: a budget that runs, pins nothing, and whose
    /// own explanation called it "the first pin boundary this ladder has". Both
    /// halves were wrong. Every byte above the floor buys nothing on a device
    /// that cannot reach the first rung — the dial floor of a run that *pins* is
    /// 6.20 GB before a single block is held — so a preset that spent the whole
    /// device on it was the dial offering a residency it has no rung for, and
    /// on the phone that is the direction that gets an app killed.
    ///
    /// So it reports the rung, which the dial draws disabled with its deficit —
    /// the same thing Balanced does, because on such a device they are the same
    /// sentence. On any device that *can* reach the first rung, Generous is the
    /// ceiling exactly as before.
    func testV41GenerousOnAPhoneIsTheFirstRungItCannotReach() {
        let candidate = v41Plan(budget: 3_410_000_000, ceiling: 4_500_000_000)
        let generous = candidate.budget(for: .generous)

        XCTAssertEqual(generous, v41LadderFloor + 191_312_088)
        XCTAssertEqual(generous, candidate.budget(for: .balanced))
        XCTAssertEqual(
            try? XCTUnwrap(candidate.presetDeficit(.generous)), generous - 4_500_000_000)

        // A Mac reaches the first rung, so its Generous is still the ceiling.
        let mac = v41Plan(budget: 3_410_000_000, ceiling: 34_400_000_000)
        XCTAssertEqual(mac.budget(for: .generous), 34_400_000_000)
        XCTAssertNil(mac.presetDeficit(.generous))
    }

    func testStagedTierAppearsOnlyWithReadAheadAndOnlyAboveTheFloor() {
        let noReadAhead = plan(budget: 8_000_000_000, ceiling: 12 << 30, readAhead: 0)
        XCTAssertEqual(noReadAhead.stagedBytes, 0)

        let belowFloor = plan(budget: 5_000_000_000, ceiling: 8 << 30, readAhead: 1)
        XCTAssertEqual(belowFloor.stagedBytes, 0)

        let funded = plan(budget: 9_000_000_000, ceiling: 12 << 30, readAhead: 1)
        XCTAssertEqual(funded.stagedBytes, 1_267_810_304)
        XCTAssertTrue(funded.stagedTierIsFunded)
    }

    // MARK: The pinned tier — the bug this file was rewritten for

    /// Dragging the budget UP must buy resident layers, not empty space.
    ///
    /// This is the owner's report, as an assertion. The dial's own arithmetic
    /// had no pinned tier at all: everything above the staged pair went to a hot
    /// set and then to free, so raising the budget grew the part of the bar that
    /// means "allocated to nothing". The derived ladder says the opposite — a
    /// deterministic layer returns 1.000 bytes saved per resident byte, the best
    /// thing after it returns 0.499, so every byte of surplus buys layers until
    /// all 93 are held.
    func testRaisingTheBudgetPinsStrictlyMoreLayers() {
        let ceiling: UInt64 = 32 << 30
        var previousBytes: UInt64 = 0
        var previousLayers = 0
        var sawAnIncrease = false

        for budget in stride(from: UInt64(6) << 30, through: UInt64(30) << 30, by: 1 << 30) {
            let candidate = plan(budget: budget, ceiling: ceiling, readAhead: 1)
            XCTAssertGreaterThanOrEqual(
                candidate.pinnedBytes, previousBytes,
                "the pinned tier shrank between budgets at \(budget)")
            if candidate.pinnedBytes > previousBytes { sawAnIncrease = true }
            previousBytes = candidate.pinnedBytes
            previousLayers = candidate.pinnedLayerCount
        }
        XCTAssertTrue(sawAnIncrease, "no budget in the whole domain bought a single layer")
        XCTAssertGreaterThanOrEqual(
            previousLayers, 20, "a 30 GiB budget should hold about twenty layers")
    }

    /// Free is what is left under the next layer's price, and nothing more.
    ///
    /// The failing behaviour was free growing without bound as the slider moved
    /// right. It now cannot reach the price of a layer, because anything that
    /// large would have been spent on one.
    func testFreeNeverExceedsTheLargestUnitTheLadderCouldStillBuy() {
        for budget in stride(from: UInt64(6) << 30, through: UInt64(30) << 30, by: 517_000_000) {
            let candidate = plan(budget: budget, ceiling: 32 << 30, readAhead: 1)
            guard candidate.isRunnable else { continue }
            XCTAssertLessThan(
                candidate.freeBytes, profile.widestDeterministicLayerStoredBytes,
                "free ran past the price of a layer at \(budget), so a layer went unbought")
        }
    }

    /// The pin set is not always a clean prefix, and that is not a bug.
    ///
    /// The ladder maximises bytes saved, not layers held. At a budget that
    /// cannot take the next 1,267,810,304 B KDA layer, an 844,398,592 B MLA
    /// layer further along still fits, so the ranges have a hole in them. The
    /// screen prints the ranges precisely so that hole reads as arithmetic.
    func testThePinSetMayReachPastALayerItCannotAfford() {
        // Preserve the same surplus over the floor as the archived 24 GiB
        // vector after adding the exact second-pass state term.
        let candidate = plan(
            budget: (24 << 30) + 2_452_295_680, ceiling: 32 << 30, readAhead: 1)
        XCTAssertEqual(candidate.pinnedLayerRanges, [0...15, 19...19])
        XCTAssertEqual(candidate.pinnedBytes, 20_509_163_520)
        XCTAssertEqual(candidate.pinnedLayerCount, 17)
    }

    func testPinnedTierCarriesFirstFillAndTheReuseHorizon() throws {
        let budget: UInt64 = (24 << 30) + 2_452_295_680
        let complete = plan(
            budget: budget, ceiling: 32 << 30, readAhead: 1,
            maximumNewTokens: 64)
        XCTAssertEqual(complete.maximumNewTokens, 64)
        XCTAssertEqual(
            complete.firstPassPinnedLayerFillBytes,
            try XCTUnwrap(complete.pinPlan?.projectedFirstPassPinnedLayerFillBytes))
        XCTAssertEqual(
            complete.pinnedLayerBytesServedAtTokenLimit,
            try XCTUnwrap(complete.pinPlan?.projectedPinnedLayerBytesServedAtTokenLimit))
        XCTAssertGreaterThan(complete.firstPassPinnedLayerFillBytes, 0)
        XCTAssertGreaterThan(complete.pinnedLayerBytesServedAtTokenLimit, 0)

        let one = plan(
            budget: budget, ceiling: 32 << 30, readAhead: 1,
            maximumNewTokens: 1)
        XCTAssertEqual(one.maximumNewTokens, 1)
        XCTAssertEqual(one.pinnedLayerBytesServedAtTokenLimit, 0)
    }

    func testChangingBudgetOrReadAheadKeepsTheResponseHorizon() {
        let original = plan(
            budget: 24 << 30, ceiling: 32 << 30, readAhead: 1,
            maximumNewTokens: 37)
        XCTAssertEqual(original.with(budgetBytes: 16 << 30).maximumNewTokens, 37)
        XCTAssertEqual(original.with(readAheadDepth: 0).maximumNewTokens, 37)
    }

    /// The app's tiers and the kit's plan are the same numbers, at seven budgets
    /// including both snap points the design document names.
    ///
    /// This is the agreement the whole relocation was for. `BudgetPlan` no
    /// longer computes a composition; it reads one off a `PinPlan`. If that ever
    /// stops being true, this fails.
    func testTheAppsTiersAreThePlannersFieldsAtEveryInterestingBudget() throws {
        let census = CatalogFixtures.k3Census
        let floor = profile.floor
        for budget: UInt64 in [
            8_000_000_000, 8 << 30, 16 << 30, 24 << 30, 32 << 30,
            116_129_117_440, 120_826_787_072,
        ] {
            let candidate = plan(budget: budget, ceiling: 128 << 30, readAhead: 1)
            let reference = try MemoryDialPlanner.plan(
                budgetBytes: budget, census: census, floor: floor, readAhead: .depthOne,
                maximumNewTokens: candidate.maximumNewTokens)

            XCTAssertEqual(candidate.pinnedBytes, reference.pinnedBytes, "pinned at \(budget)")
            XCTAssertEqual(
                candidate.pinnedLayerCount, reference.pinnedLayers.count, "layers at \(budget)")
            XCTAssertEqual(
                candidate.hotSetBytes, reference.expertHotSetBytes, "hot set at \(budget)")
            XCTAssertEqual(candidate.freeBytes, reference.unusedBudgetBytes, "free at \(budget)")
            XCTAssertEqual(
                candidate.floorBytes + candidate.stagedBytes, reference.workingFloorBytes,
                "floor at \(budget)")
            XCTAssertEqual(
                candidate.bytesSavedPerToken, reference.projectedBytesPerTokenSaved,
                "saved per token at \(budget)")
            XCTAssertTrue(reference.isResidencyBalanced, "the plan itself at \(budget)")
            XCTAssertTrue(candidate.tiersAccountForBudget, "the app's tiers at \(budget)")
        }
    }

    /// 116,129,117,440 B holds all 93 layers and still pins no expert; the
    /// globals bundle is the next unit, not an expert. The derived ladder
    /// disagrees with spec §11.5's table here, and this is that disagreement
    /// asserted rather than argued.
    func testFullDeterministicResidencyIsTheLastPinBeforeAnythingElse() {
        let full = plan(budget: 116_129_117_440, ceiling: 128 << 30, readAhead: 1)
        XCTAssertEqual(full.pinnedLayerCount, 93)
        XCTAssertEqual(full.pinnedBytes, 108_817_924_096)
        XCTAssertEqual(full.hotSetBytes, 0)
        XCTAssertEqual(full.freeBytes, 0)

        let withGlobals = plan(budget: 120_826_787_072, ceiling: 128 << 30, readAhead: 1)
        XCTAssertEqual(withGlobals.pinnedBytes, 113_515_593_728)
        XCTAssertEqual(withGlobals.hotSetBytes, 0)
    }

    /// Free grows only once there is nothing left to buy.
    func testFreeOnlyGrowsPastFullResidency() {
        let full = plan(budget: 120_826_787_072, ceiling: 256 << 30, readAhead: 1)
        XCTAssertEqual(full.freeBytes, 0)
        let over = plan(budget: 130_000_000_000, ceiling: 256 << 30, readAhead: 1)
        XCTAssertEqual(over.freeBytes, 9_173_212_928)
        XCTAssertEqual(over.pinnedBytes, full.pinnedBytes, "there was nothing more to pin")
    }

    /// A refused configuration allocates nothing. The legend and the bar have to
    /// say the same thing.
    func testARefusedBudgetAllocatesNothing() {
        let refused = plan(budget: 2_329_473_787)
        XCTAssertEqual(refused.floorBytes, 0)
        XCTAssertEqual(refused.stagedBytes, 0)
        XCTAssertEqual(refused.pinnedBytes, 0)
        XCTAssertEqual(refused.hotSetBytes, 0)
        XCTAssertEqual(refused.freeBytes, 0)
        XCTAssertNil(refused.pinPlan)
        XCTAssertTrue(refused.tiersAccountForBudget)
        XCTAssertEqual(refused.budgetBytes, 2_329_473_787, "the stated budget stands")
    }

    // MARK: The decision the storage layer would print

    func testDecisionMirrorsTheStorageLayersArithmetic() {
        let decision = plan(budget: 7_000_000_000, readAhead: 1).decision
        XCTAssertEqual(decision.residentBytes, 4_682_514_432)
        XCTAssertEqual(decision.stagedBytes, 1_267_810_304)
        XCTAssertEqual(decision.reserveBytes, 2_581_886_208)
        XCTAssertEqual(decision.requiredBytes, 8_532_210_944)
        XCTAssertFalse(decision.isAllowed)
        XCTAssertEqual(decision.headroomBytes, -1_532_210_944)
        XCTAssertTrue(decision.refusalError.description.hasPrefix("invalid argument: "))
    }

    // MARK: Presets

    /// K3's presets did not move. The V4 work changed the strategy branch above
    /// them and nothing else, and these are the exact bytes the residency
    /// branch produced before it.
    func testK3PresetsAreByteIdenticalOnTheExistingFixtures() {
        let mac = plan(budget: 8_000_000_000, ceiling: 34_400_000_000, readAhead: 1)
        XCTAssertEqual(mac.budget(for: .floor), 8_000_000_000)
        XCTAssertEqual(mac.budget(for: .balanced), 21_483_730_176)
        XCTAssertEqual(mac.budget(for: .generous), 34_159_408_384)

        let phone = plan(budget: 8_000_000_000, ceiling: 6_000_000_000, readAhead: 1)
        XCTAssertEqual(phone.budget(for: .floor), 8_000_000_000)
        XCTAssertEqual(phone.budget(for: .balanced), 10_920_260_864)
        XCTAssertEqual(phone.budget(for: .generous), 14_300_280_064)
        XCTAssertNotNil(
            phone.presetDeficit(.balanced),
            "a 6 GB device is told by how much Balanced misses, not shown a smaller one")
    }

    // MARK: The default a new chat starts from

    /// Every device starts a streamed DeepSeek chat at Balanced, and the device
    /// ceiling decides where that lands: until 2026-12-05 an iPhone or iPad
    /// started at Floor because no pinned arm had run on one, which is a fact
    /// for a run record and not a reason to hold back a device that can state
    /// the budget.
    @MainActor
    func testTheDefaultPresetIsTheSameOnEveryDevice() {
        XCTAssertEqual(AppModel.defaultPreset(for: .deepseekV4Flash), .balanced)
        XCTAssertEqual(AppModel.defaultPreset(for: .deepseekV41Flash), .balanced)
        XCTAssertEqual(AppModel.defaultPreset(for: .kimiK3), .floor)
        XCTAssertEqual(AppModel.defaultPreset(for: .minimaxH3), .floor)
        XCTAssertEqual(AppModel.defaultPreset(for: ModelID("future-model")), .floor)
    }

    /// **Row 11, on the iOS policy's own ladder.** Since the iOS pinned
    /// envelope came from the device runs (2026-12-05; priced per block, 1.6 GB
    /// plus 80 MB a block held), the 8 GB
    /// iPhone's 5.80 GB ceiling reaches V4.1's first pinning rung, so its
    /// Balanced pins inside the ceiling, as the iPad mini's 11.60 GB and a
    /// 16 GiB device's 15.47 GB do, and each larger device pins more. Where
    /// a new chat starts is `AppModel.newChatPreset`'s rule, tested below.
    func testV41BalancedOnTheIOSLadderPinsInsideEachDeviceCeiling() {
        let entry = CatalogFixtures.deepseekV41Flash
        let profile = CatalogFixtures.deepSeekV41Memory(
            policy: DeepSeekV41ProductMemoryBudget.iOSProductPolicy)
        func plan(ceiling: UInt64) -> BudgetPlan {
            BudgetPlan(
                model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
                profile: profile, budgetBytes: 1_900_000_000, maximumNewTokens: 64,
                deviceCeilingBytes: ceiling, readAheadDepth: 1)
        }
        let firstRung = DeepSeekV41MemoryDialInputs.smallestPinningBudgetBytes(
            policy: DeepSeekV41ProductMemoryBudget.iOSProductPolicy)

        XCTAssertLessThanOrEqual(firstRung, StatedDeviceCeiling.iPhone8GBBytes)

        var pinned = 0
        for limit in [6 << 30, StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes, 16 << 30]
            as [UInt64]
        {
            let device = plan(ceiling: StatedDeviceCeiling.statedCeiling(forProcessLimit: limit))
            let balanced = device.budget(for: .balanced)
            XCTAssertGreaterThanOrEqual(balanced, firstRung, "\(limit)")
            XCTAssertLessThanOrEqual(balanced, device.deviceCeilingBytes, "\(limit)")
            let layers = device.with(budgetBytes: balanced).pinnedLayerCount
            XCTAssertGreaterThan(layers, pinned, "\(limit)")
            pinned = layers
            let generous = device.budget(for: .generous)
            print(
                "[v41-ios-ladder] \(limit >> 30) GiB limit: ceiling \(device.deviceCeilingBytes) B, "
                    + "Balanced \(balanced) B with \(layers) of 40 blocks pinned, Generous "
                    + "\(generous) B with \(device.with(budgetBytes: generous).pinnedLayerCount)")
        }
    }

    /// V4 Flash has one policy on every device, so on iOS its Balanced is the
    /// Mac rule at the device's ceiling. Printed for the design note; held only
    /// to the rule that a new chat never starts above the ceiling.
    func testV4BalancedAtTheIOSCeilings() {
        let entry = CatalogFixtures.deepseekV4Flash
        for ceiling: UInt64 in [5_800_000_000, 11_600_000_000, 15_466_666_666] {
            let plan = BudgetPlan(
                model: .deepseekV4Flash, modelName: entry.descriptor.displayName,
                profile: entry.memory, budgetBytes: entry.memory.refusalThresholdBytes,
                maximumNewTokens: 64, deviceCeilingBytes: ceiling, readAheadDepth: 1)
            let balanced = plan.budget(for: .balanced)
            let start = balanced <= ceiling ? balanced : entry.memory.refusalThresholdBytes
            print(
                "V4 at a \(ceiling) B ceiling: floor \(entry.memory.refusalThresholdBytes) B, "
                    + "Balanced \(balanced) B, a new chat starts at \(start) B pinning "
                    + "\(plan.with(budgetBytes: start).pinnedLayerCount) layers")
            XCTAssertLessThanOrEqual(start, ceiling)
        }
    }

    /// The iOS V4.1 policy as it stood on 2026-12-05 before its pinned
    /// envelope was priced per block: a flat 4.0 GB, 3.6 GB of it measured.
    /// Kept so the two changes of that day can be printed against it.
    static var flatEnvelopeIOSPolicy: DeepSeekV41ProductMemoryBudget.Policy {
        let p = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        return DeepSeekV41ProductMemoryBudget.Policy(
            name: "iOS, flat 4.0 GB", transientExecutionBytes: p.transientExecutionBytes,
            pinnedTransientExecutionBytes: 4_000_000_000,
            minimumBudgetBytes: p.minimumBudgetBytes, floorPromptTokens: p.floorPromptTokens,
            floorNewTokens: p.floorNewTokens, envelopePassTokens: p.envelopePassTokens,
            maximumPassTokens: p.maximumPassTokens, boundsLiveOperands: p.boundsLiveOperands,
            liveGatherOperandTokens: p.liveGatherOperandTokens,
            expertReadAhead: p.expertReadAhead, expertPoolSlots: p.expertPoolSlots,
            headWindowRows: p.headWindowRows,
            budgetOvershootAllowanceBytes: p.budgetOvershootAllowanceBytes,
            isExperimental: p.isExperimental,
            expertSlabSlotsPerProjection: p.expertSlabSlotsPerProjection,
            widerExpertSlabSlots: Array(p.expertSlabSlotLadder.dropFirst()),
            expertSpareEntryBuffers: p.expertSpareEntryBuffers,
            measuredTransientBytes: p.measuredTransientBytes,
            measuredPinnedTransientBytes: 3_600_000_000)
    }

    /// **Where a new chat starts, before and after the share rule of
    /// 2026-12-05, on every device the notes name**, at that day's flat
    /// 4.0 GB iOS envelope (``flatEnvelopeIOSPolicy``). Before: Balanced
    /// wherever the ceiling held it. After: Balanced only where it is a stop
    /// inside three fifths of the ceiling (`AppModel.newChatPreset`). Printed
    /// for `docs/design/ios-device-limits.md` section 3. Held: the 8 GB
    /// iPhone's V4.1 chat moves to Floor, 1.90 GB; V4 stays where it was on
    /// every device; on Macs of 16 GiB and more nothing moves.
    @MainActor
    func testWhereANewChatStartsBeforeAndAfterTheShareRule() {
        let gib: UInt64 = 1 << 30
        let v41iOS = CatalogFixtures.deepSeekV41Memory(policy: Self.flatEnvelopeIOSPolicy)
        let v41Mac = CatalogFixtures.deepSeekV41Memory(
            policy: DeepSeekV41ProductMemoryBudget.macOSProductPolicy)
        let v4 = CatalogFixtures.deepseekV4Flash.memory
        struct Device {
            let name: String
            let ceiling: UInt64
            let limit: UInt64?
            let residency: UInt64?
        }
        var devices = [
            Device(
                name: "8 GB iPhone", ceiling: StatedDeviceCeiling.iPhone8GBBytes,
                limit: 6 * gib, residency: nil),
            Device(
                name: "iPad mini", ceiling: StatedDeviceCeiling.iPadMiniBytes,
                limit: 12 * gib, residency: nil),
            Device(
                name: "16 GiB limit",
                ceiling: StatedDeviceCeiling.statedCeiling(forProcessLimit: 16 * gib),
                limit: 16 * gib, residency: nil),
        ]
        for memory: UInt64 in [8, 16, 24, 32, 36, 48, 64, 128] {
            devices.append(
                Device(
                    name: "Mac \(memory) GiB", ceiling: memory * gib, limit: nil,
                    residency: memory * gib * 3 / 4))
        }
        var rows = ["device | model | share | Balanced (pinned) | before (pinned) | after (pinned)"]
        for device in devices {
            for (id, profile) in [
                (ModelID.deepseekV41Flash, device.limit == nil ? v41Mac : v41iOS),
                (ModelID.deepseekV4Flash, v4),
            ] {
                let plan = BudgetPlan(
                    model: id, modelName: id.rawValue, profile: profile,
                    budgetBytes: profile.refusalThresholdBytes, maximumNewTokens: 64,
                    deviceCeilingBytes: device.ceiling, residencyCeilingBytes: device.residency,
                    readAheadDepth: 1)
                let balanced = plan.budget(for: .balanced)
                let floor = plan.budget(for: .floor)
                let before = balanced <= device.ceiling ? balanced : floor
                let preset = AppModel.newChatPreset(
                    for: id, processLimitBytes: device.limit, plan: plan)
                let after = plan.budget(for: preset)
                XCTAssertLessThanOrEqual(after, device.ceiling, "\(device.name) \(id)")
                func pins(_ budget: UInt64) -> Int {
                    plan.with(budgetBytes: budget).pinnedLayerCount
                }
                rows.append(
                    "\(device.name) | \(id.rawValue) | \(plan.balancedShareBytes) | "
                        + "\(balanced) (\(pins(balanced))) | \(before) (\(pins(before))) | "
                        + "\(after) (\(pins(after)))")
                if id == .deepseekV4Flash {
                    XCTAssertEqual(after, before, "V4 keeps its default on \(device.name)")
                }
                if device.limit == nil, device.ceiling >= 16 * gib {
                    XCTAssertEqual(after, before, "\(device.name) \(id) is unchanged")
                }
            }
        }
        print("[new-chat-before-after]\n" + rows.joined(separator: "\n"))

        let phone = BudgetPlan(
            model: .deepseekV41Flash, modelName: "V4.1", profile: v41iOS,
            budgetBytes: v41iOS.refusalThresholdBytes, maximumNewTokens: 64,
            deviceCeilingBytes: StatedDeviceCeiling.iPhone8GBBytes, readAheadDepth: 1)
        XCTAssertEqual(
            AppModel.newChatPreset(for: .deepseekV41Flash, processLimitBytes: 6 * gib, plan: phone),
            .floor)
        XCTAssertEqual(phone.budget(for: .floor), 1_900_000_000)
        XCTAssertEqual(
            AppModel.newChatPreset(for: .kimiK3, processLimitBytes: 6 * gib, plan: phone), .floor)
    }

    /// **What each stop pins and costs, before and after the iOS pinned
    /// envelope was priced per block** (2026-12-05): before, a flat 4.0 GB;
    /// after, 1.6 GB plus 80 MB for each block held. On the 8 GB iPhone, the
    /// iPad mini, a device that reports 16 GiB, and Macs of 16 and 32 GiB,
    /// whose policy states no per-block term and does not move. Each stop is
    /// "bytes (blocks pinned, + head)". Printed for
    /// `docs/design/ios-device-limits.md` section 2; the new chat follows
    /// `AppModel.newChatPreset`.
    @MainActor
    func testWhatEachStopPinsAndCostsBeforeAndAfterThePerBlockEnvelope() {
        let gib: UInt64 = 1 << 30
        let iOSNow = DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        let devices: [(String, UInt64, UInt64?, UInt64?)] = [
            ("8 GB iPhone", StatedDeviceCeiling.iPhone8GBBytes, 6 * gib, nil),
            ("iPad mini", StatedDeviceCeiling.iPadMiniBytes, 12 * gib, nil),
            ("16 GiB limit", StatedDeviceCeiling.statedCeiling(forProcessLimit: 16 * gib),
             16 * gib, nil),
            ("Mac 16 GiB", 16 * gib, nil, 12 * gib),
            ("Mac 32 GiB", 32 * gib, nil, AppModel.testHostResidencyCeilingBytes),
        ]
        func stop(_ plan: BudgetPlan, _ budget: UInt64) -> String {
            let at = plan.with(budgetBytes: budget)
            let head = at.pinPlan?.pinnedGlobals != nil ? " + head" : ""
            return "\(budget) (\(at.pinnedLayerCount)\(head))"
        }
        var rows = [
            "device | pricing | floor | first stop | Balanced | Generous | every block + head | new chat"
        ]
        var results = [String: [String: (balanced: UInt64, pinned: Int, newChat: UInt64)]]()
        for (name, ceiling, limit, residency) in devices {
            let pricings: [(String, DeepSeekV41ProductMemoryBudget.Policy)] =
                limit == nil
                ? [("before", mac), ("after", mac)]
                : [("before", Self.flatEnvelopeIOSPolicy), ("after", iOSNow)]
            for (label, policy) in pricings {
                let profile = CatalogFixtures.deepSeekV41Memory(policy: policy)
                let plan = BudgetPlan(
                    model: .deepseekV41Flash, modelName: "DeepSeek V4.1 Flash",
                    profile: profile, budgetBytes: policy.minimumBudgetBytes,
                    maximumNewTokens: policy.floorNewTokens, deviceCeilingBytes: ceiling,
                    residencyCeilingBytes: residency, readAheadDepth: 1)
                let points = plan.deterministicSnapPoints
                let balanced = plan.budget(for: .balanced)
                let newChat = plan.budget(
                    for: AppModel.newChatPreset(
                        for: .deepseekV41Flash, processLimitBytes: limit, plan: plan))
                XCTAssertTrue(plan.with(budgetBytes: balanced).tiersAccountForBudget, name)
                XCTAssertLessThanOrEqual(newChat, ceiling, name)
                results[name, default: [:]][label] = (
                    balanced, plan.with(budgetBytes: balanced).pinnedLayerCount, newChat
                )
                rows.append(
                    "\(name) | \(label) | \(plan.budget(for: .floor)) | "
                        + "\(stop(plan, points[1])) | \(stop(plan, balanced)) | "
                        + "\(stop(plan, plan.budget(for: .generous))) | "
                        + "\(stop(plan, points.last!)) | \(stop(plan, newChat))")
            }
        }
        print("[v41-stops-per-block]\n" + rows.joined(separator: "\n"))

        // Both floors stay where they were.
        XCTAssertEqual(iOSNow.minimumBudgetBytes, 1_900_000_000)
        XCTAssertEqual(mac.minimumBudgetBytes, 3_410_000_000)
        // The Mac does not move between iOS pricings: 13.73 GB holds every block and the head.
        for name in ["Mac 16 GiB", "Mac 32 GiB"] {
            XCTAssertEqual(results[name]?["before"]?.balanced, results[name]?["after"]?.balanced)
        }
        XCTAssertEqual(results["Mac 32 GiB"]?["after"]?.balanced, 13_734_376_896)
        // The 8 GB iPhone's Balanced becomes a stop inside its 3.48 GB share,
        // three blocks, and a new chat starts there by the share rule.
        XCTAssertEqual(results["8 GB iPhone"]?["before"]?.newChat, 1_900_000_000)
        XCTAssertEqual(results["8 GB iPhone"]?["after"]?.balanced, 3_388_120_712)
        XCTAssertEqual(results["8 GB iPhone"]?["after"]?.pinned, 3)
        XCTAssertEqual(results["8 GB iPhone"]?["after"]?.newChat, 3_388_120_712)
        // The iPad mini's Balanced holds more blocks inside the same share.
        XCTAssertGreaterThan(
            results["iPad mini"]?["after"]?.pinned ?? 0,
            results["iPad mini"]?["before"]?.pinned ?? .max)
    }

    /// End to end through `AppModel`: New chat with V4.1 opens at Balanced
    /// where Balanced is a stop inside three fifths of the device ceiling, and
    /// at Floor where it is only the first stop shown above that share
    /// (`AppModel.newChatPreset`, owner's rule, 2026-12-05).
    @MainActor
    func testTheNewChatBudgetFollowsTheDeviceCeiling() throws {
        func newChatBudget(processLimit: UInt64) throws -> (UInt64, BudgetPlan) {
            let device = MinirunDeviceProfile.resolve(
                base: DeviceProfile(
                    platform: .iOS, processMemoryBudgetBytes: processLimit - 6_669_960,
                    hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                    processLimitBytes: processLimit))
            let app = AppModel.freshForTests(installedModels: [.deepseekV41Flash], device: device)
            let id = try XCTUnwrap(app.newConversation(modelID: .deepseekV41Flash))
            let conversation = try XCTUnwrap(app.conversation(id))
            let plan = try XCTUnwrap(app.budgetPlan(for: conversation))
            return (conversation.settings.memoryBudgetBytes, plan)
        }
        let (phoneBudget, phone) = try newChatBudget(
            processLimit: StatedDeviceCeiling.evidencedProcessLimitBytes)
        // Balanced where it is a stop inside its share, Floor where it is
        // not. The ladder is priced by the policy of the process running the
        // test: the iOS policy on a device, the Mac's on a Mac or in the
        // Simulator (no process limit).
        func expected(_ plan: BudgetPlan) -> UInt64 {
            plan.budget(for: .balanced) <= plan.balancedShareBytes
                ? plan.budget(for: .balanced) : plan.profile.refusalThresholdBytes
        }
        XCTAssertEqual(phone.deviceCeilingBytes, 5_800_000_000)
        XCTAssertEqual(phoneBudget, expected(phone))
        XCTAssertLessThanOrEqual(phoneBudget, phone.deviceCeilingBytes)

        let (padBudget, pad) = try newChatBudget(
            processLimit: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes)
        XCTAssertEqual(pad.deviceCeilingBytes, 11_600_000_000)
        XCTAssertNil(pad.presetDeficit(.balanced))
        XCTAssertEqual(padBudget, expected(pad))
        for (name, budget, plan) in [("8 GB iPhone", phoneBudget, phone), ("iPad mini", padBudget, pad)] {
            print(
                "[v41-new-chat] \(name): ceiling \(plan.deviceCeilingBytes) B, new chat "
                    + "\(budget) B, \(plan.pinnedLayerCount) of 40 blocks pinned; Generous "
                    + "\(plan.budget(for: .generous)) B, "
                    + "\(plan.with(budgetBytes: plan.budget(for: .generous)).pinnedLayerCount) "
                    + "blocks")
        }
    }

    func testPresetsClimbAndAreReportedRatherThanHiddenWhenTheyDoNotFit() {
        let candidate = plan(budget: 8_000_000_000, ceiling: 8_500_000_000)
        XCTAssertEqual(candidate.budget(for: .floor), 8_000_000_000)
        XCTAssertGreaterThan(candidate.budget(for: .balanced), candidate.budget(for: .floor))
        XCTAssertGreaterThan(candidate.budget(for: .generous), candidate.budget(for: .balanced))
        XCTAssertNotNil(
            candidate.presetDeficit(.generous),
            "Generous does not fit this 8.50 GB device and must state by how much")
    }

    // MARK: Read-ahead, after the v0.6.19 default flip

    /// Auto is on. The screen used to call an unset knob "the runner's own
    /// default" and then draw the dial as if that default were zero; since spec
    /// v0.6.19 the prefetchers default on wherever a budget is stated, and the
    /// dial has to draw the run that will actually happen.
    func testAutoMeansOnAndIsStillADifferentStatementFromZero() {
        XCTAssertEqual(ReadAheadSetting(nil), .auto)
        XCTAssertEqual(ReadAheadSetting(nil).effectiveDepth, 1)
        XCTAssertNil(ReadAheadSetting.auto.knobValue, "auto leaves the knob unset")

        XCTAssertEqual(ReadAheadSetting(0), .off)
        XCTAssertEqual(ReadAheadSetting.off.effectiveDepth, 0)
        XCTAssertEqual(ReadAheadSetting.off.knobValue, 0, "off states zero, and says so on the wire")

        XCTAssertTrue(ReadAheadSetting(1).isProductSupported)
        XCTAssertEqual(ReadAheadSetting(2), .explicit(2))
        XCTAssertEqual(ReadAheadSetting.explicit(2).effectiveDepth, 2)
        XCTAssertEqual(ReadAheadSetting.explicit(2).knobValue, 2)
        XCTAssertFalse(ReadAheadSetting.explicit(2).isProductSupported)
    }

    /// The knob round-trips. A control that could not recover the value it was
    /// given would silently rewrite a conversation's settings on every render.
    func testEveryKnobValueSurvivesTheRoundTrip() {
        for knob: Int? in [nil, 0, 1, 2, 4] {
            XCTAssertEqual(ReadAheadSetting(knob).knobValue, knob)
        }
    }

    /// Older builds offered depths above one. Preserve the document value, but
    /// do not silently project it as the measured depth-one plan.
    func testUnsupportedSavedDepthIsRefusedRatherThanClampedIntoAPlan() throws {
        let candidate = plan(budget: 8_000_000_000, readAhead: 2)
        let refusal = try XCTUnwrap(candidate.readAheadRefusal)

        XCTAssertEqual(refusal.requestedDepth, 2)
        XCTAssertEqual(
            refusal.notice.text, "This chat's read-ahead setting is no longer available.")
        XCTAssertEqual(refusal.notice.action, .useAutomaticReadAhead)
        XCTAssertTrue(refusal.namedError.contains("0...1"))
        XCTAssertNil(candidate.pinPlan)
        XCTAssertFalse(candidate.isRunnable)
        XCTAssertEqual(candidate.floorBytes, 0)
        XCTAssertEqual(candidate.freeBytes, 0)
    }

    /// The staged tier appears under auto, which is the visible consequence of
    /// the flip: at the same budget, the old reading drew no staged pair at all.
    func testTheStagedTierIsDrawnUnderAutoAndAbsentUnderOff() {
        let budget: UInt64 = 8_000_000_000
        let auto = plan(
            budget: budget, ceiling: 12 << 30,
            readAhead: ReadAheadSetting.auto.effectiveDepth)
        let off = plan(
            budget: budget, ceiling: 12 << 30,
            readAhead: ReadAheadSetting.off.effectiveDepth)

        XCTAssertGreaterThan(auto.stagedBytes, 0)
        XCTAssertEqual(off.stagedBytes, 0)
        // The staged pair is drawn inside the floor rather than out of the
        // surplus, because that is where its bytes actually come from: the floor
        // reserves the widest widened layer, and a narrower resident layer
        // leaves exactly that room. So turning read-ahead off moves the segment
        // back into the floor and changes nothing else — same pins, same free.
        XCTAssertEqual(off.floorBytes, auto.floorBytes + auto.stagedBytes)
        XCTAssertEqual(off.pinnedBytes, auto.pinnedBytes)
        XCTAssertEqual(off.freeBytes, auto.freeBytes)
    }

    // MARK: The composition bar's arithmetic

    /// The composition bar is normalised to the budget, so its segments have to
    /// add up to the budget exactly — at every read-ahead setting and at both
    /// ends of the domain. This is the identity the bar's own balance dot
    /// reports, asserted here so a drawing bug is a test failure.
    func testTheTiersAlwaysAccountForExactlyTheStatedBudget() {
        for depth in [0, 1] {
            for budget: UInt64 in [
                0, 1_000_000_000, profile.refusalThresholdBytes,
                profile.refusalThresholdBytes + 1, 8_000_000_000, 12 << 30,
            ] {
                let candidate = plan(budget: budget, ceiling: 12 << 30, readAhead: depth)
                XCTAssertTrue(
                    candidate.tiersAccountForBudget,
                    "depth \(depth), budget \(budget): tiers ≠ budget")
                let sum =
                    candidate.floorBytes + candidate.stagedBytes + candidate.pinnedBytes
                    + candidate.hotSetBytes + candidate.freeBytes
                XCTAssertEqual(sum, candidate.isRunnable ? budget : 0)
            }
        }
    }

    /// A refused budget allocates nothing, so the bar has nothing to apportion.
    /// Drawing a plausible split of a budget nobody accepted is the failure this
    /// guards.
    func testARefusedBudgetHasNoCompositionToDraw() {
        let refused = plan(budget: 1_000_000_000, ceiling: 12 << 30, readAhead: 1)
        XCTAssertFalse(refused.isRunnable)
        XCTAssertEqual(refused.floorBytes, 0)
        XCTAssertEqual(refused.stagedBytes, 0)
        XCTAssertEqual(refused.pinnedBytes, 0)
        XCTAssertEqual(refused.hotSetBytes, 0)
        XCTAssertEqual(refused.freeBytes, 0)
    }

    // MARK: Qwen4 Balanced spending its share on the held-expert pool

    /// On any device where `holdsExperts` is active at `layerDenseAndHead` and
    /// Balanced's three-fifths share exceeds the 32,768-token conversation
    /// price (e.g., the 12 GB iPad mini `194CCE2B` profile: ceiling 11.60 GB,
    /// share 6.96 GB vs 4.14 GB conversation), Balanced spends the full share
    /// on the held-expert pool (moving `4.14 GB (held 41) -> 6.96 GB (held 73)`).
    /// Devices where `share <= conversation` (8 GB iPhone), configurations with
    /// `holdsExperts == false`, and devices that reach `.everything` stay
    /// unchanged.
    @MainActor
    func testQwen4BalancedSpendsShareOnHeldPoolWhenShareExceedsConversation() throws {
        let config = try CatalogFixtures.qwen4PreviewConfig()
        var mappedCensus = CatalogFixtures.qwen4PreviewCensus
        mappedCensus.cleanMapping = Qwen4CleanMappingCensus(
            layerDenseBytes: 2_291_466_240 - 413_204_480, headBytes: 413_204_480)
        let positions = Qwen4DecodeRunner.defaultNewTokens

        // 12 GB iPad mini profile (`194CCE2B`): ceiling 11.60 GB, physical
        // 12,380,192,768 B, process limit 12,884,901,888 B, entry 115,034,192 B,
        // GPU ceiling holding 73 experts/layer.
        let iPadCeiling = StatedDeviceCeiling.iPadMiniBytes
        var iPadPolicy = Qwen4MemoryPolicy.iPadMini
        iPadPolicy.maximumBufferBytes = .max
        // GPU residency ceiling at which non-native layerDenseAndHead holds 73
        // experts/layer (matching `194CCE2B`'s `deviceWidth = 73`).
        let iPadGPUCeiling =
            Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: mappedCensus, config: config,
                policy: iPadPolicy.withContext(positions), budgetBytes: 0,
                heldExpertsPerLayer: 73
            ).requiredBytes + mappedCensus.mappedBytes(pinsDense: true, pinsHead: true)
        iPadPolicy.residencyCeilingBytes = iPadGPUCeiling
        let iPadRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 12_380_192_768,
            processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
            entryFootprintBytes: 115_034_192)
        let iPadLadder = Qwen4DialLadder(
            census: mappedCensus, config: config, policy: iPadPolicy,
            residencyCeilingBytes: iPadGPUCeiling, heldExpertRule: iPadRule)

        let iPadOn = BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: iPadLadder, positions: positions, holdsExperts: true)),
            budgetBytes: 0, maximumNewTokens: positions, deviceCeilingBytes: iPadCeiling,
            residencyCeilingBytes: iPadGPUCeiling, readAheadDepth: 0)
        let iPadOff = BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: iPadLadder, positions: positions, holdsExperts: false)),
            budgetBytes: 0, maximumNewTokens: positions, deviceCeilingBytes: iPadCeiling,
            residencyCeilingBytes: iPadGPUCeiling, readAheadDepth: 0)

        let iPadShare = iPadOn.balancedShareBytes
        XCTAssertEqual(iPadShare, 6_960_000_000)
        // With holdsExperts off, Balanced stays at the 32K conversation price
        // (~3.97 GB with chunked QSA prefill, down from 4.14 GB before).
        let conversationBudget = iPadOff.budget(for: .balanced)
        XCTAssertEqual(MRFormat.bytesDecimal(conversationBudget), "3.97 GB")
        XCTAssertLessThan(conversationBudget, iPadShare)
        // With holdsExperts on and share > conversation, Balanced spends the full share.
        XCTAssertEqual(iPadOn.budget(for: .balanced), iPadShare)
        XCTAssertFalse(iPadOn.balancedFundsTheRulesPool)
        XCTAssertNil(iPadOn.presetDeficit(.balanced))
        XCTAssertEqual(
            AppModel.newChatPreset(
                for: .qwen4_35BA3B,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
                plan: iPadOn),
            .balanced)
        let iPadBalanced = iPadOn.with(budgetBytes: iPadOn.budget(for: .balanced))
        XCTAssertEqual(iPadBalanced.qwen4Plan?.rung, .layerDenseAndHead)
        XCTAssertEqual(iPadBalanced.qwen4HeldExpertsPerLayer, 73)
        XCTAssertTrue(iPadBalanced.tiersAccountForBudget)

        // 8 GB iPhone profile (`share = 3.48 GB <= conversation 4.14 GB`): unchanged.
        let phoneCeiling = StatedDeviceCeiling.iPhone8GBBytes
        var phonePolicy = Qwen4MemoryPolicy.iPhone8GB
        phonePolicy.maximumBufferBytes = .max
        let phoneRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984,
            processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
            entryFootprintBytes: 82_413_552)
        let phoneLadder = Qwen4DialLadder(
            census: mappedCensus, config: config, policy: phonePolicy,
            residencyCeilingBytes: phoneCeiling, heldExpertRule: phoneRule)
        let phoneOn = BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: phoneLadder, positions: positions, holdsExperts: true)),
            budgetBytes: 0, maximumNewTokens: positions, deviceCeilingBytes: phoneCeiling,
            residencyCeilingBytes: phoneCeiling, readAheadDepth: 0)
        XCTAssertEqual(phoneOn.budget(for: .balanced), 3_480_000_000)

        // 64 GiB Mac reaching `.everything`: Balanced stays at conversation price even
        // if holdsExperts is enabled, because `.everything` already pins every expert.
        let mac64: UInt64 = 64 << 30
        var macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: mac64)
        macPolicy.maximumBufferBytes = .max
        let macLadder = Qwen4DialLadder(
            census: mappedCensus, config: config, policy: macPolicy, residencyCeilingBytes: nil)
        let macOn = BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: macLadder, positions: positions, holdsExperts: true)),
            budgetBytes: 0, maximumNewTokens: positions, deviceCeilingBytes: mac64,
            residencyCeilingBytes: nil, readAheadDepth: 0)
        let macOff = BudgetPlan(
            model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
            profile: .forQwen4(
                Qwen4DialProfile(ladder: macLadder, positions: positions, holdsExperts: false)),
            budgetBytes: 0, maximumNewTokens: positions, deviceCeilingBytes: mac64,
            residencyCeilingBytes: nil, readAheadDepth: 0)
        XCTAssertEqual(
            macOn.with(budgetBytes: macOn.budget(for: .balanced)).qwen4Plan?.rung, .everything)
        XCTAssertEqual(macOn.budget(for: .balanced), macOff.budget(for: .balanced))
        XCTAssertLessThan(macOn.budget(for: .balanced), macOn.balancedShareBytes)
    }

    /// Across 8/12/16/32/64 GB simulated devices, `Qwen4DialProfile` derives
    /// `holdsExperts` from capability (on for 8/12/16/32 GB where `.everything`
    /// does not fit Balanced, off for 64 GB where `.everything` fits) and
    /// `BudgetPlan` surfaces monotonic adaptive held widths under varying
    /// headroom and read-rate/compute ratios.
    func testCapabilityDefaultsAndAdaptiveHeldWidthAcrossDeviceMatrix() throws {
        let gib: UInt64 = 1 << 30
        let positions = 4_096
        let config = try CatalogFixtures.qwen4PreviewConfig()
        let census = CatalogFixtures.qwen4PreviewCensus

        struct DeviceCase {
            let name: String
            let physicalBytes: UInt64
            let processLimitBytes: UInt64?
            let residencyCeilingBytes: UInt64
            let expectHoldsExperts: Bool
            let expectBalancedRung: Qwen4MemoryRung
        }

        let devices: [DeviceCase] = [
            DeviceCase(
                name: "8 GB", physicalBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                residencyCeilingBytes: StatedDeviceCeiling.iPhone8GBBytes,
                expectHoldsExperts: true, expectBalancedRung: .layerDenseAndHead),
            DeviceCase(
                name: "12 GB", physicalBytes: 12_380_192_768,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
                residencyCeilingBytes: StatedDeviceCeiling.iPadMiniBytes,
                expectHoldsExperts: true, expectBalancedRung: .layerDenseAndHead),
            DeviceCase(
                name: "16 GB", physicalBytes: 16 * gib, processLimitBytes: nil,
                residencyCeilingBytes: 12 * gib,
                expectHoldsExperts: true, expectBalancedRung: .layerDenseAndHead),
            DeviceCase(
                name: "32 GB", physicalBytes: 32 * gib, processLimitBytes: nil,
                residencyCeilingBytes: 24 * gib,
                expectHoldsExperts: true, expectBalancedRung: .layerDenseAndHead),
            DeviceCase(
                name: "64 GB", physicalBytes: 64 * gib, processLimitBytes: nil,
                residencyCeilingBytes: 48 * gib,
                expectHoldsExperts: false, expectBalancedRung: .everything),
        ]

        let cost = Qwen4HeldCostProfile(
            readRateBytesPerSecond: 12.0e9, computeSecondsPerPass: 0.12)
        var previousHeld = 0
        for item in devices {
            var policy = Qwen4MemoryPolicy.forDevice(
                physicalMemoryBytes: item.physicalBytes,
                processLimitBytes: item.processLimitBytes, name: item.name)
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = item.residencyCeilingBytes
            let ceiling = policy.resolvedCeilingBytes
            let rule = Qwen4HeldExpertRule(
                physicalMemoryBytes: item.physicalBytes,
                processLimitBytes: item.processLimitBytes,
                entryFootprintBytes: 96_290_872,
                mappedBytesStayResident: item.processLimitBytes != nil,
                costProfile: cost)
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: policy,
                residencyCeilingBytes: item.residencyCeilingBytes,
                heldExpertRule: rule)
            let dial = Qwen4DialProfile(ladder: ladder, positions: positions)
            XCTAssertEqual(dial.holdsExperts, item.expectHoldsExperts, item.name)

            let basePlan = BudgetPlan(
                model: .qwen4_35BA3B, modelName: "Qwen4 35B-A3B",
                profile: .forQwen4(dial), budgetBytes: 0, maximumNewTokens: positions,
                deviceCeilingBytes: ceiling,
                residencyCeilingBytes: item.residencyCeilingBytes, readAheadDepth: 0)
            let balanced = basePlan.with(budgetBytes: basePlan.budget(for: .balanced))
            XCTAssertEqual(balanced.qwen4Plan?.rung, item.expectBalancedRung, item.name)
            XCTAssertTrue(balanced.tiersAccountForBudget, item.name)

            if item.expectBalancedRung == .layerDenseAndHead {
                let choice = try XCTUnwrap(balanced.qwen4HeldWidthChoice, item.name)
                XCTAssertNotNil(choice.adaptiveWidth, item.name)
                XCTAssertGreaterThan(balanced.qwen4HeldExpertsPerLayer, 0, item.name)
                XCTAssertGreaterThanOrEqual(
                    balanced.qwen4HeldExpertsPerLayer, previousHeld,
                    "\(item.name): held width must be monotonic with device memory")
                previousHeld = balanced.qwen4HeldExpertsPerLayer
            }
        }
    }

    // MARK: GGML GSQ-RCO Balanced budget (Qwen4 3-bit & DeepSeek V4.1 2-bit)

    private func makeQwen4GGMLCensus(mapsClean: Bool) -> Qwen4GGMLMemoryCensus {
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
            mtpDenseStreamBytes: 45_088_768,
            mapsCleanResidentWeights: mapsClean)
    }

    private func makeV41GGMLCensus(mapsClean: Bool) -> DeepSeekV41GGMLMemoryCensus {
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
            expertBundleStridesByLayer: Array(repeating: UInt64(7_481_344), count: 40),
            mapsCleanResidentWeights: mapsClean)
    }

    /// Qwen4 3-bit (`GSQ-RCO`):
    /// - 8 GB iPhone (`5.80 GB`, share `3.48 GB`): spends `3.48 GB` on SLRU expert pool.
    /// - 11.6 GB iPad (`11.60 GB`, share `6.96 GB`, GPU ceiling `8.59 GB`): defaults to `6.96 GB`,
    ///   distinct from Minimum (`~934 MB` clean-mapped).
    /// - 64 GB Mac (`64 GB`, share `38.4 GB`, GPU ceiling `48 GB`): caps at `fullExpertResidency`
    ///   (`<= 38.4 GB`), never overspending past full residency.
    @MainActor
    func testQwen4GGMLBalancedSpendsShareOnSLRUAndCapsAtFullResidency() throws {
        let positions = 4_096

        // 1. 8 GB iPhone (clean-mapped internal storage and unmapped external storage).
        for mapsClean in [true, false] {
            let ceiling = StatedDeviceCeiling.iPhone8GBBytes
            let residency: UInt64 = 5_330_000_000
            let policy = Qwen4GGMLMemoryPolicy(
                name: "iPhone 8 GB",
                deviceCeilingBytes: ceiling,
                physicalMemoryBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                residencyCeilingBytes: residency,
                maximumBufferBytes: 4_294_967_296)
            let ladder = GGMLDialLadder(
                census: makeQwen4GGMLCensus(mapsClean: mapsClean),
                policy: policy,
                residencyCeilingBytes: residency)
            let dial = GGMLDialProfile(ladder: ladder, plannedPositions: positions)
            let base = BudgetPlan(
                model: .qwen4_35BA3B_GSQRCO,
                modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
                profile: .forGGML(dial),
                budgetBytes: dial.floorBytes,
                maximumNewTokens: positions,
                deviceCeilingBytes: ceiling,
                residencyCeilingBytes: residency,
                readAheadDepth: 0)

            let floor = base.budget(for: .floor)
            let balanced = base.budget(for: .balanced)
            let maxPreset = base.budget(for: .generous)

            XCTAssertEqual(base.balancedShareBytes, 3_480_000_000)
            XCTAssertLessThan(floor, 3_480_000_000, "mapsClean=\(mapsClean)")
            XCTAssertEqual(balanced, 3_480_000_000, "mapsClean=\(mapsClean)")
            XCTAssertGreaterThan(balanced, floor, "mapsClean=\(mapsClean)")
            XCTAssertLessThanOrEqual(balanced, maxPreset, "mapsClean=\(mapsClean)")
            XCTAssertNil(base.presetDeficit(.balanced), "mapsClean=\(mapsClean)")
            XCTAssertEqual(
                AppModel.newChatPreset(
                    for: .qwen4_35BA3B_GSQRCO,
                    processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                    plan: base),
                .balanced)

            let atBalanced = base.with(budgetBytes: balanced)
            XCTAssertTrue(atBalanced.isRunnable, "mapsClean=\(mapsClean)")
            XCTAssertTrue(atBalanced.tiersAccountForBudget, "mapsClean=\(mapsClean)")
            XCTAssertGreaterThan(
                try XCTUnwrap(atBalanced.ggmlPlan).expertSlabWidth, 8,
                "Balanced on 8 GB iPhone must widen the SLRU expert pool (mapsClean=\(mapsClean))")
        }

        // 2. 11.6 GB iPad (clean-mapped internal storage: floor ~934 MB, Balanced = 6.96 GB).
        let iPadCeiling = StatedDeviceCeiling.iPadMiniBytes
        let iPadResidency: UInt64 = 8_590_000_000
        let iPadPolicy = Qwen4GGMLMemoryPolicy(
            name: "iPad 11.6 GB",
            deviceCeilingBytes: iPadCeiling,
            physicalMemoryBytes: 12_380_192_768,
            processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
            residencyCeilingBytes: iPadResidency,
            maximumBufferBytes: 8_589_934_592)
        let iPadLadder = GGMLDialLadder(
            census: makeQwen4GGMLCensus(mapsClean: true),
            policy: iPadPolicy,
            residencyCeilingBytes: iPadResidency)
        let iPadDial = GGMLDialProfile(ladder: iPadLadder, plannedPositions: positions)
        let iPadBase = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: .forGGML(iPadDial),
            budgetBytes: iPadDial.floorBytes,
            maximumNewTokens: positions,
            deviceCeilingBytes: iPadCeiling,
            residencyCeilingBytes: iPadResidency,
            readAheadDepth: 0)

        let iPadFloor = iPadBase.budget(for: .floor)
        let iPadBalanced = iPadBase.budget(for: .balanced)
        XCTAssertLessThan(iPadFloor, 1_200_000_000, "clean-mapped iPad floor is ~934 MB")
        XCTAssertEqual(iPadBase.balancedShareBytes, 6_960_000_000)
        XCTAssertEqual(iPadBalanced, 6_960_000_000)
        XCTAssertNotEqual(iPadBalanced, iPadFloor)
        XCTAssertNil(iPadBase.presetDeficit(.balanced))
        XCTAssertEqual(
            AppModel.newChatPreset(
                for: .qwen4_35BA3B_GSQRCO,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
                plan: iPadBase),
            .balanced)
        let iPadAtBalanced = iPadBase.with(budgetBytes: iPadBalanced)
        XCTAssertTrue(iPadAtBalanced.isRunnable)
        XCTAssertTrue(iPadAtBalanced.tiersAccountForBudget)
        XCTAssertGreaterThan(try XCTUnwrap(iPadAtBalanced.ggmlPlan).expertSlabWidth, 8)
        XCTAssertGreaterThan(iPadAtBalanced.ggmlHeldExpertsPerLayer, 8)

        // 3. 64 GB Mac: caps at fullExpertResidency (<= balancedShareBytes), never overspends.
        for mapsClean in [true, false] {
            let macCeiling: UInt64 = 64_000_000_000
            let macResidency: UInt64 = 48_000_000_000
            let macPolicy = Qwen4GGMLMemoryPolicy(
                name: "Mac 64 GB",
                deviceCeilingBytes: macCeiling,
                physicalMemoryBytes: macCeiling,
                processLimitBytes: nil,
                residencyCeilingBytes: macResidency,
                maximumBufferBytes: 32_000_000_000)
            let macLadder = GGMLDialLadder(
                census: makeQwen4GGMLCensus(mapsClean: mapsClean),
                policy: macPolicy,
                residencyCeilingBytes: macResidency)
            let macDial = GGMLDialProfile(ladder: macLadder, plannedPositions: positions)
            let macBase = BudgetPlan(
                model: .qwen4_35BA3B_GSQRCO,
                modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
                profile: .forGGML(macDial),
                budgetBytes: macDial.floorBytes,
                maximumNewTokens: positions,
                deviceCeilingBytes: macCeiling,
                residencyCeilingBytes: macResidency,
                readAheadDepth: 0)

            let full = try XCTUnwrap(macBase.fullExpertResidency.budgetBytes, "mapsClean=\(mapsClean)")
            XCTAssertLessThan(full, macBase.balancedShareBytes, "mapsClean=\(mapsClean)")
            let balanced = macBase.budget(for: .balanced)
            XCTAssertEqual(balanced, full, "64 GB Mac must cap at full residency (mapsClean=\(mapsClean))")
            let atBalanced = macBase.with(budgetBytes: balanced)
            XCTAssertTrue(atBalanced.isRunnable)
            XCTAssertTrue(atBalanced.tiersAccountForBudget)
            XCTAssertTrue(try XCTUnwrap(atBalanced.ggmlPlan).holdsAllExperts)
            XCTAssertEqual(atBalanced.freeBytes, 0)
        }
    }

    /// DeepSeek V4.1 2-bit (`GSQ-RCO`):
    /// - 8 GB iPhone (`5.80 GB`, share `3.48 GB`): stays `>= floor` when floor exceeds share,
    ///   never dipping below refusal threshold.
    /// - 11.6 GB iPad (`11.60 GB`, share `6.96 GB`, GPU ceiling `8.59 GB`): spends `6.96 GB`
    ///   on the SLRU expert pool.
    /// - 64 GB Mac (`64 GB`, share `38.4 GB`, GPU ceiling `48 GB`) and 48 GB Mac (share `28.8 GB`):
    ///   spends `balancedShareBytes` on SLRU experts rather than stopping at the resident-head rung.
    @MainActor
    func testDeepSeekV41GGMLBalancedSpendsShareAcrossPhoneIPadAndMac() throws {
        let positions = 4_096

        // 1. 8 GB iPhone: stays at floor when balancedShareBytes <= floor, or spends share when > floor.
        for mapsClean in [true, false] {
            let ceiling = StatedDeviceCeiling.iPhone8GBBytes
            let residency: UInt64 = 5_330_000_000
            let policy = DeepSeekV41GGMLMemoryPolicy(
                name: "iPhone 8 GB",
                deviceCeilingBytes: ceiling,
                physicalMemoryBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                residencyCeilingBytes: residency,
                maximumBufferBytes: 4_294_967_296)
            let ladder = GGMLDialLadder(
                census: makeV41GGMLCensus(mapsClean: mapsClean),
                policy: policy,
                residencyCeilingBytes: residency)
            let dial = GGMLDialProfile(ladder: ladder, plannedPositions: positions)
            let base = BudgetPlan(
                model: .deepseekV41Flash_GSQRCO,
                modelName: "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)",
                profile: .forGGML(dial),
                budgetBytes: dial.floorBytes,
                maximumNewTokens: positions,
                deviceCeilingBytes: ceiling,
                residencyCeilingBytes: residency,
                readAheadDepth: 0)

            let floor = base.budget(for: .floor)
            let balanced = base.budget(for: .balanced)
            let maxPreset = base.budget(for: .generous)
            let expected = max(floor, base.balancedShareBytes)
            XCTAssertEqual(balanced, expected, "mapsClean=\(mapsClean)")
            XCTAssertGreaterThanOrEqual(balanced, base.profile.refusalThresholdBytes)
            XCTAssertLessThanOrEqual(floor, balanced)
            XCTAssertLessThanOrEqual(balanced, maxPreset)
            let atBalanced = base.with(budgetBytes: balanced)
            XCTAssertTrue(atBalanced.isRunnable, "mapsClean=\(mapsClean)")
            XCTAssertTrue(atBalanced.tiersAccountForBudget, "mapsClean=\(mapsClean)")
        }

        // 2. 11.6 GB iPad: spends 6.96 GB share on SLRU experts.
        for mapsClean in [true, false] {
            let ceiling = StatedDeviceCeiling.iPadMiniBytes
            let residency: UInt64 = 8_590_000_000
            let policy = DeepSeekV41GGMLMemoryPolicy(
                name: "iPad 11.6 GB",
                deviceCeilingBytes: ceiling,
                physicalMemoryBytes: 12_380_192_768,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
                residencyCeilingBytes: residency,
                maximumBufferBytes: 8_589_934_592)
            let ladder = GGMLDialLadder(
                census: makeV41GGMLCensus(mapsClean: mapsClean),
                policy: policy,
                residencyCeilingBytes: residency)
            let dial = GGMLDialProfile(ladder: ladder, plannedPositions: positions)
            let base = BudgetPlan(
                model: .deepseekV41Flash_GSQRCO,
                modelName: "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)",
                profile: .forGGML(dial),
                budgetBytes: dial.floorBytes,
                maximumNewTokens: positions,
                deviceCeilingBytes: ceiling,
                residencyCeilingBytes: residency,
                readAheadDepth: 0)

            let floor = base.budget(for: .floor)
            let balanced = base.budget(for: .balanced)
            XCTAssertLessThan(floor, 6_960_000_000, "mapsClean=\(mapsClean)")
            XCTAssertEqual(balanced, 6_960_000_000, "mapsClean=\(mapsClean)")
            XCTAssertEqual(
                AppModel.newChatPreset(
                    for: .deepseekV41Flash_GSQRCO,
                    processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
                    plan: base),
                .balanced)
            let atBalanced = base.with(budgetBytes: balanced)
            XCTAssertTrue(atBalanced.isRunnable, "mapsClean=\(mapsClean)")
            XCTAssertTrue(atBalanced.tiersAccountForBudget, "mapsClean=\(mapsClean)")
            XCTAssertGreaterThan(
                try XCTUnwrap(atBalanced.ggmlPlan).expertSlabWidth, 6,
                "Balanced on 11.6 GB iPad must widen the SLRU expert pool (mapsClean=\(mapsClean))")
        }

        // 3. 64 GB Mac (share 38.4 GB) & 48 GB Mac (share 28.8 GB):
        //    spends balancedShareBytes on SLRU experts instead of stopping at resident-head (~3.4 GB / ~9.0 GB).
        for (ceiling, residency) in [
            (UInt64(64_000_000_000), UInt64(48_000_000_000)),
            (UInt64(48_000_000_000), UInt64(36_000_000_000)),
        ] {
            for mapsClean in [true, false] {
                let policy = DeepSeekV41GGMLMemoryPolicy(
                    name: "Mac \(ceiling / 1_000_000_000) GB",
                    deviceCeilingBytes: ceiling,
                    physicalMemoryBytes: ceiling,
                    processLimitBytes: nil,
                    residencyCeilingBytes: residency,
                    maximumBufferBytes: 32_000_000_000)
                let ladder = GGMLDialLadder(
                    census: makeV41GGMLCensus(mapsClean: mapsClean),
                    policy: policy,
                    residencyCeilingBytes: residency)
                let dial = GGMLDialProfile(ladder: ladder, plannedPositions: positions)
                let base = BudgetPlan(
                    model: .deepseekV41Flash_GSQRCO,
                    modelName: "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)",
                    profile: .forGGML(dial),
                    budgetBytes: dial.floorBytes,
                    maximumNewTokens: positions,
                    deviceCeilingBytes: ceiling,
                    residencyCeilingBytes: residency,
                    readAheadDepth: 0)

                XCTAssertNil(base.fullExpertResidency.budgetBytes)
                let balanced = base.budget(for: .balanced)
                XCTAssertEqual(
                    balanced, base.balancedShareBytes,
                    "ceiling=\(ceiling), mapsClean=\(mapsClean)")
                XCTAssertGreaterThan(
                    balanced, base.deterministicSnapPoints.last ?? 0,
                    "Balanced must spend past the resident-head rung onto SLRU experts")
                XCTAssertEqual(
                    AppModel.newChatPreset(
                        for: .deepseekV41Flash_GSQRCO, processLimitBytes: nil, plan: base),
                    .balanced)
                let atBalanced = base.with(budgetBytes: balanced)
                XCTAssertTrue(atBalanced.isRunnable)
                XCTAssertTrue(atBalanced.tiersAccountForBudget)
                XCTAssertEqual(atBalanced.pinnedLayerCount, 40)
                XCTAssertTrue(atBalanced.pinsOutputHead)
                XCTAssertGreaterThan(try XCTUnwrap(atBalanced.ggmlPlan).expertSlabWidth, 6)
                XCTAssertGreaterThan(atBalanced.ggmlHeldExpertsPerLayer, 6)
            }
        }
    }

    /// When a device's GPU residency ceiling sits below `balancedShareBytes` (or
    /// blocks `fullExpertResidency` via `.aboveResidencyCeiling`), GGML Balanced
    /// respects the GPU residency ceiling without dipping below floor.
    func testGGMLBalancedRespectsResidencyCeilingBelowBalancedShare() throws {
        let positions = 4_096
        let ceiling: UInt64 = 16_000_000_000
        let tightResidency: UInt64 = 6_000_000_000

        // Tight GPU ceiling below 60% share (6 GB < 9.6 GB): caps at 6 GB.
        let policy = Qwen4GGMLMemoryPolicy(
            name: "TightGPU",
            deviceCeilingBytes: ceiling,
            physicalMemoryBytes: ceiling,
            processLimitBytes: nil,
            residencyCeilingBytes: tightResidency,
            maximumBufferBytes: 32_000_000_000)
        let ladder = GGMLDialLadder(
            census: makeQwen4GGMLCensus(mapsClean: false),
            policy: policy,
            residencyCeilingBytes: tightResidency)
        let dial = GGMLDialProfile(ladder: ladder, plannedPositions: positions)
        let base = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: .forGGML(dial),
            budgetBytes: dial.floorBytes,
            maximumNewTokens: positions,
            deviceCeilingBytes: ceiling,
            residencyCeilingBytes: tightResidency,
            readAheadDepth: 0)
        XCTAssertEqual(base.balancedShareBytes, 9_600_000_000)
        XCTAssertEqual(base.budget(for: .balanced), tightResidency)
        XCTAssertGreaterThan(base.budget(for: .balanced), base.budget(for: .floor))
        XCTAssertTrue(base.with(budgetBytes: base.budget(for: .balanced)).isRunnable)

        // Unbounded ladder (full residency snap point exists ~15 GB) paired with a
        // BudgetPlan residencyCeilingBytes of 10 GB on a 64 GB Mac (share 38.4 GB):
        // fullExpertResidency is `.aboveResidencyCeiling`, so Balanced caps at 10 GB.
        let macCeiling: UInt64 = 64_000_000_000
        let macPolicy = Qwen4GGMLMemoryPolicy(
            name: "Mac",
            deviceCeilingBytes: macCeiling,
            physicalMemoryBytes: macCeiling,
            processLimitBytes: nil,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 32_000_000_000)
        let unboundedLadder = GGMLDialLadder(
            census: makeQwen4GGMLCensus(mapsClean: false),
            policy: macPolicy,
            residencyCeilingBytes: nil)
        let macDial = GGMLDialProfile(ladder: unboundedLadder, plannedPositions: positions)
        let cappedPlan = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: .forGGML(macDial),
            budgetBytes: macDial.floorBytes,
            maximumNewTokens: positions,
            deviceCeilingBytes: macCeiling,
            residencyCeilingBytes: 10_000_000_000,
            readAheadDepth: 0)
        if case .aboveResidencyCeiling = cappedPlan.fullExpertResidency {
            // expected
        } else {
            XCTFail("expected .aboveResidencyCeiling, got \(cappedPlan.fullExpertResidency)")
        }
        XCTAssertEqual(cappedPlan.budget(for: .balanced), 10_000_000_000)

        // When balancedShareBytes <= floor (Case c), Balanced stays at floor (>= refusalThresholdBytes).
        let smallCeiling: UInt64 = 3_500_000_000
        let smallPolicy = DeepSeekV41GGMLMemoryPolicy(
            name: "SmallDevice",
            deviceCeilingBytes: smallCeiling,
            physicalMemoryBytes: 4_000_000_000,
            processLimitBytes: nil,
            residencyCeilingBytes: smallCeiling,
            maximumBufferBytes: 4_294_967_296)
        let smallLadder = GGMLDialLadder(
            census: makeV41GGMLCensus(mapsClean: false),
            policy: smallPolicy,
            residencyCeilingBytes: smallCeiling)
        let smallDial = GGMLDialProfile(ladder: smallLadder, plannedPositions: positions)
        let smallBase = BudgetPlan(
            model: .deepseekV41Flash_GSQRCO,
            modelName: "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)",
            profile: .forGGML(smallDial),
            budgetBytes: smallDial.floorBytes,
            maximumNewTokens: positions,
            deviceCeilingBytes: smallCeiling,
            residencyCeilingBytes: smallCeiling,
            readAheadDepth: 0)
        XCTAssertLessThan(smallBase.balancedShareBytes, smallDial.floorBytes)
        XCTAssertEqual(smallBase.budget(for: .balanced), smallDial.floorBytes)
        XCTAssertGreaterThanOrEqual(
            smallBase.budget(for: .balanced), smallBase.profile.refusalThresholdBytes)
        XCTAssertTrue(smallBase.with(budgetBytes: smallBase.budget(for: .balanced)).isRunnable)

        // When residencyCeilingBytes < floor, Balanced stays at floor (Minimum <= Balanced <= Maximum).
        let belowFloorGPU = BudgetPlan(
            model: .qwen4_35BA3B_GSQRCO,
            modelName: "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)",
            profile: .forGGML(dial),
            budgetBytes: dial.floorBytes,
            maximumNewTokens: positions,
            deviceCeilingBytes: ceiling,
            residencyCeilingBytes: 1_000_000_000,
            readAheadDepth: 0)
        XCTAssertEqual(belowFloorGPU.budget(for: .balanced), dial.floorBytes)
        XCTAssertLessThanOrEqual(belowFloorGPU.budget(for: .floor), belowFloorGPU.budget(for: .balanced))
        XCTAssertLessThanOrEqual(belowFloorGPU.budget(for: .balanced), belowFloorGPU.budget(for: .generous))
    }

    /// End-to-end through `AppModel` on an 11.6 GB iPad: before download (catalog-only),
    /// `defaultBudgetPlan` reports the published `2.30 GB` minimum; once the GGML ladder
    /// is loaded from the verified copy, `defaultBudgetPlan` switches cleanly to `6.96 GB`
    /// (distinct from Minimum `~934 MB`).
    @MainActor
    func testAppModelQwen4GGMLDefaultBudgetCatalogOnlyVsDownloadedOnIPad() throws {
        let iPadCeiling = StatedDeviceCeiling.iPadMiniBytes
        let device = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes - 6_669_960,
                hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes))
        let app = AppModel.freshForTests(
            installedModels: [.qwen4_35BA3B_GSQRCO], device: device)

        // Catalog-only (no container ladder loaded yet): coherent published minimum (2.30 GB).
        let catalogPlan = try XCTUnwrap(app.defaultBudgetPlan(for: .qwen4_35BA3B_GSQRCO))
        XCTAssertNil(catalogPlan.profile.ggml)
        XCTAssertEqual(catalogPlan.budgetBytes, 2_300_000_000)
        XCTAssertTrue(catalogPlan.isRunnable)
        XCTAssertTrue(catalogPlan.tiersAccountForBudget)

        // After container verification loads the GGML ladder: defaults to 6.96 GB Balanced.
        let iPadResidency: UInt64 = 8_590_000_000
        let iPadPolicy = Qwen4GGMLMemoryPolicy(
            name: "iPad 11.6 GB",
            deviceCeilingBytes: iPadCeiling,
            physicalMemoryBytes: 12_380_192_768,
            processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes,
            residencyCeilingBytes: iPadResidency,
            maximumBufferBytes: 8_589_934_592)
        let ladder = GGMLDialLadder(
            census: makeQwen4GGMLCensus(mapsClean: true),
            policy: iPadPolicy,
            residencyCeilingBytes: iPadResidency)
        app.previewGGMLLadder(ladder, for: .qwen4_35BA3B_GSQRCO)

        let downloadedPlan = try XCTUnwrap(app.defaultBudgetPlan(for: .qwen4_35BA3B_GSQRCO))
        XCTAssertNotNil(downloadedPlan.profile.ggml)
        XCTAssertEqual(downloadedPlan.deviceCeilingBytes, iPadCeiling)
        XCTAssertLessThan(downloadedPlan.budget(for: .floor), 1_200_000_000)
        XCTAssertEqual(downloadedPlan.budgetBytes, 6_960_000_000)
        XCTAssertEqual(downloadedPlan.budgetBytes, downloadedPlan.budget(for: .balanced))
        XCTAssertTrue(downloadedPlan.isRunnable)
        XCTAssertTrue(downloadedPlan.tiersAccountForBudget)
        XCTAssertGreaterThan(try XCTUnwrap(downloadedPlan.ggmlPlan).expertSlabWidth, 8)
    }

    /// Qwen4 `oQ3e-mtp` (3-bit affine routed experts, mixed-bit dense layers)
    /// derives accurate 3-bit memory dial rungs and Balanced defaults through
    /// `Qwen4DialLadder` and `AppModel`: `3.48 GB` on 8 GB iPhone and
    /// `6.96 GB` on 12 GB iPad, with lower full-residency cost than 4-bit
    /// `oQ4e-mtp`.
    @MainActor
    func testQwen4OQ3EMemoryDialDefaultsOnIPhoneIPadAndMac() throws {
        let positions = Qwen4DecodeRunner.defaultNewTokens
        let config = try CatalogFixtures.qwen4PreviewConfig()
        let oq3Census = CatalogFixtures.qwen4OQ3EPreviewCensus
        let oq4Census = CatalogFixtures.qwen4PreviewCensus

        // 1. 8 GB iPhone: Balanced lands at 3.48 GB (3/5 of 5.80 GB ceiling)
        //    and already holds routed experts at layerDenseAndHead.
        let phoneCeiling = StatedDeviceCeiling.iPhone8GBBytes
        let phoneDevice = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
        var phonePolicy = Qwen4MemoryPolicy.iPhone8GB
        phonePolicy.maximumBufferBytes = .max
        let phoneLadder = Qwen4DialLadder(
            census: oq3Census, config: config, policy: phonePolicy,
            residencyCeilingBytes: phoneCeiling,
            heldExpertRule: Qwen4HeldExpertRule(
                physicalMemoryBytes: 8_016_297_984,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                entryFootprintBytes: 96_290_872))
        let phonePlan = BudgetPlan(
            model: .qwen4_35BA3B_oQ3e,
            modelName: Qwen4OQ3EPublication.compactName,
            profile: .forQwen4(
                Qwen4DialProfile(ladder: phoneLadder, positions: positions, holdsExperts: true)),
            budgetBytes: 0, maximumNewTokens: positions,
            deviceCeilingBytes: phoneCeiling, residencyCeilingBytes: phoneCeiling,
            readAheadDepth: 0)
        XCTAssertEqual(phonePlan.balancedShareBytes, 3_480_000_000)
        XCTAssertEqual(phonePlan.budget(for: .balanced), 3_480_000_000)
        XCTAssertEqual(
            MRFormat.bytesDecimal(phonePlan.budget(for: .balanced)), "3.48 GB")
        XCTAssertEqual(
            AppModel.newChatPreset(
                for: .qwen4_35BA3B_oQ3e,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                plan: phonePlan),
            .balanced)
        let phoneAtBalanced = phonePlan.with(budgetBytes: phonePlan.budget(for: .balanced))
        XCTAssertEqual(phoneAtBalanced.qwen4Plan?.rung, .layerDenseAndHead)
        XCTAssertGreaterThan(phoneAtBalanced.qwen4HeldExpertsPerLayer, 0)
        XCTAssertTrue(phoneAtBalanced.isRunnable)
        XCTAssertTrue(phoneAtBalanced.tiersAccountForBudget)

        // End-to-end through AppModel.preview for oQ3e on 8 GB iPhone.
        let phoneApp = AppModel.preview(
            model: .qwen4_35BA3B_oQ3e, device: phoneDevice, opensAChat: true)
        let phoneDefault = try XCTUnwrap(phoneApp.defaultBudgetPlan(for: .qwen4_35BA3B_oQ3e))
        XCTAssertEqual(phoneDefault.model, .qwen4_35BA3B_oQ3e)
        XCTAssertEqual(phoneDefault.budgetBytes, 3_480_000_000)

        // 2. 12 GB iPad mini: Balanced lands at 6.96 GB (3/5 of 11.60 GB ceiling).
        let iPadCeiling = StatedDeviceCeiling.iPadMiniBytes
        let iPadDevice = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes
                    - 6_669_960,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes))
        let iPadApp = AppModel.preview(
            model: .qwen4_35BA3B_oQ3e, device: iPadDevice, opensAChat: true)
        let iPadDefault = try XCTUnwrap(iPadApp.defaultBudgetPlan(for: .qwen4_35BA3B_oQ3e))
        XCTAssertEqual(iPadDefault.balancedShareBytes, 6_960_000_000)
        XCTAssertEqual(iPadDefault.budgetBytes, 6_960_000_000)
        XCTAssertEqual(MRFormat.bytesDecimal(iPadDefault.budgetBytes), "6.96 GB")
        XCTAssertEqual(iPadDefault.qwen4Plan?.rung, .layerDenseAndHead)
        XCTAssertGreaterThan(iPadDefault.qwen4HeldExpertsPerLayer, 0)
        XCTAssertTrue(iPadDefault.isRunnable)
        XCTAssertTrue(iPadDefault.tiersAccountForBudget)

        // 3. 3-bit oQ3e full residency is strictly smaller than 4-bit oQ4e (~4.3 GB less).
        let macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: 64_000_000_000)
        let oq3Mac = Qwen4DialLadder(census: oq3Census, config: config, policy: macPolicy)
        let oq4Mac = Qwen4DialLadder(census: oq4Census, config: config, policy: macPolicy)
        let oq3All = oq3Mac.plan(.everything, positions: positions).requiredBytes
        let oq4All = oq4Mac.plan(.everything, positions: positions).requiredBytes
        XCTAssertLessThan(oq3All, oq4All)
        XCTAssertGreaterThan(oq4All - oq3All, 4_000_000_000)
    }
}

import XCTest

@testable import MinirunKit

/// The V4 dial is pure arithmetic, so every case here runs with no drive, no
/// artifact and no MLX — the same property that makes `MemoryDialPlannerTests`
/// a table of fixtures rather than a set of runs.
final class DeepSeekV4MemoryDialTests: XCTestCase {

    // MARK: Fixtures

    /// A census shaped like the published artifact: 43 layers whose block-FP8
    /// tiles sum to 5,869,305,856 B, and a resident column 1/32 larger for the
    /// expanded scale grid, which is the whole reason V4 needs its own census.
    private func census(
        layers: Int = 43,
        // A multiple of 32 so the resident column is exact and the ratio is
        // exactly 32/33 rather than a rounding of it.
        readBytes: UInt64 = 136_495_488,
        residentFactorNumerator: UInt64 = 33,
        residentFactorDenominator: UInt64 = 32,
        globals: UInt64 = 1_058_996_224,
        experts: UInt64 = 3_450_000_000
    ) throws -> DeepSeekV4MemoryDial.Census {
        let read = [UInt64](repeating: readBytes, count: layers)
        return try DeepSeekV4MemoryDial.Census(
            layerReadBytes: read,
            layerResidentBytes: read.map {
                $0 * residentFactorNumerator / residentFactorDenominator
            },
            globalsBytesReadPerToken: globals,
            expertBytesPerToken: experts)
    }

    /// The published globals rung: two `[129280, 4096]` BF16 tables. The head
    /// is read whole on every pass; the embedding is read one 8,192 B row at a
    /// time, which is what puts it five orders of magnitude down the ladder.
    private static let headTableBytes: UInt64 = 1_059_061_760
    private static let embeddingRowBytes: UInt64 = 8_192

    private func globals(
        head: UInt64 = headTableBytes,
        embeddingRow: UInt64 = embeddingRowBytes
    ) -> DeepSeekV4MemoryDial.Globals {
        DeepSeekV4MemoryDial.Globals(
            headResidentBytes: head,
            headReadBytesPerToken: head,
            embeddingResidentBytes: Self.headTableBytes,
            embeddingReadBytesPerToken: embeddingRow)
    }

    /// The 43-layer census with the globals rung the artifact actually has.
    private func pinnableCensus(layers: Int = 43) throws -> DeepSeekV4MemoryDial.Census {
        let read = [UInt64](repeating: 136_495_488, count: layers)
        return try DeepSeekV4MemoryDial.Census(
            layerReadBytes: read,
            layerResidentBytes: read.map { $0 * 33 / 32 },
            globals: globals(),
            expertBytesPerToken: 0)
    }

    private func floor(
        transient: UInt64 = 1_800_000_000,
        pool: UInt64 = 46_792_704,
        reserve: UInt64 = 400_000_000
    ) -> WorkingSetFloor {
        WorkingSetFloor(
            widestResidentLayerBytes: transient,
            expertPoolBytes: pool,
            workingReserveBytes: reserve)
    }

    // MARK: The census boundary

    func testACensusRefusesARaggedOrShrinkingTable() throws {
        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.Census(
                layerReadBytes: [], layerResidentBytes: [],
                globalsBytesReadPerToken: 0, expertBytesPerToken: 0)
        ) { XCTAssertEqual($0 as? MemoryDialError, .layerTableEmpty) }

        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.Census(
                layerReadBytes: [10, 20], layerResidentBytes: [10],
                globalsBytesReadPerToken: 0, expertBytesPerToken: 0)
        ) {
            XCTAssertEqual(
                $0 as? MemoryDialError,
                .layerTableRagged(storedCount: 2, residentCount: 1))
        }

        // A layer that costs less resident than it reads would describe a
        // compression the loader does not perform, and its ratio would outrank
        // every honest candidate.
        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.Census(
                layerReadBytes: [100], layerResidentBytes: [99],
                globalsBytesReadPerToken: 0, expertBytesPerToken: 0)
        ) {
            XCTAssertEqual(
                $0 as? MemoryDialError,
                .residentSmallerThanStored(layer: 0, stored: 100, resident: 99))
        }
    }

    // MARK: Refusal, not clamping

    func testABudgetBelowTheFloorIsRefusedByNameAndNamesEveryTerm() throws {
        let census = try census()
        let floor = floor()
        let short = floor.totalBytes - 1

        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.plan(
                budgetBytes: short, census: census, floor: floor, maximumNewTokens: 8)
        ) { error in
            guard case MemoryDialError.budgetBelowWorkingFloor(
                let budget, let floorBytes, let shortfall,
                let widest, let pool, let reserve) = error
            else { return XCTFail("expected budgetBelowWorkingFloor, got \(error)") }
            XCTAssertEqual(budget, short)
            XCTAssertEqual(floorBytes, floor.totalBytes)
            XCTAssertEqual(shortfall, 1)
            // The message can say *which* term the budget failed against.
            XCTAssertEqual(widest, 1_800_000_000)
            XCTAssertEqual(pool, 46_792_704)
            XCTAssertEqual(reserve, 400_000_000)
        }
    }

    func testExactlyTheFloorIsAdmittedAndPinsNothing() throws {
        let census = try census()
        let floor = floor()
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: floor.totalBytes, census: census, floor: floor,
            maximumNewTokens: 8)

        XCTAssertTrue(plan.pinnedLayers.isEmpty)
        XCTAssertEqual(plan.pinnedBytes, 0)
        XCTAssertEqual(plan.unusedBudgetBytes, 0)
        XCTAssertEqual(plan.projectedBytesPerTokenSaved, 0)
        XCTAssertEqual(plan.projectedBytesPerTokenRead, census.bytesPerToken)
        XCTAssertNil(plan.runtimeValidationError)
    }

    // MARK: The fill

    func testTheFillPinsEveryLayerThatFitsAndNeverExceedsTheHeadroom() throws {
        let census = try census()
        let floor = floor()
        let resident = census.layerResidentBytes[0]

        // Room for exactly three layers, one byte short of a fourth.
        let budget = floor.totalBytes + resident * 4 - 1
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 8)

        XCTAssertEqual(plan.pinnedLayers.count, 3)
        XCTAssertEqual(plan.pinnedBytes, resident * 3)
        XCTAssertEqual(plan.unusedBudgetBytes, resident - 1)
        XCTAssertNil(plan.runtimeValidationError)
        // Ties break by layer order, so an equal-ratio table pins a prefix.
        XCTAssertEqual(plan.pinnedLayerRanges, [0...2])
        // `nextPinBudgetBytes` is the smallest budget that pins *more*, not the
        // size of the next unit: one more byte buys the fourth layer.
        XCTAssertEqual(plan.nextPinBudgetBytes, budget + 1)
        XCTAssertEqual(plan.nextPinUnit, .deterministicLayer(3))
        // Residency is spent, never overspent.
        XCTAssertTrue(plan.isResidencyBalanced)
        XCTAssertEqual(
            plan.workingFloorBytes + plan.pinnedBytes + plan.unusedBudgetBytes, budget)
    }

    func testTheFillSkipsAnUnaffordableCandidateAndReachesPastIt() throws {
        // One expensive layer first, then two cheap ones. A stop-at-first-miss
        // fill pins nothing; the skip rule pins both cheap layers. This is the
        // rule V4 inherits unchanged from K3's planner.
        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: [1_000, 100, 100],
            layerResidentBytes: [1_000, 100, 100],
            globalsBytesReadPerToken: 0,
            expertBytesPerToken: 0)
        let floor = floor(transient: 0, pool: 0, reserve: 0)
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 250, census: census, floor: floor, maximumNewTokens: 4)

        XCTAssertEqual(plan.pinnedLayers.count, 2)
        XCTAssertEqual(plan.pinnedLayerRanges, [1...2])
        XCTAssertEqual(plan.pinnedBytes, 200)
        XCTAssertEqual(plan.unusedBudgetBytes, 50)
        XCTAssertNil(plan.runtimeValidationError)
    }

    func testAHigherRatioOutranksLayerOrder() throws {
        // Layer 1 costs the same resident bytes but saves more, so it is ranked
        // first even though layer 0 comes earlier. The ladder maximises bytes
        // saved; layer order is only the tie-break.
        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: [50, 100],
            layerResidentBytes: [100, 100],
            globalsBytesReadPerToken: 0,
            expertBytesPerToken: 0)
        let floor = floor(transient: 0, pool: 0, reserve: 0)
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 100, census: census, floor: floor, maximumNewTokens: 2)

        XCTAssertEqual(plan.pinnedLayers.count, 1)
        XCTAssertEqual(plan.pinnedLayers.first?.unit, .deterministicLayer(1))
        XCTAssertEqual(plan.projectedBytesPerTokenSaved, 100)
    }

    // MARK: The identities a run validates before allocating

    func testAFullyPinnedPlanBalancesBothIdentitiesAndValidatesAtRuntime() throws {
        let census = try census()
        let floor = floor()
        let residency = census.layerResidentBytes.reduce(0, +)
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: floor.totalBytes + residency, census: census, floor: floor,
            maximumNewTokens: 16)

        XCTAssertEqual(plan.pinnedLayers.count, 43)
        XCTAssertEqual(plan.pinnedBytes, residency)
        XCTAssertEqual(plan.unusedBudgetBytes, 0)
        // Every deterministic layer byte is now saved; the globals walk and the
        // routed experts are not pinnable and stay in the read total.
        XCTAssertEqual(
            plan.projectedBytesPerTokenSaved, census.deterministicLayerBytesPerToken)
        XCTAssertEqual(
            plan.projectedBytesPerTokenRead,
            census.globalsBytesReadPerToken + census.expertBytesPerToken)
        XCTAssertEqual(
            plan.inlineBytesPerToken,
            census.globalsBytesReadPerToken + census.expertBytesPerToken)
        XCTAssertEqual(plan.stagedBytesPerToken, 0)

        XCTAssertTrue(plan.isAccountingBalanced)
        XCTAssertTrue(plan.isResidencyBalanced)
        XCTAssertNil(plan.runtimeValidationError)
    }

    func testTheResidentColumnIsChargedAndTheReadColumnIsSaved() throws {
        // The single fact that stops `ArtifactCensus` from being reusable here:
        // a V4 pin costs more than it saves, and the plan must state both
        // numbers rather than deriving one from the other.
        let census = try census(layers: 1)
        let floor = floor(transient: 0, pool: 0, reserve: 0)
        let resident = census.layerResidentBytes[0]
        let read = census.layerReadBytes[0]
        XCTAssertGreaterThan(resident, read)

        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: resident, census: census, floor: floor, maximumNewTokens: 2)
        let decision = try XCTUnwrap(plan.pinnedLayers.first)

        XCTAssertEqual(decision.residentBytes, resident)
        XCTAssertEqual(decision.bytesSavedPerToken, read)
        XCTAssertEqual(plan.pinnedBytes, resident)
        XCTAssertEqual(plan.projectedBytesPerTokenSaved, read)
        // ~0.970 rather than K3's 1.000, and still far above the 0.230 ceiling
        // any measured expert hot set has reached.
        XCTAssertEqual(decision.savedPerResidentByte, 32.0 / 33.0, accuracy: 1e-9)
        XCTAssertNil(plan.runtimeValidationError)
    }

    // MARK: Purity and the response horizon

    func testThePlanIsAPureFunctionOfItsInputs() throws {
        let census = try census()
        let floor = floor()
        let budget = floor.totalBytes + 20_000_000_000

        let first = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 8)
        let second = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 8)
        XCTAssertEqual(first, second)
    }

    func testTheHorizonBindsTheReuseBoundAndAOneTokenRunReusesNothing() throws {
        let census = try census()
        let floor = floor()
        let budget = floor.totalBytes + census.layerResidentBytes[0] * 3

        let single = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 1)
        XCTAssertEqual(single.requestedMaximumNewTokens, 1)
        XCTAssertEqual(single.projectedPinnedLayerBytesServedAtTokenLimit, 0)
        XCTAssertEqual(
            single.projectedFirstPassPinnedLayerFillBytes, single.pinnedBytes)
        XCTAssertNil(single.runtimeValidationError)

        let eight = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 8)
        XCTAssertEqual(
            eight.projectedPinnedLayerBytesServedAtTokenLimit, eight.pinnedBytes * 7)

        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.plan(
                budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 0)
        ) { XCTAssertEqual($0 as? MemoryDialError, .invalidMaximumNewTokens(0)) }
    }

    // MARK: The globals rung

    /// The arithmetic that made the head a rung and left the embedding out of
    /// one. Both numbers are the census's own, so a reader can check the
    /// decision rather than take it.
    func testTheGlobalsArithmeticRanksTheHeadAtOneAndTheEmbeddingAtNothing() throws {
        let census = try pinnableCensus()

        XCTAssertEqual(census.globals.headSavedPerResidentByte, 1.0, accuracy: 1e-12)
        XCTAssertEqual(
            census.globals.embeddingSavedPerResidentByte, 7.7351e-6, accuracy: 1e-10)
        // The head is read whole every pass; the embedding contributes one row.
        XCTAssertEqual(
            census.globalsBytesReadPerToken,
            Self.headTableBytes + Self.embeddingRowBytes)
        // A census that claims a table costs less to hold than it saves is
        // refused: no loader compresses a table by holding it.
        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.Census(
                layerReadBytes: [100], layerResidentBytes: [100],
                globals: DeepSeekV4MemoryDial.Globals(
                    headResidentBytes: 99, headReadBytesPerToken: 100,
                    embeddingResidentBytes: 0, embeddingReadBytesPerToken: 0),
                expertBytesPerToken: 0)
        ) {
            XCTAssertEqual(
                $0 as? MemoryDialError,
                .globalUnitResidentSmallerThanRead(
                    unit: "output head", read: 100, resident: 99))
        }
    }

    /// **The ordering rule: every layer, in schedule order, then the head.**
    ///
    /// A budget with room for all 43 layers and the head pins both, and the
    /// head's rank is last — behind every layer, even though its ratio (1.000)
    /// is above theirs (~0.970). The rung is stated rather than derived from the
    /// ratio because a layer's 0.970 undercounts: the 3% is the expanded scale
    /// grid, which is what the pin *buys*.
    func testTheHeadIsRankedAfterEveryLayerAndPinnedWithThem() throws {
        let census = try pinnableCensus()
        let floor = floor()
        let layerResidency = census.layerResidentBytes.reduce(0, +)
        let budget = floor.totalBytes + layerResidency + Self.headTableBytes

        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 16)

        XCTAssertEqual(plan.pinnedLayers.count, 43)
        let head = try XCTUnwrap(plan.pinnedGlobals)
        XCTAssertEqual(head.unit, .outputHead)
        XCTAssertEqual(head.residentBytes, Self.headTableBytes)
        XCTAssertEqual(head.bytesSavedPerToken, Self.headTableBytes)
        XCTAssertEqual(head.savedPerResidentByte, 1.0, accuracy: 1e-12)
        XCTAssertEqual(head.rank, 43, "the head is the 44th rung, not the first")
        XCTAssertGreaterThan(
            head.savedPerResidentByte,
            try XCTUnwrap(plan.pinnedLayers.first).savedPerResidentByte,
            "the ordering is the stated rule, not a consequence of the ratio")

        // The pinned term absorbs the head: residency, the saved column and the
        // reserve all include it, and no new term was needed for it.
        XCTAssertEqual(plan.pinnedBytes, layerResidency + Self.headTableBytes)
        XCTAssertEqual(
            plan.projectedBytesPerTokenSaved,
            census.deterministicLayerBytesPerToken + Self.headTableBytes)
        // What is left is the embedding row, which is never a candidate.
        XCTAssertEqual(plan.inlineBytesPerToken, Self.embeddingRowBytes)
        XCTAssertEqual(plan.projectedBytesPerTokenRead, Self.embeddingRowBytes)
        XCTAssertEqual(plan.unusedBudgetBytes, 0)

        // The layer-scoped fields stay layer-scoped, which is what the shared
        // validator checks them against.
        XCTAssertEqual(plan.projectedFirstPassPinnedLayerFillBytes, layerResidency)
        XCTAssertEqual(
            plan.projectedPinnedLayerBytesServedAtTokenLimit, layerResidency * 15)
        XCTAssertEqual(plan.projectedInlineLayerCount, 0)
        XCTAssertTrue(plan.isAccountingBalanced)
        XCTAssertTrue(plan.isResidencyBalanced)
        XCTAssertNil(plan.runtimeValidationError)
    }

    /// A budget that fits every layer but not the head pins the layers only —
    /// and says the head is what the next budget buys.
    func testABudgetThatFitsEveryLayerButNotTheHeadPinsLayersOnly() throws {
        let census = try pinnableCensus()
        let floor = floor()
        let layerResidency = census.layerResidentBytes.reduce(0, +)
        let budget = floor.totalBytes + layerResidency + Self.headTableBytes - 1

        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 8)

        XCTAssertEqual(plan.pinnedLayers.count, 43)
        XCTAssertNil(plan.pinnedGlobals)
        XCTAssertEqual(plan.pinnedBytes, layerResidency)
        XCTAssertEqual(plan.nextPinUnit, .outputHead)
        XCTAssertEqual(plan.nextPinBudgetBytes, budget + 1)
        // The whole globals read is still inline — head walk and embedding row.
        XCTAssertEqual(plan.inlineBytesPerToken, census.globalsBytesReadPerToken)
        XCTAssertNil(plan.runtimeValidationError)
    }

    /// The head never displaces a layer, and this is the budget where the rule
    /// is visible rather than incidental.
    ///
    /// With room for 42 layers plus one head table, a ladder ordered by the
    /// ratio alone would pin the head (1.000) first and then 42 layers. This one
    /// pins **all 43 layers** and skips the head, which saves fewer bytes on
    /// paper — 5.87 GB against 6.79 GB — and is the intended answer: the layer
    /// column undercounts by the per-pass host work a pin also removes, and 43
    /// layers is the residency the phone-sized budgets in this range can
    /// actually spend.
    func testTheHeadNeverDisplacesALayer() throws {
        let census = try pinnableCensus()
        let floor = floor()
        let resident = census.layerResidentBytes[0]
        let budget = floor.totalBytes + resident * 42 + Self.headTableBytes

        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 8)

        XCTAssertEqual(plan.pinnedLayers.count, 43)
        XCTAssertEqual(plan.pinnedLayerRanges, [0...42])
        XCTAssertNil(plan.pinnedGlobals, "the head does not take a layer's budget")
        XCTAssertEqual(plan.nextPinUnit, .outputHead)
        XCTAssertNil(plan.runtimeValidationError)
    }

    /// A census with no resident column for its globals — every caller before
    /// the rung existed — states its read total and pins nothing of it.
    func testACensusWithoutAStatedHeadResidencyPinsNoGlobals() throws {
        let census = try census()
        let floor = floor()
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: floor.totalBytes + 20_000_000_000, census: census, floor: floor,
            maximumNewTokens: 8)

        XCTAssertEqual(plan.pinnedLayers.count, 43)
        XCTAssertNil(plan.pinnedGlobals)
        XCTAssertEqual(
            plan.inlineBytesPerToken,
            census.globalsBytesReadPerToken + census.expertBytesPerToken)
        XCTAssertNil(plan.runtimeValidationError)
    }

    func testSnapPointsEndAtTheHeadOnceEveryLayerIsHeld() throws {
        let census = try pinnableCensus(layers: 3)
        let floor = floor()
        let points = DeepSeekV4MemoryDial.snapPoints(census: census, floor: floor)
        let resident = census.layerResidentBytes[0]

        XCTAssertEqual(
            points,
            [
                floor.totalBytes,
                floor.totalBytes + resident,
                floor.totalBytes + resident * 2,
                floor.totalBytes + resident * 3,
                floor.totalBytes + resident * 3 + Self.headTableBytes,
            ])
    }

    func testSnapPointsStartAtTheFloorAndRiseByOneCandidateEach() throws {
        let census = try census(layers: 3)
        let floor = floor()
        let points = DeepSeekV4MemoryDial.snapPoints(census: census, floor: floor)
        let resident = census.layerResidentBytes[0]

        XCTAssertEqual(
            points,
            [
                floor.totalBytes,
                floor.totalBytes + resident,
                floor.totalBytes + resident * 2,
                floor.totalBytes + resident * 3,
            ])
    }

    // MARK: A transient per pinned layer

    /// **A floor that states a transient per pinned layer charges it to each
    /// layer the fill holds**, and the plan runs on the floor grown by the
    /// layers it pins (V4.1 on iOS since 2026-12-05). A rung that holds one
    /// layer pays one layer's term, not forty's; the head pays none; both
    /// identities hold against the grown floor and the plan validates.
    func testATransientPerPinnedLayerIsChargedToEachLayerHeld() throws {
        let census = try pinnableCensus(layers: 4)
        let perLayer: UInt64 = 80_000_000
        let floor = WorkingSetFloor(
            widestResidentLayerBytes: 1_600_000_000, expertPoolBytes: 125_337_600,
            workingReserveBytes: 854_089_728, transientBytesPerPinnedLayer: perLayer)
        let resident = census.layerResidentBytes[0]
        XCTAssertEqual(floor.totalBytes, 1_600_000_000 + 125_337_600 + 854_089_728)

        let points = DeepSeekV4MemoryDial.snapPoints(census: census, floor: floor)
        XCTAssertEqual(
            points,
            [
                floor.totalBytes,
                floor.totalBytes + (resident + perLayer),
                floor.totalBytes + (resident + perLayer) * 2,
                floor.totalBytes + (resident + perLayer) * 3,
                floor.totalBytes + (resident + perLayer) * 4,
                floor.totalBytes + (resident + perLayer) * 4 + Self.headTableBytes,
            ])

        // One byte short of the second rung holds one layer and charges one
        // layer's term.
        let oneLayer = try DeepSeekV4MemoryDial.plan(
            budgetBytes: points[2] - 1, census: census, floor: floor, maximumNewTokens: 64)
        XCTAssertEqual(oneLayer.pinnedLayers.count, 1)
        XCTAssertEqual(oneLayer.pinnedBytes, resident, "residency stays residency")
        XCTAssertEqual(
            oneLayer.floor.widestResidentLayerBytes, 1_600_000_000 + perLayer,
            "the plan's floor carries the one layer it pins")
        XCTAssertNil(oneLayer.floor.transientBytesPerPinnedLayer)
        XCTAssertEqual(oneLayer.unusedBudgetBytes, resident + perLayer - 1)
        XCTAssertEqual(oneLayer.nextPinBudgetBytes, points[2])
        XCTAssertTrue(oneLayer.isResidencyBalanced)
        XCTAssertNil(oneLayer.runtimeValidationError)

        // Every layer and the head: four layers' terms, none for the head.
        let everything = try DeepSeekV4MemoryDial.plan(
            budgetBytes: points.last!, census: census, floor: floor, maximumNewTokens: 64)
        XCTAssertEqual(everything.pinnedLayers.count, 4)
        XCTAssertNotNil(everything.pinnedGlobals)
        XCTAssertEqual(everything.unusedBudgetBytes, 0)
        XCTAssertEqual(everything.workingFloorBytes, floor.totalBytes + 4 * perLayer)
        XCTAssertEqual(everything.projectedPeakBytes, points.last!)
        XCTAssertTrue(everything.isResidencyBalanced)
        XCTAssertNil(everything.runtimeValidationError)

        // At the floor nothing is pinned and nothing is charged.
        let none = try DeepSeekV4MemoryDial.plan(
            budgetBytes: floor.totalBytes, census: census, floor: floor, maximumNewTokens: 64)
        XCTAssertTrue(none.pinnedLayers.isEmpty)
        XCTAssertEqual(none.workingFloorBytes, floor.totalBytes)
        XCTAssertEqual(none.nextPinBudgetBytes, points[1])
    }

    /// A floor without the term is the floor it always was, and a record
    /// written before the term existed decodes without it.
    func testAFloorWithoutTheTermIsUnchangedAndOldRecordsDecode() throws {
        let plain = floor()
        XCTAssertNil(plain.transientBytesPerPinnedLayer)
        XCTAssertEqual(plain.pricedForPinnedLayers(43), plain)
        XCTAssertNil(
            WorkingSetFloor(
                widestResidentLayerBytes: 1, expertPoolBytes: 1, workingReserveBytes: 1,
                transientBytesPerPinnedLayer: 0
            ).transientBytesPerPinnedLayer,
            "a zero term is no term")
        let json = Data(
            #"{"widestResidentLayerBytes":1800000000,"expertPoolBytes":46792704,"workingReserveBytes":400000000}"#
                .utf8)
        XCTAssertEqual(try JSONDecoder().decode(WorkingSetFloor.self, from: json), plain)
        let encoded = try JSONEncoder().encode(plain)
        XCTAssertFalse(
            String(decoding: encoded, as: UTF8.self).contains("transientBytesPerPinnedLayer"))
    }

    // MARK: Clean-mapping credit

    func testCleanMappingCreditValidationRefusesOverCreditAndRaggedTables() throws {
        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.Census(
                layerReadBytes: [100, 100],
                layerResidentBytes: [120, 120],
                layerCleanMappableDenseBytes: [100],
                globals: .readOnly(bytesPerToken: 0),
                expertBytesPerToken: 0)
        ) {
            XCTAssertEqual(
                $0 as? MemoryDialError,
                .layerTableRagged(storedCount: 2, residentCount: 1))
        }

        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.Census(
                layerReadBytes: [100, 100],
                layerResidentBytes: [120, 120],
                layerCleanMappableDenseBytes: [80, 121],
                globals: .readOnly(bytesPerToken: 0),
                expertBytesPerToken: 0)
        ) {
            XCTAssertEqual(
                $0 as? MemoryDialError,
                .cleanMappableExceedsResident(layer: 1, cleanMappable: 121, resident: 120))
        }
    }

    func testCleanMappingCreditChargesOnlyNonCleanBytesAndBalancesAllIdentities() throws {
        // Model 40 V4.1-like layers: each reads 170 MB, holds 175 MB total
        // (128 MB clean-mappable FP8 packed + 47 MB dirty scales/wo_a/plain),
        // plus a 1.324 GB dirty output head.
        let layers = 40
        let read = [UInt64](repeating: 170_000_000, count: layers)
        let resident = [UInt64](repeating: 175_000_000, count: layers)
        let clean = [UInt64](repeating: 128_000_000, count: layers)
        let chargedPerLayer: UInt64 = 47_000_000
        let headBytes: UInt64 = 1_323_827_200
        let globals = DeepSeekV4MemoryDial.Globals(
            headResidentBytes: headBytes, headReadBytesPerToken: headBytes,
            embeddingResidentBytes: headBytes, embeddingReadBytesPerToken: 10_240)

        let credited = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: read, layerResidentBytes: resident,
            layerCleanMappableDenseBytes: clean, globals: globals,
            expertBytesPerToken: 4_512_153_600)
        let uncredited = credited.withoutCleanMappingCredit()

        XCTAssertEqual(credited.cleanMappableDenseBytes, UInt64(layers) * 128_000_000)
        XCTAssertEqual(
            credited.chargedDeterministicLayerResidentBytes, UInt64(layers) * chargedPerLayer)
        XCTAssertEqual(uncredited.cleanMappableDenseBytes, 0)
        XCTAssertEqual(uncredited.chargedDeterministicLayerResidentBytes, UInt64(layers) * 175_000_000)

        // Floor with a 5.265 GB per-layer SLRU slab pool + 6.016 GB non-pool terms.
        let floor = WorkingSetFloor(
            widestResidentLayerBytes: 5_200_000_000,
            expertPoolBytes: 5_265_162_240,
            workingReserveBytes: 816_000_000)
        let budget: UInt64 = 15_000_000_000

        let creditedPlan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: credited, floor: floor, maximumNewTokens: 40)
        XCTAssertEqual(creditedPlan.pinnedLayers.count, layers)
        XCTAssertEqual(creditedPlan.pinnedGlobals?.unit, .outputHead)
        XCTAssertEqual(
            creditedPlan.pinnedBytes, UInt64(layers) * chargedPerLayer + headBytes)
        XCTAssertEqual(
            creditedPlan.projectedBytesPerTokenSaved,
            UInt64(layers) * 170_000_000 + headBytes)
        XCTAssertTrue(creditedPlan.isResidencyBalanced)
        XCTAssertTrue(creditedPlan.isAccountingBalanced)
        XCTAssertNil(creditedPlan.runtimeValidationError)

        // Without clean-mapping credit (removable storage / opt-out), the same
        // budget pins far fewer layers and cannot pin the output head.
        let uncreditedPlan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: budget, census: uncredited, floor: floor, maximumNewTokens: 40)
        XCTAssertLessThan(uncreditedPlan.pinnedLayers.count, layers)
        XCTAssertNil(uncreditedPlan.pinnedGlobals)
        XCTAssertTrue(uncreditedPlan.isResidencyBalanced)
        XCTAssertTrue(uncreditedPlan.isAccountingBalanced)
        XCTAssertNil(uncreditedPlan.runtimeValidationError)
    }

    func testCleanMappedBytesStillCountAgainstGPUResidencyCeiling() throws {
        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: [1_000, 1_000],
            layerResidentBytes: [1_000, 1_000],
            layerCleanMappableDenseBytes: [800, 800],
            globals: .readOnly(bytesPerToken: 0),
            expertBytesPerToken: 100,
            routedExpertParts: [
                .init(layer: 0, projection: 0, residentBytes: 1_000, readBytesPerToken: 50),
                .init(layer: 1, projection: 0, residentBytes: 1_000, readBytesPerToken: 50),
            ])
        let floor = WorkingSetFloor(
            widestResidentLayerBytes: 500, expertPoolBytes: 0, workingReserveBytes: 0)
        // Footprint of floor + 2 dirty layers (400) + 2 expert parts (2000) = 2900.
        // GPU total = floor (500) + 2 gross layers (2000) + 2 expert parts (2000) = 4500.
        // At GPU ceiling 3500, only ONE expert part fits on GPU (500 + 2000 + 1000 = 3500).
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 10_000, census: census, floor: floor, maximumNewTokens: 4,
            residencyCeilingBytes: 3_500)
        XCTAssertEqual(plan.pinnedLayers.count, 2)
        XCTAssertEqual(plan.pinnedBytes, 400)
        XCTAssertEqual(plan.residentExperts?.count, 1)
        XCTAssertEqual(plan.expertHotSetBytes, 1_000)
        XCTAssertNil(plan.runtimeValidationError)

        // fullExpertResidency reports GPU total 4500 above ceiling 3500, and
        // reachable at footprint budget 2900 when ceiling >= 4500.
        XCTAssertEqual(
            DeepSeekV4MemoryDial.fullExpertResidency(
                census: census, floor: floor, residencyCeilingBytes: 3_500),
            .aboveResidencyCeiling(requiredBytes: 4_500, ceilingBytes: 3_500))
        XCTAssertEqual(
            DeepSeekV4MemoryDial.fullExpertResidency(
                census: census, floor: floor, residencyCeilingBytes: 4_500),
            .reachable(budgetBytes: 2_900))
    }

    func testFullyCleanMappedLayerAndPerLayerTransientValidateAndEncodeToJSON() throws {
        let census = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: [1_000, 1_000],
            layerResidentBytes: [1_000, 1_200],
            layerCleanMappableDenseBytes: [1_000, 600],
            globals: .readOnly(bytesPerToken: 0),
            expertBytesPerToken: 0)
        let floor = WorkingSetFloor(
            widestResidentLayerBytes: 500, expertPoolBytes: 0, workingReserveBytes: 0,
            transientBytesPerPinnedLayer: 80)
        // Layer 0 charges 0 resident + 80 transient; layer 1 charges 600 resident + 80 transient.
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: 500 + 80 + 680, census: census, floor: floor, maximumNewTokens: 4)
        XCTAssertEqual(plan.pinnedLayers.count, 2)
        XCTAssertEqual(plan.pinnedLayers[0].residentBytes, 0)
        XCTAssertEqual(plan.pinnedLayers[1].residentBytes, 600)
        XCTAssertEqual(plan.pinnedBytes, 600)
        XCTAssertEqual(plan.workingFloorBytes, 500 + 160)
        XCTAssertEqual(plan.unusedBudgetBytes, 0)
        XCTAssertTrue(plan.isResidencyBalanced)
        XCTAssertTrue(plan.isAccountingBalanced)
        XCTAssertNil(plan.runtimeValidationError)
        // Must serialize cleanly (no NaN / Inf in savedPerResidentByte).
        let encoded = try JSONEncoder().encode(plan)
        let decoded = try JSONDecoder().decode(PinPlan.self, from: encoded)
        XCTAssertEqual(decoded, plan)
    }
}

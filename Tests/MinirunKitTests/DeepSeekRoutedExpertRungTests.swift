import XCTest

@testable import MinirunKit

/// The routed-expert rung of the streamed DeepSeek dial: every expert of one
/// projection of one layer, held whole, after every layer and the head, and
/// only under the device's GPU residency ceiling.
///
/// The census is V4.1's published shape, transcribed rather than imported
/// (MinirunKit links no model code): forty blocks, the 1.32 GB head, and a
/// hundred and twenty parts of 384 experts at 6,266,880 B each, six routed a
/// pass. `DeepSeekV41RoutedExpertPartsTests` in the runner suite holds the
/// runner's own pricing to the same numbers.
final class DeepSeekRoutedExpertRungTests: XCTestCase {

    // MARK: Fixtures

    static let partResidentBytes: UInt64 = 384 * 6_266_880
    static let partReadBytes: UInt64 = 6 * 6_266_880
    static let headBytes: UInt64 = 1_323_827_200

    private func census(
        parts: [DeepSeekV4MemoryDial.RoutedExpertPart]? = nil,
        expertBytesPerToken: UInt64? = nil
    ) throws -> DeepSeekV4MemoryDial.Census {
        var read = [UInt64](repeating: 170_240_984, count: 40)
        var resident = [UInt64](repeating: 174_959_576, count: 40)
        read[1] = 327_789_528
        resident[1] = 337_243_096
        read[14] = 344_010_968
        resident[14] = 353_595_608
        let parts = parts ?? (0..<40).flatMap { layer in
            (0..<3).map { projection in
                DeepSeekV4MemoryDial.RoutedExpertPart(
                    layer: layer, projection: projection,
                    residentBytes: Self.partResidentBytes, readBytesPerToken: Self.partReadBytes)
            }
        }
        return try DeepSeekV4MemoryDial.Census(
            layerReadBytes: read,
            layerResidentBytes: resident,
            globals: DeepSeekV4MemoryDial.Globals(
                headResidentBytes: Self.headBytes, headReadBytesPerToken: Self.headBytes,
                embeddingResidentBytes: Self.headBytes, embeddingReadBytesPerToken: 10_240),
            expertBytesPerToken: expertBytesPerToken ?? 120 * Self.partReadBytes,
            routedExpertParts: parts)
    }

    /// V4.1's Mac ladder floor: the pinned envelope, the twenty-slot pool, and
    /// the cache, margin and retained host buffers.
    private let floor = WorkingSetFloor(
        widestResidentLayerBytes: 5_200_000_000,
        expertPoolBytes: 125_337_600,
        workingReserveBytes: 536_870_912 + 268_435_456 + 73_850_880)

    private func deterministicEverything(_ census: DeepSeekV4MemoryDial.Census) -> UInt64 {
        floor.totalBytes + census.layerResidentBytes.reduce(0, +) + Self.headBytes
    }

    // MARK: Ranking

    func testExpertsRankAfterEveryLayerAndTheHead() throws {
        let census = try census()
        let all = deterministicEverything(census)
        let atLastDeterministic = try DeepSeekV4MemoryDial.plan(
            budgetBytes: all, census: census, floor: floor, maximumNewTokens: 256)
        XCTAssertEqual(atLastDeterministic.pinnedLayers.count, 40)
        XCTAssertEqual(atLastDeterministic.pinnedGlobals?.unit, .outputHead)
        XCTAssertNil(atLastDeterministic.residentExperts)
        XCTAssertEqual(atLastDeterministic.expertHotSetBytes, 0)
        XCTAssertEqual(
            atLastDeterministic.nextPinUnit, .routedExperts(layer: 0, projection: 0))
        XCTAssertEqual(atLastDeterministic.nextPinBudgetBytes, all + Self.partResidentBytes)

        // One part more than that budget, and the plan holds exactly it.
        let onePart = try DeepSeekV4MemoryDial.plan(
            budgetBytes: all + Self.partResidentBytes, census: census, floor: floor,
            maximumNewTokens: 256)
        XCTAssertEqual(onePart.residentExperts?.map(\.unit), [.routedExperts(layer: 0, projection: 0)])
        XCTAssertEqual(onePart.expertHotSetBytes, Self.partResidentBytes)
        XCTAssertEqual(onePart.unusedBudgetBytes, 0)
        XCTAssertEqual(
            onePart.projectedBytesPerTokenSaved,
            atLastDeterministic.projectedBytesPerTokenSaved + Self.partReadBytes)
        XCTAssertNil(onePart.runtimeValidationError)

        // A budget below every layer buys no expert, however much a part
        // would save: the rung order is stated, not left to the column.
        let small = try DeepSeekV4MemoryDial.plan(
            budgetBytes: floor.totalBytes + Self.partResidentBytes, census: census, floor: floor,
            maximumNewTokens: 256)
        XCTAssertNil(small.residentExperts)
        XCTAssertGreaterThan(small.pinnedLayers.count, 0)
        XCTAssertLessThan(small.pinnedLayers.count, 40)
        XCTAssertNil(small.pinnedGlobals)
    }

    // MARK: Everything resident

    func testABudgetThatHoldsEveryExpertReadsOnlyTheEmbeddingRow() throws {
        let census = try census()
        let everything = deterministicEverything(census) + 120 * Self.partResidentBytes
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: everything, census: census, floor: floor, maximumNewTokens: 256)
        XCTAssertEqual(plan.residentExperts?.count, 120)
        XCTAssertEqual(plan.expertHotSetBytes, 120 * Self.partResidentBytes)
        XCTAssertEqual(plan.unusedBudgetBytes, 0)
        XCTAssertNil(plan.nextPinUnit)
        XCTAssertNil(plan.nextPinBudgetBytes)
        // What is left to read is the token's embedding row, and nothing else.
        XCTAssertEqual(plan.projectedBytesPerTokenRead, 10_240)
        XCTAssertEqual(plan.inlineBytesPerToken, 10_240)
        XCTAssertEqual(plan.projectedPeakBytes, everything)
        XCTAssertTrue(plan.isResidencyBalanced)
        XCTAssertTrue(plan.isAccountingBalanced)
        XCTAssertNil(plan.runtimeValidationError)

        // And the snap points end there, one per part, in layer order.
        let points = DeepSeekV4MemoryDial.snapPoints(census: census, floor: floor)
        XCTAssertEqual(points.count, 1 + 40 + 1 + 120)
        XCTAssertEqual(points.last, everything)
    }

    // MARK: The GPU residency ceiling

    func testTheResidencyCeilingBoundsTheExpertsAndNothingElse() throws {
        let census = try census()
        let all = deterministicEverything(census)
        // A ceiling with room for two parts and a little more.
        let ceiling = all + 2 * Self.partResidentBytes + 1_000_000_000
        for budget in [all + 10 * Self.partResidentBytes, 512_000_000_000] {
            let plan = try DeepSeekV4MemoryDial.plan(
                budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 256,
                residencyCeilingBytes: ceiling)
            XCTAssertEqual(plan.residentExperts?.count, 2, "budget \(budget)")
            XCTAssertEqual(plan.pinnedLayers.count, 40)
            XCTAssertLessThanOrEqual(plan.projectedPeakBytes, ceiling)
            // More budget does not move a ceiling, so no next pin is offered.
            XCTAssertNil(plan.nextPinUnit, "budget \(budget)")
            XCTAssertEqual(
                plan.unusedBudgetBytes, budget - all - 2 * Self.partResidentBytes)
            XCTAssertNil(plan.runtimeValidationError)
        }
        // The ceiling does not touch a deterministic rung, even one above it.
        let low = try DeepSeekV4MemoryDial.plan(
            budgetBytes: all, census: census, floor: floor, maximumNewTokens: 256,
            residencyCeilingBytes: floor.totalBytes)
        XCTAssertEqual(low.pinnedLayers.count, 40)
        XCTAssertEqual(low.pinnedGlobals?.unit, .outputHead)
        XCTAssertNil(low.residentExperts)

        let points = DeepSeekV4MemoryDial.snapPoints(
            census: census, floor: floor, residencyCeilingBytes: ceiling)
        XCTAssertEqual(points.count, 1 + 40 + 1 + 2)
        XCTAssertLessThanOrEqual(points.last ?? .max, ceiling)
    }

    // MARK: The deterministic points, which Balanced chooses from

    /// Without the expert rungs the points end at every layer and the head,
    /// whatever the ceiling, and are a prefix of the full ladder.
    func testTheDeterministicPointsEndAtTheHead() throws {
        let census = try census()
        let all = deterministicEverything(census)
        for ceiling: UInt64? in [nil, all + 2 * Self.partResidentBytes, floor.totalBytes] {
            let deterministic = DeepSeekV4MemoryDial.snapPoints(
                census: census, floor: floor, residencyCeilingBytes: ceiling,
                includingExpertRungs: false)
            XCTAssertEqual(deterministic.count, 1 + 40 + 1)
            XCTAssertEqual(deterministic.last, all)
            let full = DeepSeekV4MemoryDial.snapPoints(
                census: census, floor: floor, residencyCeilingBytes: ceiling)
            XCTAssertEqual(Array(full.prefix(deterministic.count)), deterministic)
        }
        XCTAssertTrue(PinDecision.Unit.routedExperts(layer: 0, projection: 0).isExpertRung)
        XCTAssertTrue(PinDecision.Unit.expertHotSet(expertsPerLayer: 8).isExpertRung)
        XCTAssertFalse(PinDecision.Unit.deterministicLayer(0).isExpertRung)
        XCTAssertFalse(PinDecision.Unit.outputHead.isExpertRung)
        XCTAssertFalse(PinDecision.Unit.globalsBundle.isExpertRung)
    }

    // MARK: Every expert at once, the one expert stop Balanced may take

    /// The whole set is the full ladder's last point, and the plan there holds
    /// every part: no expert is left to read, under any ceiling that admits it.
    func testFullExpertResidencyIsTheLastPointAndHoldsEveryPart() throws {
        let census = try census()
        let everything = deterministicEverything(census) + 120 * Self.partResidentBytes
        for ceiling: UInt64? in [nil, everything, .max] {
            let full = DeepSeekV4MemoryDial.fullExpertResidency(
                census: census, floor: floor, residencyCeilingBytes: ceiling)
            XCTAssertEqual(full, .reachable(budgetBytes: everything))
            XCTAssertEqual(
                full.budgetBytes,
                DeepSeekV4MemoryDial.snapPoints(
                    census: census, floor: floor, residencyCeilingBytes: ceiling
                ).last)
            let plan = try DeepSeekV4MemoryDial.plan(
                budgetBytes: everything, census: census, floor: floor, maximumNewTokens: 256,
                residencyCeilingBytes: ceiling)
            XCTAssertEqual(plan.residentExperts?.count, 120)
            XCTAssertEqual(plan.inlineBytesPerToken, 10_240)
        }
    }

    /// A ceiling one byte short of the whole set refuses it by name, with
    /// both numbers, rather than offering the parts that would fit.
    func testTheResidencyCeilingStopsTheWholeSetByName() throws {
        let census = try census()
        let everything = deterministicEverything(census) + 120 * Self.partResidentBytes
        XCTAssertEqual(
            DeepSeekV4MemoryDial.fullExpertResidency(
                census: census, floor: floor, residencyCeilingBytes: everything - 1),
            .aboveResidencyCeiling(requiredBytes: everything, ceilingBytes: everything - 1))
    }

    /// A part the census left out (its array exceeds the device's largest
    /// buffer) still counts in the experts a pass reads, so the parts offered
    /// are not every expert. A census with no parts has no expert rung.
    func testAPartLeftOutIsNotEveryExpert() throws {
        var parts = try census().routedExpertParts
        parts.removeLast()
        let short = try census(parts: parts, expertBytesPerToken: 120 * Self.partReadBytes)
        XCTAssertEqual(
            DeepSeekV4MemoryDial.fullExpertResidency(census: short, floor: floor),
            .notEveryExpertOffered)
        let none = try census(parts: [], expertBytesPerToken: 120 * Self.partReadBytes)
        XCTAssertEqual(
            DeepSeekV4MemoryDial.fullExpertResidency(census: none, floor: floor),
            .noExpertRungs)
    }

    /// K3's expert rung is a hot set: whole only when it names every expert
    /// of a layer, never a measured subset.
    func testAK3HotSetIsWholeOnlyWhenItNamesEveryExpert() throws {
        let census = try ArtifactCensus.measuredFlagship()
        let k3Floor = WorkingSetFloor(
            widestResidentLayerBytes: 4_682_514_432, expertPoolBytes: 280_756_224,
            workingReserveBytes: 536_870_912)
        XCTAssertEqual(
            MemoryDialPlanner.fullExpertResidency(census: census, floor: k3Floor),
            .noExpertRungs)
        XCTAssertEqual(
            MemoryDialPlanner.fullExpertResidency(
                census: census, floor: k3Floor,
                expertHotSet: .measured(expertsPerLayer: 8, hitRate: 0.115, traceLabel: "M8")),
            .notEveryExpertOffered)
        let whole = ExpertHotSetOption.measured(
            expertsPerLayer: census.expertsPerLayer, hitRate: 1, traceLabel: "every expert")
        let full = MemoryDialPlanner.fullExpertResidency(
            census: census, floor: k3Floor, expertHotSet: whole)
        XCTAssertEqual(
            full.budgetBytes,
            MemoryDialPlanner.snapPoints(census: census, floor: k3Floor, expertHotSet: whole).last)
        XCTAssertEqual(
            full.budgetBytes,
            k3Floor.totalBytes + census.layerStoredBytes.reduce(0, +)
                + census.globalsStoredBytes + 896 * 92 * census.expertStrideBytes)
    }

    // MARK: The budget is never exceeded

    func testEveryBudgetIsSpentWithinItselfAndUnderItsCeiling() throws {
        let census = try census()
        let all = deterministicEverything(census)
        let ceilings: [UInt64?] = [nil, 26_800_603_136, 96_000_000_000, 384_000_000_000]
        var budget = floor.totalBytes
        while budget < 600_000_000_000 {
            for ceiling in ceilings {
                let plan = try DeepSeekV4MemoryDial.plan(
                    budgetBytes: budget, census: census, floor: floor, maximumNewTokens: 64,
                    residencyCeilingBytes: ceiling)
                XCTAssertLessThanOrEqual(plan.projectedPeakBytes, budget)
                XCTAssertTrue(plan.isResidencyBalanced)
                XCTAssertTrue(plan.isAccountingBalanced)
                XCTAssertNil(plan.runtimeValidationError, "budget \(budget)")
                if let ceiling, plan.expertHotSetBytes > 0 {
                    XCTAssertLessThanOrEqual(plan.projectedPeakBytes, ceiling)
                }
                if let next = plan.nextPinBudgetBytes {
                    let raised = try DeepSeekV4MemoryDial.plan(
                        budgetBytes: next, census: census, floor: floor,
                        maximumNewTokens: 64, residencyCeilingBytes: ceiling)
                    let before = plan.pinnedLayers.count + (plan.residentExperts?.count ?? 0)
                        + (plan.pinnedGlobals == nil ? 0 : 1)
                    let after = raised.pinnedLayers.count + (raised.residentExperts?.count ?? 0)
                        + (raised.pinnedGlobals == nil ? 0 : 1)
                    XCTAssertGreaterThan(after, before, "budget \(budget) next \(next)")
                }
            }
            budget += budget < all ? 997_000_000 : 3_331_000_000
        }
        XCTAssertThrowsError(
            try DeepSeekV4MemoryDial.plan(
                budgetBytes: floor.totalBytes - 1, census: census, floor: floor,
                maximumNewTokens: 64, residencyCeilingBytes: 512_000_000_000)
        ) { error in
            guard case .budgetBelowWorkingFloor? = error as? MemoryDialError else {
                return XCTFail("\(error)")
            }
        }
    }

    // MARK: The census boundary

    func testACensusRefusesAPartItCannotStand() throws {
        let part = DeepSeekV4MemoryDial.RoutedExpertPart(
            layer: 0, projection: 0, residentBytes: Self.partResidentBytes,
            readBytesPerToken: Self.partReadBytes)
        // Named twice.
        XCTAssertThrowsError(try census(parts: [part, part]))
        // Outside the layer table.
        XCTAssertThrowsError(
            try census(parts: [
                .init(
                    layer: 40, projection: 0, residentBytes: Self.partResidentBytes,
                    readBytesPerToken: Self.partReadBytes)
            ]))
        // Holding less than a pass reads of it.
        XCTAssertThrowsError(
            try census(parts: [
                .init(layer: 0, projection: 0, residentBytes: 10, readBytesPerToken: 11)
            ]))
        // Saving more than the census says the experts read.
        XCTAssertThrowsError(try census(parts: [part], expertBytesPerToken: 1))
    }

    // MARK: Records

    func testAPlanWithExpertsRoundTripsAndAnOldRecordStillDecodes() throws {
        let census = try census()
        let plan = try DeepSeekV4MemoryDial.plan(
            budgetBytes: deterministicEverything(census) + 3 * Self.partResidentBytes,
            census: census, floor: floor, maximumNewTokens: 16)
        let data = try JSONEncoder().encode(plan)
        let decoded = try JSONDecoder().decode(PinPlan.self, from: data)
        XCTAssertEqual(decoded, plan)
        XCTAssertNil(decoded.runtimeValidationError)

        // A record written before the field existed has no key for it.
        let bare = try DeepSeekV4MemoryDial.plan(
            budgetBytes: deterministicEverything(census), census: census, floor: floor,
            maximumNewTokens: 16)
        let bareJSON = String(decoding: try JSONEncoder().encode(bare), as: UTF8.self)
        XCTAssertFalse(bareJSON.contains("residentExperts"))
        XCTAssertNil(try JSONDecoder().decode(PinPlan.self, from: Data(bareJSON.utf8))
            .runtimeValidationError)

        // A plan whose expert decisions disagree with its byte total is refused.
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any])
        object["expertHotSetBytes"] = plan.expertHotSetBytes - 1
        object["unusedBudgetBytes"] = plan.unusedBudgetBytes + 1
        let tampered = try JSONDecoder().decode(
            PinPlan.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNotNil(tampered.runtimeValidationError)
    }
}

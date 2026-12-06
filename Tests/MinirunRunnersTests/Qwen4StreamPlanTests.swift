import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The plan's two terms for the weights a pass streams: the head window and
/// the read-ahead depth, taken from what the context and the pass leave of
/// the budget, at the device sizes that matter, and the refusal when not even
/// the shortest plan (window one, no read-ahead) fits.
final class Qwen4StreamPlanTests: XCTestCase {
    static let devices: [(String, Qwen4MemoryPolicy)] = {
        let listed: [(String, Qwen4MemoryPolicy)] = [
            ("iOS 6 GiB", Qwen4MemoryPolicy.forIOS(processLimitBytes: 6 << 30)),
            ("iOS 8 GiB", Qwen4MemoryPolicy.forIOS(processLimitBytes: 8 << 30)),
            ("iOS 12 GiB", Qwen4MemoryPolicy.forIOS(processLimitBytes: 12 << 30)),
            ("Mac 16 GiB", Qwen4MemoryPolicy.forMac(memoryBytes: 16 << 30)),
            ("Mac 32 GiB", Qwen4MemoryPolicy.forMac(memoryBytes: 32 << 30)),
            ("Mac 64 GiB", Qwen4MemoryPolicy.forMac(memoryBytes: 64 << 30)),
        ]
        return listed.map { entry -> (String, Qwen4MemoryPolicy) in
            var policy = entry.1
            policy.maximumBufferBytes = UInt64.max
            return (entry.0, policy)
        }
    }()

    /// The standing prompt's run: 30 ids, 24 new, so 53 positions fed and a
    /// block of 30.
    static let standingPositions = 54
    static let standingBlock = 30

    func testTheCensusStatesTheStepAndTheWidestWindow() {
        let a = Qwen4MemoryPlanTests.realCensus("a")
        let b = Qwen4MemoryPlanTests.realCensus("b")
        XCTAssertEqual(a.headTileCount, 485)
        XCTAssertEqual(b.headTileCount, 485)
        // As many head tiles as fit in the largest layer (the PLE layer).
        XCTAssertEqual(a.largestLayerDenseBytes, 71_563_776)
        XCTAssertEqual(a.widestHeadWindowTiles, 83)
        XCTAssertEqual(b.largestLayerDenseBytes, 71_662_080)
        XCTAssertEqual(b.widestHeadWindowTiles, 64)
        for (census, cycle) in [(a, UInt64(2_351_791_360)), (b, 2_482_863_360)] {
            let floor = Qwen4MemoryPlan.streamTerms(
                census: census, pinsDense: false, pinsHead: false,
                window: census.widestHeadWindowTiles)
            XCTAssertEqual(floor.step, census.largestLayerDenseBytes)
            XCTAssertEqual(floor.cycle, cycle)
            XCTAssertEqual(floor.cycle, census.layerDenseBytes + census.finalMixerBytes + census.headBytes)
            let dense = Qwen4MemoryPlan.streamTerms(
                census: census, pinsDense: true, pinsHead: false,
                window: census.widestHeadWindowTiles)
            XCTAssertEqual(dense.step, UInt64(census.widestHeadWindowTiles) * census.headTileBytes)
            XCTAssertEqual(dense.cycle, census.headBytes)
            // 485 tiles in windows of 83 (A, 6 windows) or 64 (B, 8 windows).
            XCTAssertEqual(dense.deepest, census.widestHeadWindowTiles == 83 ? 6 : 8)
            let none = Qwen4MemoryPlan.streamTerms(
                census: census, pinsDense: true, pinsHead: true, window: 1)
            XCTAssertEqual(none.step, 0)
            XCTAssertEqual(none.cycle, 0)
        }
        // A: 2,351,791,360 B in steps of 71,563,776 B is 33 steps; B: 35.
        XCTAssertEqual(
            Qwen4MemoryPlan.streamTerms(census: a, pinsDense: false, pinsHead: false, window: 83).deepest,
            33)
        XCTAssertEqual(
            Qwen4MemoryPlan.streamTerms(census: b, pinsDense: false, pinsHead: false, window: 64).deepest,
            35)
    }

    /// Every plan at every device size: the terms are consistent, nothing is
    /// held beyond the ceiling, and neither term could be larger.
    func testTheTermsAtDeviceSizes() throws {
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            for (device, policy) in Self.devices {
                let ceiling = policy.resolvedCeilingBytes
                for rung in [Qwen4MemoryRung.floor, .layerDense, .layerDenseAndHead] {
                    let cases: [(String, Qwen4MemoryPolicy, Int?)] = [
                        ("standing", policy.withContext(Self.standingPositions), Self.standingBlock),
                        ("32,768 positions", policy.withContext(32_768), 2_048),
                        ("capacity", policy, nil),
                    ]
                    for (name, stated, block) in cases {
                        let label = "\(layout.uppercased()) \(device) \(rung.rawValue) \(name)"
                        let plan = Qwen4MemoryPlan.plan(
                            rung: rung, census: census, config: config, policy: stated,
                            blockTokens: block)
                        print(
                            "Qwen4 streams, \(label): context \(plan.contextPositions), pass "
                                + "\(plan.passTokens), head window \(plan.headWindowTiles), depth "
                                + "\(plan.readAheadDepth) (\(plan.readAheadBytes) B ahead), required "
                                + "\(plan.requiredBytes) B of \(ceiling) B")
                        if rung == .layerDenseAndHead {
                            XCTAssertEqual(plan.headWindowTiles, 0, label)
                            XCTAssertEqual(plan.readAheadDepth, 0, label)
                            XCTAssertEqual(plan.readAheadBytes, 0, label)
                            XCTAssertEqual(plan.streamSchedule, .serial, label)
                            continue
                        }
                        guard plan.requiredBytes <= ceiling else {
                            XCTAssertEqual(plan.headWindowTiles, 1, label)
                            XCTAssertEqual(plan.readAheadDepth, 0, label)
                            continue
                        }
                        let terms = Qwen4MemoryPlan.streamTerms(
                            census: census, pinsDense: rung != .floor, pinsHead: false,
                            window: plan.headWindowTiles)
                        XCTAssertEqual(plan.readAheadStepBytes, terms.step, label)
                        XCTAssertEqual(plan.streamCycleBytes, terms.cycle, label)
                        XCTAssertEqual(
                            plan.readAheadBytes,
                            Swift.min(UInt64(plan.readAheadDepth) * terms.step, terms.cycle), label)
                        XCTAssertEqual(
                            plan.headTileBufferBytes,
                            UInt64(plan.headWindowTiles) * census.headTileBytes, label)
                        XCTAssertEqual(
                            plan.streamSchedule,
                            Qwen4StreamSchedule(
                                readAheadBytes: plan.readAheadBytes,
                                headWindowTiles: plan.headWindowTiles,
                                readsInFlight: plan.readsInFlight), label)
                        XCTAssertGreaterThanOrEqual(plan.headWindowTiles, 1, label)
                        XCTAssertLessThanOrEqual(plan.headWindowTiles, census.widestHeadWindowTiles, label)
                        let deepest = terms.holdingTheHead
                        XCTAssertLessThanOrEqual(plan.readAheadDepth, deepest, label)
                        // The shortest plan at the same context and pass.
                        let shortest = Qwen4MemoryPlan.priced(
                            rung: rung, census: census, config: config, policy: plan.policy,
                            passTokens: plan.passTokens, expertPoolSlots: nil, mtp: false,
                            blockTokens: plan.blockTokens, passLimit: plan.passLimit)
                        XCTAssertEqual(
                            plan.requiredBytes,
                            shortest.requiredBytes
                                + UInt64(plan.headWindowTiles - 1) * census.headTileBytes
                                + plan.readAheadBytes, label)
                        // Neither term could be larger.
                        if plan.headWindowTiles < census.widestHeadWindowTiles {
                            XCTAssertEqual(plan.readAheadDepth, 0, label)
                            XCTAssertGreaterThan(
                                plan.requiredBytes + census.headTileBytes, ceiling, label)
                        }
                        if plan.readAheadDepth < deepest {
                            let deeper = Swift.min(
                                UInt64(plan.readAheadDepth + 1) * terms.step, terms.cycle)
                            XCTAssertGreaterThan(
                                plan.requiredBytes - plan.readAheadBytes + deeper, ceiling, label)
                        }
                    }
                }
            }
        }
    }

    /// The standing run, on every device: the widest window and the head
    /// and one step ahead at the floor (A 7 steps, B 9), the whole head at
    /// "layer dense"; a caller may ask for a whole cycle.
    func testTheStandingRunHoldsTheWidestWindowAndTheHeadAhead() throws {
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            let floorTerms = Qwen4MemoryPlan.streamTerms(
                census: census, pinsDense: false, pinsHead: false,
                window: census.widestHeadWindowTiles)
            XCTAssertEqual(floorTerms.holdingTheHead, layout == "a" ? 7 : 9)
            XCTAssertGreaterThanOrEqual(
                UInt64(floorTerms.holdingTheHead) * floorTerms.step,
                census.headBytes + floorTerms.step)
            for (device, policy) in Self.devices {
                let label = "\(layout.uppercased()) \(device)"
                let standing = policy.withContext(Self.standingPositions)
                let floor = try Qwen4MemoryPlan.admitted(
                    rung: .floor, census: census, config: config, policy: standing,
                    blockTokens: Self.standingBlock)
                XCTAssertEqual(floor.headWindowTiles, census.widestHeadWindowTiles, label)
                XCTAssertEqual(floor.readAheadDepth, layout == "a" ? 7 : 9, label)
                XCTAssertEqual(
                    floor.readAheadBytes,
                    UInt64(floor.readAheadDepth) * census.largestLayerDenseBytes, label)
                let dense = try Qwen4MemoryPlan.admitted(
                    rung: .layerDense, census: census, config: config, policy: standing,
                    blockTokens: Self.standingBlock)
                XCTAssertEqual(dense.headWindowTiles, census.widestHeadWindowTiles, label)
                XCTAssertEqual(dense.readAheadDepth, layout == "a" ? 6 : 8, label)
                XCTAssertEqual(dense.readAheadBytes, census.headBytes, label)
                var whole = standing
                whole.statedReadAheadDepth = 1_000
                let cycle = try Qwen4MemoryPlan.admitted(
                    rung: .floor, census: census, config: config, policy: whole,
                    blockTokens: Self.standingBlock)
                XCTAssertEqual(cycle.readAheadDepth, layout == "a" ? 33 : 35, label)
                XCTAssertEqual(
                    cycle.readAheadBytes,
                    census.layerDenseBytes + census.finalMixerBytes + census.headBytes, label)
            }
        }
    }

    /// The reads in flight: the default, never more than the depth, one
    /// without read-ahead; the file cache on unless asked.
    func testTheReadsInFlightAreBoundedByTheDepth() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        let standing = Self.devices[0].1.withContext(Self.standingPositions)
        func plan(_ policy: Qwen4MemoryPolicy, budget: UInt64? = nil) throws -> Qwen4MemoryPlan {
            try Qwen4MemoryPlan.admitted(
                rung: .floor, census: census, config: config, policy: policy, budgetBytes: budget,
                blockTokens: Self.standingBlock)
        }
        let roomy = try plan(standing)
        XCTAssertEqual(roomy.readAheadDepth, 7)
        XCTAssertEqual(roomy.readsInFlight, Qwen4MemoryPlan.defaultReadsInFlight)
        XCTAssertEqual(roomy.streamSchedule.readsInFlight, roomy.readsInFlight)
        XCTAssertEqual(roomy.streamSchedule.bypassesFileCache, Qwen4MemoryPlan.defaultBypassesFileCache)
        var two = standing
        two.statedReadAheadDepth = 2
        two.statedReadsInFlight = 8
        XCTAssertEqual(try plan(two).readsInFlight, 2)
        var serial = standing
        serial.statedReadAheadDepth = 0
        serial.statedReadsInFlight = 8
        serial.streamsBypassFileCache = true
        let none = try plan(serial)
        XCTAssertEqual(none.readsInFlight, 1)
        XCTAssertFalse(none.streamSchedule.bypassesFileCache)
        var uncached = standing
        uncached.streamsBypassFileCache = true
        uncached.statedReadsInFlight = 3
        let three = try plan(uncached)
        XCTAssertEqual(three.streamSchedule.readsInFlight, 3)
        XCTAssertTrue(three.streamSchedule.bypassesFileCache)
    }

    /// What the floor holds as the conversation grows, on the phone and the
    /// iPad-sized limit: printed for the record, and the terms never grow
    /// with the context.
    func testTheFloorsTermsAsTheContextGrows() throws {
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            for (device, policy) in Self.devices {
                let capacity = Qwen4MemoryPlan.plan(
                    rung: .floor, census: census, config: config, policy: policy)
                var previous: (window: Int, depth: Int)?
                var line = [String]()
                for positions in [
                    54, 8_192, 32_768, 65_536, 98_304, 131_072, 262_144, 524_288,
                    capacity.contextPositions,
                ] where positions <= capacity.contextPositions {
                    let plan = Qwen4MemoryPlan.plan(
                        rung: .floor, census: census, config: config,
                        policy: policy.withContext(positions),
                        blockTokens: Swift.min(positions, Qwen4MemoryPlan.referencePrefillStepTokens))
                    XCTAssertLessThanOrEqual(plan.requiredBytes, policy.resolvedCeilingBytes)
                    if let previous {
                        XCTAssertLessThanOrEqual(plan.headWindowTiles, previous.window)
                        XCTAssertLessThanOrEqual(plan.readAheadDepth, previous.depth)
                    }
                    previous = (plan.headWindowTiles, plan.readAheadDepth)
                    line.append(
                        "\(positions): window \(plan.headWindowTiles), depth \(plan.readAheadDepth)")
                }
                print("Qwen4 floor streams, \(layout.uppercased()) \(device): " + line.joined(separator: "; "))
            }
        }
    }

    /// At the shortest plan's own bytes the plan holds window one and no
    /// read-ahead; a byte less is refused; a byte more than one tile widens
    /// the window; a window's and a step's more give depth one; the caller's
    /// bounds hold.
    func testTheShortestPlanIsTheRefusalLineAndTheRemainderBuysWindowThenDepth() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        let policy = Self.devices[0].1.withContext(Self.standingPositions)
        // A block of the shortest pass, so that the remainder cannot go to
        // a longer pass.
        let block = Qwen4MemoryPlan.minimumPassTokens
        let shortest = Qwen4MemoryPlan.priced(
            rung: .floor, census: census, config: config, policy: policy,
            passTokens: block, expertPoolSlots: nil, mtp: false, blockTokens: block)
        func plan(_ budget: UInt64, _ stated: Qwen4MemoryPolicy = policy) throws -> Qwen4MemoryPlan {
            try Qwen4MemoryPlan.admitted(
                rung: .floor, census: census, config: config, policy: stated, budgetBytes: budget,
                blockTokens: block)
        }
        XCTAssertThrowsError(try plan(shortest.requiredBytes - 1)) { error in
            guard case .contextDoesNotFit(_, _, let required, _, _)? = error as? Qwen4MemoryPlanError
            else { return XCTFail("\(error)") }
            XCTAssertEqual(required, shortest.requiredBytes)
        }
        let exact = try plan(shortest.requiredBytes)
        XCTAssertEqual(exact, shortest)
        XCTAssertEqual(exact.headWindowTiles, 1)
        XCTAssertEqual(exact.readAheadDepth, 0)
        XCTAssertEqual(exact.streamSchedule, .serial)

        let oneTile = try plan(shortest.requiredBytes + census.headTileBytes)
        XCTAssertEqual(oneTile.headWindowTiles, 2)
        XCTAssertEqual(oneTile.readAheadDepth, 0)

        let widest = UInt64(census.widestHeadWindowTiles - 1) * census.headTileBytes
        let step = census.largestLayerDenseBytes
        let window = try plan(shortest.requiredBytes + widest + step - 1)
        XCTAssertEqual(window.headWindowTiles, 83)
        XCTAssertEqual(window.readAheadDepth, 0)
        let one = try plan(shortest.requiredBytes + widest + step)
        XCTAssertEqual(one.headWindowTiles, 83)
        XCTAssertEqual(one.readAheadDepth, 1)
        XCTAssertEqual(one.readAheadBytes, step)
        XCTAssertEqual(one.requiredBytes, shortest.requiredBytes + widest + step)

        // The caller's bounds: no read-ahead and one tile a window reproduce
        // the model before read-ahead at any budget.
        var serial = policy
        serial.statedReadAheadDepth = 0
        serial.statedHeadWindowTiles = 1
        let serialPlan = try plan(1 << 40, serial)
        XCTAssertEqual(serialPlan.requiredBytes, shortest.requiredBytes)
        XCTAssertEqual(serialPlan.headWindowTiles, 1)
        XCTAssertEqual(serialPlan.readAheadDepth, 0)
        XCTAssertEqual(serialPlan.streamSchedule, .serial)
        var bounded = policy
        bounded.statedReadAheadDepth = 1
        bounded.statedHeadWindowTiles = 16
        let small = try plan(1 << 40, bounded)
        XCTAssertEqual(small.headWindowTiles, 16)
        XCTAssertEqual(small.readAheadDepth, 1)
        XCTAssertEqual(small.readAheadBytes, step)

        // The every-expert rung streams nothing.
        let everything = Qwen4MemoryPlan.plan(
            rung: .everything, census: census, config: config,
            policy: Qwen4MemoryPolicy.forMac(memoryBytes: 64 << 30).withContext(54))
        XCTAssertEqual(everything.readAheadBytes, 0)
        XCTAssertEqual(everything.headWindowTiles, 0)
        XCTAssertEqual(everything.streamSchedule, .serial)
    }
}

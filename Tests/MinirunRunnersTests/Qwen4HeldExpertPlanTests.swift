import Foundation
import MLX
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// Routed experts held across tokens, in the memory plan: priced to the
/// byte the model reserves, sized by the budget, offered by the device, and
/// refused when they do not fit.
final class Qwen4HeldExpertPlanTests: XCTestCase {
    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("held-plan")
            scratch = root
            for layout in ["a", "b"] {
                containers[layout] = try Qwen4ModelFixture.unpack(layout, into: root)
            }
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        containers = [:]
        super.tearDown()
    }

    /// The real artifacts' census, with each projection's tile as a held slot
    /// stores it (design section 5.2: 4-bit 512 x 2048 gate and up, group 64;
    /// B's down 5-bit 2048 x 512).
    static func realCensus(_ layout: String) -> Qwen4ByteCensus {
        var census = Qwen4MemoryPlanTests.realCensus(layout)
        let fourBit = Qwen4ExpertTileBytes(packedBytes: 524_288, scaleBytes: 32_768)
        let down = layout == "a"
            ? fourBit : Qwen4ExpertTileBytes(packedBytes: 655_360, scaleBytes: 32_768)
        census.expertTiles = [fourBit, fourBit, down]
        return census
    }

    // MARK: - The fixture

    /// The model's held slabs are the plan's held term, byte for byte, at
    /// every width; the streaming pool and its operands are gone; the ids
    /// are the reference's.
    func testTheModelReservesWhatThePlanPricesAtEveryWidth() throws {
        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let container = try Qwen4Container(directory: try XCTUnwrap(Self.containers[layout]))
            let config = container.config
            let census = try Qwen4ByteCensus(manifest: container.manifest, config: config)
            XCTAssertEqual(census.expertTiles.count, 3)
            XCTAssertEqual(census.expertTiles.reduce(0) { $0 + $1.tileBytes }, census.expertBytes)
            let positions = reference.prompt.count + reference.generated.count - 1
            let policy = Qwen4MemoryPolicy(
                name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 0,
                maximumPositions: positions, statedPassTokens: reference.prompt.count,
                rollbackWindow: 0, activationBytes: 4)
            for width in config.expertsPerToken...config.routedExpertCount {
                let plan = Qwen4MemoryPlan.plan(
                    rung: .layerDenseAndHead, census: census, config: config, policy: policy,
                    heldExpertsPerLayer: width)
                XCTAssertEqual(plan.heldExpertsPerLayer, width)
                XCTAssertEqual(plan.expertPoolSlots, 0)
                XCTAssertEqual(plan.expertPoolBytes, 0)
                XCTAssertEqual(plan.liveGatherOperandBytes, 0)
                var options = Qwen4ModelOptions()
                options.activationDType = .float32
                options.rowDequantization = .float32
                options.residency = .layerDenseAndHead
                options.heldExpertsPerLayer = plan.heldExpertsPerLayer
                let model = try Qwen4Model(container: container, options: options)
                var state = try model.makeState()
                var steps = [try model.prefill(reference.prompt, state: &state)]
                while steps.count < reference.generated.count {
                    steps.append(try model.decode(steps.last!.greedyTokenID, state: &state))
                }
                XCTAssertEqual(steps.map(\.greedyTokenID), reference.generated, "\(layout) \(width)")
                XCTAssertEqual(model.experts.heldBytes, plan.heldExpertBytes, "\(layout) \(width)")
                print(
                    "Qwen4 fixture \(layout) held \(width): \(plan.heldExpertBytes) B held, "
                        + "plan \(plan.requiredBytes) B")
            }
            // No other rung holds experts, and no stated width means none.
            for rung in [Qwen4MemoryRung.floor, .layerDense, .everything] {
                XCTAssertEqual(
                    Qwen4MemoryPlan.plan(
                        rung: rung, census: census, config: config, policy: policy,
                        heldExpertsPerLayer: 3
                    ).heldExpertBytes, 0, "\(rung)")
            }
            XCTAssertEqual(
                Qwen4MemoryPlan.plan(
                    rung: .layerDenseAndHead, census: census, config: config, policy: policy
                ).heldExpertsPerLayer, 0)
        }
    }

    /// The fixture's stated run holds experts when asked: the same step
    /// scores as streaming, byte for byte, and the record says so.
    func testAStatedRunWithHeldExpertsScoresTheSameSteps() throws {
        let layout = "b"
        let reference = try Qwen4ModelFixture.reference(layout)
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        let policy = Qwen4MemoryPolicy(
            name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 64 << 20,
            maximumPositions: 64, statedPassTokens: 16, rollbackWindow: 0, residencyCeilingBytes: .max)
        func record(held: Int) throws -> Qwen4StatedRun.Record {
            var stated = options
            stated.heldExpertsPerLayer = held
            return try Qwen4StatedRun.run(
                Qwen4StatedRun.Configuration(
                    containerDirectory: try XCTUnwrap(Self.containers[layout]),
                    promptTokenIDs: reference.prompt, newTokens: reference.generated.count,
                    rung: .layerDenseAndHead, policy: policy, options: stated,
                    expectedTokenIDs: reference.generated))
        }
        let streamed = try record(held: 0)
        let held = try record(held: 2)
        let again = try record(held: 0)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        func text(_ step: Qwen4StepScore) -> String {
            String(decoding: (try? encoder.encode(step)) ?? Data(), as: UTF8.self)
        }
        for (index, (a, b)) in zip(held.steps, streamed.steps).enumerated() where a != b {
            print("Qwen4 held step \(index):\n  held     \(text(a))\n  streamed \(text(b))")
        }
        for (index, (a, b)) in zip(again.steps, streamed.steps).enumerated() where a != b {
            print("Qwen4 streamed again step \(index):\n  again    \(text(a))\n  streamed \(text(b))")
        }
        print("Qwen4 held passes \(held.prefillPasses), streamed \(streamed.prefillPasses); plans "
            + "\(held.plan.passTokens) and \(streamed.plan.passTokens)")
        func first(_ x: [Qwen4StepScore], _ y: [Qwen4StepScore]) -> String {
            guard let i = x.indices.first(where: { $0 < y.count && x[$0] != y[$0] }) else { return "none" }
            return "step \(i): \(text(x[i])) against \(text(y[i]))"
        }
        XCTAssertEqual(again.steps, streamed.steps, "two streamed runs, \(first(again.steps, streamed.steps))")
        XCTAssertEqual(held.steps, streamed.steps, "held and streamed, \(first(held.steps, streamed.steps))")
        // Repeated, alternating streamed and every held width, each held to
        // the first streamed run: a difference names the arm and the step.
        for round in 0..<4 {
            for width in [0, 2, 3, 4] {
                let other = try record(held: width)
                XCTAssertEqual(
                    other.steps, streamed.steps,
                    "round \(round), held \(width): \(first(other.steps, streamed.steps))")
            }
        }
        XCTAssertEqual(held.heldExpertsPerLayer, 2)
        XCTAssertEqual(held.plan.heldExpertsPerLayer, 2)
        XCTAssertEqual(held.heldExpertBytes, held.plan.heldExpertBytes)
        XCTAssertEqual(streamed.heldExpertsPerLayer, 0)
        XCTAssertTrue(Qwen4StatedRun.recordName(held).contains("-held2-"))
        let decodeTiles = 3 * 4 * 2 * (reference.generated.count - 1)
        XCTAssertEqual(
            (held.expertTilesRead["decode"] ?? 0) + (held.expertTileHits["decode"] ?? 0), decodeTiles)
        XCTAssertEqual(streamed.expertTilesRead["decode"], decodeTiles)
        XCTAssertThrowsError(
            try Qwen4StatedRun.plan(
                for: Qwen4StatedRun.Configuration(
                    containerDirectory: try XCTUnwrap(Self.containers[layout]),
                    promptTokenIDs: reference.prompt, newTokens: 2, rung: .layerDenseAndHead,
                    policy: policy,
                    options: { var o = options; o.heldExpertsPerLayer = 1; return o }())),
            "a width below one token's experts is refused, not raised")
    }

    func testTheEnvironmentStatesAHeldWidthAtTheDenseAndHeadRungOnly() throws {
        let base = ["MINIRUN_QWEN4_ARTIFACT": "/x", "MINIRUN_QWEN4_PROMPT_IDS": "1,2"]
        let plain = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: base))
        XCTAssertEqual(plain.options.heldExpertsPerLayer, 0)
        XCTAssertFalse(plain.options.recordsRouting)
        let held = try XCTUnwrap(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_RUNG": "layer-dense-and-head", "MINIRUN_QWEN4_HELD_EXPERTS": "16",
                    "MINIRUN_QWEN4_ROUTING": "1",
                ]) { $1 }))
        XCTAssertEqual(held.options.heldExpertsPerLayer, 16)
        XCTAssertTrue(held.options.recordsRouting)
        XCTAssertThrowsError(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging(["MINIRUN_QWEN4_HELD_EXPERTS": "16"]) { $1 }),
            "the floor holds no expert")
        XCTAssertThrowsError(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging([
                    "MINIRUN_QWEN4_RUNG": "layer-dense-and-head", "MINIRUN_QWEN4_HELD_EXPERTS": "-1",
                ]) { $1 }))
        XCTAssertThrowsError(
            try Qwen4StatedRun.Configuration.load(
                environment: base.merging(["MINIRUN_QWEN4_ROUTING": "yes"]) { $1 }))
    }

    // MARK: - Pricing and sizing

    /// A held slot of A is one expert's three tiles, 1,769,472 B, in every
    /// layer, and B's 1,900,544 B: every array is whole pages, so the term is
    /// exact with no rounding. Budget-sized widths are the widest that fit.
    func testTheRealHeldTermAndTheBudgetsWidth() throws {
        for layout in ["a", "b"] {
            let census = Self.realCensus(layout)
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            XCTAssertEqual(census.expertTiles.reduce(0) { $0 + $1.tileBytes }, census.expertBytes)
            for width in [8, 16, 100, 256] {
                XCTAssertEqual(
                    census.heldExpertBytes(width: width), 40 * UInt64(width) * census.expertBytes)
            }
            XCTAssertEqual(census.heldExpertBytes(width: 8), census.expertReadBytesPerToken)
            XCTAssertEqual(census.heldExpertBytes(width: 256), census.routedExpertBytes)
            XCTAssertEqual(Qwen4MemoryPlan.heldExpertWidths(census: census), [8, 16, 32, 64, 128])

            let policy = Qwen4MemoryPolicy.forMac(memoryBytes: 64 << 30).withContext(4_096)
            var stated = policy
            stated.maximumBufferBytes = .max
            stated.residencyCeilingBytes = .max
            let streaming = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config, policy: stated)
            XCTAssertEqual(streaming.heldExpertsPerLayer, 0, "no budget, no held experts")
            XCTAssertEqual(
                Qwen4MemoryPlan.plan(
                    rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                    budgetBytes: streaming.requiredBytes + 9_000_000_000
                ).heldExpertsPerLayer, 0, "a budget holds experts only when asked to")
            for extra in [UInt64(0), 500_000_000, 2_000_000_000, 9_000_000_000, 40_000_000_000] {
                let budget = streaming.requiredBytes + extra
                let sized = Qwen4MemoryPlan.plan(
                    rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                    budgetBytes: budget, sizesHeldExpertsByBudget: true)
                XCTAssertLessThanOrEqual(sized.requiredBytes, budget)
                let width = sized.heldExpertsPerLayer
                if width == 0 {
                    let one = Qwen4MemoryPlan.plan(
                        rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                        budgetBytes: budget, heldExpertsPerLayer: 8)
                    XCTAssertGreaterThan(one.requiredBytes, budget, "\(layout) \(extra)")
                } else if width < 256 {
                    let wider = Qwen4MemoryPlan.plan(
                        rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                        budgetBytes: budget, heldExpertsPerLayer: width + 1)
                    XCTAssertGreaterThan(wider.requiredBytes, budget, "\(layout) \(extra)")
                }
                print("Qwen4 \(layout.uppercased()) dense and head, \(extra) B over: hold \(width) a layer")
            }
            // The residency ceiling bounds the width as the budget does.
            var bounded = stated
            bounded.residencyCeilingBytes = streaming.requiredBytes + 2_000_000_000
            let underCeiling = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config, policy: bounded,
                budgetBytes: streaming.requiredBytes + 40_000_000_000, sizesHeldExpertsByBudget: true)
            XCTAssertLessThanOrEqual(underCeiling.requiredBytes, bounded.residencyCeilingBytes!)
            XCTAssertGreaterThan(underCeiling.heldExpertsPerLayer, 0)
            XCTAssertLessThan(underCeiling.heldExpertsPerLayer, 256)
            // A stated width that does not fit is refused, by its shortfall
            // with the shortest pass: one byte under its price.
            let price = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                budgetBytes: 0, heldExpertsPerLayer: 64)
            XCTAssertEqual(price.passTokens, Qwen4MemoryPlan.minimumPassTokens)
            XCTAssertNoThrow(
                try Qwen4MemoryPlan.admitted(
                    rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                    budgetBytes: price.requiredBytes, heldExpertsPerLayer: 64))
            XCTAssertThrowsError(
                try Qwen4MemoryPlan.admitted(
                    rung: .layerDenseAndHead, census: census, config: config, policy: stated,
                    budgetBytes: price.requiredBytes - 1, heldExpertsPerLayer: 64)
            ) { error in
                guard case .contextDoesNotFit(_, _, let required, let budget, _)? =
                    error as? Qwen4MemoryPlanError
                else { return XCTFail("\(error)") }
                XCTAssertEqual(required - budget, 1)
            }
            // Admitted with no budget holds none, as before; with one, the
            // budget's width.
            let admittedPlain = try Qwen4MemoryPlan.admitted(
                rung: .layerDenseAndHead, census: census, config: config, policy: stated)
            XCTAssertEqual(admittedPlain.heldExpertsPerLayer, 0)
        }
    }

    // MARK: - The devices

    /// One device of the rung table.
    struct Device {
        let name: String
        let policy: Qwen4MemoryPolicy
    }

    /// iPhones and iPads by the process limit the system reports, Macs by
    /// their memory. A Mac's GPU ceiling is three quarters of its memory, as
    /// a fixture of the table (V4.1's table does the same); a device reads its
    /// own (`GPUResidencyLimits.current()`). An iOS device's GPU is bounded
    /// here by its process ceiling alone. No device states a buffer limit.
    static var devices: [Device] {
        let gib: UInt64 = 1 << 30
        var devices = [Device]()
        for limit in [6, 8, 12, 16] as [UInt64] {
            var policy = Qwen4MemoryPolicy.forIOS(processLimitBytes: limit * gib, name: "iOS \(limit) GiB")
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = .max
            devices.append(Device(name: "iOS, \(limit) GiB process limit", policy: policy))
        }
        for memory in [16, 24, 32, 48, 64, 96, 128, 192, 256, 512] as [UInt64] {
            var policy = Qwen4MemoryPolicy.forMac(memoryBytes: memory * gib)
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = memory * gib / 4 * 3
            devices.append(Device(name: "Mac, \(memory) GB", policy: policy))
        }
        return devices
    }

    /// The rungs each device offers between dense and head and every expert,
    /// for a conversation of 4,096 positions, and what its whole ceiling
    /// holds; printed for the record. A 512 GB Mac ends with every expert
    /// resident; no width is capped by any device but its own ceiling.
    func testTheRungTableByDevice() throws {
        let positions = 4_096
        for layout in ["a", "b"] {
            let census = Self.realCensus(layout)
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            var widest = [String: Int]()
            print("Qwen4 \(layout.uppercased()) rung table at \(positions) positions")
            for device in Self.devices {
                let policy = device.policy.withContext(positions)
                let ceiling = policy.resolvedCeilingBytes
                let residency = policy.resolvedResidencyCeilingBytes
                let dense = Qwen4MemoryPlan.plan(
                    rung: .layerDenseAndHead, census: census, config: config, policy: policy,
                    budgetBytes: 0, sizesHeldExpertsByBudget: true)
                let rungs = Qwen4MemoryPlan.heldExpertRungs(census: census, config: config, policy: policy)
                for rung in rungs {
                    XCTAssertLessThanOrEqual(rung.requiredBytes, Swift.min(ceiling, residency))
                    // A budget at a held rung's price holds that width: the
                    // width is bought before the pass, as a rung is.
                    let bought = Qwen4MemoryPlan.plan(
                        rung: .layerDenseAndHead, census: census, config: config, policy: policy,
                        budgetBytes: rung.requiredBytes, sizesHeldExpertsByBudget: true)
                    XCTAssertGreaterThanOrEqual(
                        bought.heldExpertsPerLayer, rung.heldExpertsPerLayer, device.name)
                    XCTAssertLessThanOrEqual(bought.requiredBytes, rung.requiredBytes)
                }
                let atCeiling = Qwen4MemoryPlan.plan(
                    rung: .layerDenseAndHead, census: census, config: config, policy: policy,
                    budgetBytes: ceiling, sizesHeldExpertsByBudget: true)
                let everything = Qwen4MemoryPlan.plan(
                    rung: .everything, census: census, config: config, policy: policy, budgetBytes: 0)
                let everythingFits = everything.requiredBytes <= ceiling
                    && everything.pinnedBytes <= residency
                let denseFits = dense.requiredBytes <= ceiling
                if !denseFits { XCTAssertTrue(rungs.isEmpty, device.name) }
                let width = denseFits ? atCeiling.heldExpertsPerLayer : 0
                let family = String(device.name.prefix(while: { $0 != "," }))
                XCTAssertGreaterThanOrEqual(
                    width, widest[family] ?? 0, "\(device.name): more memory, never fewer")
                widest[family] = width
                func gb(_ bytes: UInt64) -> String { String(format: "%.2f GB", Double(bytes) / 1e9) }
                let offered = rungs.map { "\($0.heldExpertsPerLayer) (\(gb($0.requiredBytes)))" }
                    .joined(separator: ", ")
                print(
                    "| \(device.name) | \(gb(ceiling)) | \(denseFits ? gb(dense.requiredBytes) : "does not fit") | "
                        + "\(offered.isEmpty ? "none" : offered) | "
                        + "\(width == 0 ? "none" : "\(width) of 256, \(gb(atCeiling.requiredBytes))") | "
                        + "\(everythingFits ? gb(everything.requiredBytes) : "no") |")
            }
            let mac512 = try XCTUnwrap(Self.devices.last).policy.withContext(positions)
            let everything = Qwen4MemoryPlan.plan(
                rung: .everything, census: census, config: config, policy: mac512, budgetBytes: 0)
            XCTAssertLessThanOrEqual(everything.requiredBytes, mac512.resolvedCeilingBytes)
            XCTAssertLessThanOrEqual(everything.pinnedBytes, mac512.resolvedResidencyCeilingBytes)
            XCTAssertEqual(widest["Mac"], 256, "the 512 GB Mac holds every expert at dense and head too")
        }
    }

    /// The presets the owner's review asked for, at a 32,768-token
    /// conversation: Balanced is three fifths of the device's ceiling,
    /// Generous the whole ceiling; each takes every expert when that rung
    /// fits whole, and otherwise the widest held width its budget funds at
    /// dense and head. A Mac's GPU ceiling is three quarters of its memory (a
    /// fixture, as in the rung table); an iPhone's and the iPad's are their
    /// process ceilings. Printed for the record.
    func testThePresetTable() throws {
        let positions = 32_768
        let gib: UInt64 = 1 << 30
        var devices: [(String, Qwen4MemoryPolicy)] = [
            ("iPhone, 8 GB", .iPhone8GB), ("iPad mini", .iPadMini),
        ]
        for memory in [16, 32, 64, 128] as [UInt64] {
            var policy = Qwen4MemoryPolicy.forMac(memoryBytes: memory * gib)
            policy.residencyCeilingBytes = memory * gib / 4 * 3
            devices.append(("Mac, \(memory) GB", policy))
        }
        for layout in ["a", "b"] {
            let census = Self.realCensus(layout)
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            print("Qwen4 \(layout.uppercased()) presets at \(positions) positions")
            for (name, device) in devices {
                var policy = device.withContext(positions)
                policy.maximumBufferBytes = .max
                if policy.residencyCeilingBytes == nil {
                    policy.residencyCeilingBytes = policy.resolvedCeilingBytes
                }
                let ceiling = policy.resolvedCeilingBytes
                func preset(_ budget: UInt64) -> Qwen4MemoryPlan? {
                    for rung in [Qwen4MemoryRung.everything, .layerDenseAndHead, .layerDense, .floor] {
                        let plan = Qwen4MemoryPlan.plan(
                            rung: rung, census: census, config: config, policy: policy,
                            budgetBytes: budget, sizesHeldExpertsByBudget: true)
                        if plan.requiredBytes <= budget,
                            rung != .everything || plan.pinnedBytes <= policy.resolvedResidencyCeilingBytes
                        {
                            return plan
                        }
                    }
                    return nil
                }
                func gb(_ bytes: UInt64) -> String { String(format: "%.2f GB", Double(bytes) / 1e9) }
                func cell(_ budget: UInt64) -> String {
                    guard let plan = preset(budget) else { return "\(gb(budget)): nothing fits" }
                    let held = plan.heldExpertsPerLayer > 0 ? ", \(plan.heldExpertsPerLayer) held" : ""
                    return "\(gb(budget)): \(plan.rung.rawValue)\(held), plan \(gb(plan.requiredBytes))"
                }
                let balanced = ceiling / 5 * 3
                if let plan = preset(ceiling), plan.rung == .layerDenseAndHead {
                    XCTAssertGreaterThanOrEqual(
                        plan.heldExpertsPerLayer, preset(balanced)?.heldExpertsPerLayer ?? 0, name)
                }
                print("| \(name) | \(gb(ceiling)) | \(cell(balanced)) | \(cell(ceiling)) |")
            }
        }
    }

    /// Resize between turns prices one layer's new slab only when changing to a
    /// different positive width, keeps `previousHeld` with 0 resize transient,
    /// and shrinks gracefully to 0 as context grows without changing zero-pool
    /// context capacity. Prints the iPhone 5.80 GB and iPad mini 11.60 GB
    /// elastic held widths across contexts for the record.
    func testElasticSizingPricedAcrossTurnsAndRealDeviceCeilings() throws {
        let census = Self.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")

        // iPhone 5.80 GB and iPad mini 11.60 GB elastic tables across context lengths.
        for (name, policy) in [
            ("iPhone 16 Pro 5.80 GB", Qwen4MemoryPolicy.iPhone8GB),
            ("iPad mini 11.60 GB", Qwen4MemoryPolicy.iPadMini),
        ] {
            var statedPolicy = policy
            statedPolicy.maximumBufferBytes = .max
            statedPolicy.residencyCeilingBytes = statedPolicy.resolvedCeilingBytes
            let ceiling = statedPolicy.resolvedCeilingBytes
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: statedPolicy,
                residencyCeilingBytes: ceiling)
            let zeroCeiling = try XCTUnwrap(
                ladder.largestContext(rung: .layerDenseAndHead, budgetBytes: ceiling))
            let at4k = try XCTUnwrap(ladder.choice(budgetBytes: ceiling, positions: 4_096))
            let at32k = try XCTUnwrap(ladder.choice(budgetBytes: ceiling, positions: 32_768))
            XCTAssertEqual(at4k.rung, .layerDenseAndHead, name)
            XCTAssertGreaterThan(at4k.heldExpertsPerLayer, 0, name)
            XCTAssertGreaterThanOrEqual(at4k.heldExpertsPerLayer, at32k.heldExpertsPerLayer, name)
            let atZeroCeiling = try XCTUnwrap(
                ladder.choice(budgetBytes: ceiling, positions: zeroCeiling))
            XCTAssertEqual(atZeroCeiling.rung, .layerDenseAndHead, name)
            let pastHead = ladder.choice(budgetBytes: ceiling, positions: zeroCeiling + 1)
            XCTAssertNotEqual(pastHead?.rung, .layerDenseAndHead, name)
            let floorZeroCeiling = try XCTUnwrap(
                ladder.largestContext(rung: .floor, budgetBytes: ceiling))
            XCTAssertNotNil(
                ladder.choice(budgetBytes: ceiling, positions: floorZeroCeiling), name)
            XCTAssertNil(
                ladder.choice(budgetBytes: ceiling, positions: floorZeroCeiling + 1),
                "\(name) longest zero-pool context at floor")

            // Exact keep-without-resize check: keeping previousHeld == W at the
            // shortest-pass minimum charges 0 resize bytes even when 1 byte less
            // forces a shrink with 1-layer resize transient.
            let minKeepBudget = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config,
                policy: statedPolicy.withContext(4_096), budgetBytes: 0,
                heldExpertsPerLayer: at4k.heldExpertsPerLayer,
                previousHeldExpertsPerLayer: at4k.heldExpertsPerLayer).requiredBytes
            let keepPlan = ladder.choice(
                budgetBytes: minKeepBudget, positions: 4_096,
                previousHeldExpertsPerLayer: at4k.heldExpertsPerLayer)
            XCTAssertEqual(keepPlan?.heldExpertsPerLayer, at4k.heldExpertsPerLayer, name)
            XCTAssertEqual(keepPlan?.heldExpertResizeBytes, 0, name)

            if at4k.heldExpertsPerLayer > census.expertsPerToken {
                let tightBudget = minKeepBudget - 1
                let shrinkPlan = try XCTUnwrap(
                    ladder.choice(
                        budgetBytes: tightBudget, positions: 4_096,
                        previousHeldExpertsPerLayer: at4k.heldExpertsPerLayer))
                XCTAssertLessThan(shrinkPlan.heldExpertsPerLayer, at4k.heldExpertsPerLayer, name)
                if shrinkPlan.heldExpertsPerLayer > 0 {
                    XCTAssertEqual(
                        shrinkPlan.heldExpertResizeBytes,
                        census.heldExpertLayerBytes(width: shrinkPlan.heldExpertsPerLayer),
                        name)
                }
            }
            print(
                "elastic \(name): 4k held=\(at4k.heldExpertsPerLayer)/256 "
                    + "(\(at4k.heldExpertBytes) B, req=\(at4k.requiredBytes) B), "
                    + "32k held=\(at32k.heldExpertsPerLayer)/256 (\(at32k.heldExpertBytes) B), "
                    + "zeroCeiling=\(zeroCeiling) pos (floorMax=\(floorZeroCeiling))")
        }

        // Elastic multi-turn Qwen4Conversation on fixture "a" shrinking width as
        // context grows and dropping to 0 without refusing until zero-pool ceiling.
        let container = try Qwen4Container(directory: try XCTUnwrap(Self.containers["a"]))
        let fixtureCensus = try Qwen4ByteCensus(manifest: container.manifest, config: container.config)
        let fixtureConfig = container.config
        let ref = try Qwen4ModelFixture.reference("a")
        let fixturePolicy = Qwen4MemoryPolicy(
            name: "fixture-elastic", transientExecutionBytes: 1, mlxCacheBytes: 0,
            maximumPositions: nil, statedPassTokens: nil, rollbackWindow: 0,
            activationBytes: 4, deviceCeilingBytes: 1 << 30, maximumBufferBytes: .max,
            residencyCeilingBytes: .max)
        let fixtureLadder = Qwen4DialLadder(
            census: fixtureCensus, config: fixtureConfig, policy: fixturePolicy,
            residencyCeilingBytes: .max)

        // Choose a budget that holds all 4 experts at short Turn 1, then feed turns
        // up to a context that drops to 0 (if within maximumPositionCount) or verify
        // elastic budget shrink down to 0 while matching unpooled outputs bit-for-bit.
        let pos1 = ref.prompt.count + ref.generated.count - 1
        let turn1Budget = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: fixtureCensus, config: fixtureConfig,
            policy: fixturePolicy.withContext(pos1), budgetBytes: 0,
            blockTokens: ref.prompt.count,
            heldExpertsPerLayer: fixtureConfig.routedExpertCount).requiredBytes
        let plan1 = try Qwen4MemoryPlan.admitted(
            rung: .layerDenseAndHead, census: fixtureCensus, config: fixtureConfig,
            policy: fixturePolicy.withContext(pos1), budgetBytes: turn1Budget,
            blockTokens: ref.prompt.count, sizesHeldExpertsByBudget: true)
        XCTAssertEqual(plan1.heldExpertsPerLayer, fixtureConfig.routedExpertCount)

        let fixtureStops = [1_023, 1_022]
        var unpooledOpts = Qwen4ModelOptions()
        unpooledOpts.activationDType = .float32
        unpooledOpts.rowDequantization = .float32
        unpooledOpts.residency = .layerDenseAndHead
        unpooledOpts.heldExpertsPerLayer = 0
        let unpooledModel = try Qwen4Model(container: container, options: unpooledOpts)
        let unpooledConv = try Qwen4Conversation(
            model: unpooledModel, passTokens: nil, stopTokenIDs: fixtureStops)
        let unpooledT1 = try unpooledConv.respond(to: ref.prompt, maxNewTokens: ref.generated.count)
        let continuation2 = [17, 401, 9]
        let unpooledT2 = try unpooledConv.respond(to: continuation2, maxNewTokens: 3)
        let continuation3 = [21, 55, 11]
        let unpooledT3 = try unpooledConv.respond(to: continuation3, maxNewTokens: 3)

        var elasticOpts = unpooledOpts
        elasticOpts.heldExpertsPerLayer = plan1.heldExpertsPerLayer
        let elasticModel = try Qwen4Model(container: container, options: elasticOpts)
        let elasticConv = try Qwen4Conversation(
            model: elasticModel, passTokens: plan1.passTokens, stopTokenIDs: fixtureStops)
        let t1 = try elasticConv.respond(
            to: ref.prompt, maxNewTokens: ref.generated.count,
            passTokens: plan1.passTokens, heldExpertsPerLayer: plan1.heldExpertsPerLayer)
        XCTAssertEqual(t1.heldExpertsPerLayer, fixtureConfig.routedExpertCount)
        XCTAssertEqual(t1.generatedTokenIDs, unpooledT1.generatedTokenIDs)

        // Turn 2: shrink to minimum positive width (2), e.g. under a smaller turn budget.
        let pos2 = elasticConv.positions(afterTurnOf: continuation2, maxNewTokens: 3)
        let block2 = elasticConv.fedTokenIDs(for: continuation2).count
        let tightFor2 = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: fixtureCensus, config: fixtureConfig,
            policy: fixturePolicy.withContext(pos2), budgetBytes: 0, blockTokens: block2,
            heldExpertsPerLayer: fixtureConfig.expertsPerToken,
            previousHeldExpertsPerLayer: t1.heldExpertsPerLayer).requiredBytes
        let plan2 = try Qwen4MemoryPlan.admitted(
            rung: .layerDenseAndHead, census: fixtureCensus, config: fixtureConfig,
            policy: fixturePolicy.withContext(pos2), budgetBytes: tightFor2,
            blockTokens: block2, sizesHeldExpertsByBudget: true,
            previousHeldExpertsPerLayer: t1.heldExpertsPerLayer)
        XCTAssertEqual(plan2.heldExpertsPerLayer, fixtureConfig.expertsPerToken)
        let t2 = try elasticConv.respond(
            to: continuation2, maxNewTokens: 3, passTokens: plan2.passTokens,
            heldExpertsPerLayer: plan2.heldExpertsPerLayer)
        XCTAssertEqual(t2.heldExpertsPerLayer, fixtureConfig.expertsPerToken)
        XCTAssertEqual(t2.generatedTokenIDs, unpooledT2.generatedTokenIDs)

        // Turn 3: budget equal to zero-pool floor admits turn cleanly at held = 0;
        // 1 byte below the zero-pool floor is refused.
        let pos3 = elasticConv.positions(afterTurnOf: continuation3, maxNewTokens: 3)
        let block3 = elasticConv.fedTokenIDs(for: continuation3).count
        let zeroFloor = fixtureLadder.plan(
            .layerDenseAndHead, positions: pos3, blockTokens: block3).requiredBytes
        let plan3 = try Qwen4MemoryPlan.admitted(
            rung: .layerDenseAndHead, census: fixtureCensus, config: fixtureConfig,
            policy: fixturePolicy.withContext(pos3), budgetBytes: zeroFloor,
            blockTokens: block3, sizesHeldExpertsByBudget: true,
            previousHeldExpertsPerLayer: t2.heldExpertsPerLayer)
        XCTAssertEqual(plan3.rung, .layerDenseAndHead)
        XCTAssertEqual(plan3.heldExpertsPerLayer, 0)
        XCTAssertThrowsError(
            try Qwen4MemoryPlan.admitted(
                rung: .layerDenseAndHead, census: fixtureCensus, config: fixtureConfig,
                policy: fixturePolicy.withContext(pos3), budgetBytes: zeroFloor - 1,
                blockTokens: block3, sizesHeldExpertsByBudget: true,
                previousHeldExpertsPerLayer: t2.heldExpertsPerLayer))
        let t3 = try elasticConv.respond(
            to: continuation3, maxNewTokens: 3, passTokens: plan3.passTokens,
            heldExpertsPerLayer: plan3.heldExpertsPerLayer)
        XCTAssertEqual(t3.heldExpertsPerLayer, 0)
        XCTAssertEqual(t3.generatedTokenIDs, unpooledT3.generatedTokenIDs)
    }
}

import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The plan with clean read-only file mappings of the resident weights
/// (``Qwen4ByteCensus/cleanMapping``): what is mapped leaves the stated
/// footprint and goes to the held pool on internal storage, every pinned
/// byte is priced elsewhere, no budget and no GPU ceiling is passed, and
/// what the owner's phone and iPad get.
final class Qwen4CleanMappingPlanTests: XCTestCase {
    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("clean-mapping-plan")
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

    /// A's clean mapping at `layer-dense-and-head`: 2,291,466,240 B of the
    /// 2,351,791,360 B pinned, as the plan and the model of the M1 Max's run
    /// 48911816955 (470c0c75, the v2 container `a1207`) both recorded it
    /// (docs/experiments/2026-12-12-qwen4-mmap-pool.md). The head's 485
    /// tiles are whole pages in all three parts (packed at 16,384 B into the
    /// tile, scales at 802,816 B, biases at 835,584 B), so all 413,204,480 B
    /// of it map; the rest is the dense weights and the final mixer, stated
    /// here as one figure.
    static let aMapping = Qwen4CleanMappingCensus(
        layerDenseBytes: 2_291_466_240 - 413_204_480, finalMixerBytes: 0, headBytes: 413_204_480,
        mtpDenseBytes: 0)

    /// A's mapping before the head and the merged projections were stitched
    /// (Route 2A, `docs/experiments/2026-12-11-qwen4-route2a-ios-storage-and-vm.md`):
    /// 808,714,240 B of whole tensors, dense weights and the final mixer.
    static let route2AMappedBytes: UInt64 = 808_714_240

    static func census(_ mapping: Qwen4CleanMappingCensus) -> Qwen4ByteCensus {
        var census = Qwen4HeldExpertPlanTests.realCensus("a")
        census.cleanMapping = mapping
        return census
    }

    private func fixture(_ layout: String, confirmed: Bool) throws -> Qwen4Container {
        let url = try XCTUnwrap(Self.containers[layout])
        if confirmed { return try Qwen4Container(directory: url) }
        return try Qwen4Container(
            config: try Data(contentsOf: url.appendingPathComponent("config.json")),
            manifest: try Data(contentsOf: url.appendingPathComponent("manifest.json")),
            fileAccess: .filesystem, referencePrefix: url.standardizedFileURL.path + "/")
    }

    /// On internal storage the census is the model's mapping census and a
    /// plan pins the same bytes but requires the mapped ones fewer; on
    /// storage not confirmed internal, or with the mapping off, it maps
    /// nothing and every pinned byte is priced, as before.
    func testMappedBytesLeaveTheFootprintOnlyOnInternalStorage() throws {
        for layout in ["a", "b"] {
            let onInternal = try fixture(layout, confirmed: true)
            XCTAssertTrue(onInternal.isOnInternalNonRemovableStorage)
            let mapped = try Qwen4ByteCensus(container: onInternal)
            XCTAssertEqual(mapped.cleanMapping, try Qwen4Model.cleanMappingCensus(container: onInternal))
            XCTAssertGreaterThan(mapped.cleanMapping.headBytes, 0)
            let off = try Qwen4ByteCensus(container: onInternal, mapsCleanFiles: false)
            let external = try Qwen4ByteCensus(container: try fixture(layout, confirmed: false))
            let manifestOnly = try Qwen4ByteCensus(
                manifest: onInternal.manifest, config: onInternal.config)
            XCTAssertEqual(off, manifestOnly)
            XCTAssertEqual(external, manifestOnly)
            XCTAssertEqual(external.cleanMapping, .none)

            let policy = Qwen4MemoryPolicy(
                name: "fixture", transientExecutionBytes: 1, mlxCacheBytes: 0,
                maximumPositions: 64, rollbackWindow: 0, residencyCeilingBytes: .max)
            for rung in Qwen4MemoryRung.allCases {
                let full = Qwen4MemoryPlan.plan(
                    rung: rung, census: external, config: onInternal.config, policy: policy,
                    budgetBytes: 0)
                let less = Qwen4MemoryPlan.plan(
                    rung: rung, census: mapped, config: onInternal.config, policy: policy,
                    budgetBytes: 0)
                XCTAssertEqual(full.mappedResidentBytes, 0, "\(layout) \(rung)")
                XCTAssertEqual(less.pinnedBytes, full.pinnedBytes, "\(layout) \(rung)")
                let expected = mapped.mappedBytes(
                    pinsDense: rung != .floor,
                    pinsHead: rung == .layerDenseAndHead || rung == .mtpDense || rung == .everything)
                XCTAssertEqual(less.mappedResidentBytes, expected, "\(layout) \(rung)")
                XCTAssertEqual(
                    less.requiredBytes, full.requiredBytes - expected, "\(layout) \(rung)")
            }
        }
    }

    /// At a budget that bounds the held pool, what is mapped buys experts:
    /// the width grows by the slots the mapped bytes pay for, and the plan
    /// still requires no more than the budget.
    func testWhatIsMappedGoesToTheHeldPool() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        var policy = Qwen4MemoryPolicy.iPhone8GB.withContext(30 + 4_096 - 1)
        policy.maximumBufferBytes = .max
        policy.residencyCeilingBytes = .max
        let budget: UInt64 = 4_700_000_000
        func width(_ census: Qwen4ByteCensus) -> Qwen4MemoryPlan {
            Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config, policy: policy,
                budgetBytes: budget, sizesHeldExpertsByBudget: true)
        }
        let none = width(Self.census(.none))
        let route2A = width(
            Self.census(Qwen4CleanMappingCensus(layerDenseBytes: Self.route2AMappedBytes)))
        let all = width(Self.census(Self.aMapping))
        XCTAssertEqual(none.heldWidthChoice?.bound, .budget)
        XCTAssertGreaterThan(route2A.heldExpertsPerLayer, none.heldExpertsPerLayer)
        XCTAssertGreaterThan(all.heldExpertsPerLayer, route2A.heldExpertsPerLayer)
        let slot = Qwen4HeldExpertPlanTests.realCensus("a").heldExpertBytes(width: 1)
        for plan in [none, route2A, all] {
            XCTAssertLessThanOrEqual(plan.requiredBytes, budget)
            // One more a layer would not fit: the mapped bytes went to the pool.
            XCTAssertGreaterThan(plan.requiredBytes + slot, budget)
        }
        print(
            "Qwen4 A held at \(budget) B, budget-bound: \(none.heldExpertsPerLayer) a layer with "
                + "nothing mapped, \(route2A.heldExpertsPerLayer) with Route 2A's "
                + "\(Self.route2AMappedBytes) B, \(all.heldExpertsPerLayer) with "
                + "\(all.mappedResidentBytes) B")
    }

    /// Over every budget from the floor's to the device's ceiling, on every
    /// device shape, no plan requires more than its budget, none holds more
    /// on the GPU, mapped bytes included, than the GPU's ceiling, and a
    /// width the margin set is priced, at the chat it was chosen for and
    /// with the mapped bytes resident (the rule's default), under the rule's
    /// ceiling.
    func testNoPlanPassesItsBudgetOrTheGPUCeiling() throws {
        let census = Self.census(Self.aMapping)
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 30 + 4_096 - 1
        for shape in Qwen4HeldExpertRuleTests.shapes {
            let rule = Qwen4HeldExpertRule(
                device: shape.device, entryFootprintBytes: Qwen4HeldExpertRuleTests.entry)
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: shape.policy,
                residencyCeilingBytes: shape.policy.residencyCeilingBytes, heldExpertRule: rule)
            let ceiling = shape.policy.resolvedCeilingBytes
            let gpu = try XCTUnwrap(shape.policy.residencyCeilingBytes)
            for step in 1...40 {
                let budget = ceiling / 40 * UInt64(step)
                guard let plan = ladder.choice(budgetBytes: budget, positions: positions) else {
                    continue
                }
                XCTAssertLessThanOrEqual(plan.requiredBytes, budget, "\(shape.name) \(budget)")
                if plan.heldExpertsPerLayer > 0 {
                    XCTAssertLessThanOrEqual(
                        plan.requiredBytes + plan.mappedResidentBytes, gpu,
                        "\(shape.name) \(budget)")
                    if plan.heldWidthChoice?.bound == .margin {
                        let priced = Qwen4MemoryPlan.plan(
                            rung: .layerDenseAndHead, census: census, config: config,
                            policy: shape.policy.withContext(positions), budgetBytes: 0,
                            heldExpertsPerLayer: plan.heldExpertsPerLayer)
                        XCTAssertLessThanOrEqual(
                            priced.requiredBytes, rule.ceilingBytes,
                            "\(shape.name) \(budget): Jetsam dirty margin")
                        XCTAssertLessThanOrEqual(
                            priced.requiredBytes + priced.mappedResidentBytes,
                            rule.physicalCeilingBytes,
                            "\(shape.name) \(budget): physical RAM margin, mapped bytes resident")
                    }
                }
            }
        }
    }

    /// The GPU ceiling at which a plan of the device's terms has `width` as
    /// its device width: the least residency ceiling that holds it. The
    /// records give the device width and not the ceiling (the phone's 33 of
    /// 2026-12-10, the iPad mini's 74 of 2026-12-09, each with nothing
    /// mapped); any ceiling from this one to the next width's gives the same
    /// widths.
    static func ceiling(
        holding width: Int, shape: Qwen4HeldExpertRuleTests.Shape, config: Qwen4Config,
        positions: Int, entry: UInt64
    ) -> UInt64 {
        func deviceWidth(_ ceiling: UInt64) -> Int {
            var policy = shape.policy
            policy.residencyCeilingBytes = ceiling
            let ladder = Qwen4DialLadder(
                census: census(.none), config: config, policy: policy,
                residencyCeilingBytes: ceiling,
                heldExpertRule: Qwen4HeldExpertRule(device: shape.device, entryFootprintBytes: entry))
            return ladder.choice(budgetBytes: shape.policy.resolvedCeilingBytes, positions: positions)?
                .heldWidthChoice?.deviceWidth ?? 0
        }
        var low: UInt64 = 0
        var high = shape.policy.resolvedCeilingBytes * 2
        while high - low > 1 {
            let middle = low + (high - low) / 2
            if deviceWidth(middle) >= width { high = middle } else { low = middle }
        }
        return high
    }

    /// The owner's 8 GB iPhone and iPad mini on their stated terms: the
    /// rule's entry (the phone's 96 MB; the iPad's 167 MB of its run), a new
    /// chat's 4,096 positions, and each device's GPU ceiling as its record
    /// shows it (``ceiling(holding:shape:config:positions:entry:)``: the
    /// phone's device width 33, the iPad's 74). The width at each preset with
    /// nothing mapped, Route 2A's whole tensors and everything the census
    /// maps, with the resident weights locked (the iOS default), so mapped
    /// bytes stay resident and the margin counts them, and unlocked.
    ///
    /// Locked, mapping frees the footprint but not the phone's physical
    /// memory: the margin holds the phone at the 19 it held before. Only
    /// the Balanced budget, which funded no pool, gains (the footprint the
    /// mapping freed buys experts up to the margin). Unlocked, the margin
    /// leaves out the mapped pages, the system's to drop, and the phone's
    /// GPU ceiling binds at 33, which counts every mapped byte. The iPad mini
    /// is held at 74 by its GPU, mapped or not; its Balanced rises to it.
    func testTheWidthsOnThePhoneAndTheIPadMini() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 30 + 4_096 - 1
        let shapes = Qwen4HeldExpertRuleTests.shapes
        let terms: [(shape: Qwen4HeldExpertRuleTests.Shape, entry: UInt64, deviceWidth: Int)] = [
            (shapes[0], Qwen4HeldExpertRuleTests.entry, 33),
            (shapes[1], 166_873_504, 74),
        ]
        let mappings: [(String, Qwen4CleanMappingCensus)] = [
            ("none", .none),
            ("route 2A", Qwen4CleanMappingCensus(layerDenseBytes: Self.route2AMappedBytes)),
            ("all", Self.aMapping),
        ]
        var lines = [String]()
        var widths = [String: Int]()
        var bounds = [String: Qwen4HeldWidthChoice.Bound]()
        for (shape, entry, deviceWidth) in terms {
            let gpu = Self.ceiling(
                holding: deviceWidth, shape: shape, config: config, positions: positions,
                entry: entry)
            var policy = shape.policy
            policy.residencyCeilingBytes = gpu
            lines.append("\(shape.name): GPU ceiling \(gpu) B holds \(deviceWidth) with nothing mapped")
            let ceiling = shape.policy.resolvedCeilingBytes
            for locked in [true, false] {
                for (preset, budget) in [("Balanced", ceiling / 5 * 3), ("Maximum", ceiling)] {
                    var cells = [String]()
                    for (name, mapping) in mappings {
                        let rule = Qwen4HeldExpertRule(
                            device: shape.device, entryFootprintBytes: entry,
                            mappedBytesStayResident: locked)
                        let ladder = Qwen4DialLadder(
                            census: Self.census(mapping), config: config, policy: policy,
                            residencyCeilingBytes: gpu, heldExpertRule: rule)
                        let plan = try XCTUnwrap(ladder.choice(budgetBytes: budget, positions: positions))
                        let key = "\(shape.name) \(locked ? "locked" : "unlocked") \(preset) \(name)"
                        XCTAssertEqual(plan.rung, .layerDenseAndHead, key)
                        XCTAssertLessThanOrEqual(plan.requiredBytes, budget, key)
                        let choice = try XCTUnwrap(plan.heldWidthChoice, key)
                        widths[key] = plan.heldExpertsPerLayer
                        bounds[key] = choice.bound
                        XCTAssertLessThanOrEqual(plan.heldExpertsPerLayer, choice.deviceWidth, key)
                        if plan.heldExpertsPerLayer > 0 {
                            // Both separated margins hold: dirty footprint under Jetsam's
                            // 3/4 ceiling, and dirty + locked clean-mapped under physical
                            // RAM's 3/4 ceiling.
                            let priced = Qwen4MemoryPlan.plan(
                                rung: .layerDenseAndHead, census: Self.census(mapping), config: config,
                                policy: policy.withContext(positions), budgetBytes: 0,
                                heldExpertsPerLayer: plan.heldExpertsPerLayer)
                            XCTAssertLessThanOrEqual(
                                priced.requiredBytes, rule.ceilingBytes, "\(key): Jetsam dirty margin")
                            XCTAssertLessThanOrEqual(
                                priced.requiredBytes + (locked ? priced.mappedResidentBytes : 0),
                                rule.physicalCeilingBytes, "\(key): physical RAM margin")
                        }
                        cells.append(
                            "\(name) \(plan.heldExpertsPerLayer) (\(choice.bound.rawValue); budget "
                                + "\(choice.budgetWidth), margin \(choice.marginWidth ?? -1), device "
                                + "\(choice.deviceWidth))")
                    }
                    lines.append(
                        "\(shape.name) \(locked ? "locked" : "unlocked") \(preset) \(budget) B: "
                            + cells.joined(separator: ", "))
                }
            }
        }
        print("Qwen4 A held width by the rule\n" + lines.joined(separator: "\n"))
        // Nothing mapped: the records and the rule's table (design section
        // 19.7), the iPad's Maximum at the 74 its GPU held its run to.
        XCTAssertEqual(widths["iPhone 8 GB locked Maximum none"], 19)
        XCTAssertEqual(bounds["iPhone 8 GB locked Maximum none"], .margin)
        XCTAssertEqual(widths["iPhone 8 GB locked Balanced none"], 0)
        XCTAssertEqual(widths["iPad mini 12 GB locked Balanced none"], 51)
        XCTAssertEqual(widths["iPad mini 12 GB locked Maximum none"], 74)
        XCTAssertEqual(bounds["iPad mini 12 GB locked Maximum none"], .device)
        // Locked with clean mapping: clean pages sit outside Jetsam (`dirty <= 4.74 GB`)
        // and count against physical RAM (`dirty + mapped <= 5.92 GB`), so the GPU ceiling
        // (33, `5.67 GB`) binds cleanly when all dense+head weights map clean, and Route 2A's
        // partial mapping lifts Maximum from 19 to 31 (still within Jetsam dirty ceiling).
        XCTAssertEqual(widths["iPhone 8 GB locked Maximum route 2A"], 31)
        XCTAssertEqual(widths["iPhone 8 GB locked Maximum all"], 33)
        XCTAssertEqual(bounds["iPhone 8 GB locked Maximum all"], .device)
        // Balanced (3.48 GB), whose budget funded none unmapped, now fills up to the GPU ceiling.
        XCTAssertEqual(widths["iPhone 8 GB locked Balanced all"], 33)
        XCTAssertEqual(bounds["iPhone 8 GB locked Balanced all"], .device)
        // Unlocked (the margin as it stood before it counted mapped bytes),
        // the phone's GPU ceiling binds, at its record's 33.
        XCTAssertEqual(widths["iPhone 8 GB unlocked Maximum route 2A"], 31)
        XCTAssertEqual(widths["iPhone 8 GB unlocked Maximum all"], 33)
        XCTAssertEqual(bounds["iPhone 8 GB unlocked Maximum all"], .device)
        // The iPad mini: its GPU, mapped or not, locked or not.
        for key in [
            "locked Maximum route 2A", "locked Maximum all", "unlocked Maximum all",
        ] {
            XCTAssertEqual(widths["iPad mini 12 GB \(key)"], 74, key)
        }
        // Its Balanced budget gains up to that ceiling.
        XCTAssertEqual(widths["iPad mini 12 GB locked Balanced route 2A"], 62)
        XCTAssertEqual(widths["iPad mini 12 GB locked Balanced all"], 74)
    }

    /// A model that mapped fewer bytes than its plan left out of the budget
    /// pays for them out of the held pool, or is refused.
    func testAShortMappingIsPaidForOutOfTheHeldPool() throws {
        let census = Self.census(Self.aMapping)
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        var policy = Qwen4MemoryPolicy.iPhone8GB.withContext(30 + 4_096 - 1)
        policy.maximumBufferBytes = .max
        policy.residencyCeilingBytes = .max
        let budget: UInt64 = 4_700_000_000
        let plan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config, policy: policy,
            budgetBytes: budget, sizesHeldExpertsByBudget: true)
        XCTAssertGreaterThan(plan.heldExpertsPerLayer, config.expertsPerToken)
        func covered(_ shortfall: UInt64, mtp: UInt64 = 0, budget: UInt64 = budget) -> Int? {
            Qwen4RunEngine.heldWidthCoveringMappingShortfall(
                plan: plan, mtpBytes: mtp, census: census, budgetBytes: budget,
                shortfallBytes: shortfall)
        }
        // Room beside the plan: the width stays.
        XCTAssertEqual(covered(budget - plan.requiredBytes), plan.heldExpertsPerLayer)
        // Every byte over the budget comes out of the pool, and no more.
        let slot = census.heldExpertBytes(width: plan.heldExpertsPerLayer)
            - census.heldExpertBytes(width: plan.heldExpertsPerLayer - 1)
        let over = budget - plan.requiredBytes + 1
        XCTAssertEqual(covered(over), plan.heldExpertsPerLayer - 1)
        XCTAssertEqual(covered(over + slot), plan.heldExpertsPerLayer - 2)
        let shortfall = Self.aMapping.headBytes
        let narrowed = try XCTUnwrap(covered(shortfall))
        XCTAssertLessThanOrEqual(
            plan.requiredBytes + shortfall + census.heldExpertBytes(width: narrowed)
                - census.heldExpertBytes(width: plan.heldExpertsPerLayer), budget)
        XCTAssertGreaterThan(
            plan.requiredBytes + shortfall + census.heldExpertBytes(width: narrowed + 1)
                - census.heldExpertBytes(width: plan.heldExpertsPerLayer), budget)
        // More than the pool can give: refused.
        XCTAssertNil(covered(census.heldExpertBytes(width: plan.heldExpertsPerLayer) + budget))
    }
}

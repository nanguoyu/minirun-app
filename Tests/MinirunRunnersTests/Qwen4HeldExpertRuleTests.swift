import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// How much of a device Qwen4's held experts may take
/// (``Qwen4HeldExpertRule``): its terms from the device, the width it lets a
/// plan hold on every device shape, the evidence it was chosen from, and
/// what it leaves alone (the rung, the refusal, the longest chat).
final class Qwen4HeldExpertRuleTests: XCTestCase {
    private static let gib: UInt64 = 1 << 30

    /// A device shape: its memory, its process limit, the policy its plans are
    /// priced at, and a GPU residency ceiling (an iOS device's is its process
    /// ceiling here, a Mac's three quarters of its memory, as the rung table
    /// states them).
    struct Shape {
        let name: String
        let device: Qwen4HeldExpertRule.Device
        let policy: Qwen4MemoryPolicy
    }

    /// The owner's 8 GB iPhone 16 Pro and 12 GB iPad mini as their records
    /// state them, a 16 GB iPhone that does not exist yet (its limit assumed
    /// at the 8 GB phone's share, 12 GiB), and Macs.
    static var shapes: [Shape] {
        func iOS(_ name: String, memory: UInt64, limit: UInt64) -> Shape {
            var policy = Qwen4MemoryPolicy.forIOS(processLimitBytes: limit, name: name)
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = policy.resolvedCeilingBytes
            return Shape(
                name: name,
                device: .init(physicalMemoryBytes: memory, processLimitBytes: limit),
                policy: policy)
        }
        var shapes = [
            iOS("iPhone 8 GB", memory: 8_016_297_984, limit: 6 * gib),
            iOS("iPad mini 12 GB", memory: 12_380_000_000, limit: 12 * gib),
            iOS("iPhone 16 GB", memory: 2 * 8_016_297_984, limit: 12 * gib),
        ]
        for memory in [16, 32, 64, 128, 512] as [UInt64] {
            var policy = Qwen4MemoryPolicy.forMac(memoryBytes: memory * gib)
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = memory * gib / 4 * 3
            shapes.append(
                Shape(
                    name: "Mac \(memory) GB",
                    device: .init(physicalMemoryBytes: memory * gib, processLimitBytes: nil),
                    policy: policy))
        }
        return shapes
    }

    /// The records' entry footprint on the phone (99aad4eb, 96 MB).
    static let entry: UInt64 = 96_290_872

    // MARK: - The terms

    /// The device's memory is its limit, never above physical memory; the
    /// margin is a quarter of that; the ceiling is what is left of it after
    /// the entry and the margin, never below zero. On the 8 GB iPhone the
    /// margin is 1.61 GB, the "about 1.6 GB" the width-20 run left
    /// (`docs/experiments/2026-12-08-iphone-held-width-and-mtp.md`). The
    /// record names the memory the margin is a share of, and the share.
    func testTheTermsComeFromTheDevice() {
        let phone = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984, processLimitBytes: 6_442_450_944,
            entryFootprintBytes: Self.entry)
        XCTAssertEqual(phone.marginBytes, 1_610_612_736)
        XCTAssertEqual(phone.deviceBytes, 6_442_450_944)
        XCTAssertEqual(phone.ceilingBytes, 6_442_450_944 - Self.entry - 1_610_612_736)
        let record = Qwen4HeldWidthChoice(
            budgetWidth: 0, marginWidth: 0, deviceWidth: 0, statedWidth: nil, width: 0,
            bound: .none, rule: phone
        ).record
        XCTAssertEqual(record.deviceMemoryBytes, 6_442_450_944)
        XCTAssertEqual(record.marginDivisor, 4)
        XCTAssertEqual(record.marginBytes, 1_610_612_736)

        // The iPad's limit stands above its memory: memory is the term.
        let iPad = Qwen4HeldExpertRule(
            physicalMemoryBytes: 12_380_000_000, processLimitBytes: 12 * Self.gib,
            entryFootprintBytes: 115_000_000)
        XCTAssertEqual(iPad.deviceBytes, 12_380_000_000)
        XCTAssertEqual(iPad.ceilingBytes, 12_380_000_000 - 115_000_000 - 3_095_000_000)

        // A Mac enforces no limit: its memory.
        let mac = Qwen4HeldExpertRule(
            physicalMemoryBytes: 64 * Self.gib, processLimitBytes: nil, entryFootprintBytes: 0)
        XCTAssertEqual(mac.deviceBytes, 64 * Self.gib)
        XCTAssertEqual(mac.ceilingBytes, 48 * Self.gib)

        // A process already holding most of the device leaves nothing.
        let full = Qwen4HeldExpertRule(
            physicalMemoryBytes: 8_016_297_984, processLimitBytes: 6_442_450_944,
            entryFootprintBytes: 5_000_000_000)
        XCTAssertEqual(full.ceilingBytes, 0)
        XCTAssertEqual(
            Qwen4HeldExpertRule(
                physicalMemoryBytes: 4, processLimitBytes: nil, entryFootprintBytes: .max
            ).ceilingBytes, 0)
    }

    /// Where the system enforces no limit (a Mac) or one above physical
    /// memory (the iPad mini), the device's memory is physical memory, so
    /// the margin is the quarter of physical memory it was before and every
    /// width is what it was. Only a device whose limit stands below its
    /// memory (an iPhone) keeps less.
    func testNothingMovesOnAMacOrTheIPadMini() {
        for shape in Self.shapes {
            let rule = Qwen4HeldExpertRule(device: shape.device, entryFootprintBytes: Self.entry)
            let before = shape.device.physicalMemoryBytes / 4
            if shape.device.processLimitBytes.map({ $0 >= shape.device.physicalMemoryBytes })
                ?? true
            {
                XCTAssertEqual(rule.marginBytes, before, shape.name)
            } else {
                XCTAssertLessThan(rule.marginBytes, before, shape.name)
                XCTAssertEqual(rule.marginBytes, shape.device.processLimitBytes! / 4, shape.name)
            }
        }
        // The iPad mini's run of 2026-12-09 (`docs/experiments/2026-12-09-qwen4-ipad-run.md`):
        // its record's margin, from its own terms.
        let iPad = Qwen4HeldExpertRule(
            physicalMemoryBytes: 12_380_192_768, processLimitBytes: 12_884_901_888,
            entryFootprintBytes: 166_873_504)
        XCTAssertEqual(iPad.marginBytes, 3_095_048_192)
        XCTAssertEqual(iPad.ceilingBytes, 9_118_271_072)
    }

    /// No path holds more than the plan's budget: on every device shape, at
    /// every preset, for a new chat and a long one, with the rule's width or
    /// any width set by hand, the plan requires at most the budget.
    func testNoWidthHoldsMoreThanTheBudget() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        for shape in Self.shapes {
            let rule = Qwen4HeldExpertRule(device: shape.device, entryFootprintBytes: Self.entry)
            let ceiling = shape.policy.resolvedCeilingBytes
            for byHand in [nil, 8, 20, 33, 128] as [Int?] {
                let ladder = Qwen4DialLadder(
                    census: census, config: config, policy: shape.policy,
                    residencyCeilingBytes: shape.policy.residencyCeilingBytes,
                    heldExpertRule: rule, heldExpertsByHand: byHand)
                for budget in [ceiling / 5 * 3, ceiling / 4 * 3, ceiling] {
                    for positions in [30 + 4_096 - 1, 32_768] {
                        guard let plan = ladder.choice(budgetBytes: budget, positions: positions)
                        else { continue }
                        XCTAssertLessThanOrEqual(
                            plan.requiredBytes, budget,
                            "\(shape.name) \(budget) \(positions) \(String(describing: byHand))")
                    }
                }
            }
        }
    }

    // MARK: - The evidence it was chosen from

    /// The rule allows what ran well and not what ran badly, in the plan's
    /// own terms at the records' turn (30 prompt ids, 4,096 asked for): on
    /// the phone, at the 5.80 GB of the record's section 3 with the pool
    /// locked, it forbids 24 a layer (0.313 s) and 33 (0.40 to 0.43 s; 3.28 s
    /// unlocked) and allows 19, one under the 20 that ran fastest (0.293 s);
    /// on the iPad it allows the 74 the iPad ran fastest with.
    func testTheRuleAllowsWhatRanWellAndNotWhatRanBadly() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 30 + 4_096 - 1
        let shapes = Self.shapes
        func required(_ shape: Shape, width: Int) -> UInt64 {
            Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config,
                policy: shape.policy.withContext(positions), budgetBytes: 0, blockTokens: 30,
                heldExpertsPerLayer: width
            ).requiredBytes
        }
        let phone = shapes[0]
        let phoneRule = Qwen4HeldExpertRule(device: phone.device, entryFootprintBytes: Self.entry)
        XCTAssertGreaterThan(required(phone, width: 33), phoneRule.ceilingBytes)
        XCTAssertGreaterThan(required(phone, width: 24), phoneRule.ceilingBytes)
        XCTAssertGreaterThan(required(phone, width: 20), phoneRule.ceilingBytes)
        XCTAssertLessThanOrEqual(required(phone, width: 19), phoneRule.ceilingBytes)
        // 20 a layer is the plan's 4.75 GB, and 18.8 MB over the ceiling
        // (+8.3 MB from honest sparse-gather `2*e + 4` K/V operand pricing at
        // 4,125 positions; 19 remains admitted and 20 remains refused).
        XCTAssertEqual(required(phone, width: 20), 4_754_313_648)
        XCTAssertEqual(required(phone, width: 20) - phoneRule.ceilingBytes, 18_766_312)
        print(
            "Qwen4 A rule on the phone: ceiling \(phoneRule.ceilingBytes) B; 16 a layer "
                + "\(required(phone, width: 16)) B, 33 a layer \(required(phone, width: 33)) B")

        let iPad = shapes[1]
        let iPadRule = Qwen4HeldExpertRule(device: iPad.device, entryFootprintBytes: 115_000_000)
        XCTAssertLessThanOrEqual(required(iPad, width: 74), iPadRule.ceilingBytes)
    }

    // MARK: - Every device shape

    /// At each device's Balanced and Maximum budgets, for the records' turn
    /// and for a 32,768-position chat: the width is the least the budget,
    /// the margin and the device allow, the bound named is the one that set
    /// it, a margin-bound width is the widest whose plan fits the rule's
    /// ceiling, and a device with more memory never holds fewer. Without
    /// the rule the rung and the refusal are the same, and the longest chat
    /// does not depend on it. Printed for the record.
    func testTheWidthOnEveryDeviceShape() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        var previousMaximum = [String: Int]()
        for positions in [30 + 4_096 - 1, 32_768] {
            print("Qwen4 A held width by rule at \(positions) positions")
            for shape in Self.shapes {
                let rule = Qwen4HeldExpertRule(device: shape.device, entryFootprintBytes: Self.entry)
                let ceiling = shape.policy.resolvedCeilingBytes
                let ruled = Qwen4DialLadder(
                    census: census, config: config, policy: shape.policy,
                    residencyCeilingBytes: shape.policy.residencyCeilingBytes,
                    heldExpertRule: rule)
                let unruled = Qwen4DialLadder(
                    census: census, config: config, policy: shape.policy,
                    residencyCeilingBytes: shape.policy.residencyCeilingBytes)
                var cells = [String]()
                for (preset, budget) in [("Balanced", ceiling / 5 * 3), ("Maximum", ceiling)] {
                    let withRule = ruled.choice(budgetBytes: budget, positions: positions)
                    let without = unruled.choice(budgetBytes: budget, positions: positions)
                    XCTAssertEqual(withRule?.rung, without?.rung, "\(shape.name) \(preset)")
                    XCTAssertEqual(withRule == nil, without == nil, "\(shape.name) \(preset)")
                    guard let plan = withRule else {
                        cells.append("\(preset): refused")
                        continue
                    }
                    guard plan.rung == .layerDenseAndHead else {
                        cells.append("\(preset): \(plan.rung.rawValue)")
                        continue
                    }
                    let choice = try XCTUnwrap(plan.heldWidthChoice, shape.name)
                    let name = "\(shape.name) \(preset) \(positions)"
                    XCTAssertEqual(plan.heldExpertsPerLayer, choice.width, name)
                    XCTAssertEqual(
                        choice.width, min(choice.budgetWidth, choice.marginWidth ?? .max), name)
                    XCTAssertLessThanOrEqual(choice.budgetWidth, choice.deviceWidth, name)
                    XCTAssertLessThanOrEqual(
                        plan.heldExpertsPerLayer, without?.heldExpertsPerLayer ?? 0, name)
                    XCTAssertEqual(
                        without?.heldExpertsPerLayer, choice.budgetWidth, "\(name): the budget's width")
                    switch choice.bound {
                    case .margin:
                        XCTAssertLessThan(choice.width, choice.budgetWidth, name)
                        func price(_ width: Int) -> UInt64 {
                            Qwen4MemoryPlan.plan(
                                rung: .layerDenseAndHead, census: census, config: config,
                                policy: shape.policy.withContext(positions), budgetBytes: 0,
                                heldExpertsPerLayer: width
                            ).requiredBytes
                        }
                        if choice.width > 0 {
                            XCTAssertLessThanOrEqual(price(choice.width), rule.ceilingBytes, name)
                        }
                        // One more (one token's experts when none) does not fit.
                        XCTAssertGreaterThan(price(choice.width + 1), rule.ceilingBytes, name)
                    case .budget:
                        XCTAssertLessThan(choice.budgetWidth, choice.deviceWidth, name)
                        XCTAssertLessThanOrEqual(choice.budgetWidth, choice.marginWidth ?? .max, name)
                    case .device:
                        XCTAssertEqual(choice.budgetWidth, choice.deviceWidth, name)
                    case .everyExpert:
                        XCTAssertEqual(choice.width, census.routedExperts, name)
                    case .none:
                        XCTAssertEqual(choice.width, 0, name)
                    case .adaptive:
                        XCTFail("\(name): no cost profile was set")
                    case .stated:
                        XCTFail("\(name): no width was set by hand")
                    }
                    if preset == "Maximum" {
                        let family = String(shape.name.prefix(while: { $0 != " " }))
                        XCTAssertGreaterThanOrEqual(
                            choice.width, previousMaximum[family] ?? 0,
                            "\(name): more memory, never fewer")
                        previousMaximum[family] = choice.width
                    }
                    let gb = String(format: "%.2f GB", Double(budget) / 1e9)
                    cells.append(
                        "\(preset) \(gb): \(choice.width) (\(choice.bound.rawValue); budget "
                            + "\(choice.budgetWidth), margin \(choice.marginWidth.map(String.init) ?? "-"), "
                            + "device \(choice.deviceWidth))")
                }
                // The longest chat is the budget's alone.
                XCTAssertEqual(
                    ruled.largestContext(budgetBytes: ceiling),
                    unruled.largestContext(budgetBytes: ceiling), shape.name)
                print(
                    "| \(shape.name) | margin \(String(format: "%.2f GB", Double(rule.marginBytes) / 1e9)), "
                        + "ceiling \(String(format: "%.2f GB", Double(rule.ceilingBytes) / 1e9)) | "
                        + cells.joined(separator: " | ") + " |")
            }
            previousMaximum = [:]
        }
    }

    /// What the owner's phone and iPad get by default at the records' turn:
    /// the phone's Balanced share holds none (its 3.48 GB funds no pool) and
    /// its Maximum, the 5.80 GB of the record's section 3, is held to the
    /// margin, 19 a layer; the iPad's Balanced is held by its budget, 51, and
    /// its Maximum by the margin, 82, as before (its run of 2026-12-09 was
    /// held to 74 by its GPU's buffer limit, which this shape leaves out).
    func testWhatThePhoneAndTheIPadGetByDefault() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 30 + 4_096 - 1
        let shapes = Self.shapes
        func choice(_ shape: Shape, _ budget: UInt64) throws -> Qwen4MemoryPlan {
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: shape.policy,
                residencyCeilingBytes: shape.policy.residencyCeilingBytes,
                heldExpertRule: Qwen4HeldExpertRule(
                    device: shape.device, entryFootprintBytes: Self.entry))
            return try XCTUnwrap(ladder.choice(budgetBytes: budget, positions: positions))
        }
        let phone = shapes[0]
        let phoneCeiling = phone.policy.resolvedCeilingBytes
        XCTAssertEqual(phoneCeiling, 5_800_000_000)
        let phoneBalanced = try choice(phone, 3_480_000_000)
        XCTAssertEqual(phoneBalanced.rung, .layerDenseAndHead)
        XCTAssertEqual(phoneBalanced.heldExpertsPerLayer, 0)
        XCTAssertEqual(phoneBalanced.heldWidthChoice?.bound, Qwen4HeldWidthChoice.Bound.none)
        let phoneMaximum = try choice(phone, phoneCeiling)
        XCTAssertEqual(phoneMaximum.heldWidthChoice?.bound, .margin)
        XCTAssertEqual(phoneMaximum.heldExpertsPerLayer, 19)
        XCTAssertLessThanOrEqual(phoneMaximum.requiredBytes, phoneCeiling)

        let iPad = shapes[1]
        let iPadCeiling = iPad.policy.resolvedCeilingBytes
        let iPadBalanced = try choice(iPad, iPadCeiling / 5 * 3)
        XCTAssertEqual(iPadBalanced.heldWidthChoice?.bound, .budget)
        XCTAssertEqual(iPadBalanced.heldExpertsPerLayer, 51)
        let iPadMaximum = try choice(iPad, iPadCeiling)
        XCTAssertEqual(iPadMaximum.heldWidthChoice?.bound, .margin)
        XCTAssertEqual(iPadMaximum.heldExpertsPerLayer, 82)
        XCTAssertGreaterThan(iPadBalanced.heldExpertsPerLayer, phoneMaximum.heldExpertsPerLayer)
        print(
            "Qwen4 A defaults at \(positions) positions: iPhone 8 GB Balanced "
                + "\(phoneBalanced.heldExpertsPerLayer), Maximum \(phoneMaximum.heldExpertsPerLayer) "
                + "(\(phoneMaximum.requiredBytes) B); iPad mini Balanced "
                + "\(iPadBalanced.heldExpertsPerLayer), Maximum \(iPadMaximum.heldExpertsPerLayer)")
    }

    // MARK: - The budget that funds the rule's pool

    /// The smallest budget that funds the margin's width, for a new chat
    /// (4,096 positions asked for), on each device shape: it holds exactly
    /// that width and a byte less one fewer, it stays under the ceiling, and
    /// the conversation keeps priority there: the longest chat is the
    /// budget's alone and the pool yields as the chat grows, down to none,
    /// with no turn refused before the longest chat. The 8 GB phone's is
    /// 19 a layer; the iPad mini's, where Balanced already holds a pool, is
    /// stated for the record.
    func testTheBudgetThatFundsTheRulesPool() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 4_096
        var funded = [String: (bytes: UInt64, width: Int)]()
        for shape in Self.shapes {
            let rule = Qwen4HeldExpertRule(device: shape.device, entryFootprintBytes: Self.entry)
            let ceiling = shape.policy.resolvedCeilingBytes
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: shape.policy,
                residencyCeilingBytes: shape.policy.residencyCeilingBytes, heldExpertRule: rule)
            guard let budget = ladder.marginFundedBudget(positions: positions, ceilingBytes: ceiling)
            else {
                let top = ladder.choice(budgetBytes: ceiling, positions: positions)
                XCTAssertNotEqual(top?.heldWidthChoice?.bound, .margin, shape.name)
                continue
            }
            funded[shape.name] = budget
            XCTAssertLessThanOrEqual(budget.bytes, ceiling, shape.name)
            let at = try XCTUnwrap(ladder.choice(budgetBytes: budget.bytes, positions: positions))
            XCTAssertEqual(at.rung, .layerDenseAndHead, shape.name)
            XCTAssertEqual(at.heldExpertsPerLayer, budget.width, shape.name)
            XCTAssertLessThanOrEqual(at.requiredBytes, budget.bytes, shape.name)
            let under = try XCTUnwrap(
                ladder.choice(budgetBytes: budget.bytes - 1, positions: positions))
            XCTAssertLessThan(under.heldExpertsPerLayer, budget.width, shape.name)

            // The conversation first: the longest chat is the budget's, with
            // or without the rule and the pool, and the pool yields as the
            // chat grows.
            let unruled = Qwen4DialLadder(
                census: census, config: config, policy: shape.policy,
                residencyCeilingBytes: shape.policy.residencyCeilingBytes)
            let longest = try XCTUnwrap(ladder.largestContext(budgetBytes: budget.bytes))
            XCTAssertEqual(longest, unruled.largestContext(budgetBytes: budget.bytes), shape.name)
            var previous = budget.width
            for length in [positions, 8_192, 16_384, 32_768, 65_536, longest] where length <= longest {
                let plan = try XCTUnwrap(
                    ladder.choice(budgetBytes: budget.bytes, positions: length),
                    "\(shape.name) refused at \(length) of \(longest)")
                XCTAssertLessThanOrEqual(plan.heldExpertsPerLayer, previous, "\(shape.name) \(length)")
                previous = plan.heldExpertsPerLayer
            }
            XCTAssertEqual(previous, 0, "\(shape.name): no pool at the longest chat")
            if longest < config.maximumPositionCount {
                XCTAssertNil(ladder.choice(budgetBytes: budget.bytes, positions: longest + 1))
            }
            print(
                "Qwen4 A pool-funded budget, \(shape.name): \(budget.bytes) B for "
                    + "\(budget.width) a layer; longest chat \(longest)")
        }
        let phone = try XCTUnwrap(funded["iPhone 8 GB"])
        XCTAssertEqual(phone.width, 19)
        // +8.42 MB at 4,096 positions from honest sparse-gather `2*e + 4`
        // K/V operand pricing (widths 19 and 82 unchanged).
        XCTAssertEqual(phone.bytes, 4_682_873_728)
        let iPad = try XCTUnwrap(funded["iPad mini 12 GB"])
        XCTAssertEqual(iPad.width, 82)
        XCTAssertEqual(iPad.bytes, 9_141_943_168)
    }

    // MARK: - By hand

    /// A width set by hand replaces the rule's, still within what the budget
    /// funds; the record says which. At the phone's Maximum the budget is
    /// its whole ceiling, so a width past it is held to the device.
    func testAWidthSetByHandReplacesTheRuleWithinTheBudget() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let phone = Self.shapes[0]
        let rule = Qwen4HeldExpertRule(device: phone.device, entryFootprintBytes: Self.entry)
        let positions = 30 + 4_096 - 1
        let budget: UInt64 = 5_800_000_000
        for (stated, expected, bound) in [
            (8, 8, Qwen4HeldWidthChoice.Bound.stated), (24, 24, .stated), (33, 33, .stated),
            (64, nil, .device),
        ] as [(Int, Int?, Qwen4HeldWidthChoice.Bound)] {
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: phone.policy,
                residencyCeilingBytes: phone.policy.residencyCeilingBytes, heldExpertRule: rule,
                heldExpertsByHand: stated)
            let plan = try XCTUnwrap(ladder.choice(budgetBytes: budget, positions: positions))
            let choice = try XCTUnwrap(plan.heldWidthChoice)
            XCTAssertEqual(choice.statedWidth, stated)
            XCTAssertEqual(choice.bound, bound, "\(stated)")
            XCTAssertEqual(plan.heldExpertsPerLayer, expected ?? choice.budgetWidth, "\(stated)")
            XCTAssertLessThanOrEqual(plan.requiredBytes, budget)
            XCTAssertEqual(choice.record.bound, bound.rawValue)
            XCTAssertEqual(choice.record.statedWidth, stated)
        }
    }

    // MARK: - Device-adaptive held width (Next #0)

    /// The model hit curve is bounded in `[0, 1]`, strictly non-decreasing in
    /// width, matches the measured Qwen4 replay anchors, and scales cleanly to
    /// arbitrary routed-expert counts.
    func testAdaptiveHitCurveMonotonicityAndAnchors() {
        let curve = Qwen4ExpertHitCurve.qwen4Default
        XCTAssertEqual(curve.hitRate(width: 0, routedExperts: 256), 0.0, accuracy: 1e-9)
        XCTAssertEqual(curve.hitRate(width: 8, routedExperts: 256), 0.440, accuracy: 1e-9)
        XCTAssertEqual(curve.hitRate(width: 16, routedExperts: 256), 0.589, accuracy: 1e-9)
        XCTAssertEqual(curve.hitRate(width: 32, routedExperts: 256), 0.731, accuracy: 1e-9)
        XCTAssertEqual(curve.hitRate(width: 64, routedExperts: 256), 0.847, accuracy: 1e-9)
        XCTAssertEqual(curve.hitRate(width: 128, routedExperts: 256), 0.931, accuracy: 1e-9)
        XCTAssertEqual(curve.hitRate(width: 256, routedExperts: 256), 0.980, accuracy: 1e-9)

        var previous = 0.0
        for width in 0...256 {
            let hit = curve.hitRate(width: width, routedExperts: 256)
            XCTAssertGreaterThanOrEqual(hit, previous, "width \(width)")
            XCTAssertLessThanOrEqual(hit, 1.0, "width \(width)")
            XCTAssertEqual(curve.missRate(width: width, routedExperts: 256), 1.0 - hit, accuracy: 1e-12)
            previous = hit
        }
        // Arbitrary routed-expert count scales by width / routedExperts.
        XCTAssertEqual(curve.hitRate(width: 8, routedExperts: 16), 0.931, accuracy: 1e-9)
    }

    /// Across simulated 8 GB, 12 GB, 16 GB, 32 GB, and 64 GB devices, adaptive
    /// held width is:
    /// 1. Monotonically non-decreasing with memory headroom (holding read rate
    ///    and compute fixed);
    /// 2. Monotonically non-increasing as storage read rate increases (faster
    ///    storage or warm cache needs fewer held experts);
    /// 3. Monotonically non-increasing as base compute time increases (more
    ///    compute-bound passes benefit less from holding extra experts);
    /// 4. Always within the budget, margin, and GPU ceilings, with
    ///    `RunHeldExpertRule` preserving `adaptiveWidth` across JSON round-trip.
    func testAdaptiveHeldWidthMonotonicAcrossDeviceMatrixAndCostRatios() throws {
        let census = Qwen4HeldExpertPlanTests.realCensus("a")
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 30 + 4_096 - 1

        struct DeviceSpec {
            let name: String
            let physicalBytes: UInt64
            let processLimitBytes: UInt64?
            let residencyCeilingBytes: UInt64
        }
        let matrix: [DeviceSpec] = [
            DeviceSpec(
                name: "8 GB bounded", physicalBytes: 8_016_297_984,
                processLimitBytes: 6 * Self.gib, residencyCeilingBytes: 5_800_000_000),
            DeviceSpec(
                name: "12 GB bounded", physicalBytes: 12_380_000_000,
                processLimitBytes: 12 * Self.gib, residencyCeilingBytes: 11_600_000_000),
            DeviceSpec(
                name: "16 GB unbounded", physicalBytes: 16 * Self.gib,
                processLimitBytes: nil, residencyCeilingBytes: 12 * Self.gib),
            DeviceSpec(
                name: "32 GB unbounded", physicalBytes: 32 * Self.gib,
                processLimitBytes: nil, residencyCeilingBytes: 24 * Self.gib),
            DeviceSpec(
                name: "64 GB unbounded", physicalBytes: 64 * Self.gib,
                processLimitBytes: nil, residencyCeilingBytes: 48 * Self.gib),
        ]

        // 1. Monotonicity in memory headroom at fixed read-rate/compute profile.
        let fixedCost = Qwen4HeldCostProfile(
            readRateBytesPerSecond: 12.0e9, computeSecondsPerPass: 0.12)
        var previousAdaptive = 0
        for spec in matrix {
            var policy = Qwen4MemoryPolicy.forDevice(
                physicalMemoryBytes: spec.physicalBytes,
                processLimitBytes: spec.processLimitBytes, name: spec.name)
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = spec.residencyCeilingBytes
            let rule = Qwen4HeldExpertRule(
                physicalMemoryBytes: spec.physicalBytes,
                processLimitBytes: spec.processLimitBytes,
                entryFootprintBytes: Self.entry,
                mappedBytesStayResident: spec.processLimitBytes != nil,
                costProfile: fixedCost)
            let base = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config,
                policy: policy.withContext(positions), budgetBytes: policy.resolvedCeilingBytes)
            let adaptive = try XCTUnwrap(rule.adaptiveWidth(after: base, census: census), spec.name)
            XCTAssertGreaterThanOrEqual(
                adaptive, previousAdaptive,
                "\(spec.name): adaptive width must be non-decreasing with memory headroom")
            previousAdaptive = adaptive

            // Never exceeds budget, margin, or GPU residency ceilings.
            let plan = Qwen4MemoryPlan.plan(
                rung: .layerDenseAndHead, census: census, config: config,
                policy: policy.withContext(positions), budgetBytes: policy.resolvedCeilingBytes,
                sizesHeldExpertsByBudget: true, heldExpertRule: rule)
            let choice = try XCTUnwrap(plan.heldWidthChoice, spec.name)
            XCTAssertEqual(choice.adaptiveWidth, adaptive, spec.name)
            XCTAssertLessThanOrEqual(plan.requiredBytes, policy.resolvedCeilingBytes, spec.name)
            XCTAssertLessThanOrEqual(choice.width, choice.budgetWidth, spec.name)
            XCTAssertLessThanOrEqual(choice.width, choice.marginWidth ?? .max, spec.name)
            XCTAssertLessThanOrEqual(choice.width, adaptive, spec.name)
            XCTAssertLessThanOrEqual(choice.width, choice.deviceWidth, spec.name)
        }
        // 64 GB has strictly more headroom than 8 GB, so adaptive width strictly grows.
        XCTAssertGreaterThan(previousAdaptive, 0)

        // 2. Monotonicity in read rate and compute cost on a 16 GB Mac.
        var mac16Policy = Qwen4MemoryPolicy.forDevice(
            physicalMemoryBytes: 16 * Self.gib, processLimitBytes: nil, name: "Mac 16 GB")
        mac16Policy.maximumBufferBytes = .max
        mac16Policy.residencyCeilingBytes = 12 * Self.gib
        let mac16Base = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: census, config: config,
            policy: mac16Policy.withContext(positions), budgetBytes: mac16Policy.resolvedCeilingBytes)

        let readRatesGBs: [Double] = [0.5, 2.0, 5.0, 15.0, 40.0, 120.0]
        var widthsByReadRate = [Int]()
        for rate in readRatesGBs {
            let rule = Qwen4HeldExpertRule(
                physicalMemoryBytes: 16 * Self.gib, processLimitBytes: nil,
                entryFootprintBytes: Self.entry, mappedBytesStayResident: false,
                costProfile: Qwen4HeldCostProfile(
                    readRateBytesPerSecond: rate * 1e9, computeSecondsPerPass: 0.12))
            let width = try XCTUnwrap(rule.adaptiveWidth(after: mac16Base, census: census))
            if let last = widthsByReadRate.last {
                XCTAssertLessThanOrEqual(
                    width, last, "faster read rate \(rate) GB/s must not increase held width")
            }
            widthsByReadRate.append(width)
        }
        XCTAssertGreaterThan(widthsByReadRate.first!, widthsByReadRate.last!)

        let computeSeconds: [Double] = [0.02, 0.05, 0.12, 0.25, 0.60]
        var widthsByCompute = [Int]()
        for compute in computeSeconds {
            let rule = Qwen4HeldExpertRule(
                physicalMemoryBytes: 16 * Self.gib, processLimitBytes: nil,
                entryFootprintBytes: Self.entry, mappedBytesStayResident: false,
                costProfile: Qwen4HeldCostProfile(
                    readRateBytesPerSecond: 10.0e9, computeSecondsPerPass: compute))
            let width = try XCTUnwrap(rule.adaptiveWidth(after: mac16Base, census: census))
            if let last = widthsByCompute.last {
                XCTAssertLessThanOrEqual(
                    width, last, "slower compute \(compute) s must not increase held width")
            }
            widthsByCompute.append(width)
        }
        XCTAssertGreaterThan(widthsByCompute.first!, widthsByCompute.last!)

        // 3. Adaptive bound integrates with Qwen4DialLadder.marginFundedBudget
        //    and RunHeldExpertRule JSON encoding.
        let fastCacheRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 16 * Self.gib, processLimitBytes: nil,
            entryFootprintBytes: Self.entry, mappedBytesStayResident: false,
            costProfile: Qwen4HeldCostProfile(
                readRateBytesPerSecond: 40.0e9, computeSecondsPerPass: 0.15))
        let ladder = Qwen4DialLadder(
            census: census, config: config, policy: mac16Policy,
            residencyCeilingBytes: mac16Policy.residencyCeilingBytes,
            heldExpertRule: fastCacheRule)
        let top = try XCTUnwrap(
            ladder.choice(budgetBytes: mac16Policy.resolvedCeilingBytes, positions: positions))
        let topChoice = try XCTUnwrap(top.heldWidthChoice)
        XCTAssertEqual(topChoice.bound, .adaptive)
        XCTAssertEqual(topChoice.width, topChoice.adaptiveWidth)
        XCTAssertLessThan(topChoice.width, topChoice.marginWidth ?? .max)
        let funded = try XCTUnwrap(
            ladder.marginFundedBudget(
                positions: positions, ceilingBytes: mac16Policy.resolvedCeilingBytes))
        XCTAssertEqual(funded.width, topChoice.width)
        XCTAssertLessThanOrEqual(funded.bytes, mac16Policy.resolvedCeilingBytes)

        let encoded = try JSONEncoder().encode(topChoice.record)
        let decoded = try JSONDecoder().decode(RunHeldExpertRule.self, from: encoded)
        XCTAssertEqual(decoded.adaptiveWidth, topChoice.adaptiveWidth)
        XCTAssertEqual(decoded.bound, "adaptive")
    }

    /// Bounding `mlock`-wired clean-mapped physical residency by `deviceBytes`
    /// (`min(processLimitBytes, physicalMemoryBytes)`) keeps 8 GB iPhone
    /// `oQ3e-mtp` safely under iOS's wired-memory ceiling (`entry + dirty + mapped
    /// <= deviceBytes * 3/4`, `held = 36`), while keeping 12 GB iPad mini
    /// (`deviceBytes == physicalMemoryBytes`), Macs (`processLimitBytes == nil`),
    /// unmapped `oQ4e-mtp` (`held = 19`), and unlocked runs (`mappedBytesStayResident == false`)
    /// intact.
    func testMlockCeilingBounds8GBIPhoneOQ3EWhileKeepingIPadMiniAndMacsIntact() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let positions = 30 + 4_096 - 1
        let phys: UInt64 = 8_016_297_984
        let processLimit: UInt64 = 6_442_450_944
        let entry: UInt64 = Self.entry
        let effectiveGPUCeiling: UInt64 = 5_726_633_984 - 268_435_456 - entry  // 5,361,907,656 B

        let oq3eMapped = Qwen4CleanMappingCensus(
            layerDenseBytes: 1_570_000_000, finalMixerBytes: 2_899_968,
            headBytes: 413_204_480, mtpDenseBytes: 31_000_000)
        let oq3eCensus = Qwen4ByteCensus(
            layers: 40, expertsPerToken: 8, routedExperts: 256,
            layerDenseBytes: 1_627_389_466 - 282, largestLayerDenseBytes: 60_500_000,
            finalMixerBytes: 2_899_968, headBytes: 413_204_480, headTileBytes: 851_968,
            embeddingRowBytes: 2_048 + 64 + 64, ngramPageBytes: 4_096, ngramHeads: 16,
            routedExpertBytes: 14_092_861_440, expertBytes: 1_376_256,
            largestExpertTileBytes: 458_752, mtpDenseBytes: 32_272_000,
            mtpExpertBytes: 452_984_832,
            expertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 393_216, scaleBytes: 32_768),
                count: 3),
            cleanMapping: oq3eMapped,
            mtpExpertTiles: Array(
                repeating: Qwen4ExpertTileBytes(packedBytes: 524_288, scaleBytes: 32_768),
                count: 3),
            mtpSingleExpertBytes: 1_769_472,
            mtpLargestExpertTileBytes: 589_824)

        var policy = Qwen4MemoryPolicy.forIOS(processLimitBytes: processLimit, name: "iPhone 8 GB")
        policy.maximumBufferBytes = .max
        policy.residencyCeilingBytes = effectiveGPUCeiling
        policy.nativeDecode = true

        let rule = Qwen4HeldExpertRule(
            physicalMemoryBytes: phys, processLimitBytes: processLimit,
            entryFootprintBytes: entry, mappedBytesStayResident: true)
        let mappedBytes = oq3eCensus.mappedBytes(pinsDense: true, pinsHead: true)
        XCTAssertEqual(
            rule.marginCeilingBytes(mappedBytes: mappedBytes),
            rule.ceilingBytes - mappedBytes,
            "Locked clean-mapped ceiling on process-limited 8 GB iPhone must subtract mappedBytes from ceilingBytes")
        XCTAssertEqual(
            rule.marginCeilingBytes(mappedBytes: 0),
            rule.ceilingBytes,
            "Unmapped checkpoints must use full ceilingBytes")
        let unlockedRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: phys, processLimitBytes: processLimit,
            entryFootprintBytes: entry, mappedBytesStayResident: false)
        XCTAssertEqual(
            unlockedRule.marginCeilingBytes(mappedBytes: mappedBytes),
            unlockedRule.ceilingBytes,
            "Unlocked runs must not subtract mappedBytes")

        let ladder = Qwen4DialLadder(
            census: oq3eCensus, config: config, policy: policy,
            residencyCeilingBytes: effectiveGPUCeiling, heldExpertRule: rule)

        let maxPlan = try XCTUnwrap(
            ladder.choice(budgetBytes: 5_800_000_000, positions: positions, blockTokens: 30))
        XCTAssertEqual(
            maxPlan.heldExpertsPerLayer, 36,
            "8 GB iPhone oQ3e-mtp at 5.80 GB must hold 36 experts (mlock ~4.13 GB, zero EAGAIN); got \(maxPlan.heldExpertsPerLayer)")
        XCTAssertEqual(maxPlan.heldWidthChoice?.bound, .margin)
        let shortestAtMax = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: config,
            policy: policy.withContext(positions), budgetBytes: 0,
            heldExpertsPerLayer: maxPlan.heldExpertsPerLayer)
        let shortestOneWider = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: config,
            policy: policy.withContext(positions), budgetBytes: 0,
            heldExpertsPerLayer: maxPlan.heldExpertsPerLayer + 1)
        XCTAssertLessThanOrEqual(
            entry + shortestAtMax.requiredBytes + shortestAtMax.mappedResidentBytes,
            processLimit - processLimit / 4,
            "Total locked residency (entry + dirty + mapped) must stay under deviceBytes * 3/4")
        XCTAssertGreaterThan(
            entry + shortestOneWider.requiredBytes + shortestOneWider.mappedResidentBytes,
            processLimit - processLimit / 4,
            "Width 37 must exceed locked deviceBytes * 3/4 ceiling")
        XCTAssertLessThanOrEqual(
            maxPlan.requiredBytes + maxPlan.mappedResidentBytes, effectiveGPUCeiling,
            "GPU residency ceiling must hold")

        // availableHeadroomBytes stays consistent with marginCeilingBytes on process-limited devices.
        let basePlan = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: config,
            policy: policy.withContext(positions), budgetBytes: 0, blockTokens: 30)
        XCTAssertEqual(
            rule.availableHeadroomBytes(after: basePlan),
            rule.deviceBytes - entry - basePlan.requiredBytes - basePlan.mappedResidentBytes)
        XCTAssertEqual(
            unlockedRule.availableHeadroomBytes(after: basePlan),
            unlockedRule.deviceBytes - entry - basePlan.requiredBytes)

        // Balanced 3.48 GB budget on 8 GB iPhone stays strictly within budget and locked deviceBytes 3/4.
        let balancedPlan = try XCTUnwrap(
            ladder.choice(budgetBytes: 3_480_000_000, positions: positions, blockTokens: 30))
        XCTAssertLessThanOrEqual(balancedPlan.requiredBytes, 3_480_000_000)
        let shortestAtBalanced = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq3eCensus, config: config,
            policy: policy.withContext(positions), budgetBytes: 0,
            heldExpertsPerLayer: balancedPlan.heldExpertsPerLayer)
        XCTAssertLessThanOrEqual(
            entry + shortestAtBalanced.requiredBytes + shortestAtBalanced.mappedResidentBytes,
            processLimit - processLimit / 4)
        XCTAssertLessThanOrEqual(balancedPlan.heldExpertsPerLayer, maxPlan.heldExpertsPerLayer)

        // 12 GB iPad mini (`processLimitBytes = 12.88 GB >= physical = 12.38 GB`):
        // `deviceBytes == physicalMemoryBytes`, so `ceilingBytes == physicalCeilingBytes` and
        // `oQ3e-mtp` held width is completely untouched (`held = 94`).
        let iPadPhys: UInt64 = 12_380_192_768
        let iPadLimit: UInt64 = 12_884_901_888
        let iPadEntry: UInt64 = 166_873_504
        let iPadWorkingSet: UInt64 = 8_589_934_592
        let iPadEffectiveGPU: UInt64 = iPadWorkingSet - 268_435_456 - iPadEntry
        var iPadPolicy = Qwen4MemoryPolicy.forIOS(processLimitBytes: iPadLimit, name: "iPad mini 12 GB")
        iPadPolicy.maximumBufferBytes = .max
        iPadPolicy.residencyCeilingBytes = iPadEffectiveGPU
        iPadPolicy.nativeDecode = true
        let iPadRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: iPadPhys, processLimitBytes: iPadLimit,
            entryFootprintBytes: iPadEntry, mappedBytesStayResident: true)
        XCTAssertEqual(iPadRule.deviceBytes, iPadPhys)
        XCTAssertEqual(iPadRule.ceilingBytes, iPadRule.physicalCeilingBytes)
        XCTAssertEqual(
            iPadRule.marginCeilingBytes(mappedBytes: mappedBytes),
            iPadRule.physicalCeilingBytes - mappedBytes)
        let iPadLadder = Qwen4DialLadder(
            census: oq3eCensus, config: config, policy: iPadPolicy,
            residencyCeilingBytes: iPadEffectiveGPU, heldExpertRule: iPadRule)
        let iPadMaxPlan = try XCTUnwrap(
            iPadLadder.choice(budgetBytes: iPadPolicy.resolvedCeilingBytes, positions: positions, blockTokens: 30))
        XCTAssertGreaterThanOrEqual(iPadMaxPlan.heldExpertsPerLayer, 94)

        // Macs (`processLimitBytes == nil`): `ceilingBytes == physicalCeilingBytes`, untouched.
        let macRule = Qwen4HeldExpertRule(
            physicalMemoryBytes: 16 * Self.gib, processLimitBytes: nil,
            entryFootprintBytes: entry, mappedBytesStayResident: true)
        XCTAssertEqual(macRule.deviceBytes, 16 * Self.gib)
        XCTAssertEqual(macRule.ceilingBytes, macRule.physicalCeilingBytes)
        XCTAssertEqual(
            macRule.marginCeilingBytes(mappedBytes: mappedBytes),
            macRule.physicalCeilingBytes - mappedBytes)

        // Unmapped oQ4e-mtp (2026-12-08 safety envelope) stays strictly at held = 19 (20 refused).
        var mlxPolicy = Qwen4MemoryPolicy.forIOS(processLimitBytes: processLimit, name: "iPhone 8 GB")
        mlxPolicy.maximumBufferBytes = .max
        mlxPolicy.residencyCeilingBytes = mlxPolicy.resolvedCeilingBytes
        let oq4eUnmapped = Qwen4HeldExpertPlanTests.realCensus("a")
        let oq4eLadder = Qwen4DialLadder(
            census: oq4eUnmapped, config: config, policy: mlxPolicy,
            residencyCeilingBytes: mlxPolicy.residencyCeilingBytes, heldExpertRule: rule)
        let oq4ePlan = try XCTUnwrap(
            oq4eLadder.choice(budgetBytes: 5_800_000_000, positions: positions, blockTokens: 30))
        XCTAssertEqual(oq4ePlan.heldExpertsPerLayer, 19)
        XCTAssertEqual(oq4ePlan.heldWidthChoice?.bound, .margin)

        // Clean-mapped oQ4e-mtp obeys locked deviceBytes 3/4 ceiling on 8 GB iPhone.
        var oq4eMapped = oq4eUnmapped
        oq4eMapped.cleanMapping = Qwen4CleanMappingPlanTests.aMapping
        let oq4eMappedLadder = Qwen4DialLadder(
            census: oq4eMapped, config: config, policy: policy,
            residencyCeilingBytes: effectiveGPUCeiling, heldExpertRule: rule)
        let oq4eMappedPlan = try XCTUnwrap(
            oq4eMappedLadder.choice(budgetBytes: 5_800_000_000, positions: positions, blockTokens: 30))
        let shortestOQ4EMapped = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: oq4eMapped, config: config,
            policy: policy.withContext(positions), budgetBytes: 0,
            heldExpertsPerLayer: oq4eMappedPlan.heldExpertsPerLayer)
        XCTAssertLessThanOrEqual(
            entry + shortestOQ4EMapped.requiredBytes + shortestOQ4EMapped.mappedResidentBytes,
            processLimit - processLimit / 4)
        XCTAssertLessThanOrEqual(
            oq4eMappedPlan.requiredBytes + oq4eMappedPlan.mappedResidentBytes,
            effectiveGPUCeiling)
    }
}

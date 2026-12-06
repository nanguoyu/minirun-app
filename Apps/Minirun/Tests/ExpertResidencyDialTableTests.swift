import MinirunKit
import MinirunRunners
import XCTest

@testable import MinirunApp

/// **What the V4.1 dial shows on Macs from 16 GB up**, now that headroom
/// above the last deterministic rung buys routed experts held whole. Balanced
/// takes them only as a whole: where its share holds every routed expert it
/// holds them all, and elsewhere none. Generous and a dragged budget take
/// any number.
///
/// Every device here is described by two numbers the device itself reports:
/// its memory (the dial's ceiling) and what its GPU keeps resident (the
/// expert rungs' ceiling). A real device reads both; this table cannot, so it
/// takes the GPU ceiling as three quarters of memory, which is close to what
/// Apple silicon Macs report and is a fixture of this table only. The 32 GB
/// reference Mac's own reading, 26,800,603,136 B, is the last row. The sizes
/// past 512 GB are data points for the rule, which names no size.
///
/// The table is printed (`[v41-dial-table]`) and copied into
/// `docs/design/expert-residency.md`.
final class ExpertResidencyDialTableTests: XCTestCase {

    private let entry = CatalogFixtures.deepseekV41Flash
    private let policy = DeepSeekV41ProductMemoryBudget.macOSProductPolicy

    /// Every block, the head and all 120 parts: 14,934,376,896 B and
    /// 120 x 2,406,481,920 B.
    private let everyExpertBudget: UInt64 = 14_934_376_896 + 120 * 2_406_481_920

    private func plan(memory: UInt64, ceiling: UInt64?) -> BudgetPlan {
        let profile = CatalogFixtures.deepSeekV41Memory(policy: policy)
        return BudgetPlan(
            model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
            profile: profile, budgetBytes: profile.refusalThresholdBytes,
            maximumNewTokens: policy.floorNewTokens, deviceCeilingBytes: memory,
            residencyCeilingBytes: ceiling, readAheadDepth: 1)
    }

    private func gb(_ bytes: UInt64) -> String {
        bytes >= 1_000_000_000_000
            ? String(format: "%.2f TB", Double(bytes) / 1e12)
            : String(format: "%.2f GB", Double(bytes) / 1e9)
    }

    private func read(_ bytes: UInt64) -> String {
        bytes < 1_000_000 ? "\(MRFormat.grouped(bytes)) B" : gb(bytes)
    }

    func testTheDialAtEveryDeviceSize() throws {
        let gib: UInt64 = 1 << 30
        let sizes: [UInt64] = [16, 32, 64, 128, 256, 512, 1024, 4096]
        var devices: [(label: String, memory: UInt64, ceiling: UInt64)] = sizes.map {
            (label: "\($0) GB", memory: $0 * gib, ceiling: $0 * gib * 3 / 4)
        }
        devices.append(("32 GB, measured", 32 * gib, AppModel.testHostResidencyCeilingBytes))

        print(
            "[v41-dial-table] | device | GPU ceiling | Floor | Balanced | Balanced reads a token "
                + "| Generous | Generous reads a token |")
        print("[v41-dial-table] | --- | ---: | --- | --- | ---: | --- | ---: |")
        var generousParts = [String: Int]()
        var balancedParts = [String: Int]()
        var balancedBudgets = [String: UInt64]()
        var reads = [String: UInt64]()
        for device in devices {
            let base = plan(memory: device.memory, ceiling: device.ceiling)
            var cells = [String]()
            for preset in BudgetPlan.Preset.allCases {
                let budget = base.budget(for: preset)
                let candidate = base.with(budgetBytes: budget)
                if let deficit = base.presetDeficit(preset) {
                    cells.append("\(gb(budget)), short \(gb(deficit))")
                    continue
                }
                XCTAssertTrue(candidate.isRunnable, "\(device.label) \(preset)")
                XCTAssertTrue(candidate.tiersAccountForBudget, "\(device.label) \(preset)")
                if preset == .floor {
                    // The product floor, below the dial's floor: no plan, nothing held.
                    XCTAssertNil(candidate.pinPlan)
                    cells.append("\(gb(budget)): \(candidate.residentUnitsLabel)")
                    continue
                }
                let pin = try XCTUnwrap(candidate.pinPlan, "\(device.label) \(preset)")
                XCTAssertNil(pin.runtimeValidationError)
                // Never above the budget, and the experts never above the GPU.
                XCTAssertLessThanOrEqual(pin.projectedPeakBytes, budget)
                if pin.expertHotSetBytes > 0 {
                    XCTAssertLessThanOrEqual(pin.projectedPeakBytes, device.ceiling)
                }
                cells.append("\(gb(budget)): \(candidate.residentUnitsLabel)")
                switch preset {
                case .generous:
                    generousParts[device.label] = candidate.residentExpertPartCount
                case .balanced:
                    // Never a partial expert set: none, or all of them.
                    XCTAssertTrue(
                        [0, candidate.expertPartCount].contains(
                            candidate.residentExpertPartCount), device.label)
                    balancedParts[device.label] = candidate.residentExpertPartCount
                    balancedBudgets[device.label] = budget
                    reads[device.label] = candidate.bytesReadPerToken
                    cells.append(read(candidate.bytesReadPerToken))
                case .floor:
                    break
                }
            }
            let generous = base.with(budgetBytes: base.budget(for: .generous))
            print(
                "[v41-dial-table] | \(device.label) | \(gb(device.ceiling)) | "
                    + cells.joined(separator: " | ") + " | "
                    + "\(read(generous.bytesReadPerToken)) |")
        }

        // Below the last deterministic rung nothing changed; above it the
        // device's GPU decides how many projections Generous holds.
        XCTAssertEqual(generousParts["16 GB"], 0)
        XCTAssertEqual(generousParts["32 GB"], 4)
        XCTAssertEqual(generousParts["32 GB, measured"], 4)
        for label in ["512 GB", "1024 GB", "4096 GB"] {
            XCTAssertEqual(generousParts[label], 120, label)
        }
        // Every expert held: a pass reads only its embedding row.
        let big = plan(memory: 512 * gib, ceiling: 384 * gib)
        let everything = big.with(budgetBytes: big.budget(for: .generous))
        XCTAssertEqual(everything.bytesReadPerToken, 10_240)
        XCTAssertEqual(everything.residentExpertReadFraction, 1)

        // Balanced is every block and the head, 14.93 GB, from the 32 GB Mac
        // up to the last device whose share does not hold every expert, and
        // every expert from the first whose share does.
        XCTAssertEqual(big.deterministicSnapPoints.last, 14_934_376_896)
        XCTAssertEqual(big.fullExpertResidency, .reachable(budgetBytes: everyExpertBudget))
        for label in ["32 GB", "32 GB, measured", "64 GB", "128 GB", "256 GB"] {
            XCTAssertEqual(balancedBudgets[label], 14_934_376_896, label)
            XCTAssertEqual(balancedParts[label], 0, label)
            XCTAssertEqual(reads[label], 4_512_153_600 + 10_240, label)
        }
        XCTAssertLessThan(try XCTUnwrap(balancedBudgets["16 GB"]), 14_934_376_896)
        for label in ["512 GB", "1024 GB", "4096 GB"] {
            XCTAssertEqual(balancedBudgets[label], everyExpertBudget, label)
            XCTAssertEqual(balancedParts[label], 120, label)
            XCTAssertEqual(reads[label], 10_240, label)
        }
        // Which devices those are follows from the share alone: the first
        // whose three fifths reach every expert.
        for device in devices {
            let base = plan(memory: device.memory, ceiling: device.ceiling)
            XCTAssertEqual(
                balancedParts[device.label] == 120,
                base.balancedShareBytes >= everyExpertBudget, device.label)
            XCTAssertNil(base.balancedFullResidencyLimit, device.label)
        }
    }

    /// Where the share would hold every expert but the GPU keeps less
    /// resident, Balanced stays at the head and the plan says why; it never
    /// takes the parts that would fit.
    func testAGPUCeilingBelowTheWholeSetKeepsBalancedAtTheHeadAndSaysWhy() throws {
        let gib: UInt64 = 1 << 30
        let base = plan(memory: 1024 * gib, ceiling: everyExpertBudget - 1)
        XCTAssertEqual(
            base.fullExpertResidency,
            .aboveResidencyCeiling(
                requiredBytes: everyExpertBudget, ceilingBytes: everyExpertBudget - 1))
        XCTAssertEqual(base.balancedFullResidencyLimit, base.fullExpertResidency)
        XCTAssertEqual(base.budget(for: .balanced), 14_934_376_896)
        let balanced = base.with(budgetBytes: base.budget(for: .balanced))
        XCTAssertEqual(balanced.residentExpertPartCount, 0)
        XCTAssertTrue(
            base.explanation(for: .balanced).hasSuffix(
                "Every routed expert would fit in this share, but this device's GPU keeps at "
                    + "most 304 GB resident."),
            base.explanation(for: .balanced))
        // Generous still holds what the ceiling admits.
        let generous = base.with(budgetBytes: base.budget(for: .generous))
        XCTAssertEqual(generous.residentExpertPartCount, 119)

        // A share too small for the whole set is the share's own limit, and
        // no GPU reason is given.
        let small = plan(memory: 256 * gib, ceiling: 64 * gib)
        XCTAssertNil(small.balancedFullResidencyLimit)
        XCTAssertFalse(small.explanation(for: .balanced).contains("routed expert"))
    }

    /// A part whose array exceeds the device's largest buffer is left out of
    /// the census, so the whole set is not offered: Balanced stays at the head
    /// and the plan names the buffer.
    func testAnExpertArrayAboveTheLargestBufferKeepsBalancedAtTheHeadAndSaysWhy() throws {
        let gib: UInt64 = 1 << 30
        let full = CatalogFixtures.deepSeekV41Memory(policy: policy)
        let ladder = try XCTUnwrap(full.deepSeekLadder)
        let census = ladder.census
        let short = try DeepSeekV4MemoryDial.Census(
            layerReadBytes: census.layerReadBytes,
            layerResidentBytes: census.layerResidentBytes,
            globals: census.globals,
            expertBytesPerToken: census.expertBytesPerToken,
            routedExpertParts: Array(census.routedExpertParts.dropLast()))
        let profile = MemoryProfile(
            census: full.census, expertPoolBytes: full.expertPoolBytes,
            workingSetReserveBytes: full.workingSetReserveBytes,
            requiredMinimumBudgetBytes: full.requiredMinimumBudgetBytes,
            onRecordMinimumBudgetBytes: full.onRecordMinimumBudgetBytes,
            provenance: full.provenance,
            deepSeekLadder: .init(
                census: short, floor: ladder.floor, expertPoolBytes: ladder.expertPoolBytes))
        let base = BudgetPlan(
            model: .deepseekV41Flash, modelName: entry.descriptor.displayName,
            profile: profile, budgetBytes: profile.refusalThresholdBytes,
            maximumNewTokens: policy.floorNewTokens, deviceCeilingBytes: 1024 * gib,
            residencyCeilingBytes: 768 * gib, readAheadDepth: 1)
        XCTAssertEqual(base.fullExpertResidency, .notEveryExpertOffered)
        XCTAssertEqual(base.balancedFullResidencyLimit, .notEveryExpertOffered)
        XCTAssertEqual(base.budget(for: .balanced), 14_934_376_896)
        XCTAssertTrue(
            base.explanation(for: .balanced).hasSuffix(
                "but some of their arrays are larger than the largest buffer this device's "
                    + "GPU allocates."),
            base.explanation(for: .balanced))
    }

    /// The ceiling holds the experts back even where the budget would pay
    /// for them, and a budget above the device is refused by name as before.
    func testTheGPUCeilingAndTheDeviceCeilingStillRefuse() {
        let gib: UInt64 = 1 << 30
        let base = plan(memory: 64 * gib, ceiling: 20 * gib)
        let generous = base.with(budgetBytes: 64 * gib)
        XCTAssertTrue(generous.isRunnable)
        XCTAssertEqual(generous.residentExpertPartCount, 2)
        XCTAssertNil(generous.nextPinSentence, "more budget cannot move the GPU's ceiling")
        let above = base.with(budgetBytes: 64 * gib + 1)
        XCTAssertEqual(above.refusal, .aboveDeviceCeiling(ceiling: 64 * gib, stated: 64 * gib + 1))
        XCTAssertNil(above.pinPlan)
    }
}

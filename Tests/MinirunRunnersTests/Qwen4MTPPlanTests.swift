import Foundation
import XCTest

@testable import MinirunRunners

/// What drafting adds to a plan, and that it never changes the plan without
/// it: the rung, the refusals and the longest conversation a budget holds
/// (`docs/design/qwen4-mtp.md` section 5).
final class Qwen4MTPPlanTests: XCTestCase {
    private let census = Qwen4MemoryPlanTests.realCensus("a")

    private func ladder(_ policy: Qwen4MemoryPolicy) throws -> Qwen4DialLadder {
        Qwen4DialLadder(census: census, config: try Qwen4MemoryPlanTests.realConfig("a"), policy: policy)
    }

    /// The terms at each depth, on A at "dense and head" for the iPhone's
    /// Balanced budget: the head's 57 MB of dense weights, its cache, a few
    /// MB of replay inputs, and the wider pool and operands of a verify
    /// pass's union.
    func testTheTermsAtEachDepth() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let ladder = try ladder(.iPhone8GB)
        let plan = try XCTUnwrap(
            ladder.choice(budgetBytes: 3_480_000_000, positions: 2_048, holdsExperts: false))
        XCTAssertEqual(plan.rung, .layerDenseAndHead)
        var previous: UInt64 = 0
        for depth in 1...3 {
            let terms = Qwen4MTPPlan.terms(depth: depth, plan: plan, census: census, config: config)
            XCTAssertEqual(terms.headDenseBytes, 57_077_376)
            XCTAssertEqual(terms.expertPoolSlots, Swift.max(plan.expertPoolSlots, 24 * (depth + 1)))
            XCTAssertEqual(
                terms.expertBytes,
                UInt64(terms.expertPoolSlots - plan.expertPoolSlots) * census.largestExpertTileBytes
                    + UInt64(depth) * 8 * census.expertBytes)
            // 30 Gated DeltaNet layers, a row's convolution input (16 KiB in
            // BF16) and its rule inputs (48 KiB and two gates).
            XCTAssertEqual(
                terms.replayBytes, 30 * UInt64(depth + 1) * (16_384 + 3 * 32 * 128 * 4 + 2 * 32 * 4))
            XCTAssertGreaterThan(terms.bytes, previous)
            XCTAssertLessThan(terms.bytes, 400_000_000, "depth \(depth)")
            previous = terms.bytes
            print("Qwen4 MTP terms at depth \(depth), iPhone Balanced: \(terms.bytes) B \(terms)")
        }
    }

    /// The plan a budget buys is the same with MTP enabled or not: the rung,
    /// the context, the pass. MTP takes what is left, or is off.
    func testMTPNeverChangesThePlanItPricesBeside() throws {
        for policy in [Qwen4MemoryPolicy.iPhone8GB, .mac] {
            let ladder = try ladder(policy)
            for budget: UInt64 in [
                1_500_000_000, 2_600_000_000, 3_000_000_000, 3_480_000_000, 4_400_000_000,
                6_000_000_000,
            ] {
                for positions in [64, 2_048, 8_192] {
                    let plain = ladder.choice(
                        budgetBytes: budget, positions: positions, holdsExperts: false)
                    let drafted = ladder.mtpChoice(
                        budgetBytes: budget, positions: positions, holdsExperts: false, enabled: true)
                    let name = "\(policy.name) \(budget) B \(positions)"
                    XCTAssertEqual(plain == nil, drafted == nil, name)
                    guard let plain, let drafted else { continue }
                    XCTAssertEqual(drafted.plan, plain, name)
                    if drafted.mtp.depth > 0 {
                        XCTAssertLessThanOrEqual(plain.requiredBytes + drafted.mtp.bytes, budget, name)
                    }
                    let off = ladder.mtpChoice(
                        budgetBytes: budget, positions: positions, holdsExperts: false,
                        enabled: false)
                    XCTAssertEqual(off?.mtp.depth, 0, name)
                }
            }
            // The longest conversation a budget holds is the floor's, priced
            // without MTP.
            XCTAssertEqual(
                ladder.largestContext(budgetBytes: 3_480_000_000),
                Qwen4MemoryPlan.largestContext(
                    rung: .floor, census: census, config: ladder.config, policy: policy,
                    ceilingBytes: 3_480_000_000, passTokens: Qwen4MemoryPlan.minimumPassTokens))
        }
    }

    /// A budget that holds the plan but not the head's terms runs MTP off;
    /// a container without a head never drafts.
    func testTheDepthIsWhatTheRemainderHolds() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let ladder = try ladder(.mac)
        let plan = ladder.plan(.layerDenseAndHead, positions: 2_048)
        let exact = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config, budgetBytes: plan.requiredBytes,
            enabled: true)
        XCTAssertEqual(exact.depth, 0)
        let ample = Qwen4MTPPlan.choice(
            for: plan, census: census, config: config, budgetBytes: plan.requiredBytes + 1_000_000_000,
            enabled: true)
        XCTAssertEqual(
            ample.depth, Qwen4MTPEvidence.measured.gainingDepths(rung: .layerDenseAndHead).first)
        var headless = census
        headless.mtpDenseBytes = 0
        headless.mtpExpertBytes = 0
        let none = Qwen4MTPPlan.choice(
            for: plan, census: headless, config: config,
            budgetBytes: plan.requiredBytes + 1_000_000_000, enabled: true)
        XCTAssertEqual(none.depth, 0)
        // Held experts that took the remainder are sized again after the
        // head's terms, at the same rung; never for a container without a
        // head.
        let fullBudget = ladder.plan(.everything, positions: 2_048).requiredBytes - 1
        let held = try XCTUnwrap(
            ladder.choice(budgetBytes: fullBudget, positions: 2_048, holdsExperts: true))
        XCTAssertGreaterThan(held.heldExpertsPerLayer, 0)
        let shared = try XCTUnwrap(
            ladder.mtpChoice(
                budgetBytes: fullBudget, positions: 2_048, holdsExperts: true, enabled: true))
        XCTAssertEqual(shared.plan.rung, held.rung)
        XCTAssertGreaterThan(shared.mtp.depth, 0)
        XCTAssertLessThanOrEqual(shared.plan.requiredBytes + shared.mtp.bytes, fullBudget)
        let headlessLadder = Qwen4DialLadder(census: headless, config: config, policy: .mac)
        let noHead = try XCTUnwrap(
            headlessLadder.mtpChoice(
                budgetBytes: fullBudget, positions: 2_048, holdsExperts: true, enabled: true))
        XCTAssertEqual(noHead.mtp.depth, 0)
        // Evidence that gains nowhere offers nothing.
        let flat = Qwen4MTPEvidence(expectedGain: ["layer-dense-and-head": [0.9, 0.95, 1.0]])
        XCTAssertEqual(flat.gainingDepths(rung: .layerDenseAndHead), [])
    }

    /// Each head drafts at the depths its own evidence gains at, and a turn
    /// that thinks at those its thinking evidence gains at: the head of
    /// 2026-12-07 keeps depth 1 at "dense and head" without thinking and
    /// takes depth 2 with it; the first head's evidence is unchanged for the
    /// copies that still carry it.
    func testTheDepthFollowsTheHeadAndTheThinking() throws {
        let first = "1818a053e7a73515b84be7661dd628c4db7e375f"
        let second = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"
        XCTAssertEqual(Qwen4MTPEvidence.forHead(sourceRevision: first), .measured)
        XCTAssertEqual(Qwen4MTPEvidence.forHead(sourceRevision: "fixture", thinking: true), .measured)
        let cases: [(String, Bool, Qwen4MemoryRung, [Int])] = [
            (first, false, .layerDenseAndHead, [1, 2]),
            (first, false, .floor, [1]),
            (first, true, .layerDenseAndHead, [2, 1, 3]),
            (first, true, .floor, [1, 2, 3]),
            (second, false, .layerDenseAndHead, [1, 2, 3]),
            (second, false, .floor, [1, 2]),
            (second, true, .layerDenseAndHead, [2, 3, 1]),
            (second, true, .floor, [2, 3, 1]),
        ]
        for (head, thinking, rung, depths) in cases {
            XCTAssertEqual(
                Qwen4MTPEvidence.forHead(sourceRevision: head, thinking: thinking)
                    .gainingDepths(rung: rung),
                depths, "\(head.prefix(8)) thinking \(thinking) at \(rung.rawValue)")
        }
        // The plan takes the best depth the remainder holds.
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let plan = try ladder(.mac).plan(.layerDenseAndHead, positions: 2_048)
        for (thinking, depth) in [(false, 1), (true, 2)] {
            let chosen = Qwen4MTPPlan.choice(
                for: plan, census: census, config: config,
                budgetBytes: plan.requiredBytes + 1_000_000_000, enabled: true,
                evidence: .forHead(sourceRevision: second, thinking: thinking))
            XCTAssertEqual(chosen.depth, depth)
        }
    }

    /// The setting's key lives with the other development settings and is on
    /// until stated otherwise.
    func testTheSettingDefaultsOnAndReadsItsKey() throws {
        let suite = "qwen4-mtp-setting-\(ProcessInfo.processInfo.processIdentifier)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertTrue(Qwen4MTPSetting.defaultsKey.hasPrefix("minirun.development."))
        XCTAssertEqual(Qwen4MTPSetting.isEnabled(in: defaults), Qwen4MTPSetting.defaultValue)
        defaults.set(false, forKey: Qwen4MTPSetting.defaultsKey)
        XCTAssertFalse(Qwen4MTPSetting.isEnabled(in: defaults))
    }
}

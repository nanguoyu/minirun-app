import BenchScenarios
import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import XCTest

@testable import ModelAdapters

/// K3's reply ceiling is what the declared budget holds, up to the model's
/// own position limit, not a count taken from the project's test devices.
///
/// The arithmetic is the floor the run already refuses against: the widest
/// resident layer, the routed-expert pool, the platform's runtime term, the
/// KDA state and 55,296 B per cached MLA position. A reply at the ceiling is
/// admitted by that floor and one token more is refused with its shortfall.
final class K3ReplyCeilingTests: XCTestCase {

    private static let gib: UInt64 = 1 << 30

    private func flagship() throws -> (state: K3GenerationStateMemory, fixed: UInt64) {
        let state = try K3GenerationStateMemory(config: K3DecodeScenario.flagshipConfig())
        let census = try ArtifactCensus.measuredFlagship()
        let floor = WorkingSetFloor.measuredFlagship(census)
        let fixed = try XCTUnwrap(
            UInt64Accounting.checkedSum([floor.widestResidentLayerBytes, floor.expertPoolBytes]))
        return (state, fixed)
    }

    private func floorBytes(
        state: K3GenerationStateMemory, fixed: UInt64, prompt: Int, reply: Int,
        policy: K3ProductMemoryBudget.Policy,
    ) throws -> UInt64 {
        let reserve = try K3ProductMemoryBudget.workingReserveBytes(
            state: state, promptTokenCount: prompt, maximumNewTokens: reply,
            policy: policy,
        )
        return try XCTUnwrap(UInt64Accounting.checkedSum([fixed, reserve]))
    }

    func testTheFlagshipConfigurationStatesItsPositionLimit() throws {
        let config = try K3DecodeScenario.flagshipConfig()
        XCTAssertEqual(config.maximumPositionCount, 1_048_576)
        XCTAssertEqual(
            config.maximumPositionCount, K3ProductMemoryBudget.flagshipMaximumPositionCount)
        XCTAssertEqual(try K3GenerationStateMemory(config: config).maximumPositionCount, 1_048_576)
    }

    /// The 64-token Mac ceiling is gone; 64 remains the default a new chat asks
    /// for. The iOS two-token tier is gone too: the model's limit on every
    /// device, two tokens the default the iOS floor is priced for.
    func testTheMacPolicyStatesTheModelsLimitAndA64TokenDefault() {
        let mac = K3ProductMemoryBudget.macOSProductPolicy
        XCTAssertEqual(mac.maximumNewTokens, 1_048_576)
        XCTAssertEqual(mac.defaultNewTokens, 64)
        let phone = K3ProductMemoryBudget.iOSExperimentalPolicy
        XCTAssertEqual(phone.maximumNewTokens, 1_048_576)
        XCTAssertEqual(phone.defaultNewTokens, 2)
    }

    /// The table for the devices the product meets, at the model's floor and at
    /// the top rung (the device ceiling). The raw container; replies for a
    /// one-id prompt and for a 512-id prompt.
    func testTheReplyCeilingScalesWithTheBudget() throws {
        let (state, fixed) = try flagship()
        let mac = K3ProductMemoryBudget.macOSProductPolicy
        let phone = K3ProductMemoryBudget.iOSExperimentalPolicy
        let rows: [(name: String, policy: K3ProductMemoryBudget.Policy, budget: UInt64,
            atOne: Int, at512: Int)] = [
            // Two tokens by arithmetic: the 5.80 GB ceiling does not fund the
            // 2.1 GB a longer reply is priced with.
            ("iPhone 8 GB, floor and top rung", phone, 5_800_000_000, 2, 2),
            // The iPad mini's own ceiling funds it, as the Mac's 11.6 GB does.
            ("iPad 11.60 GB, top rung", phone, 11_600_000_000, 77_688, 77_177),
            ("iPad 11.60 GB at the iOS floor", phone, 5_800_000_000, 2, 2),
            ("Mac, 8 GB floor", mac, 8_000_000_000, 12_584, 12_073),
            ("Mac 32 GB, top rung", mac, 32 * Self.gib, 489_287, 488_776),
            ("Mac 64 GB, top rung", mac, 64 * Self.gib, 1_048_576, 1_048_065),
            ("Mac 128 GB, top rung", mac, 128 * Self.gib, 1_048_576, 1_048_065),
            ("Mac 512 GB, top rung", mac, 512 * Self.gib, 1_048_576, 1_048_065),
        ]
        for row in rows {
            for (prompt, expected) in [(1, row.atOne), (512, row.at512)] {
                let ceiling = try K3ProductMemoryBudget.maximumNewTokens(
                    budgetBytes: row.budget, promptTokenCount: prompt, state: state,
                    fixedBytes: fixed, policy: row.policy)
                XCTAssertEqual(ceiling, expected, "\(row.name), \(prompt)-id prompt")
            }
        }
    }

    /// A reply at the ceiling fits the run's own floor; one token more is
    /// refused, and the refusal names how much the budget lacks.
    func testAReplyAboveTheCeilingIsRefusedWithItsShortfall() throws {
        let (state, fixed) = try flagship()
        let mac = K3ProductMemoryBudget.macOSProductPolicy
        for budget in [8_000_000_000, 12 * Self.gib, 32 * Self.gib] as [UInt64] {
            for prompt in [1, 700, 9_000] {
                let ceiling = try K3ProductMemoryBudget.maximumNewTokens(
                    budgetBytes: budget, promptTokenCount: prompt, state: state,
                    fixedBytes: fixed, policy: mac)
                XCTAssertGreaterThan(ceiling, 0)
                let fits = try floorBytes(
                    state: state, fixed: fixed, prompt: prompt, reply: ceiling, policy: mac)
                XCTAssertLessThanOrEqual(fits, budget)
                let over = try floorBytes(
                    state: state, fixed: fixed, prompt: prompt, reply: ceiling + 1, policy: mac)
                XCTAssertGreaterThan(over, budget, "\(budget) B, \(prompt)-id prompt")
                // The shortfall is one MLA position at most.
                XCTAssertLessThanOrEqual(over - budget, state.mlaBytesPerCachedPosition)
            }
        }
    }

    /// The position limit ends the ceiling on a budget large enough to hold
    /// every position.
    func testThePositionLimitBoundsTheCeiling() throws {
        let (state, fixed) = try flagship()
        let mac = K3ProductMemoryBudget.macOSProductPolicy
        XCTAssertEqual(
            try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: 512 * Self.gib, promptTokenCount: 1_048_576, state: state,
                fixedBytes: fixed, policy: mac),
            1)
        XCTAssertEqual(
            try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: 512 * Self.gib, promptTokenCount: 1_048_577, state: state,
                fixedBytes: fixed, policy: mac),
            0)
    }

    /// Below the floor nothing fits, and the answer is 0 rather than a
    /// negative count; a floor that cannot be represented is refused.
    func testABudgetBelowTheFloorHoldsNoReply() throws {
        let (state, fixed) = try flagship()
        let mac = K3ProductMemoryBudget.macOSProductPolicy
        let floor = try floorBytes(
            state: state, fixed: fixed, prompt: 1, reply: 1, policy: mac)
        XCTAssertEqual(
            try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: floor - 1, promptTokenCount: 1, state: state,
                fixedBytes: fixed, policy: mac),
            0)
        XCTAssertGreaterThan(
            try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: floor, promptTokenCount: 1, state: state,
                fixedBytes: fixed, policy: mac),
            0)
        XCTAssertThrowsError(
            try K3ProductMemoryBudget.maximumNewTokens(
                budgetBytes: 0, promptTokenCount: 1, state: state, fixedBytes: .max,
                policy: mac),
            "a floor that overflows is refused by name, never wrapped")
    }
}

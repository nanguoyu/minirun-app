import Foundation
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The dial and the run read one ladder: the rung a budget buys for a
/// conversation, the budget each rung needs, and how long a conversation a
/// budget holds, at artifact A's published geometry on several devices.
final class Qwen4DialLadderTests: XCTestCase {
    private static let gib: UInt64 = 1 << 30

    private func ladder(
        _ policy: Qwen4MemoryPolicy, residency: UInt64? = nil
    ) throws -> Qwen4DialLadder {
        Qwen4DialLadder(
            census: Qwen4MemoryPlanTests.realCensus("a"),
            config: try Qwen4MemoryPlanTests.realConfig("a"), policy: policy,
            residencyCeilingBytes: residency)
    }

    func testEachRungsBudgetIsItsPlanAtTheConversationsLength() throws {
        let ladder = try ladder(.forMac(memoryBytes: 64 * Self.gib))
        let points = ladder.snapPoints(positions: 4_096)
        XCTAssertEqual(points.map(\.rung), [.floor, .layerDense, .layerDenseAndHead, .everything])
        XCTAssertEqual(points.map(\.bytes), points.map(\.bytes).sorted())
        for (rung, bytes) in points {
            XCTAssertEqual(ladder.plan(rung, positions: 4_096).requiredBytes, bytes)
            // At exactly that budget the run takes that rung.
            XCTAssertEqual(ladder.choice(budgetBytes: bytes, positions: 4_096)?.rung, rung)
        }
        // A byte below the floor holds no rung.
        XCTAssertNil(ladder.choice(budgetBytes: points[0].bytes - 1, positions: 4_096))
        // A longer conversation moves every rung up.
        let longer = ladder.snapPoints(positions: 65_536)
        for (short, long) in zip(points, longer) { XCTAssertGreaterThan(long.bytes, short.bytes) }
    }

    func testABudgetBetweenTwoRungsBuysTheLowerOneAndALongerContext() throws {
        let ladder = try ladder(.forMac(memoryBytes: 64 * Self.gib))
        let points = ladder.snapPoints(positions: 4_096)
        let between = (points[1].bytes + points[2].bytes) / 2
        XCTAssertEqual(ladder.choice(budgetBytes: between, positions: 4_096)?.rung, .layerDense)
        // The floor at the same budget holds the longest conversation.
        let context = try XCTUnwrap(ladder.largestContext(budgetBytes: between))
        XCTAssertGreaterThan(context, 4_096)
        XCTAssertEqual(ladder.choice(budgetBytes: between, positions: context)?.rung, .floor)
        XCTAssertNil(ladder.choice(budgetBytes: between, positions: context + 1))
        XCTAssertEqual(ladder.replyCeiling(budgetBytes: between, promptTokens: 100), context - 99)
    }

    /// The every-expert rung is offered only where the GPU keeps its pinned
    /// bytes resident, as V4.1's expert rungs are.
    func testTheEveryExpertRungNeedsTheGPUToKeepIt() throws {
        let open = try ladder(.forMac(memoryBytes: 64 * Self.gib))
        let pinned = open.plan(.everything, positions: 1).pinnedBytes
        XCTAssertTrue(open.offers(.everything))
        let tight = try ladder(.forMac(memoryBytes: 64 * Self.gib), residency: pinned - 1)
        XCTAssertFalse(tight.offers(.everything))
        XCTAssertEqual(tight.offeredRungs.last, .layerDenseAndHead)
        XCTAssertEqual(
            tight.choice(budgetBytes: 60 * Self.gib, positions: 4_096)?.rung, .layerDenseAndHead)
        let roomy = try ladder(.forMac(memoryBytes: 64 * Self.gib), residency: pinned)
        XCTAssertEqual(roomy.choice(budgetBytes: 60 * Self.gib, positions: 4_096)?.rung, .everything)
    }

    /// The device's own limits, never a constant: an iPhone, the iPad mini
    /// and a 512 GiB Mac at their own ceilings, and the context grows with the
    /// device.
    func testTheContextAndTheRungFollowTheDevice() throws {
        let iPhone = try ladder(.iPhone8GB)
        let iPad = try ladder(.iPadMini)
        let mac = try ladder(.forMac(memoryBytes: 512 * Self.gib))
        let phoneCeiling = Qwen4MemoryPolicy.iPhone8GB.resolvedCeilingBytes
        let padCeiling = Qwen4MemoryPolicy.iPadMini.resolvedCeilingBytes
        let phone = try XCTUnwrap(iPhone.largestContext(budgetBytes: phoneCeiling))
        let pad = try XCTUnwrap(iPad.largestContext(budgetBytes: padCeiling))
        XCTAssertGreaterThan(pad, phone)
        XCTAssertEqual(mac.largestContext(budgetBytes: 512 * Self.gib), 1_048_576)
        XCTAssertEqual(
            iPhone.choice(budgetBytes: phoneCeiling, positions: 4_096)?.rung, .layerDenseAndHead)
        XCTAssertEqual(mac.choice(budgetBytes: 512 * Self.gib, positions: 4_096)?.rung, .everything)
        // The model's own limit holds the conversation, whatever the budget.
        XCTAssertNil(mac.choice(budgetBytes: 512 * Self.gib, positions: 1_048_577))
    }
}

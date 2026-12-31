import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The Floor preset admits the turn it is set for. A chat at Floor was
/// refused on every turn by 0.8 to 3 MB: the dial priced the conversation so
/// far and the reply limit, and the message being sent added its own ids.
/// Walked on every device policy, for both artifacts, through both checks a
/// turn passes: the App's (the floor's plan at the prompt and the reply
/// limit, `BudgetPlan.refusal`) and the run's (`Qwen4DialLadder.choice`).
final class Qwen4FloorPresetTests: XCTestCase {
    static let devices: [(String, Qwen4MemoryPolicy)] = {
        let listed: [(String, Qwen4MemoryPolicy)] = [
            ("iOS 5.80 GB", Qwen4MemoryPolicy.forIOS(processLimitBytes: 6 << 30)),
            ("iOS 11.6 GB", Qwen4MemoryPolicy.forIOS(processLimitBytes: 12 << 30)),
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

    /// The standing question's first prompt (30 ids), its reference reply
    /// (37 ids, ending at `<|im_end|>`), and a short follow-up's ids.
    static let firstPrompt = 30
    static let firstReply = 37
    static let followUp = 20

    /// The App's check: the floor's plan at the whole prompt the turn sends
    /// and the reply limit, as `AppModel` prices a conversation.
    private func appAdmits(
        _ ladder: Qwen4DialLadder, budget: UInt64, promptTokens: Int, replyLimit: Int
    ) -> Bool {
        ladder.plan(.floor, positions: promptTokens + replyLimit).requiredBytes <= budget
    }

    func testAFloorPresetAdmitsAFirstTurnAndAContinuedSecondOnEveryDevice() throws {
        let reply = Qwen4DecodeRunner.defaultNewTokens
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            for (device, policy) in Self.devices {
                let label = "\(layout.uppercased()) \(device)"
                let ladder = Qwen4DialLadder(
                    census: census, config: config, policy: policy, residencyCeilingBytes: nil)
                // A new chat: no prompt yet, the default reply limit.
                let before = reply
                let floor = ladder.floorMinimum(positions: before)
                XCTAssertLessThanOrEqual(floor, policy.resolvedCeilingBytes, label)
                // What Floor was: the floor at the conversation so far, which
                // the first message's own ids put out of reach.
                let old = try XCTUnwrap(ladder.snapPoints(positions: before).first?.bytes)
                XCTAssertFalse(
                    appAdmits(ladder, budget: old, promptTokens: Self.firstPrompt, replyLimit: reply),
                    "\(label): the old Floor admitted the first turn")
                XCTAssertGreaterThan(floor, old, label)

                // The first turn.
                XCTAssertTrue(
                    appAdmits(ladder, budget: floor, promptTokens: Self.firstPrompt, replyLimit: reply),
                    label)
                let first = try XCTUnwrap(
                    ladder.choice(
                        budgetBytes: floor, positions: Self.firstPrompt + reply - 1,
                        blockTokens: Self.firstPrompt), label)
                XCTAssertEqual(first.rung, .floor, label)

                // The second, continued from the first: the App prices the
                // whole rendering (prompt, reply, the closing id, the
                // follow-up); the run feeds the reply's last id, the closing
                // id and the follow-up after what the state holds.
                let rendering = Self.firstPrompt + Self.firstReply + 1 + Self.followUp
                XCTAssertTrue(
                    appAdmits(ladder, budget: floor, promptTokens: rendering, replyLimit: reply),
                    label)
                let held = Self.firstPrompt + Self.firstReply - 1
                let fed = 1 + Self.followUp
                let second = try XCTUnwrap(
                    ladder.choice(
                        budgetBytes: floor, positions: held + fed + reply - 1, blockTokens: fed),
                    label)
                XCTAssertEqual(second.rung, .floor, label)
                print(
                    "Qwen4 Floor preset, \(label): \(floor) B (was \(old) B, +\(floor - old) B); "
                        + "first turn head window \(first.headWindowTiles), depth \(first.readAheadDepth)")
            }
        }
    }

    /// The minimum is the plan the admission prices, at the conversation and
    /// the allowance: the same function, so the two cannot drift.
    func testTheFloorMinimumIsTheFloorsPlanAtTheConversationAndTheAllowance() throws {
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        let census = Qwen4MemoryPlanTests.realCensus("a")
        let ladder = Qwen4DialLadder(
            census: census, config: config, policy: Self.devices[0].1, residencyCeilingBytes: nil)
        XCTAssertEqual(Qwen4DialLadder.floorTurnAllowanceTokens, 2_048)
        for positions in [1, 4_096, 32_768] {
            XCTAssertEqual(
                ladder.floorMinimum(positions: positions),
                ladder.plan(.floor, positions: positions + 2_048).requiredBytes)
        }
        // Clamped at the model's own limit.
        XCTAssertEqual(
            ladder.floorMinimum(positions: config.maximumPositionCount),
            ladder.plan(.floor, positions: config.maximumPositionCount).requiredBytes)
    }

    // MARK: - Floor with the head window and the read-ahead

    /// Every device's Floor preset, for both artifacts: the minimum and what
    /// the widest window and the head-and-a-step read-ahead add; a first turn
    /// at it runs with that window and read-ahead, and a continued turn keeps
    /// them.
    func testTheFloorPresetHoldsTheWidestWindowAndTheHeadAhead() throws {
        let reply = Qwen4DecodeRunner.defaultNewTokens
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            let depth = layout == "a" ? 7 : 9
            for (device, policy) in Self.devices {
                let label = "\(layout.uppercased()) \(device)"
                let ladder = Qwen4DialLadder(
                    census: census, config: config, policy: policy, residencyCeilingBytes: nil)
                XCTAssertEqual(
                    ladder.floorStreamBytes,
                    UInt64(census.widestHeadWindowTiles - 1) * census.headTileBytes
                        + UInt64(depth) * census.largestLayerDenseBytes, label)
                XCTAssertEqual(ladder.floorStreamBytes, layout == "a" ? 570_807_808 : 715_147_776)
                let minimum = ladder.floorMinimum(positions: reply)
                let floor = ladder.floorPreset(positions: reply)
                XCTAssertEqual(floor, minimum + ladder.floorStreamBytes, label)
                // The lowest the dial goes and the refusal line are the
                // conversation's own minimum, below the preset.
                let lowest = try XCTUnwrap(ladder.snapPoints(positions: reply).first?.bytes)
                XCTAssertLessThan(lowest, minimum, label)

                let first = try XCTUnwrap(
                    ladder.choice(
                        budgetBytes: floor, positions: Self.firstPrompt + reply - 1,
                        blockTokens: Self.firstPrompt), label)
                XCTAssertEqual(first.rung, .floor, label)
                XCTAssertEqual(first.headWindowTiles, census.widestHeadWindowTiles, label)
                XCTAssertEqual(first.readAheadDepth, depth, label)
                XCTAssertEqual(
                    first.streamSchedule,
                    Qwen4StreamSchedule(
                        readAheadBytes: UInt64(depth) * census.largestLayerDenseBytes,
                        headWindowTiles: census.widestHeadWindowTiles,
                        readsInFlight: first.readsInFlight), label)
                let held = Self.firstPrompt + Self.firstReply - 1
                let fed = 1 + Self.followUp
                let second = try XCTUnwrap(
                    ladder.choice(
                        budgetBytes: floor, positions: held + fed + reply - 1, blockTokens: fed),
                    label)
                XCTAssertEqual(second.rung, .floor, label)
                XCTAssertEqual(second.streamSchedule, first.streamSchedule, label)
            }
        }
    }

    /// Where the device's ceiling holds the minimum but not the window and
    /// the read-ahead, the preset is the minimum, and a first turn is still
    /// admitted at it.
    func testWithoutRoomForTheStreamsTheFloorPresetIsTheMinimum() throws {
        let reply = Qwen4DecodeRunner.defaultNewTokens
        for layout in ["a", "b"] {
            let config = try Qwen4MemoryPlanTests.realConfig(layout)
            let census = Qwen4MemoryPlanTests.realCensus(layout)
            var policy = Self.devices[0].1
            let probe = Qwen4DialLadder(
                census: census, config: config, policy: policy, residencyCeilingBytes: nil)
            let minimum = probe.floorMinimum(positions: reply)
            policy.deviceCeilingBytes = minimum + probe.floorStreamBytes - 1
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: policy, residencyCeilingBytes: nil)
            let floor = ladder.floorPreset(positions: reply)
            XCTAssertEqual(floor, minimum, layout)
            let first = try XCTUnwrap(
                ladder.choice(
                    budgetBytes: floor, positions: Self.firstPrompt + reply - 1,
                    blockTokens: Self.firstPrompt), layout)
            XCTAssertEqual(first.rung, .floor, layout)
            XCTAssertLessThan(first.readAheadDepth, layout == "a" ? 7 : 9, layout)
            // With one byte more of ceiling, the preset holds both.
            policy.deviceCeilingBytes = minimum + probe.floorStreamBytes
            XCTAssertEqual(
                Qwen4DialLadder(
                    census: census, config: config, policy: policy, residencyCeilingBytes: nil
                ).floorPreset(positions: reply),
                minimum + probe.floorStreamBytes, layout)
        }
    }

    /// Clean-mapped containers (such as oQ3e-mtp and oQ4e-mtp on internal
    /// iPhone/iPad/Mac storage) already enter `.layerDenseAndHead` at
    /// `floorMinimum` with zero head-window and dense read-ahead buffers, so
    /// `floorPreset` does not add unused `floorStreamBytes` above `floorMinimum`.
    func testCleanMappedContainersDoNotInflateFloorPresetWithStreamBytes() throws {
        let reply = Qwen4DecodeRunner.defaultNewTokens
        let config = try Qwen4MemoryPlanTests.realConfig("a")
        var census = Qwen4MemoryPlanTests.realCensus("a")
        census.cleanMapping = Qwen4CleanMappingCensus(
            layerDenseBytes: census.layerDenseBytes,
            finalMixerBytes: census.finalMixerBytes,
            headBytes: census.headBytes,
            mtpDenseBytes: census.mtpDenseBytes)
        for (device, policy) in Self.devices {
            let ladder = Qwen4DialLadder(
                census: census, config: config, policy: policy, residencyCeilingBytes: nil)
            let minimum = ladder.floorMinimum(positions: reply)
            let floor = ladder.floorPreset(positions: reply)
            XCTAssertEqual(floor, minimum, device)
            let chosen = try XCTUnwrap(
                ladder.choice(
                    budgetBytes: floor, positions: Self.firstPrompt + reply - 1,
                    blockTokens: Self.firstPrompt), device)
            XCTAssertEqual(chosen.rung, .layerDenseAndHead, device)
            XCTAssertEqual(chosen.headWindowTiles, 0, device)
            XCTAssertEqual(chosen.readAheadDepth, 0, device)
        }
    }
}

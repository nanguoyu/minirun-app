import Foundation
import MLX
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// The chat's session feeds what ``Qwen4Conversation`` feeds, turn for turn,
/// and leaves a state that continues after a stop between two tokens.
final class Qwen4ChatSessionTests: XCTestCase {
    /// The fixture's vocabulary is 1,024 ids: its own last two stand for
    /// `<|im_end|>` and `<|endoftext|>`.
    private let stops = [1_023, 1_022]

    private static var scratch: URL?
    private static var containers: [String: URL] = [:]

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("chat-session")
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

    private func model(_ layout: String) throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        return try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.containers[layout])),
            options: options)
    }

    /// Two turns, the second at an offset in passes of the plan's length: the
    /// same fed ids, the same generated ids and the same positions as the
    /// stated runs' entry.
    func testTwoTurnsEqualTheConversationsTwoTurns() throws {
        for layout in ["a", "b"] {
            let model = try model(layout)
            let reference = try Qwen4ModelFixture.reference(layout)
            let conversation = try Qwen4Conversation(model: model, passTokens: 3, stopTokenIDs: stops)
            let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
            let second = [17, 401, 9, 33, 250]

            let expected1 = try conversation.respond(to: reference.prompt, maxNewTokens: 3)
            let turn1 = try session.respond(
                model: model, to: reference.prompt, maxNewTokens: 3, passTokens: 3)
            XCTAssertEqual(turn1.generatedTokenIDs, expected1.generatedTokenIDs, layout)
            XCTAssertEqual(turn1.passes, expected1.passes, layout)
            XCTAssertEqual(turn1.endPosition, expected1.endPosition, layout)

            let expected2 = try conversation.respond(to: second, maxNewTokens: 3)
            let turn2 = try session.respond(model: model, to: second, maxNewTokens: 3, passTokens: 3)
            XCTAssertEqual(turn2.fedTokenIDs, expected2.fedTokenIDs, layout)
            XCTAssertEqual(turn2.generatedTokenIDs, expected2.generatedTokenIDs, layout)
            XCTAssertEqual(turn2.endPosition, expected2.endPosition, layout)
            XCTAssertEqual(session.consumedTokenIDs, conversation.consumedTokenIDs, layout)
            XCTAssertEqual(session.pendingTokenID, conversation.pendingTokenID, layout)
            let closes = session.pendingTokenID == stops[0] ? 0 : 1
            XCTAssertEqual(session.fedTokenIDs(for: [1]).count, 2 + closes, layout)
            XCTAssertEqual(
                session.positions(afterTurnOf: [1], maxNewTokens: 4),
                conversation.consumedTokenIDs.count + 2 + closes + 3, layout)
        }
    }

    /// Each reply asks its decode steps once for a native dispatch profile:
    /// the request stands from the reply's first decode step until a native
    /// step takes it, here none (the fixture decodes through MLX's pass), and
    /// the reply withdraws it when it ends, so no later step outside a reply
    /// profiles.
    func testAReplyAsksItsDecodeStepsForOneDispatchProfile() throws {
        let model = try model("a")
        let reference = try Qwen4ModelFixture.reference("a")
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        var asked = [Bool]()
        let observer = Qwen4ChatSession.Observer(decodeStep: { _ in
            asked.append(model.nativeDispatchProfileRequested)
        })
        for turn in [reference.prompt, [17, 401, 9]] {
            asked = []
            XCTAssertFalse(model.nativeDispatchProfileRequested)
            _ = try session.respond(
                model: model, to: turn, maxNewTokens: 3, passTokens: nil, observer: observer)
            XCTAssertEqual(asked, [true, true])
            XCTAssertFalse(model.nativeDispatchProfileRequested)
        }
    }

    /// A stop between two decode steps leaves the state a turn that reached
    /// that length leaves: the next turn closes the answer with `<|im_end|>`
    /// and continues it.
    func testAStopBetweenTwoTokensLeavesAStateThatContinues() throws {
        let model = try model("a")
        let reference = try Qwen4ModelFixture.reference("a")
        struct Stop: Error {}
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        var seen = [Int]()
        let observer = Qwen4ChatSession.Observer(
            checkpoint: { if seen.count == 2 { throw Stop() } },
            token: { _, id, _ in seen.append(id) })
        XCTAssertThrowsError(
            try session.respond(
                model: model, to: reference.prompt, maxNewTokens: 6, passTokens: nil,
                observer: observer)
        ) { error in
            let stopped = error as? Qwen4ChatSession.Stopped
            XCTAssertTrue(stopped?.underlying is Stop)
            XCTAssertEqual(stopped?.generatedTokenIDs, seen)
            XCTAssertEqual(stopped?.prefillCompleted, true)
        }
        XCTAssertTrue(session.isUsable)
        XCTAssertEqual(session.pendingTokenID, seen.last)
        XCTAssertEqual(session.consumedTokenIDs.count, reference.prompt.count + 1)

        let conversation = try Qwen4Conversation(model: model, stopTokenIDs: stops)
        let first = try conversation.respond(to: reference.prompt, maxNewTokens: 2)
        XCTAssertEqual(first.generatedTokenIDs, seen)
        let expected = try conversation.respond(to: [5, 6, 7], maxNewTokens: 3)
        let turn = try session.respond(model: model, to: [5, 6, 7], maxNewTokens: 3, passTokens: nil)
        XCTAssertEqual(turn.fedTokenIDs, expected.fedTokenIDs)
        XCTAssertEqual(turn.generatedTokenIDs, expected.generatedTokenIDs)
    }

    /// A stop inside the prefill leaves part of the turn fed: the session
    /// refuses to continue rather than continue from a state no history
    /// describes.
    func testAStopInsideThePrefillLeavesNoStateToContinue() throws {
        let model = try model("a")
        let reference = try Qwen4ModelFixture.reference("a")
        XCTAssertGreaterThan(reference.prompt.count, 2)
        struct Stop: Error {}
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        var passes = 0
        let observer = Qwen4ChatSession.Observer(
            checkpoint: {
                passes += 1
                if passes == 2 { throw Stop() }
            })
        XCTAssertThrowsError(
            try session.respond(
                model: model, to: reference.prompt, maxNewTokens: 2, passTokens: 2,
                observer: observer))
        XCTAssertFalse(session.isUsable)
        XCTAssertThrowsError(
            try session.respond(model: model, to: [1], maxNewTokens: 1, passTokens: nil))
    }

    func testAStopBeforeTheFirstPassChangesNothing() throws {
        let model = try model("a")
        struct Stop: Error {}
        let session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
        XCTAssertThrowsError(
            try session.respond(
                model: model, to: [1, 2, 3], maxNewTokens: 2, passTokens: nil,
                observer: Qwen4ChatSession.Observer(checkpoint: { throw Stop() })))
        XCTAssertTrue(session.isUsable)
        XCTAssertEqual(session.consumedTokenIDs, [])
        XCTAssertEqual(session.state.position, 0)
    }

    /// Restoring a `.qwen4session` into a fresh `Qwen4ChatSession` on a brand
    /// new `Qwen4Model` continues turn 2 with 0 bit diffs in ids, positions,
    /// and every step's logits vs in-memory continuation.
    func testRestoredChatSessionContinuesWithZeroBitDiffs() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-chat-session-restore-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        for layout in ["a", "b"] {
            let reference = try Qwen4ModelFixture.reference(layout)
            let second = [17, 401, 9, 33, 250]

            // In-memory baseline: Turn 1 -> Turn 2.
            let memModel = try model(layout)
            let memSession = try Qwen4ChatSession(model: memModel, stopTokenIDs: stops)
            let memTurn1 = try memSession.respond(
                model: memModel, to: reference.prompt, maxNewTokens: 3, passTokens: 3)
            let file = dir.appendingPathComponent("chat-\(layout).qwen4session")
            let binding = Qwen4SessionBinding.forContainer(memModel.container)
            try Qwen4SessionState.snapshot(
                state: memSession.state,
                consumedTokenIDs: memSession.consumedTokenIDs,
                pendingTokenID: memSession.pendingTokenID,
                turnCount: memSession.turnCount,
                model: memModel,
                binding: binding,
                to: file)

            var memLogits2 = [[Float]]()
            let memTurn2 = try memSession.respond(
                model: memModel, to: second, maxNewTokens: 3, passTokens: 3,
                observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                    memLogits2.append(logits)
                }))

            // Cold restore into a brand new model + chat session.
            let coldModel = try model(layout)
            let restored = try Qwen4SessionState.restore(
                from: file, model: coldModel, binding: binding)
            let coldSession = try Qwen4ChatSession(restored: restored, stopTokenIDs: stops)
            XCTAssertEqual(coldSession.turnCount, 1, layout)
            XCTAssertEqual(coldSession.pendingTokenID, memTurn1.generatedTokenIDs.last, layout)

            var coldLogits2 = [[Float]]()
            let coldTurn2 = try coldSession.respond(
                model: coldModel, to: second, maxNewTokens: 3, passTokens: 3,
                observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                    coldLogits2.append(logits)
                }))

            XCTAssertEqual(coldTurn2.fedTokenIDs, memTurn2.fedTokenIDs, layout)
            XCTAssertEqual(coldTurn2.passes, memTurn2.passes, layout)
            XCTAssertEqual(coldTurn2.generatedTokenIDs, memTurn2.generatedTokenIDs, layout)
            XCTAssertEqual(coldTurn2.endPosition, memTurn2.endPosition, layout)
            XCTAssertEqual(coldSession.consumedTokenIDs, memSession.consumedTokenIDs, layout)
            XCTAssertEqual(coldSession.pendingTokenID, memSession.pendingTokenID, layout)
            XCTAssertEqual(coldLogits2.count, memLogits2.count, layout)
            for (stepIdx, (a, b)) in zip(coldLogits2, memLogits2).enumerated() {
                XCTAssertEqual(
                    a.map(\.bitPattern), b.map(\.bitPattern),
                    "\(layout) turn 2 step \(stepIdx) logits differ")
            }
        }
    }

    /// A stop between speculative cycles at `temperature > 0` leaves a clean
    /// session state that continues turn 2 identically to `mtpDepth = 0`.
    func testTempGt0SpeculativeStopBetweenCyclesContinuesIdentically() throws {
        let reference = try Qwen4ModelFixture.reference("a")
        struct Stop: Error {}
        let sampling1 = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 31415)
        let sampling2 = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 27182)

        var specOptions = Qwen4ModelOptions()
        specOptions.activationDType = .float32
        specOptions.rowDequantization = .float32
        specOptions.verifyRows = 5
        specOptions.expertPoolSlots = 3 * 2 * 5
        let specModel = try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.containers["a"])),
            options: specOptions)
        try Qwen4MTPFixture.install(on: specModel)
        let specSession = try Qwen4ChatSession(model: specModel, stopTokenIDs: stops)
        var emitted = [Int]()
        var cyclesSeen = 0
        let observer = Qwen4ChatSession.Observer(
            checkpoint: { if cyclesSeen >= 1 { throw Stop() } },
            token: { _, id, _ in emitted.append(id) },
            cycle: { _, _, _ in cyclesSeen += 1 })
        XCTAssertThrowsError(
            try specSession.respond(
                model: specModel, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                mtpDepth: 3, sampling: sampling1, observer: observer)
        ) { error in
            let stopped = error as? Qwen4ChatSession.Stopped
            XCTAssertTrue(stopped?.underlying is Stop)
            XCTAssertEqual(stopped?.prefillCompleted, true)
            XCTAssertEqual(stopped?.generatedTokenIDs, emitted)
        }
        XCTAssertTrue(specSession.isUsable)
        XCTAssertGreaterThanOrEqual(emitted.count, 2)

        // Compare against depth=0 stopped at the exact same token count, then continue turn 2.
        let baseModel = try model("a")
        let baseSession = try Qwen4ChatSession(model: baseModel, stopTokenIDs: stops)
        let baseTurn1 = try baseSession.respond(
            model: baseModel, to: reference.prompt, maxNewTokens: emitted.count, passTokens: 4,
            mtpDepth: 0, sampling: sampling1)
        XCTAssertEqual(emitted, baseTurn1.generatedTokenIDs)
        XCTAssertEqual(specSession.consumedTokenIDs, baseSession.consumedTokenIDs)
        XCTAssertEqual(specSession.pendingTokenID, baseSession.pendingTokenID)

        let baseTurn2 = try baseSession.respond(
            model: baseModel, to: [5, 6, 7], maxNewTokens: 6, passTokens: 4,
            mtpDepth: 0, sampling: sampling2)
        let specTurn2 = try specSession.respond(
            model: specModel, to: [5, 6, 7], maxNewTokens: 6, passTokens: 4,
            mtpDepth: 3, sampling: sampling2)
        XCTAssertNotNil(specTurn2.mtp)
        XCTAssertEqual(specTurn2.generatedTokenIDs, baseTurn2.generatedTokenIDs)
        XCTAssertEqual(specSession.consumedTokenIDs, baseSession.consumedTokenIDs)
    }
}

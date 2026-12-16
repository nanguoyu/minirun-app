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
}

import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import XCTest

@testable import MinirunApp

/// A reply that thought is drawn as its answer, with its reasoning apart in a
/// row above it, split at the markers the model's runtime declares. What is
/// stored, and what the next turn's prompt carries, stay as the model wrote
/// them.
@MainActor
final class ThinkingApartTests: XCTestCase {

    private let markers = Qwen4DecodeRunner.thinkingMarkers

    // MARK: What the runtime declares

    /// The split is the runtime's, not a model name's: Qwen4's runner
    /// declares the tags its chat template writes, a runner that does not
    /// think declares none, and the App reads them from the capabilities.
    func testTheMarkersAreWhatTheRuntimeDeclares() throws {
        XCTAssertEqual(
            Qwen4DecodeRunner().capabilities.thinkingMarkers,
            ThinkingMarkers(open: "<think>", close: "</think>"))
        let model = Self.model()
        XCTAssertEqual(model.thinkingMarkers(for: .qwen4_35BA3B), markers)
        XCTAssertNil(model.thinkingMarkers(for: .deepseekV41Flash))
        // A model that declares none has its text drawn as it is.
        let parts = ReplyParts("a</think>b", markers: nil, thought: true)
        XCTAssertNil(parts.reasoning)
        XCTAssertEqual(parts.answer, "a</think>b")
    }

    // MARK: The split

    func testAReplyThatThoughtIsItsAnswerWithItsReasoningApart() {
        let parts = ReplyParts(
            "The sky scatters blue.\n</think>\n\nBlue light scatters most.",
            markers: markers, thought: true)
        XCTAssertEqual(parts.reasoning, "The sky scatters blue.")
        XCTAssertEqual(parts.answer, "Blue light scatters most.")
        XCTAssertTrue(parts.reasoningClosed)
        XCTAssertFalse(parts.endedBeforeAnswer)
        for text in [parts.answer, parts.reasoning ?? ""] {
            XCTAssertFalse(text.contains("<think>"), text)
            XCTAssertFalse(text.contains("</think>"), text)
        }
        // A model that writes its own opening tag loses it too.
        let opened = ReplyParts("<think>Hm.</think>Yes.", markers: markers, thought: true)
        XCTAssertEqual(opened.reasoning, "Hm.")
        XCTAssertEqual(opened.answer, "Yes.")
    }

    /// While the model thinks, everything written so far is reasoning and
    /// there is no answer yet; the moment it closes its reasoning, the answer
    /// has begun.
    func testAReplyStillThinkingIsAllReasoning() {
        // Before the first word there is nothing to open: no row beside
        // "Reading".
        XCTAssertNil(ReplyParts("", markers: markers, thought: true).reasoning)
        XCTAssertNil(ReplyParts("</think>Yes.", markers: markers, thought: true).reasoning)
        let thinking = ReplyParts("The question asks", markers: markers, thought: true)
        XCTAssertEqual(thinking.reasoning, "The question asks")
        XCTAssertEqual(thinking.answer, "")
        XCTAssertFalse(thinking.reasoningClosed)

        let started = ReplyParts("The question asks.</think>", markers: markers, thought: true)
        XCTAssertTrue(started.reasoningClosed)
        XCTAssertEqual(started.answer, "")
        XCTAssertEqual(started.reasoning, "The question asks.")
    }

    /// A reply that reached its length inside its reasoning is all reasoning,
    /// and says it ended before an answer.
    func testAReplyThatEndedInsideItsThinkingSaysSo() {
        let parts = ReplyParts("The question asks why", markers: markers, thought: true)
        XCTAssertTrue(parts.endedBeforeAnswer)
        XCTAssertEqual(parts.answer, "")
        // The length reached on the closing tag itself: still no answer.
        let closed = ReplyParts("The question asks why.\n</think>\n\n", markers: markers, thought: true)
        XCTAssertTrue(closed.reasoningClosed)
        XCTAssertTrue(closed.endedBeforeAnswer)
        // An answer, however short, is an answer.
        XCTAssertFalse(ReplyParts("Hm.</think>Yes.", markers: markers, thought: true).endedBeforeAnswer)
    }

    /// A reply written at Off has no reasoning, and no row.
    func testAReplyThatDidNotThinkHasNoRow() {
        let parts = ReplyParts("Blue light scatters most.", markers: markers, thought: nil)
        XCTAssertNil(parts.reasoning)
        XCTAssertEqual(parts.answer, "Blue light scatters most.")
        XCTAssertFalse(parts.endedBeforeAnswer)
    }

    // MARK: What is stored

    /// A reply written at High is stored as the model wrote it, closing tag
    /// and all, and marked as written at a level that thinks; the transcript
    /// draws its answer and its reasoning apart.
    func testAReplyWrittenAtAThinkingLevelIsStoredAsWrittenAndMarked() throws {
        let model = AppModel.reviewFixture(
            .chatThought, arguments: [],
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!)
        let id = try XCTUnwrap(model.conversations.first?.id)
        try waitUntil { !model.isRunning(id) && model.conversation(id)?.messages.count == 2 }
        let reply = try XCTUnwrap(model.conversation(id)?.messages.last)
        XCTAssertEqual(reply.role, .assistant)
        XCTAssertEqual(reply.thought, true)
        XCTAssertEqual(reply.text, PreviewReplies.thought.map(\.text).joined())
        XCTAssertTrue(reply.text.contains("</think>"), "the stored text lost its closing tag")

        let parts = ReplyParts(
            reply.text, markers: model.thinkingMarkers(for: .qwen4_35BA3B), thought: reply.thought)
        XCTAssertTrue(try XCTUnwrap(parts.reasoning).hasPrefix("The question asks"))
        XCTAssertTrue(parts.answer.hasPrefix("Air molecules scatter"), parts.answer)
        XCTAssertEqual(MessageBlock.copiedText(reply, markers: markers), parts.answer)
    }

    /// A reply written at Off is not marked.
    func testAReplyWrittenAtOffIsNotMarked() throws {
        let model = AppModel.reviewFixture(
            .chatFinished, arguments: [],
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!)
        let id = try XCTUnwrap(model.conversations.first?.id)
        try waitUntil { !model.isRunning(id) && model.conversation(id)?.messages.count == 2 }
        XCTAssertNil(try XCTUnwrap(model.conversation(id)?.messages.last).thought)
    }

    /// A chat stored by build 2026120901, whose replies carry no mark, opens
    /// with a thinking reply's two parts apart: its closing tag is enough.
    /// Its stored text, and the prompt of a next turn, are what they were.
    func testAChatStoredByBuild2026120901OpensWithTheTwoPartsApart() throws {
        // A reply as build 2026120901 wrote it: the keys it had, no more.
        let stored = """
            {"id":"6B1C8B0E-3F7B-4C0A-9E57-0B3F1E7C2A11","role":"assistant",\
            "text":"The user asks about the sky.\\n</think>\\n\\nBlue light scatters most.",\
            "createdAt":"2026-12-09T10:00:00Z","tokenIDs":[]}
            """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let reply = try decoder.decode(Message.self, from: Data(stored.utf8))
        XCTAssertNil(reply.thought)
        let parts = ReplyParts(reply.text, markers: markers, thought: reply.thought)
        XCTAssertEqual(parts.reasoning, "The user asks about the sky.")
        XCTAssertEqual(parts.answer, "Blue light scatters most.")
        XCTAssertEqual(MessageBlock.copiedText(reply, markers: markers), "Blue light scatters most.")

        // The stored text is what it was, and the next turn's prompt splits
        // it for the template as it did.
        XCTAssertEqual(reply.text, "The user asks about the sky.\n</think>\n\nBlue light scatters most.")
        XCTAssertEqual(
            Qwen4ProductTokenizer.message(for: PromptTurn(role: .assistant, text: reply.text)),
            .assistant("\n\nBlue light scatters most.", reasoning: "The user asks about the sky.\n"))
    }

    // MARK: Copy and VoiceOver

    /// Copy takes the answer; what VoiceOver reads of the reply is the answer
    /// too. The reasoning is copied from its own row.
    func testCopyTakesTheAnswer() {
        let reply = Message(
            role: .assistant, text: "Hm, blue.</think>Blue light scatters most.", thought: true)
        XCTAssertEqual(MessageBlock.copiedText(reply, markers: markers), "Blue light scatters most.")
        XCTAssertEqual(
            MessageBlock.spokenText(reply, markers: markers), "Blue light scatters most.")
        XCTAssertEqual(ThinkingRowText.copy, "Copy Reasoning")
    }

    // MARK: Helpers

    private func waitUntil(
        timeout: TimeInterval = 20, _ condition: () -> Bool,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            guard Date() < deadline else {
                XCTFail("timed out", file: file, line: line)
                return
            }
            RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        }
    }

    private static func model() -> AppModel {
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let entries = CatalogFixtures.productPreview
        let snapshot = CatalogFixtures.productPreviewSnapshot
        return AppModel(
            entries: entries,
            catalogSnapshot: snapshot,
            runtimes: .preview(entries: entries),
            store: ConversationStore(
                directory: URL(fileURLWithPath: NSTemporaryDirectory())
                    .appendingPathComponent("ThinkingApartTests-\(UUID().uuidString)", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: .preview(entries: entries),
            installed: AppModel.previewInstalledModels(
                models: [.qwen4_35BA3B, .deepseekV41Flash], snapshot: snapshot,
                verification: .fullyVerified, storage: storage),
            seedRecordedRuns: false,
            startDiscovery: false)
    }
}

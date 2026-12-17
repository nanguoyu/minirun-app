import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import XCTest

@testable import MinirunApp

/// A conversation's saved generation state: where it lives, which changes keep
/// it, and which discard it so the next turn replays (ADR 0023).
@MainActor
final class ConversationSessionTests: XCTestCase {
    private var root: URL!
    private var store: ConversationStore!

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunSessionTests-\(UUID().uuidString)", isDirectory: true)
        store = ConversationStore(
            directory: root.appendingPathComponent("Conversations", isDirectory: true))
        try store.createDirectoryIfNeeded()
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private var sessions: ConversationSessionStore {
        ConversationSessionStore(besideConversationsIn: store)
    }

    private func writeSessionFile(for id: UUID) throws {
        let url = try XCTUnwrap(sessions.fileURL(for: id))
        XCTAssertTrue(ConversationSessionStore.ensureDirectory(for: url))
        try Data("state".utf8).write(to: url)
    }

    private func conversation(_ messages: [Message], model: ModelID = .kimiK3) -> Conversation {
        Conversation(
            settings: ConversationSettings(model: model, memoryBudgetBytes: 8 << 30),
            messages: messages)
    }

    // MARK: - The store

    func testAFileLivesBesideTheConversationsAndOnlyWhenTheyAreKept() throws {
        let id = UUID()
        XCTAssertEqual(
            sessions.fileURL(for: id),
            root.appendingPathComponent("Sessions", isDirectory: true)
                .appendingPathComponent("\(id.uuidString).v41session"))
        XCTAssertEqual(
            sessions.fileURL(for: id, model: .qwen4_35BA3B),
            root.appendingPathComponent("Sessions", isDirectory: true)
                .appendingPathComponent("\(id.uuidString).qwen4session"))
        XCTAssertEqual(
            sessions.fileURL(for: id, model: .deepseekV41Flash),
            root.appendingPathComponent("Sessions", isDirectory: true)
                .appendingPathComponent("\(id.uuidString).v41session"))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent("Sessions").path),
            "naming a file creates nothing")
        let ephemeral = ConversationSessionStore(besideConversationsIn: .ephemeral())
        XCTAssertFalse(ephemeral.isPersistent)
        XCTAssertNil(ephemeral.fileURL(for: id))
        XCTAssertNil(ephemeral.fileURL(for: id, model: .qwen4_35BA3B))
    }

    func testOrphansGoAndAConversationsOwnFileStays() throws {
        let kept = UUID()
        let gone = UUID()
        let keptQwen4 = UUID()
        let goneQwen4 = UUID()
        try writeSessionFile(for: kept)
        try writeSessionFile(for: gone)
        for id in [keptQwen4, goneQwen4] {
            let url = try XCTUnwrap(sessions.fileURL(for: id, model: .qwen4_35BA3B))
            XCTAssertTrue(ConversationSessionStore.ensureDirectory(for: url))
            try Data("qwen4state".utf8).write(to: url)
        }
        sessions.removeOrphans(keeping: [kept, keptQwen4])
        XCTAssertTrue(sessions.exists(for: kept))
        XCTAssertFalse(sessions.exists(for: gone))
        XCTAssertTrue(sessions.exists(for: keptQwen4, model: .qwen4_35BA3B))
        XCTAssertTrue(sessions.exists(for: keptQwen4))
        XCTAssertFalse(sessions.exists(for: goneQwen4, model: .qwen4_35BA3B))
        sessions.delete(keptQwen4)
        XCTAssertFalse(sessions.exists(for: keptQwen4))
    }

    // MARK: - The rule

    func testOnlyAnAppendKeepsTheState() {
        let first = Message(role: .user, text: "what is the capital of austria")
        let answer = Message(role: .assistant, text: "The capital of Austria is Vienna.")
        let second = Message(role: .user, text: "and of hungary?")
        let before = conversation([first, answer])

        XCTAssertFalse(
            ConversationSessionStore.invalidates(before: before, after: before),
            "a rename or a budget leaves the transcript as it was")
        XCTAssertFalse(
            ConversationSessionStore.invalidates(
                before: before, after: conversation([first, answer, second])))

        var regenerated = before
        _ = regenerated.removeLastAssistantTurn()
        XCTAssertTrue(ConversationSessionStore.invalidates(before: before, after: regenerated))

        var edited = before
        edited.messages[0].text = "what is the capital of hungary"
        XCTAssertTrue(ConversationSessionStore.invalidates(before: before, after: edited))

        var removed = before
        removed.messages.remove(at: 0)
        XCTAssertTrue(ConversationSessionStore.invalidates(before: before, after: removed))

        var otherModel = before
        otherModel.settings.model = .deepseekV41Flash
        XCTAssertTrue(ConversationSessionStore.invalidates(before: before, after: otherModel))

        var otherBudget = before
        otherBudget.settings.memoryBudgetBytes = 15 << 30
        XCTAssertFalse(
            ConversationSessionStore.invalidates(before: before, after: otherBudget),
            "state does not depend on residency, so a budget keeps it")
    }

    // MARK: - The lifecycle, through the app model

    func testTheAppModelKeepsTheStateThroughAppendsAndBudgetsAndDropsItOnEverythingElse()
        throws
    {
        let model = AppModel.freshForTests(store: store)
        let id = try XCTUnwrap(model.newConversation())
        model.update(id) {
            $0.append(Message(role: .user, text: "what is the capital of austria"))
            $0.append(Message(role: .assistant, text: "Vienna."))
        }
        try writeSessionFile(for: id)

        model.update(id) { $0.append(Message(role: .user, text: "and of hungary?")) }
        XCTAssertTrue(sessions.exists(for: id), "a new turn keeps it")
        model.update(id) { $0.append(Message(role: .assistant, text: "Budapest.")) }
        XCTAssertTrue(sessions.exists(for: id), "a reply keeps it")
        model.setBudget(9 << 30, in: id)
        XCTAssertTrue(sessions.exists(for: id), "a budget keeps it")
        model.rename(id, to: "capitals")
        XCTAssertTrue(sessions.exists(for: id), "a title keeps it")

        // Regenerate drops the last reply before its turn starts; the turn
        // after it replays the transcript up to the turn being regenerated.
        model.update(id) { _ = $0.removeLastAssistantTurn() }
        XCTAssertFalse(sessions.exists(for: id), "regenerate discards it")

        try writeSessionFile(for: id)
        model.update(id) { $0.messages[0].text = "what is the capital of hungary" }
        XCTAssertFalse(sessions.exists(for: id), "an edited earlier message discards it")

        try writeSessionFile(for: id)
        model.update(id) { $0.settings.model = .deepseekV41Flash }
        XCTAssertFalse(sessions.exists(for: id), "another model discards it")

        try writeSessionFile(for: id)
        model.delete(id)
        XCTAssertFalse(sessions.exists(for: id), "deleting the conversation deletes it")
    }

    func testRegenerateThroughTheAppModelDiscardsTheState() async throws {
        let model = AppModel.freshForTests(store: store)
        let id = try XCTUnwrap(model.newConversation())
        model.send("first turn", in: id)
        // A stopped turn is still a recorded reply, and that is all this needs.
        model.stopTurn()
        for _ in 0..<1_000 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.hasActiveRun)
        XCTAssertEqual(model.conversation(id)?.messages.last?.role, .assistant)
        try writeSessionFile(for: id)
        model.regenerateLastTurn(in: id)
        XCTAssertFalse(sessions.exists(for: id))
        model.stopTurn()
        for _ in 0..<1_000 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
    }

    /// A reply the previous process never finished is recorded at launch as an
    /// interrupted turn, which appends, so its state stays for the next turn.
    /// A file whose conversation is gone does not.
    func testAnInterruptedReplyKeepsItsStateAndAnOrphanGoes() throws {
        let interrupted = conversation([Message(role: .user, text: "a reply that never ended")])
        try store.save(interrupted)
        try writeSessionFile(for: interrupted.id)
        let orphan = UUID()
        try writeSessionFile(for: orphan)

        let model = AppModel.freshForTests(store: store)
        let loaded = try XCTUnwrap(model.conversation(interrupted.id))
        XCTAssertEqual(loaded.messages.last?.failure, .interrupted)
        XCTAssertTrue(sessions.exists(for: interrupted.id))
        XCTAssertFalse(sessions.exists(for: orphan))
    }

    // MARK: - The ceiling

    /// The whole conversation is the prompt. Past the runtime's ceiling the
    /// next turn is refused in a sentence, before the transcript or the draft
    /// changes, and never answered by cutting earlier turns.
    func testAConversationPastThePromptCeilingIsRefusedInASentence() throws {
        let model = AppModel.freshForTests(runtimePromptTokenCeiling: 6, store: store)
        let id = try XCTUnwrap(model.newConversation())
        model.drafts[id] = "a question long enough to pass six preview ids"
        model.send("a question long enough to pass six preview ids", in: id)

        XCTAssertTrue(try XCTUnwrap(model.conversation(id)).messages.isEmpty)
        XCTAssertFalse(model.run.isRunning)
        XCTAssertEqual(model.drafts[id], "a question long enough to pass six preview ids")
        XCTAssertTrue(model.runPreparationReachedLength(for: id))
        let notice = try XCTUnwrap(model.runPreparationNotice(for: id))
        XCTAssertTrue(notice.text.hasPrefix("This chat has reached "), notice.text)
        XCTAssertTrue(notice.text.hasSuffix("'s length limit."), notice.text)
        XCTAssertEqual(notice.action, .newChat)
        XCTAssertEqual(model.runPreparationError(for: id), notice.text)
        let details = try XCTUnwrap(notice.details)
        XCTAssertTrue(details.hasPrefix("With this message the chat would be "), details)
        XCTAssertTrue(details.hasSuffix("reads at most 6 in one conversation."), details)

        // A turn that fits is not refused for its length.
        let roomy = AppModel.freshForTests(runtimePromptTokenCeiling: 512, store: store)
        let other = try XCTUnwrap(roomy.newConversation())
        roomy.send("short", in: other)
        XCTAssertFalse(roomy.runPreparationReachedLength(for: other))
        XCTAssertNil(roomy.runPreparationError(for: other))
        roomy.stopTurn()
    }

    func testTheSentenceNamesTheCountTheModelAndTheCeiling() {
        XCTAssertEqual(
            ConversationLengthRefusal(
                modelName: "DeepSeek V4.1 Flash", promptTokens: 530, ceiling: 512
            ).description,
            "With this message the chat would be 530 tokens, and DeepSeek V4.1 Flash reads "
                + "at most 512 in one conversation.")
        XCTAssertEqual(
            ConversationLengthRefusal(
                modelName: "DeepSeek V4.1 Flash", promptTokens: 530, ceiling: 512
            ).notice.text,
            "This chat has reached DeepSeek V4.1 Flash's length limit.")
    }

    // MARK: - V4.1's options

    func testAV41TurnStatesItsFirstTurnAndItsFile() throws {
        let tokenizer = PreviewTokenizer()
        let first = "what is the capital of austria"
        let chat = conversation(
            [
                Message(role: .user, text: first),
                Message(role: .assistant, text: "Vienna."),
                Message(role: .user, text: "and of hungary?"),
            ], model: .deepseekV41Flash)
        let file = try XCTUnwrap(sessions.fileURL(for: chat.id))
        let options = try XCTUnwrap(
            DeepSeekV41ProductRuntimeProvider.sessionOptions(
                for: chat, tokenizer: tokenizer, sessionFile: file))
        XCTAssertEqual(
            options.firstTurnTokenCount,
            try tokenizer.encode(turns: [PromptTurn(role: .user, text: first)]).count)
        XCTAssertEqual(options.restoreFrom, file)
        XCTAssertEqual(options.writeTo, file)
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: file.deletingLastPathComponent().path),
            "the runner's atomic replace needs the directory")
        XCTAssertEqual(
            options.checkpoint,
            DeepSeekV41SessionOptions.Checkpoint.capabilityDefault())

        // No file: the first-turn length still travels, so the turn replays.
        let unsaved = try XCTUnwrap(
            DeepSeekV41ProductRuntimeProvider.sessionOptions(
                for: chat, tokenizer: tokenizer, sessionFile: nil))
        XCTAssertNil(unsaved.restoreFrom)
        XCTAssertNil(unsaved.writeTo)
        XCTAssertEqual(unsaved.firstTurnTokenCount, options.firstTurnTokenCount)

        XCTAssertNil(
            try DeepSeekV41ProductRuntimeProvider.sessionOptions(
                for: conversation([], model: .deepseekV41Flash), tokenizer: tokenizer,
                sessionFile: file))
    }

    /// Two turns of a V4.1 chat as the App runs them (ADR 0023, amendment of
    /// 2026-12-05): the second message goes in as one block, from the id
    /// that closes the first answer to the end of its generation prefix, and
    /// a turn that finds no file rebuilds the same block.
    func testAV41SecondMessageIsOneBlockContinuedOrReplayed() throws {
        let tokenizer = TemplateTokenizer()
        let first = "what is the capital of austria"
        let answer = "The capital of Austria is Vienna."
        let second = "and of germany?"
        let chat = conversation(
            [
                Message(role: .user, text: first),
                Message(role: .assistant, text: answer),
                Message(role: .user, text: second),
            ], model: .deepseekV41Flash)
        let options = try XCTUnwrap(
            DeepSeekV41ProductRuntimeProvider.sessionOptions(
                for: chat, tokenizer: tokenizer, sessionFile: nil))
        let prompt = try PromptAssembler.assemble(conversation: chat, tokenizer: tokenizer)
            .tokenIDs
        let firstTurn = try tokenizer.encode(turns: [PromptTurn(role: .user, text: first)])
        let throughAnswer = try tokenizer.encode(turns: [
            PromptTurn(role: .user, text: first), PromptTurn(role: .assistant, text: answer),
        ])
        XCTAssertEqual(options.laterTurns, .block)
        XCTAssertEqual(options.firstTurnTokenCount, firstTurn.count)
        XCTAssertEqual(options.laterTurnBlocks, [(throughAnswer.count - 1)..<prompt.count])
        XCTAssertEqual(prompt[throughAnswer.count - 1], TemplateTokenizer.endOfSentence)

        // The first turn's run consumed its prompt and every answer id but
        // the closing one, which the model generated and never fed.
        let consumed = Array(prompt[..<(throughAnswer.count - 1)])
        let continued = try DeepSeekV41PromptSchedule.make(
            prompt: prompt, firstBlockTokens: firstTurn.count,
            restored: (consumed, firstTurn.count), laterTurns: options.laterTurns,
            laterTurnBlocks: options.laterTurnBlocks)
        XCTAssertEqual(continued.groups, [Array(prompt[(throughAnswer.count - 1)...])])
        XCTAssertEqual(continued.passCount(passTokens: 512), 1)

        let replayed = try DeepSeekV41PromptSchedule.make(
            prompt: prompt, firstBlockTokens: firstTurn.count, restored: nil,
            laterTurns: options.laterTurns, laterTurnBlocks: options.laterTurnBlocks)
        XCTAssertEqual(replayed.path, .replayed)
        XCTAssertEqual(replayed.groups.last, continued.groups.last)
        XCTAssertEqual(
            replayed.groups.dropLast().map(\.count),
            Array(repeating: 1, count: throughAnswer.count - 1 - firstTurn.count),
            "the answer's ids go one pass each, as they were generated")

        // A third message: one more block, the second's still named.
        let longer = conversation(
            chat.messages + [
                Message(role: .assistant, text: "Berlin."),
                Message(role: .user, text: "and of france?"),
            ], model: .deepseekV41Flash)
        let three = try XCTUnwrap(
            DeepSeekV41ProductRuntimeProvider.sessionOptions(
                for: longer, tokenizer: tokenizer, sessionFile: nil))
        XCTAssertEqual(three.laterTurnBlocks.count, 2)
        XCTAssertEqual(three.laterTurnBlocks.first, options.laterTurnBlocks.first)
    }
}

/// A stand-in with the V4.1 chat encoding's shape and made-up ids: a
/// beginning id, a user id and the text, an assistant id and a thinking-end
/// id after every user turn, and an answer closed by an end-of-sentence id.
private struct TemplateTokenizer: PromptTokenizing {
    static let beginning = 0
    static let endOfSentence = 1
    static let user = 2
    static let assistant = 3
    static let thinkingEnd = 4

    let provenance = "a test stand-in for the V4.1 chat encoding"
    let appliesChatTemplate = true

    func encode(turns: [PromptTurn]) throws -> [Int] {
        var ids = [Self.beginning]
        for (index, turn) in turns.enumerated() {
            let text = turn.text.unicodeScalars.map { 10 + Int($0.value) % 1_000 }
            switch turn.role {
            case .user:
                ids.append(Self.user)
                ids += text
                let next = index + 1 < turns.count ? turns[index + 1].role : nil
                if next != .user { ids += [Self.assistant, Self.thinkingEnd] }
            case .assistant:
                ids += text
                ids.append(Self.endOfSentence)
            }
        }
        return ids
    }

    func decode(tokenIDs: [Int]) -> String { "" }
}

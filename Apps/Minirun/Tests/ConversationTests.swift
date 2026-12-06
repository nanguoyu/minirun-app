import Darwin
import Foundation
import MinirunRunners
import StorageCore
import XCTest

@testable import MinirunKit
@testable import MinirunApp

/// The conversation layer: what is written to disk, what a title is derived
/// from, and — the one that keeps the settings split honest — that a default is
/// copied once and never consulted again.
final class ConversationStoreTests: XCTestCase {

    private var directory: URL!
    private var store: ConversationStore!

    override func setUpWithError() throws {
        directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunStoreTests-\(UUID().uuidString)", isDirectory: true)
        store = ConversationStore(directory: directory)
        try store.createDirectoryIfNeeded()
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func sample(title: String = "A chat") -> Conversation {
        var conversation = Conversation(
            title: title,
            settings: ConversationSettings(
                model: .kimiK3, memoryBudgetBytes: 5_800_000_000, maximumNewTokens: 1,
                deterministicReadAheadLayers: 1, telemetryDensity: .cockpit))
        conversation.append(Message(role: .user, text: "北京是中国的首都。请补全下一个词。"))
        conversation.append(
            Message(
                role: .assistant, text: "北京",
                telemetry: MessageTelemetry(
                    wallSeconds: 357.4, tokensPerSecond: 0.0028,
                    bytesPerToken: 188_600_000_000, peakFootprintBytes: 5_261_334_528,
                    declaredBudgetBytes: 5_800_000_000, budgetRespected: true,
                    logitsDigest: CatalogFixtures.deviceLogitsDigest, thermalState: "nominal"),
                tokenIDs: [3372]))
        return conversation
    }

    func testARoundTripKeepsEveryFieldTheTranscriptClaims() throws {
        let original = sample()
        try store.save(original)

        let loaded = store.load()
        XCTAssertTrue(loaded.failures.isEmpty, "nothing should have failed to decode")
        XCTAssertEqual(loaded.conversations.count, 1)

        let restored = try XCTUnwrap(loaded.conversations.first)
        XCTAssertEqual(restored.id, original.id)
        XCTAssertEqual(restored.title, original.title)
        XCTAssertEqual(restored.messages.count, 2)
        XCTAssertEqual(restored.messages[1].tokenIDs, [3372])
        XCTAssertEqual(restored.settings, original.settings)
        XCTAssertEqual(
            restored.messages[1].telemetry?.peakFootprintBytes, 5_261_334_528,
            "a byte count that changed in a round trip would make every receipt suspect")
        XCTAssertEqual(
            restored.updatedAt.timeIntervalSince1970,
            original.updatedAt.timeIntervalSince1970, accuracy: 1)
    }

    /// A turn's attribution is computed on the device that ran it and is gone
    /// when the run is. If the transcript does not keep it, the only way back to
    /// it is another 220-second token on the phone.
    func testATurnKeepsWhereItsTimeWentAcrossARoundTrip() throws {
        let prefill = RunPhaseSummary(
            passKind: .prefill, passIndex: 0, passSeconds: 220,
            terms: [
                RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 118, count: 13_248),
                RunPhaseTerm(name: RunPhaseTermName.expertGatherCompute, seconds: 31),
                RunPhaseTerm(
                    name: RunPhaseTermName.stagedRead, seconds: 96, isInsidePass: false),
                RunPhaseTerm(name: "aTermThisBuildDoesNotKnow", seconds: 4),
            ])
        let decode = RunPhaseSummary(
            passKind: .decode, passIndex: 1, passSeconds: 214,
            terms: [RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 110)])
        var conversation = sample()
        conversation.messages[1].telemetry?.phases = [prefill, decode]
        conversation.messages[1].telemetry?.prefillPhase = prefill
        conversation.messages[1].telemetry?.decodePhaseAggregate =
            RunPhaseSummary.aggregate([decode])
        try store.save(conversation)

        let restored = try XCTUnwrap(store.load().conversations.first)
        let telemetry = try XCTUnwrap(restored.messages[1].telemetry)
        XCTAssertEqual(telemetry.phases, [prefill, decode])
        XCTAssertEqual(telemetry.prefillPhase, prefill)
        XCTAssertEqual(telemetry.decodePhaseAggregate?.passCount, 1)
        XCTAssertEqual(
            telemetry.prefillPhase?.seconds(of: "aTermThisBuildDoesNotKnow"), 4,
            "a term this build cannot name is still this run's measurement")
        XCTAssertEqual(
            try XCTUnwrap(telemetry.prefillPhase).attributedSeconds, 153, accuracy: 1e-9,
            "the staged read overlaps the pass and is not part of it")
        XCTAssertEqual(
            try XCTUnwrap(telemetry.prefillPhase).unattributedSeconds, 67, accuracy: 1e-9)
    }

    /// Every turn recorded before the engines could publish a decomposition.
    func testATurnWrittenBeforeThePhaseSplitDecodesWithNone() throws {
        let current = Message(
            role: .assistant, text: "北京",
            telemetry: MessageTelemetry(
                wallSeconds: 357.4, tokensPerSecond: nil, bytesPerToken: nil,
                peakFootprintBytes: 5_261_334_528, declaredBudgetBytes: 5_800_000_000,
                budgetRespected: true))
        let encoded = try JSONEncoder().encode(current)
        var legacy = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        var telemetry = try XCTUnwrap(legacy["telemetry"] as? [String: Any])
        for key in ["phases", "prefillPhase", "decodePhaseAggregate"] {
            telemetry.removeValue(forKey: key)
        }
        legacy["telemetry"] = telemetry

        let decoded = try JSONDecoder().decode(
            Message.self, from: JSONSerialization.data(withJSONObject: legacy))
        XCTAssertNil(decoded.telemetry?.phases)
        XCTAssertNil(decoded.telemetry?.prefillPhase)
        XCTAssertNil(decoded.telemetry?.decodePhaseAggregate)
        XCTAssertEqual(decoded.telemetry?.peakFootprintBytes, 5_261_334_528)
    }

    func testAMessageWrittenBeforeStructuredRecoveryStillDecodes() throws {
        let current = Message(
            role: .assistant, text: "", namedError: "old exact error",
            failure: .verifyModelFiles)
        let encoded = try JSONEncoder().encode(current)
        var legacy = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        legacy.removeValue(forKey: "failure")

        let decoded = try JSONDecoder().decode(
            Message.self, from: JSONSerialization.data(withJSONObject: legacy))

        XCTAssertEqual(decoded.namedError, "old exact error")
        XCTAssertNil(decoded.failure)
    }

    func testEphemeralStoreNeverCreatesOrReadsAConversationFile() throws {
        let ephemeral = ConversationStore.ephemeral()
        let conversation = sample(title: "visual review only")

        XCTAssertFalse(ephemeral.isPersistent)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ephemeral.directory.path))

        try ephemeral.createDirectoryIfNeeded()
        try ephemeral.save(conversation)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ephemeral.directory.path))
        XCTAssertEqual(ephemeral.load(), .init(conversations: [], failures: []))

        try ephemeral.delete(conversation.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ephemeral.directory.path))
    }

    func testTheDocumentIsReadableJSONWithTheBudgetInIt() throws {
        let conversation = sample()
        try store.save(conversation)
        let text = try String(contentsOf: store.fileURL(for: conversation.id), encoding: .utf8)
        XCTAssertTrue(text.contains("5800000000"), "the stated budget is in the file, in plain")
        XCTAssertTrue(text.contains("\"model\""))
    }

    func testConversationsComeBackNewestFirst() throws {
        var older = sample()
        older.rename(to: "older")
        older.updatedAt = Date(timeIntervalSince1970: 1_000_000)
        var newer = sample()
        newer.rename(to: "newer")
        newer.updatedAt = Date(timeIntervalSince1970: 2_000_000)
        try store.save(older)
        try store.save(newer)
        XCTAssertEqual(store.load().conversations.map { $0.title }, ["newer", "older"])
    }

    /// A document that will not decode is REPORTED. Skipping it silently would
    /// lose a transcript without anybody being told.
    func testAnUnreadableDocumentIsReportedRatherThanSwallowed() throws {
        try store.save(sample())
        try "{ not json".write(
            to: directory.appendingPathComponent("broken.json"), atomically: true, encoding: .utf8)
        let loaded = store.load()
        XCTAssertEqual(loaded.conversations.count, 1)
        XCTAssertEqual(loaded.failures.map { $0.filename }, ["broken.json"])
        XCTAssertFalse(loaded.failures[0].reason.isEmpty)
    }

    func testDeleteRemovesTheDocumentAndIsIdempotent() throws {
        let conversation = sample()
        try store.save(conversation)
        try store.delete(conversation.id)
        XCTAssertTrue(store.load().conversations.isEmpty)
        XCTAssertNoThrow(try store.delete(conversation.id))
    }
}

/// Titles: derived from what was actually said, never invented, and never
/// overwritten once a human has named the thing.
final class ConversationTitleTests: XCTestCase {

    func testTheTitleComesFromTheFirstUserMessage() {
        var conversation = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 5_800_000_000))
        XCTAssertEqual(conversation.title, Conversation.untitled)
        conversation.append(Message(role: .user, text: "What does a stated budget mean?"))
        XCTAssertEqual(conversation.title, "What does a stated budget mean?")
    }

    func testALongTitleIsCutAtAWordBoundaryAndSaysItWasCut() {
        let text =
            "Explain exactly why widening the widest deterministic layer to float32 doubles it"
        let title = Conversation.derivedTitle(from: text)
        XCTAssertTrue(title.hasSuffix("…"))
        XCTAssertLessThanOrEqual(title.count, 43)
        XCTAssertTrue(text.hasPrefix(title.dropLast()))
    }

    func testWhitespaceAndNewlinesCollapse() {
        XCTAssertEqual(
            Conversation.derivedTitle(from: "  a  question\nover\ttwo lines "),
            "a question over two lines")
        XCTAssertEqual(Conversation.derivedTitle(from: "   \n "), Conversation.untitled)
    }

    func testTextWithNoSpacesIsStillCutRatherThanRunOn() {
        let title = Conversation.derivedTitle(from: String(repeating: "北", count: 90))
        XCTAssertTrue(title.hasSuffix("…"))
        XCTAssertEqual(title.count, 43)
    }

    func testARenamedConversationStopsDerivingItsTitle() {
        var conversation = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 5_800_000_000))
        conversation.rename(to: "K3 receipts")
        conversation.append(Message(role: .user, text: "something else entirely"))
        XCTAssertEqual(conversation.title, "K3 receipts")
    }

    func testRegenerateDropsTheLastAssistantTurnAndKeepsTheQuestion() {
        var conversation = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 5_800_000_000))
        conversation.append(Message(role: .user, text: "first"))
        conversation.append(Message(role: .assistant, text: "北京"))
        let question = conversation.removeLastAssistantTurn()
        XCTAssertEqual(question?.text, "first")
        XCTAssertEqual(conversation.messages.count, 1)
        XCTAssertTrue(conversation.awaitsAnswer)
    }

    func testRelaunchInterruptionAddsNoOutputAndIsRetryableExactlyOnce() throws {
        let recoveredAt = Date(timeIntervalSince1970: 2_000_000)
        var conversation = Conversation(
            settings: ConversationSettings(
                model: .kimiK3, memoryBudgetBytes: 8_000_000_000))
        conversation.append(Message(role: .user, text: "answer me"))

        XCTAssertTrue(conversation.recordInterruptedReplyIfNeeded(at: recoveredAt))
        XCTAssertFalse(conversation.recordInterruptedReplyIfNeeded(at: recoveredAt))
        XCTAssertEqual(conversation.messages.map(\.role), [.user, .assistant])

        let interruption = try XCTUnwrap(conversation.messages.last)
        XCTAssertEqual(interruption.text, "")
        XCTAssertTrue(interruption.tokenIDs.isEmpty)
        XCTAssertNil(interruption.telemetry)
        XCTAssertEqual(interruption.failure, .interrupted)
        XCTAssertTrue(try XCTUnwrap(interruption.failure).allowsRetry)
        XCTAssertEqual(interruption.createdAt, recoveredAt)
        XCTAssertTrue(try XCTUnwrap(interruption.namedError).contains("previous app session"))
    }
}

final class ConversationPresentationTests: XCTestCase {
    /// The footer's "/token" is the decode figure the Instruments panel
    /// shows, prefill excluded. The numbers are the owner's iPad mini at
    /// Balanced on 2026-12-05: 185.06 GB read in all, 33.26 GB of it by the
    /// end of prefill, 18 ids of which 17 decode. Every byte over every id
    /// is 10.28 GB; a decode token read 8.93.
    func testTheFooterShowsBytesPerDecodeTokenAsThePanelDoes() throws {
        func telemetry(reported: UInt64?, decodeTokens: Int?) -> RunTelemetry {
            RunTelemetry(
                at: Date(), elapsed: 348.1, phase: "finished", tokensPerSecond: 0.059,
                generationStage: .decode,
                bytes: ByteAccounting(totalBytesRead: 185_062_182_144),
                bytesPerSecond: nil,
                completedTokenBytes: ByteAccounting(totalBytesRead: 185_062_182_144),
                prefillBytes: ByteAccounting(totalBytesRead: 33_264_619_072),
                bytesPerToken: reported,
                decodeTokensCompleted: decodeTokens,
                declaredBudgetBytes: 6_733_862_242, footprintBytes: 1,
                peakFootprintBytes: 4_544_563_936, residentBytes: 1, availableBytes: nil,
                mlxActiveBytes: 0, mlxCacheBytes: 0, mlxPeakBytes: 0, thermalState: .nominal,
                lowPowerMode: false, batteryLevel: nil)
        }
        let decode: UInt64 = (185_062_182_144 - 33_264_619_072) / 17
        XCTAssertEqual(decode, 8_929_268_416)

        // Derived from the boundaries, and the runner's own figure when given.
        for final in [
            telemetry(reported: nil, decodeTokens: 17),
            telemetry(reported: nil, decodeTokens: nil),
            telemetry(reported: 8_929_268_416, decodeTokens: 17),
        ] {
            let footer = try XCTUnwrap(
                MessageTelemetry.decodeBytesPerToken(final, generatedTokens: 18))
            XCTAssertEqual(footer, decode)
            XCTAssertNotEqual(footer, 185_062_182_144 / 18, "not every byte over every id")
            var snapshot = RunSnapshot()
            snapshot.telemetry = final
            if final.decodeTokensCompleted != nil {
                XCTAssertEqual(snapshot.bytesPerToken, footer, "the panel's figure")
            }
        }
        let message = MessageTelemetry(
            wallSeconds: 348.1, tokensPerSecond: 0.059,
            bytesPerToken: MessageTelemetry.decodeBytesPerToken(
                telemetry(reported: nil, decodeTokens: 17), generatedTokens: 18),
            peakFootprintBytes: 4_544_563_936, declaredBudgetBytes: 6_733_862_242,
            budgetRespected: true)
        XCTAssertTrue(message.figures.contains("8.93 GB/token"), "\(message.figures)")

        // A reply of one id has no decode token: no figure, not the prompt's.
        XCTAssertNil(
            MessageTelemetry.decodeBytesPerToken(
                telemetry(reported: nil, decodeTokens: 0), generatedTokens: 1))
    }

    func testChatSettingHelpUsesProductLanguage() {
        for setting in [ReadAheadSetting.auto, .off, .explicit(2)] {
            let copy = setting.explanation.lowercased()
            XCTAssertFalse(copy.contains("spec v"))
            XCTAssertFalse(copy.contains("measurement"))
            XCTAssertFalse(copy.contains("runner"))
            XCTAssertFalse(copy.contains("usb4"))
        }
        XCTAssertTrue(ReadAheadSetting.explicit(2).explanation.contains("Choose Auto or Off"))
    }

    func testInstrumentPreferenceExplainsWhetherThePanelOpens() {
        XCTAssertEqual(TelemetryDensity.strip.label, "Manual")
        XCTAssertEqual(TelemetryDensity.cockpit.label, "Automatic")
        XCTAssertTrue(TelemetryDensity.cockpit.explanation.contains("generation begins"))
    }

    func testLayerCensusFailureUsesProductCopyAndKeepsTechnicalDetailSeparate() {
        let raw =
            "the memory plan's layer census old does not match the opened artifact's layer census new"
        let summary = ConversationErrorCopy.summary(for: raw)

        XCTAssertEqual(
            summary, "The model files changed and this reply could not start.")
        XCTAssertFalse(summary.contains("census"))
        XCTAssertFalse(summary.contains("old"))
    }

    func testStoppedGenerationHasADirectChatMessage() {
        XCTAssertEqual(
            ConversationErrorCopy.summary(for: "cancelled — stopped at a layer boundary"),
            "Generation stopped.")
    }

    func testStructuredRecoveryNeverParsesTheNamedErrorForItsAction() {
        let misleading = "cancelled layer census storage vanished"
        XCTAssertEqual(
            ConversationErrorCopy.summary(for: misleading, failure: .verifyModelFiles),
            "The local model files need to be checked.")
        XCTAssertFalse(MessageFailure.verifyModelFiles.allowsRetry)
        XCTAssertTrue(MessageFailure.retryAfterStorageReturns.allowsRetry)
    }

    // MARK: An answer is Markdown

    /// The reply that started this: the bubble printed
    /// `The capital of Austria is **Vienna** (German: *Wien*).` with the
    /// asterisks on.
    func testAnAnswerIsDrawnAsMarkdownRatherThanPrintedAsSource() {
        let answer = "The capital of Austria is **Vienna** (German: *Wien*)."
        let blocks = MRAnswerMarkdown.blocks(in: answer)
        XCTAssertEqual(blocks.count, 1)
        XCTAssertEqual(blocks.first?.kind, .paragraph)

        let inline = MRAnswerMarkdown.inline(answer)
        XCTAssertEqual(
            String(inline.characters), "The capital of Austria is Vienna (German: Wien).")

        let bold = inline.runs.first { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true }
        let italic = inline.runs.first { $0.inlinePresentationIntent?.contains(.emphasized) == true }
        XCTAssertEqual(bold.map { String(inline[$0.range].characters) }, "Vienna")
        XCTAssertEqual(italic.map { String(inline[$0.range].characters) }, "Wien")
    }

    /// Inline code, bullets, ordered items and a fenced block are the rest of
    /// the subset. A fence still open is the block being written, not a stray
    /// fence line, so the closing fence changes nothing on screen when it
    /// arrives.
    func testTheBlockSubsetIsParsedAndAnOpenFenceIsAlreadyItsBlock() {
        let closed = """
            Steps:

            - run `swift build`
            1. then ship

            ```swift
            let city = "Vienna"
            ```
            """
        let blocks = MRAnswerMarkdown.blocks(in: closed)
        XCTAssertEqual(
            blocks.map(\.kind),
            [.paragraph, .bullet, .ordered(number: 1), .code(language: "swift")])
        XCTAssertEqual(blocks.last?.text, "let city = \"Vienna\"")
        XCTAssertEqual(String(MRAnswerMarkdown.inline("run `swift build`").characters),
            "run swift build")

        let stillOpen = String(closed.dropLast(4))
        XCTAssertEqual(MRAnswerMarkdown.blocks(in: stillOpen).map(\.kind), blocks.map(\.kind))
        XCTAssertEqual(MRAnswerMarkdown.blocks(in: stillOpen).last?.text, blocks.last?.text)
    }

    /// Every prefix of an answer is rendered at some point, because the
    /// transcript redraws on every token. None of them may throw, blank the
    /// bubble, or swallow characters that have already arrived: a half-written
    /// `**Vien` stays exactly that until its closer lands.
    func testEveryPrefixOfAStreamedAnswerRendersWhatHasArrived() {
        let answer = """
            The capital of Austria is **Vienna** (German: *Wien*).

            - `Wien` is the endonym

            ```swift
            let city = "Vienna"
            ```
            """
        for length in 1...answer.count {
            let prefix = String(answer.prefix(length))
            let blocks = MRAnswerMarkdown.blocks(in: prefix)
            let visible = blocks
                .map { String(MRAnswerMarkdown.inline($0.text).characters) }
                .joined()
            XCTAssertFalse(blocks.isEmpty, "no block for prefix of length \(length)")
            XCTAssertFalse(visible.isEmpty, "empty bubble at prefix of length \(length)")
        }

        XCTAssertEqual(
            String(MRAnswerMarkdown.inline("The capital of Austria is **Vien").characters),
            "The capital of Austria is **Vien",
            "an unclosed emphasis stays literal instead of flashing bold or vanishing")
    }

    /// Prose that only looks like Markdown must survive intact — the product
    /// talks about `snake_case` fields and multiplies numbers.
    func testProseThatMerelyLooksLikeMarkdownIsLeftAlone() {
        for text in ["a_b_c and snake_case_name", "5 * 3 * 2 experts", "trailing *", "**"] {
            XCTAssertEqual(String(MRAnswerMarkdown.inline(text).characters), text, text)
        }
    }

    /// A generated string may not open a browser, and may not hide where it
    /// points behind a name it chose.
    func testALinkInAnAnswerIsNotTappableAndNamesItsDestination() {
        let rendered = MRAnswerMarkdown.inline("See [the docs](https://example.com/x) first.")
        XCTAssertEqual(
            String(rendered.characters),
            "See the docs (https://example.com/x) first.")
        XCTAssertTrue(rendered.runs.allSatisfy { $0.link == nil })

        // A bare URL is already its own destination and is not printed twice.
        let bare = MRAnswerMarkdown.inline("[https://example.com](https://example.com)")
        XCTAssertEqual(String(bare.characters), "https://example.com")
        XCTAssertTrue(bare.runs.allSatisfy { $0.link == nil })
    }

    /// VoiceOver gets what the bubble shows. Reading the source aloud would say
    /// "asterisk asterisk Vienna" about a screen that says Vienna; the markers
    /// a sighted reader can see are spoken, the delimiters that became bold are
    /// not.
    func testTheSpokenAnswerIsWhatTheBubbleShows() {
        let spoken = MRAnswerMarkdown.spokenText(
            """
            The capital is **Vienna**.

            - The endonym is `Wien`
            1. Visit it
            """)
        XCTAssertEqual(spoken, "The capital is Vienna.\n• The endonym is Wien\n1. Visit it")
        XCTAssertFalse(spoken.contains("*"))
        XCTAssertFalse(spoken.contains("`"))
    }
}

/// The settings split, which is the point of this milestone: a global default
/// is a starting value, and a conversation owns what it runs at.
@MainActor
final class ConversationSettingsInheritanceTests: XCTestCase {

    func testSettingsReturnsToTheConversationThatOpenedIt() throws {
        let model = AppModel.freshForTests()
        let first = try XCTUnwrap(model.newConversation())
        _ = try XCTUnwrap(model.newConversation())
        model.destination = .conversation(first)

        model.openSettings(.models)
        model.backToApp()

        XCTAssertEqual(model.destination, .conversation(first))
    }

    func testAppModelOwnsSettingsAndConversationNavigationPaths() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())

        model.openSettingsRoot()
        XCTAssertEqual(model.destination, .settings)
        XCTAssertTrue(model.settingsNavigationPath.isEmpty)

        model.setSettingsNavigationPath([.models])
        XCTAssertEqual(model.settingsSection, .models)
        XCTAssertEqual(model.settingsNavigationPath, [.models])

        model.backToApp()
        XCTAssertEqual(model.destination, .conversation(id))
        // Leaving Settings is a programmatic route like any other, so the Chats
        // stack acknowledges it before an empty path means Back again.
        model.activatePendingConversationNavigation()

        model.setConversationNavigationPath([])
        XCTAssertEqual(model.destination, .chats)
        model.setConversationNavigationPath([id])
        XCTAssertEqual(model.destination, .conversation(id))

        let conversationMirror = model.sceneNavigationMirror
        model.setConversationNavigationPath([])
        model.restoreNavigation(from: conversationMirror)
        XCTAssertEqual(model.destination, .conversation(id))

        model.restoreNavigation(
            from: AppModel.SceneNavigationMirror(
                place: .conversation, conversationID: UUID(), settingsSection: nil))
        XCTAssertEqual(
            model.destination, .chats,
            "a scene record cannot resurrect a conversation that is no longer durable")
    }

    func testFirstSettingsStackInitializationCannotEraseAHomeShortcut() {
        let model = AppModel.freshForTests()

        model.openSettings(.models)
        XCTAssertEqual(model.settingsNavigationPath, [.models])

        // A lazily created NavigationStack writes its empty initial value back
        // before the destination view appears. This is not a user pressing Back.
        model.setSettingsNavigationPath([])
        XCTAssertEqual(model.settingsNavigationPath, [.models])
        XCTAssertEqual(model.sceneNavigationMirror.settingsSection, .models)

        model.activatePendingSettingsNavigation()
        model.setSettingsNavigationPath([])
        XCTAssertTrue(
            model.settingsNavigationPath.isEmpty,
            "after activation, an ordinary Back gesture must still pop to Settings")
    }

    func testFirstStorageShortcutSurvivesLazyRegularWidthSelection() {
        let model = AppModel.freshForTests()

        model.openSettings(.storage)
        model.setSettingsNavigationPath([])
        model.activatePendingSettingsNavigation()

        XCTAssertEqual(model.destination, .settings)
        XCTAssertEqual(model.settingsNavigationPath, [.storage])
        XCTAssertEqual(model.settingsSection, .storage)
    }

    /// Reported from an iPhone 16 Pro: **New chat** on the model page created
    /// and saved the conversation, and the screen stayed where it was. One row
    /// appeared in Chats per tap, which is what a route that was written and
    /// then erased looks like from the list.
    func testANewChatRouteSurvivesTheLazyChatsStackInitialization() throws {
        let model = AppModel.freshForTests()
        model.openSettings(.models)
        model.activatePendingSettingsNavigation()

        let activationBefore = model.conversationNavigationActivationID
        let id = try XCTUnwrap(model.newConversation())
        XCTAssertEqual(model.destination, .conversation(id))
        XCTAssertNotEqual(
            model.conversationNavigationActivationID, activationBefore,
            "a retained Chats tab needs a new task identity to acknowledge this route")

        // Crossing to the Chats tab builds its NavigationStack, and SwiftUI
        // introduces that stack by writing its empty initial path back.
        model.setConversationNavigationPath([])
        XCTAssertEqual(
            model.destination, .conversation(id),
            "the framework's initialization write is not a person pressing Back")

        model.activatePendingConversationNavigation()
        XCTAssertEqual(model.destination, .conversation(id))

        model.setConversationNavigationPath([])
        XCTAssertEqual(
            model.destination, .chats,
            "after acknowledgement an ordinary Back must still pop to Chats")
    }

    func testASecondNewChatReusesTheNewestEmptyOne() throws {
        let model = AppModel.freshForTests()
        let first = try XCTUnwrap(model.newConversation())
        XCTAssertEqual(
            model.newConversation(), first,
            "a second New chat lands in the empty one rather than beside it")
        XCTAssertEqual(model.conversations.count, 1)

        // Typing in a chat is using it.
        model.setDraft("Where does the K3 index live?", in: first)
        let second = try XCTUnwrap(model.newConversation())
        XCTAssertNotEqual(second, first)
        XCTAssertEqual(model.conversations.count, 2)

        // Naming one is using it too.
        model.rename(second, to: "Budget notes")
        let third = try XCTUnwrap(model.newConversation())
        XCTAssertNotEqual(third, second)
        XCTAssertEqual(model.conversations.count, 3)

        // And a chat with a turn in it is never reused, however empty the
        // transcript looks after a refused answer.
        model.update(third) { $0.append(Message(role: .user, text: "Hello")) }
        let fourth = try XCTUnwrap(model.newConversation())
        XCTAssertNotEqual(fourth, third)
        XCTAssertEqual(model.conversations.count, 4)
        XCTAssertEqual(
            model.reusableEmptyConversationID, fourth,
            "only the untouched chat is offered for reuse")
    }

    func testReusingAnEmptyChatRestatesItsModelWithoutRewritingTheDefault() throws {
        let model = AppModel.freshForTests(installedModels: [.kimiK3, .deepseekV4Flash])
        model.defaults.model = .kimiK3

        let empty = try XCTUnwrap(model.newConversation())
        let reused = try XCTUnwrap(model.newConversation(modelID: .deepseekV4Flash))

        XCTAssertEqual(reused, empty)
        XCTAssertEqual(model.conversations.count, 1)
        XCTAssertEqual(
            model.conversation(reused)?.settings.model, .deepseekV4Flash,
            "the reused chat has to answer with the model that was asked for")
        XCTAssertEqual(
            model.defaults.model, .kimiK3,
            "a model-page chat is a choice for this chat, not a new default")
    }

    func testReadyNewChatUsesFallbackWithoutChangingTheDefault() throws {
        let model = AppModel.freshForTests(installedModels: [.deepseekV4Flash])
        model.defaults.model = .kimiK3

        XCTAssertEqual(model.chatReadiness, .ready(model: .deepseekV4Flash))
        XCTAssertEqual(model.newChatModel, .deepseekV4Flash)
        XCTAssertTrue(model.canCreateConversation, "⌘N is not disabled by an absent default")
        XCTAssertNil(model.newConversationUnavailableReason)
        let id = try XCTUnwrap(model.newReadyConversation())

        XCTAssertEqual(model.conversation(id)?.settings.model, .deepseekV4Flash)
        XCTAssertEqual(model.defaults.model, .kimiK3)

        // The defaults API follows the same rule: a default that cannot run
        // does not leave New chat doing nothing.
        model.setDraft("used", in: id)
        let second = try XCTUnwrap(model.newConversation())
        XCTAssertEqual(model.conversation(second)?.settings.model, .deepseekV4Flash)
        XCTAssertEqual(model.defaults.model, .kimiK3, "the stated choice is kept")
    }

    func testRelaunchAtomicallyRecordsAnUnansweredDurableTurnOnce() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent(
                "MinirunInterruptedConversation-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ConversationStore(directory: directory)
        var pending = Conversation(
            settings: ConversationSettings(
                model: .kimiK3, memoryBudgetBytes: 8_000_000_000))
        pending.append(Message(role: .user, text: "persisted before the runner started"))
        try store.save(pending)
        let recoveryDate = Date(timeIntervalSince1970: 3_000_000)

        let firstLaunch = AppModel.freshForTests(store: store, now: recoveryDate)
        let recovered = try XCTUnwrap(firstLaunch.conversation(pending.id))
        XCTAssertEqual(recovered.messages.map(\.role), [.user, .assistant])
        XCTAssertEqual(recovered.messages.last?.failure, .interrupted)
        XCTAssertEqual(recovered.messages.last?.createdAt, recoveryDate)
        XCTAssertEqual(store.load().conversations.first?.messages, recovered.messages)

        let secondLaunch = AppModel.freshForTests(
            store: store, now: recoveryDate.addingTimeInterval(100))
        XCTAssertEqual(secondLaunch.conversation(pending.id)?.messages.count, 2)
        XCTAssertEqual(
            secondLaunch.conversation(pending.id)?.messages.last?.createdAt,
            recoveryDate)
    }

    func testLeavingTheActiveSceneRequestsSafeGenerationStop() async throws {
        let model = AppModel.freshForTests()
        model.transitionScene(to: .active)
        let id = try XCTUnwrap(model.newConversation())
        model.send("keep the process safe", in: id)
        XCTAssertTrue(model.run.isRunning)

        model.transitionScene(to: .inactive)

        XCTAssertEqual(model.sceneState, .inactive)
        XCTAssertTrue(
            model.run.isStopping || !model.run.isRunning,
            "a very fast runner may already have reached its safe cancellation boundary")
        model.transitionScene(to: .background)
        XCTAssertEqual(model.sceneState, .background)

        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.hasActiveRun)
        XCTAssertEqual(model.conversation(id)?.messages.last?.failure, .stopped)
    }

    func testSettingsCanReturnToAnHonestEmptyChatWorkspaceWithoutAModel() {
        let model = AppModel.freshForTests(installedModel: nil)
        XCTAssertFalse(model.canCreateConversation)
        XCTAssertTrue(model.conversations.isEmpty)

        model.openSettings()
        model.backToApp()

        XCTAssertEqual(model.destination, .chats)
        XCTAssertTrue(model.conversations.isEmpty)
        XCTAssertTrue(model.conversationStore.load().conversations.isEmpty)
    }

    func testDeletingTheLastChatReturnsToTheChatsWorkspace() {
        let model = AppModel.freshForTests()
        let id = model.newConversation()!
        model.delete(id)

        XCTAssertEqual(model.destination, .chats)
        XCTAssertTrue(model.conversations.isEmpty)
    }

    func testANewChatCopiesTheDefaultsInForceAtItsCreation() {
        let model = AppModel.freshForTests()
        model.defaults.model = .kimiK3
        model.setDefaultBudget(6_100_000_000, for: .kimiK3)
        model.defaults.telemetryDensity = .cockpit

        let id = model.newConversation()!
        let conversation = model.conversation(id)!
        XCTAssertEqual(conversation.settings.model, .kimiK3)
        XCTAssertEqual(conversation.settings.memoryBudgetBytes, 6_100_000_000)
        XCTAssertEqual(conversation.settings.telemetryDensity, .cockpit)
    }

    func testStartingAChatForOneModelDoesNotChangeTheGlobalDefault() throws {
        let model = AppModel.freshForTests()
        model.defaults.model = .deepseekV4Flash

        let id = try XCTUnwrap(model.newConversation(modelID: .kimiK3))

        XCTAssertEqual(model.conversation(id)?.settings.model, .kimiK3)
        XCTAssertEqual(model.defaults.model, .deepseekV4Flash)
    }

    func testGettingReadyStateIsDerivedFromCurrentProductFacts() {
        let ready = AppModel.freshForTests()
        XCTAssertEqual(ready.chatReadiness, .ready(model: .kimiK3))

        let noStorage = AppModel.freshForTests(installedModel: nil)
        XCTAssertEqual(noStorage.chatReadiness, .needsStorage)

        let needsVerification = AppModel.freshForTests(verification: .unverified)
        XCTAssertEqual(
            needsVerification.chatReadiness,
            .needsVerification(model: .kimiK3))
    }

    func testInstrumentsOpenAutomaticallyByDefaultForNewChats() {
        let model = AppModel.freshForTests()

        XCTAssertEqual(model.defaults.telemetryDensity, .cockpit)
        let id = model.newConversation()!
        XCTAssertEqual(model.conversation(id)?.settings.telemetryDensity, .cockpit)
    }

    /// The invariant this whole milestone rests on: changing a default cannot
    /// change what an existing conversation runs at.
    func testChangingADefaultLeavesAnExistingChatAlone() {
        let model = AppModel.freshForTests()
        model.setDefaultBudget(5_800_000_000, for: .kimiK3)
        let id = model.newConversation()!

        model.setDefaultBudget(9_000_000_000, for: .kimiK3)

        XCTAssertEqual(model.conversation(id)?.settings.memoryBudgetBytes, 5_800_000_000)
        XCTAssertEqual(
            model.makeRequest(for: model.conversation(id)!)?.memoryBudgetBytes, 5_800_000_000)
    }

    /// And the other direction: editing one chat never edits the defaults or
    /// any other chat.
    func testEditingOneChatTouchesNeitherTheDefaultsNorAnotherChat() {
        let model = AppModel.freshForTests()
        model.setDefaultBudget(5_800_000_000, for: .kimiK3)
        let first = model.newConversation()!
        // Naming it makes it somebody's chat, so the second New chat is a
        // second chat rather than the reuse of an untouched one.
        model.rename(first, to: "first chat")
        let second = model.newConversation()!

        model.setBudget(7_000_000_000, in: first)

        XCTAssertEqual(model.defaults.budget(for: .kimiK3), 5_800_000_000)
        XCTAssertEqual(model.conversation(second)?.settings.memoryBudgetBytes, 5_800_000_000)
        XCTAssertEqual(model.conversation(first)?.settings.memoryBudgetBytes, 7_000_000_000)
    }

    func testLegacyAutomaticK3BudgetMigratesOnceWithoutRewritingOtherChoices() throws {
        func loadedModel(legacyBudget: UInt64) throws -> (AppModel, UserDefaults) {
            let suite = "minirun.tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
            let legacy = NewChatDefaults(
                budgetBytes: [ModelID.kimiK3.rawValue: legacyBudget],
                budgetSchemaVersion: nil)
            defaults.set(
                try JSONEncoder().encode(legacy),
                forKey: "minirun.newChatDefaults")
            return (AppModel.freshForTests(userDefaults: defaults), defaults)
        }

        let (automatic, automaticStore) = try loadedModel(legacyBudget: 5_800_000_000)
        XCTAssertEqual(
            automatic.defaults.budget(for: .kimiK3),
            K3ProductMemoryBudget.minimumBudgetBytes)
        let persisted = try XCTUnwrap(
            automaticStore.data(forKey: "minirun.newChatDefaults"))
        XCTAssertEqual(
            try JSONDecoder().decode(NewChatDefaults.self, from: persisted).budgetSchemaVersion,
            NewChatDefaults.currentBudgetSchemaVersion)

        let (operatorChoice, _) = try loadedModel(legacyBudget: 6_100_000_000)
        XCTAssertEqual(operatorChoice.defaults.budget(for: .kimiK3), 6_100_000_000)
        XCTAssertEqual(
            operatorChoice.defaults.budgetSchemaVersion,
            NewChatDefaults.currentBudgetSchemaVersion)
    }

    func testIOSExperimentalK3PolicyMigratesOnlyTheFormerAutomaticConversationBoundary() {
        var automatic = Conversation(
            settings: ConversationSettings(
                model: .kimiK3, memoryBudgetBytes: 8_000_000_000,
                maximumNewTokens: 64))
        XCTAssertTrue(
            AppModel.migrateK3Conversation(
                &automatic, to: K3ProductMemoryBudget.iOSExperimentalPolicy))
        XCTAssertEqual(automatic.settings.memoryBudgetBytes, 5_800_000_000)
        XCTAssertEqual(automatic.settings.maximumNewTokens, 2)

        // An operator's budget and reply stay theirs: a reply is no longer a
        // count on iOS, and one the budget does not hold is refused with the
        // budget it needs.
        var operatorChoice = Conversation(
            settings: ConversationSettings(
                model: .kimiK3, memoryBudgetBytes: 6_100_000_000,
                maximumNewTokens: 64))
        XCTAssertFalse(
            AppModel.migrateK3Conversation(
                &operatorChoice, to: K3ProductMemoryBudget.iOSExperimentalPolicy))
        XCTAssertEqual(operatorChoice.settings.memoryBudgetBytes, 6_100_000_000)
        XCTAssertEqual(operatorChoice.settings.maximumNewTokens, 64)

        var v4 = Conversation(
            settings: ConversationSettings(
                model: .deepseekV4Flash, memoryBudgetBytes: 8_000_000_000,
                maximumNewTokens: 64))
        XCTAssertFalse(
            AppModel.migrateK3Conversation(
                &v4, to: K3ProductMemoryBudget.iOSExperimentalPolicy))
        XCTAssertEqual(v4.settings.memoryBudgetBytes, 8_000_000_000)
        XCTAssertEqual(v4.settings.maximumNewTokens, 64)
    }

    /// **The chat the phone was killed in carried the Mac's floor.**
    ///
    /// `settings.memoryBudgetBytes = 3400000000`, pulled out of the app
    /// container after the second Jetsam kill, on a build whose iOS policy
    /// already said 1.9 GB. Nothing had ever revisited the number, so the only
    /// thing that can: the exact former automatic floor moves, and a budget the
    /// operator stated stays theirs even when it is larger.
    func testTheIOSV41PolicyMigratesOnlyTheFormerAutomaticConversationBoundary() {
        var automatic = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash, memoryBudgetBytes: 3_400_000_000,
                maximumNewTokens: 64))
        XCTAssertTrue(
            AppModel.migrateDeepSeekV41Conversation(
                &automatic, to: DeepSeekV41ProductMemoryBudget.iOSProductPolicy))
        XCTAssertEqual(automatic.settings.memoryBudgetBytes, 1_900_000_000)
        XCTAssertEqual(automatic.settings.maximumNewTokens, 64)

        var operatorChoice = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash, memoryBudgetBytes: 4_200_000_000,
                maximumNewTokens: 64))
        XCTAssertFalse(
            AppModel.migrateDeepSeekV41Conversation(
                &operatorChoice, to: DeepSeekV41ProductMemoryBudget.iOSProductPolicy))
        XCTAssertEqual(operatorChoice.settings.memoryBudgetBytes, 4_200_000_000)

        // A chat already carrying this platform's floor is not touched, and a
        // chat with another model is never this migration's business.
        var already = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash, memoryBudgetBytes: 1_900_000_000,
                maximumNewTokens: 64))
        XCTAssertFalse(
            AppModel.migrateDeepSeekV41Conversation(
                &already, to: DeepSeekV41ProductMemoryBudget.iOSProductPolicy))
        var v4 = Conversation(
            settings: ConversationSettings(
                model: .deepseekV4Flash, memoryBudgetBytes: 3_400_000_000,
                maximumNewTokens: 64))
        XCTAssertFalse(
            AppModel.migrateDeepSeekV41Conversation(
                &v4, to: DeepSeekV41ProductMemoryBudget.iOSProductPolicy))
        XCTAssertEqual(v4.settings.memoryBudgetBytes, 3_400_000_000)

        // On the Mac the same function moves the phone's floor back, so a
        // defaults file that travelled between platforms cannot leave a chat on
        // a floor its runner does not have.
        var fromPhone = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash, memoryBudgetBytes: 1_900_000_000,
                maximumNewTokens: 64))
        XCTAssertTrue(
            AppModel.migrateDeepSeekV41Conversation(
                &fromPhone, to: DeepSeekV41ProductMemoryBudget.macOSProductPolicy))
        XCTAssertEqual(fromPhone.settings.memoryBudgetBytes, 3_410_000_000)

        // And the Mac's own floor before 2026-12-04, 3.4 GB, which it now
        // refuses, moves to today's 3.41 GB on the Mac and to 1.9 GB on a phone.
        for (policy, floor): (DeepSeekV41ProductMemoryBudget.Policy, UInt64) in [
            (DeepSeekV41ProductMemoryBudget.macOSProductPolicy, 3_410_000_000),
            (DeepSeekV41ProductMemoryBudget.iOSProductPolicy, 1_900_000_000),
        ] {
            var former = Conversation(
                settings: ConversationSettings(
                    model: .deepseekV41Flash, memoryBudgetBytes: 3_400_000_000,
                    maximumNewTokens: 64))
            XCTAssertTrue(AppModel.migrateDeepSeekV41Conversation(&former, to: policy))
            XCTAssertEqual(former.settings.memoryBudgetBytes, floor, policy.name)
        }
    }

    /// **A stated response limit is the operator's, on either platform.**
    /// Since 2026-12-05 V4.1's length is what a run's plan admits at its
    /// budget, so no stored limit is migrated: a Mac chat keeps 64, and a chat
    /// carried to an iPhone keeps 256 (its run is admitted or refused by the
    /// phone's plan at its budget). A new chat starts at the reply its
    /// platform's floor is priced at, 256 on a Mac and 64 on an iPhone, and the
    /// field offers up to the runner's ceiling.
    func testARaisedV41ReplyCeilingKeepsAStoredLimit() {
        let mac = DeepSeekV41ProductMemoryBudget.macOSProductPolicy
        XCTAssertEqual(mac.floorNewTokens, 256)
        var stored = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash, memoryBudgetBytes: 3_410_000_000,
                maximumNewTokens: 64))
        XCTAssertFalse(AppModel.migrateDeepSeekV41Conversation(&stored, to: mac))
        XCTAssertEqual(stored.settings.maximumNewTokens, 64)

        var fromMac = Conversation(
            settings: ConversationSettings(
                model: .deepseekV41Flash, memoryBudgetBytes: 1_900_000_000,
                maximumNewTokens: 256))
        XCTAssertFalse(
            AppModel.migrateDeepSeekV41Conversation(
                &fromMac, to: DeepSeekV41ProductMemoryBudget.iOSProductPolicy))
        XCTAssertEqual(fromMac.settings.maximumNewTokens, 256)

        let capabilities = DeepSeekV41DecodeRunner(scale: .product).capabilities
        XCTAssertGreaterThan(
            capabilities.maximumNewTokens,
            DeepSeekV41ProductMemoryBudget.currentPolicy.floorNewTokens)
        XCTAssertEqual(
            capabilities.defaultNewTokens,
            DeepSeekV41ProductMemoryBudget.currentPolicy.floorNewTokens)
    }

    /// The same rule for the seed a new chat inherits. Without it the migrated
    /// conversation was the only one fixed, and the *next* chat opened at
    /// 3.4 GB again.
    func testTheStoredV41DefaultMovesToThisPlatformsFloorOnce() throws {
        func loadedModel(stored: UInt64, schema: Int?) throws -> (AppModel, UserDefaults) {
            let suite = "minirun.v41-default-tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
            let legacy = NewChatDefaults(
                budgetBytes: [ModelID.deepseekV41Flash.rawValue: stored],
                budgetSchemaVersion: schema)
            defaults.set(
                try JSONEncoder().encode(legacy), forKey: "minirun.newChatDefaults")
            return (AppModel.freshForTests(userDefaults: defaults), defaults)
        }

        // A defaults file written by a build that had already run the schema-4
        // migration is exactly the phone's case: the seed is the other
        // platform's floor and no later launch ever looked at it again.
        let other = DeepSeekV41ProductMemoryBudget.currentPolicy.isExperimental
            ? DeepSeekV41ProductMemoryBudget.macOSProductPolicy
            : DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        let (migrated, store) = try loadedModel(stored: other.minimumBudgetBytes, schema: 4)
        // On an iPhone or iPad, schema 7 then drops the floor it moved to, an
        // automatic seed, and the default is derived from the device ceiling.
        let movedFloor: UInt64? = migrated.device.platform == .iOS
            ? nil : DeepSeekV41ProductMemoryBudget.minimumBudgetBytes
        XCTAssertEqual(migrated.defaults.budget(for: .deepseekV41Flash), movedFloor)
        let persisted = try XCTUnwrap(store.data(forKey: "minirun.newChatDefaults"))
        XCTAssertEqual(
            try JSONDecoder().decode(NewChatDefaults.self, from: persisted).budgetSchemaVersion,
            NewChatDefaults.currentBudgetSchemaVersion)
        XCTAssertEqual(NewChatDefaults.currentBudgetSchemaVersion, 7)

        let (choice, _) = try loadedModel(stored: 4_200_000_000, schema: 4)
        XCTAssertEqual(choice.defaults.budget(for: .deepseekV41Flash), 4_200_000_000)

        // Schema 6: the former Mac floor, 3.4 GB, which the Mac now refuses,
        // moves to this platform's floor even in a file that had already run
        // schema 5; an operator's other numbers stay.
        let (former, _) = try loadedModel(stored: 3_400_000_000, schema: 5)
        XCTAssertEqual(former.defaults.budget(for: .deepseekV41Flash), movedFloor)
        let (current, _) = try loadedModel(stored: 4_200_000_000, schema: 5)
        XCTAssertEqual(current.defaults.budget(for: .deepseekV41Flash), 4_200_000_000)
    }

    /// Schema 7: an iPhone or iPad build seeded the streamed models' floors as
    /// their stored defaults; on such a device the exact seed is dropped once,
    /// so a new chat starts where the device ceiling puts it. A Mac's stored
    /// floor, which the operator chose, and any other number stay.
    func testAnIOSSeededStreamedFloorIsDerivedAgainOnce() throws {
        let iPad = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: 12_878_231_928,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes))
        let mac = DeviceProfile(
            platform: .macOS, processMemoryBudgetBytes: 34_359_738_368,
            hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: false)
        func loaded(stored: UInt64, device: DeviceProfile) throws -> AppModel {
            let suite = "minirun.ios-seed-tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
            let legacy = NewChatDefaults(
                budgetBytes: [ModelID.deepseekV41Flash.rawValue: stored],
                budgetSchemaVersion: 6)
            defaults.set(try JSONEncoder().encode(legacy), forKey: "minirun.newChatDefaults")
            return AppModel.freshForTests(
                installedModels: [.deepseekV41Flash], userDefaults: defaults, device: device)
        }
        let seed = try XCTUnwrap(
            CatalogFixtures.deepseekV41Flash.memory.requiredMinimumBudgetBytes)
        XCTAssertNil(try loaded(stored: seed, device: iPad).defaults.budget(for: .deepseekV41Flash))
        XCTAssertEqual(
            try loaded(stored: 7_000_000_000, device: iPad).defaults.budget(for: .deepseekV41Flash),
            7_000_000_000)
        XCTAssertEqual(
            try loaded(stored: seed, device: mac).defaults.budget(for: .deepseekV41Flash), seed)
    }

    func testLegacyManualInstrumentDefaultMigratesOnceThenPreservesAnExplicitOff() throws {
        let suite = "minirun.instrument-default-tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let legacy = NewChatDefaults(
            telemetryDensity: .strip,
            instrumentPanelSchemaVersion: nil)
        defaults.set(
            try JSONEncoder().encode(legacy),
            forKey: "minirun.newChatDefaults")

        let migrated = AppModel.freshForTests(userDefaults: defaults)
        XCTAssertEqual(migrated.defaults.telemetryDensity, .cockpit)
        XCTAssertEqual(
            migrated.defaults.instrumentPanelSchemaVersion,
            NewChatDefaults.currentInstrumentPanelSchemaVersion)

        migrated.defaults.telemetryDensity = .strip
        let relaunched = AppModel.freshForTests(userDefaults: defaults)
        XCTAssertEqual(relaunched.defaults.telemetryDensity, .strip)
        XCTAssertEqual(
            relaunched.defaults.instrumentPanelSchemaVersion,
            NewChatDefaults.currentInstrumentPanelSchemaVersion)
    }

    func testAppearanceDefaultsToSystemAndPersistsAnExplicitChoice() throws {
        let suite = "minirun.appearance-tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let first = AppModel.freshForTests(userDefaults: defaults)
        XCTAssertEqual(first.appearance, .system)

        first.appearance = .dark
        XCTAssertEqual(defaults.string(forKey: "minirun.appearance"), "Dark")

        let relaunched = AppModel.freshForTests(userDefaults: defaults)
        XCTAssertEqual(relaunched.appearance, .dark)
    }

    #if DEBUG
        func testReviewAppearanceCannotReadOrRewriteProductDefaults() throws {
            let suite = "minirun.appearance-review-tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
            defer { defaults.removePersistentDomain(forName: suite) }
            defaults.set("Dark", forKey: "minirun.appearance")

            let review = AppModel.preview(userDefaults: defaults)
            XCTAssertEqual(review.appearance, .system)
            review.appearance = .light
            XCTAssertEqual(defaults.string(forKey: "minirun.appearance"), "Dark")
        }
    #endif

    func testPromptSpecificFloorRefusesBeforeMutatingTheConversation() throws {
        let model = AppModel.freshForTests(
            runtimeWorkingSetReserveBytes: { _, _ in 3_500_000_000 })
        let id = try XCTUnwrap(model.newConversation())
        model.setBudget(K3ProductMemoryBudget.minimumBudgetBytes, in: id)

        model.send("a prompt whose prepared state is larger", in: id)

        XCTAssertTrue(try XCTUnwrap(model.conversation(id)).messages.isEmpty)
        XCTAssertFalse(model.run.isRunning)
        let reason = try XCTUnwrap(model.runPreparationError(for: id))
        // The prompt's own floor is arithmetic over the census and does not
        // move; what the chat states is the platform's product boundary, which
        // is 8.00 GB on the Mac and the bounded tier's 5.80 GB on a phone.
        XCTAssertEqual(
            reason,
            "This prompt needs 8.23 GB; this chat states "
                + "\(MRFormat.bytesDecimal(K3ProductMemoryBudget.minimumBudgetBytes)).")
        XCTAssertEqual(model.runPreparationBudgetTarget(for: id), 8_229_307_136)
        let saved = try XCTUnwrap(model.conversation(id))
        let preparedPlan = try XCTUnwrap(model.budgetPlan(for: saved))
        XCTAssertFalse(preparedPlan.isRunnable)
        XCTAssertEqual(preparedPlan.refusal?.suggestedBudgetBytes, 8_229_307_136)

        model.setBudget(8_229_307_136, in: id)
        XCTAssertNil(model.runPreparationError(for: id))
        XCTAssertNil(model.runPreparationBudgetTarget(for: id))
        XCTAssertTrue(
            try XCTUnwrap(model.budgetPlan(for: XCTUnwrap(model.conversation(id)))).isRunnable)

        model.setDraft("different", in: id)
        XCTAssertEqual(
            try XCTUnwrap(
                model.budgetPlan(for: XCTUnwrap(model.conversation(id)))
            ).profile.workingSetReserveBytes,
            CatalogFixtures.workingSetReserve)
    }

    func testEveryEditIsOnDiskWithoutTheCallSiteRememberingTo() {
        let model = AppModel.freshForTests()
        let id = model.newConversation()!
        model.setBudget(6_500_000_000, in: id)
        model.rename(id, to: "budget experiment")

        let reloaded = model.conversationStore.load().conversations.first { $0.id == id }
        XCTAssertEqual(reloaded?.settings.memoryBudgetBytes, 6_500_000_000)
        XCTAssertEqual(reloaded?.title, "budget experiment")
    }

    func testDeletingAConversationRemovesItsDocument() {
        let model = AppModel.freshForTests()
        let id = model.newConversation()!
        model.delete(id)
        XCTAssertNil(model.conversation(id))
        XCTAssertTrue(model.conversationStore.load().conversations.contains { $0.id == id } == false)
    }

    func testConversationDeletionConfirmationNamesTheChatAndPermanentEffect() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        model.rename(id, to: "A careful title")
        let conversation = try XCTUnwrap(model.conversation(id))

        let request = ConversationDeletionRequest(conversation, isRunning: false)

        XCTAssertEqual(request.id, id)
        XCTAssertTrue(request.message.contains("A careful title"))
        XCTAssertTrue(request.message.localizedCaseInsensitiveContains("permanently"))
        XCTAssertTrue(request.message.localizedCaseInsensitiveContains("cannot be undone"))
        XCTAssertTrue(request.message.contains("Model files and other conversations"))
        XCTAssertFalse(request.message.contains("current response"))
    }

    func testRunningConversationDeletionExplainsThatTheResponseStopsSafely() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        let conversation = try XCTUnwrap(model.conversation(id))

        let request = ConversationDeletionRequest(conversation, isRunning: true)

        XCTAssertTrue(request.message.contains("current response"))
        XCTAssertTrue(request.message.contains("stopped safely before deletion"))
    }

    /// Only the knobs somebody actually stated are sent. An unset knob is a
    /// different statement from a zero, and the runner refuses by name either
    /// way rather than being handed a default it did not ask for.
    func testOnlyStatedKnobsReachTheRequest() {
        var settings = ConversationSettings(model: .kimiK3, memoryBudgetBytes: 5_800_000_000)
        XCTAssertTrue(settings.knobs.setKnobNames.isEmpty)
        settings.deterministicReadAheadLayers = 1
        XCTAssertEqual(settings.knobs.setKnobNames, ["deterministicReadAheadLayers"])
        XCTAssertTrue(settings.readAheadIsOn)
        settings.deterministicReadAheadLayers = 2
        XCTAssertFalse(settings.readAheadIsOn, "an unsupported saved depth is not a valid on state")
    }

    func testSwitchingModelsRemovesEveryKnobTheNewRunnerCannotHonour() throws {
        let model = AppModel.freshForTests(
            installedModels: [.kimiK3, .deepseekV4Flash])
        let id = try XCTUnwrap(model.newConversation())
        // The K3 ceiling is a platform policy — the model's position limit on
        // the Mac, 2 on the bounded iPhone tier (ADR 0011) — so the value this
        // test carries across the two switches is that policy rather than a
        // literal.
        let k3Ceiling = K3ProductMemoryBudget.currentPolicy.maximumNewTokens
        model.update(id) {
            $0.settings.maximumNewTokens = k3Ceiling
            $0.settings.deterministicReadAheadLayers = 1
            $0.settings.expertReadAhead = 2
            $0.settings.expertPoolSlots = 8
        }

        model.selectModel(.deepseekV4Flash, in: id)
        var settings = try XCTUnwrap(model.conversation(id)?.settings)
        XCTAssertEqual(settings.model, .deepseekV4Flash)
        XCTAssertNil(
            settings.deterministicReadAheadLayers,
            "V4 has no deterministic read-ahead knob to attach this to")
        XCTAssertEqual(settings.expertReadAhead, 2, "V4 honours this knob")
        XCTAssertEqual(settings.expertPoolSlots, 8, "V4 honours this knob")
        XCTAssertEqual(settings.maximumNewTokens, k3Ceiling)

        model.selectModel(.kimiK3, in: id)
        settings = try XCTUnwrap(model.conversation(id)?.settings)
        XCTAssertEqual(settings.model, .kimiK3)
        XCTAssertNil(settings.expertPoolSlots, "K3 has no expert-pool knob")
        XCTAssertEqual(settings.expertReadAhead, 2, "K3 honours this one too")
        XCTAssertEqual(
            settings.maximumNewTokens, k3Ceiling,
            "switching models preserves a value the K3 runner can honour")
        XCTAssertEqual(settings.knobs.setKnobNames, ["expertReadAhead"])
    }

    /// A budget nobody personally stated belongs to the model it was derived
    /// from, so changing the model re-derives it. V4's floor is not K3's, and
    /// carrying K3's number across would state a budget about the wrong
    /// artifact.
    func testADerivedBudgetIsReDerivedWhenTheModelChanges() throws {
        let model = AppModel.freshForTests(installedModels: [.kimiK3, .deepseekV4Flash])
        let id = try XCTUnwrap(model.newConversation())
        let k3Default = try XCTUnwrap(model.defaultBudgetPlan(for: .kimiK3)).budgetBytes
        XCTAssertEqual(model.conversation(id)?.settings.memoryBudgetBytes, k3Default)

        model.selectModel(.deepseekV4Flash, in: id)
        let v4Default = try XCTUnwrap(model.defaultBudgetPlan(for: .deepseekV4Flash)).budgetBytes
        XCTAssertEqual(model.conversation(id)?.settings.memoryBudgetBytes, v4Default)
        XCTAssertNotEqual(v4Default, k3Default, "the two models must not share a floor")

        // A preset of the current model counts as derived too.
        let conversation = try XCTUnwrap(model.conversation(id))
        let generous = try XCTUnwrap(model.budgetPlan(for: conversation)).budget(for: .generous)
        model.setBudget(generous, in: id)
        model.selectModel(.kimiK3, in: id)
        XCTAssertEqual(model.conversation(id)?.settings.memoryBudgetBytes, k3Default)
    }

    /// A budget somebody chose is theirs. Changing the model keeps it, and only
    /// moves it when the new model's floor makes the old number impossible to
    /// state.
    func testACustomizedBudgetSurvivesAModelChangeAndIsOnlyMovedWhenImpossible() throws {
        let model = AppModel.freshForTests(installedModels: [.kimiK3, .deepseekV4Flash])
        let id = try XCTUnwrap(model.newConversation())
        let k3Default = try XCTUnwrap(model.defaultBudgetPlan(for: .kimiK3)).budgetBytes
        let customized = k3Default + 3_000_000_000
        model.setBudget(customized, in: id)

        model.selectModel(.deepseekV4Flash, in: id)
        XCTAssertEqual(
            model.conversation(id)?.settings.memoryBudgetBytes, customized,
            "a stated budget the new model can hold is not silently restated")

        // Below the new model's floor it cannot be stated at all, so it is
        // raised to that floor rather than left as a configuration that only
        // ever produces a refusal.
        model.setBudget(1_000_000, in: id)
        model.selectModel(.kimiK3, in: id)
        let k3Floor = try XCTUnwrap(model.defaultBudgetPlan(for: .kimiK3)).profile
            .refusalThresholdBytes
        XCTAssertEqual(model.conversation(id)?.settings.memoryBudgetBytes, k3Floor)
    }

    func testANewChatConstrainsEvenAStalePersistedDefaultToItsRunner() throws {
        let model = AppModel.freshForTests(
            installedModels: [.kimiK3, .deepseekV4Flash])
        // Models from an older build could persist this impossible pair. The
        // creation boundary is the final guard even when a UI setter was not.
        model.defaults.model = .deepseekV4Flash
        model.defaults.deterministicReadAheadLayers = 1

        let id = try XCTUnwrap(model.newConversation())
        let settings = try XCTUnwrap(model.conversation(id)?.settings)
        XCTAssertEqual(settings.model, .deepseekV4Flash)
        XCTAssertNil(settings.deterministicReadAheadLayers)
        XCTAssertTrue(settings.knobs.setKnobNames.isEmpty)
    }

    func testRunSnapshotAndFaultBelongOnlyToTheConversationThatStartedThem() async throws {
        let model = AppModel.freshForTests(runFault: .shortRead(atLayer: 0))
        let first = try XCTUnwrap(model.newConversation())
        // Before the second: an unused chat is reused, not duplicated.
        model.rename(first, to: "owner chat")
        let second = try XCTUnwrap(model.newConversation())

        model.send("first turn", in: first)
        XCTAssertTrue(model.isRunning(first))
        XCTAssertFalse(model.isRunning(second))
        XCTAssertEqual(model.runSnapshot(for: first).state, .running)
        XCTAssertEqual(model.runSnapshot(for: second), RunSnapshot())
        XCTAssertEqual(model.runBusyReason(for: second), "A turn is already running in “owner chat”.")

        model.drafts[second] = "keep this draft"
        model.send("must not append", in: second)
        XCTAssertTrue(try XCTUnwrap(model.conversation(second)).messages.isEmpty)
        XCTAssertEqual(model.drafts[second], "keep this draft")

        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(model.hasActiveRun, "the injected short read never reached the controller")
        XCTAssertNotNil(model.runSnapshot(for: first).fault)
        XCTAssertNil(model.runSnapshot(for: second).fault)
        XCTAssertEqual(model.runSnapshot(for: second), RunSnapshot())

        let failed = try XCTUnwrap(model.conversation(first))
        XCTAssertEqual(failed.messages.map(\.role), [.user, .assistant])
        XCTAssertEqual(failed.messages.first?.text, "first turn")
        XCTAssertEqual(failed.messages.last?.failure, .verifyModelFiles)
        XCTAssertFalse(failed.messages.last?.namedError?.isEmpty ?? true)
    }

    func testANewChatStartsAtTheRunnersDefaultReplyBelowItsCeiling() {
        let model = AppModel.freshForTests()
        model.defaults.model = .kimiK3
        let id = model.newConversation()!
        let policy = K3ProductMemoryBudget.currentPolicy
        XCTAssertEqual(model.conversation(id)?.settings.maximumNewTokens, policy.defaultNewTokens)
        XCTAssertEqual(model.capabilities(for: .kimiK3)?.defaultNewTokens, policy.defaultNewTokens)
        XCTAssertEqual(
            model.capabilities(for: .kimiK3)?.maximumNewTokens, policy.maximumNewTokens,
            "the operator can raise the reply up to what the budget holds")
        XCTAssertEqual(policy.maximumNewTokens, 1_048_576)
        XCTAssertEqual(
            policy.defaultNewTokens,
            StatedDeviceCeiling.runningProcessLimitBytes == nil ? 64 : 2)
    }

    func testAnUnavailablePersistedDefaultIsNotSilentlyReplacedOrOfferedForANewChat() throws {
        let model = AppModel.freshForTests(installedModel: nil)
        model.defaults.model = .deepseekV4Flash

        XCTAssertNil(model.newConversation())
        XCTAssertTrue(model.conversations.isEmpty)
        XCTAssertEqual(model.defaults.model, .deepseekV4Flash)
        XCTAssertFalse(
            model.modelPickerChoices(current: .deepseekV4Flash).contains {
                $0.modelID == .deepseekV4Flash
            })
    }

    func testDownloadsNavigationDoesNotAdvertiseAnEmptyOperationalSurface() {
        let model = AppModel.freshForTests()

        XCTAssertTrue(model.transfersForPresentation.isEmpty)
        XCTAssertFalse(model.showsDownloadsSection)
    }

    func testARequestUsesTheArtifactRootTheScanActuallyFound() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        let conversation = try XCTUnwrap(model.conversation(id))
        let scanned = try XCTUnwrap(model.installed.runnableArtifact(for: .kimiK3))

        XCTAssertEqual(model.makeRequest(for: conversation)?.artifact.root.path, scanned.rootPath)
    }

    func testSendDoesNotAppendAUserTurnWhenTheSelectedModelIsUnavailable() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunUnavailableSend-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ConversationStore(directory: directory)
        let conversation = Conversation(
            settings: ConversationSettings(
                model: .kimiK3,
                memoryBudgetBytes: CatalogFixtures.k3OnRecordMinimumBudget))
        try store.save(conversation)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: store,
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: InstalledModels(
                storage: StorageManager(),
                catalog: CatalogFixtures.snapshot,
                ledger: InMemoryVerificationLedger()),
            seedRecordedRuns: false,
            startDiscovery: false)

        model.send("must not be recorded", in: conversation.id)

        XCTAssertTrue(try XCTUnwrap(model.conversation(conversation.id)).messages.isEmpty)
        XCTAssertNil(model.makeRequest(for: conversation))
    }

    func testAStorageGrantFailureChangesNeitherSendNorRegenerateTranscript() throws {
        let model = makeModelWhoseRunGrantFails()
        let id = try XCTUnwrap(model.newConversation())
        model.drafts[id] = "draft survives"

        model.send("must not be recorded", in: id)
        XCTAssertTrue(try XCTUnwrap(model.conversation(id)).messages.isEmpty)
        XCTAssertEqual(model.drafts[id], "draft survives")
        XCTAssertNotNil(model.runPreparationError(for: id))

        model.update(id) {
            $0.append(Message(role: .user, text: "existing question"))
            $0.append(Message(role: .assistant, text: "existing answer"))
        }
        let before = try XCTUnwrap(model.conversation(id)).messages
        model.regenerateLastTurn(in: id)
        XCTAssertEqual(try XCTUnwrap(model.conversation(id)).messages, before)
        XCTAssertNotNil(model.runPreparationError(for: id))
    }

    private func makeModelWhoseRunGrantFails() -> AppModel {
        let location = "/Volumes/UNPLUGGED"
        let descriptor = CatalogFixtures.kimiK3.descriptor
        let now = Date()
        let artifact = DiscoveredArtifact(
            rootPath: "\(location)/k3-artifact", locationPath: location,
            index: .unreadable, model: .kimiK3, displayName: descriptor.displayName,
            bytesOnDisk: descriptor.totalBytes, fileCount: descriptor.totalFileCount,
            expectedFileCount: descriptor.totalFileCount, expectedBytes: descriptor.totalBytes,
            verification: .fullyVerified, verifiedAt: now, scannedAt: now)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: location, displayName: "UNPLUGGED", isMounted: true,
                    storageKey: FailingRunScopeStorage.key, artifacts: [artifact],
                    unreadable: [:], scannedAt: now)
            ],
            scannedAt: now)
        let installed = InstalledModels(
            storage: FailingRunScopeStorage(location: URL(fileURLWithPath: location)),
            catalog: CatalogFixtures.snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report)
        return AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            runtimes: .preview(entries: CatalogFixtures.all),
            store: ConversationStore(
                directory: URL(fileURLWithPath: NSTemporaryDirectory())
                    .appendingPathComponent("MinirunGrantGuard-\(UUID().uuidString)")),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: installed,
            seedRecordedRuns: false,
            startDiscovery: false)
    }
}

/// The product boundary is stricter than the preview boundary. Finding and
/// fully verifying an artifact is necessary, but it cannot make a stand-in
/// tokenizer or an invented runner become a product runtime.
@MainActor
final class ProductRuntimeTruthGateTests: XCTestCase {

    func testProductRuntimeCompositionContainsOnlyCompletedProviders() {
        #if arch(arm64)
            // Four completed providers. A family enters this list only when
            // its artifact-published tokenizer and its real runner are one
            // binding; V4.1 joined when `DeepSeekV41ProductRuntime` supplied
            // both (`docs/experiments/2026-09-11-v41-phase3-runner.md`), and
            // Qwen4 when its publication was promoted (design revision I.52).
            XCTAssertEqual(
                ModelRuntimeRegistry.product.registeredModelIDs,
                [.kimiK3, .deepseekV4Flash, .deepseekV41Flash, .qwen4_35BA3B])
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV4Flash))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash))
        #else
            XCTAssertEqual(ModelRuntimeRegistry.product.registeredModelIDs, [])
            XCTAssertNil(ModelRuntimeRegistry.product.runtime(for: .kimiK3))
            XCTAssertNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV4Flash))
            XCTAssertNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash))
        #endif
        XCTAssertNil(ModelRuntimeRegistry.product.runtime(for: .minimaxH3))
    }

    func testProductTokenizerUsesTheVerifiedCurrentArtifactIdentity() throws {
        let location = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunProductTokenizer-\(UUID().uuidString)")
        let artifact = location.appendingPathComponent("artifact", isDirectory: true)
        try FileManager.default.createDirectory(at: artifact, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: location) }

        let vocabulary = try syntheticK3Vocabulary()
        let tokenizerURL = artifact.appendingPathComponent("tiktoken.model")
        try vocabulary.write(to: tokenizerURL)
        let tokenizerDigest = FileDigestComputer.sha256(of: vocabulary)
        let sourceRevision = String(repeating: "d", count: 40)
        let indexData = Data(
            """
            {
              "format": "quantized_tile_container",
              "relationship": "byte_preserving_repack",
              "source_repo": "moonshotai/Kimi-K3",
              "source_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
              "files": 1,
              "bytes": \(vocabulary.count),
              "tokenizer": {
                "file": "tiktoken.model",
                "bytes": \(vocabulary.count),
                "sha256": "\(tokenizerDigest)",
                "source_repo": "moonshotai/Kimi-K3",
                "source_revision": "\(sourceRevision)",
                "license": "LICENSE"
              }
            }
            """.utf8)
        let indexURL = artifact.appendingPathComponent("index.json")
        try indexData.write(to: indexURL)
        let licenseData = Data("synthetic tokenizer license".utf8)
        let licenseURL = artifact.appendingPathComponent("LICENSE")
        try licenseData.write(to: licenseURL)
        let index = ArtifactIndexIdentity.parse(indexData)
        let rooted = try ArtifactVerificationRoot.open(
            relativeComponents: ["artifact"], beneath: location)
        let files = try [
            verifiedFile(
                path: "tiktoken.model", url: tokenizerURL, isPayload: true),
            verifiedFile(path: "index.json", url: indexURL, isPayload: false),
            verifiedFile(path: "LICENSE", url: licenseURL, isPayload: false),
        ]
        let repoFiles = files.map {
            RepoFile(
                path: $0.path, sizeBytes: $0.expectedSizeBytes, digest: $0.digest,
                isPayload: $0.isPayload)
        }
        let identity = ArtifactDigestPlanIdentity.compute(repoFiles)
        let total = files.reduce(UInt64(0)) { $0 + $1.expectedSizeBytes }
        let evidence = ArtifactVerificationEvidence(
            model: .kimiK3,
            repository: HuggingFaceRepoRef(
                repoID: "nanguoyu/Kimi-K3-minirun",
                revision: String(repeating: "e", count: 40)),
            treeIdentity: identity,
            completenessAuthorityIdentity: identity,
            selectedPlanIdentity: identity,
            treeFileCount: files.count,
            treePayloadFileCount: 1,
            treeMetadataFileCount: 2,
            treeBytes: total,
            treePayloadBytes: UInt64(vocabulary.count),
            treeMetadataBytes: UInt64(indexData.count + licenseData.count),
            selectedBytes: total,
            index: index,
            root: rooted.artifactIdentity,
            files: files)
        let authority = try ArtifactRuntimeAuthority(root: rooted, evidence: evidence)

        let tokenizer = try K3ProductTokenizer(
            artifact: ArtifactReference(root: artifact, runtimeAuthority: authority))
        let ids = try tokenizer.encode(turns: [PromptTurn(role: .user, text: "A")])

        XCTAssertFalse(ids.isEmpty)
        XCTAssertEqual(
            tokenizer.verifiedIdentity.artifactRevision,
            String(repeating: "e", count: 40))
        XCTAssertEqual(tokenizer.verifiedIdentity.sourceRevision, sourceRevision)
        XCTAssertEqual(tokenizer.verifiedIdentity.sha256, tokenizerDigest)
        XCTAssertTrue(tokenizer.appliesChatTemplate)
        XCTAssertTrue(tokenizer.provenance.contains(String(repeating: "e", count: 12)))
        XCTAssertTrue(tokenizer.provenance.contains(sourceRevision.prefix(12)))
        // K3's first reserved token is 163,584; close is reserved offset 4.
        // The package-level boundary test separately binds that offset to the
        // typed K3SpecialToken enum, so the App test needs no transitive import.
        let terminal = 163_584 + 4
        XCTAssertEqual(
            tokenizer.decode(tokenIDs: [65, terminal, 66]), "A",
            "chat protocol closing tags must not appear as assistant prose")
    }

    func testProductK3RuntimeRequiresCurrentRuntimeFilesButNotACompiledArtifactCommit() throws {
        let withoutTokenizer = ArtifactIndexIdentity.parse(
            Data(
                """
                {
                  "format": "quantized_tile_container",
                  "relationship": "byte_preserving_repack",
                  "source_repo": "moonshotai/Kimi-K3",
                  "source_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                  "files": 372,
                  "bytes": 1559976181760
                }
                """.utf8))
        let withTokenizerFromAnotherSourceCommit = ArtifactIndexIdentity.parse(
            Data(
                """
                {
                  "format": "quantized_tile_container",
                  "relationship": "byte_preserving_repack",
                  "source_repo": "moonshotai/Kimi-K3",
                  "source_revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                  "files": 372,
                  "bytes": 1559976181760,
                  "tokenizer": {
                    "file": "tiktoken.model",
                    "bytes": 2795286,
                    "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                    "source_repo": "moonshotai/Kimi-K3",
                    "source_revision": "dddddddddddddddddddddddddddddddddddddddd",
                    "license": "LICENSE"
                  }
                }
                """.utf8))
        let withUnsupportedFormat = ArtifactIndexIdentity.parse(
            Data(
                """
                {
                  "format": "future_container_v2",
                  "relationship": "byte_preserving_repack",
                  "source_repo": "moonshotai/Kimi-K3",
                  "source_revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                  "files": 372,
                  "bytes": 1559976181760,
                  "tokenizer": {
                    "file": "tiktoken.model",
                    "bytes": 2795286,
                    "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                    "source_repo": "moonshotai/Kimi-K3",
                    "source_revision": "dddddddddddddddddddddddddddddddddddddddd",
                    "license": "LICENSE"
                  }
                }
                """.utf8))

        let oldCopy = makeProductK3Model(index: withoutTokenizer)
        XCTAssertEqual(
            oldCopy.modelAvailability(for: .kimiK3), .runtimeFilesUnavailable)
        XCTAssertEqual(
            oldCopy.modelAvailability(for: .kimiK3).productReason,
            "Update this model copy, then verify it again")

        let updatedCopy = makeProductK3Model(index: withTokenizerFromAnotherSourceCommit)
        XCTAssertEqual(updatedCopy.modelAvailability(for: .kimiK3), .available)

        let incompatibleCopy = makeProductK3Model(index: withUnsupportedFormat)
        XCTAssertEqual(
            incompatibleCopy.modelAvailability(for: .kimiK3), .runtimeFilesUnavailable)
    }

    func testProductDefaultsRefuseAFoundArtifactWithoutAVerifiedRuntimeAndWriteNothing() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunProductRuntimeGate-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ConversationStore(directory: directory)
        let conversation = Conversation(
            settings: ConversationSettings(
                model: .kimiK3,
                memoryBudgetBytes: CatalogFixtures.k3OnRecordMinimumBudget))
        try store.save(conversation)

        // No runtime registry is injected. This is the product-safe default,
        // even though the fixture below is complete and fully verified.
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: store,
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: AppModel.previewInstalledModels(
                model: .kimiK3, snapshot: CatalogFixtures.snapshot),
            startDiscovery: false)
        let loaded = try XCTUnwrap(model.conversation(conversation.id))
        let document = store.fileURL(for: conversation.id)
        let beforeDocument = try Data(contentsOf: document)
        let beforeFiles = try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        let beforeDestination = model.destination
        model.drafts[conversation.id] = "keep this draft"

        XCTAssertEqual(model.modelAvailability(for: .kimiK3), .runtimeUnavailable)
        XCTAssertTrue(
            model.modelAvailability(for: .kimiK3).reason.contains("verified runner and tokenizer"))
        XCTAssertNil(model.capabilities(for: .kimiK3))
        XCTAssertNil(model.assembledPrompt(for: loaded), "the product must not fall back to preview ids")
        XCTAssertNil(model.makeRequest(for: loaded))
        XCTAssertNil(model.newConversation())
        model.send("must not become a turn", in: conversation.id)

        XCTAssertEqual(try Data(contentsOf: document), beforeDocument)
        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted(), beforeFiles)
        XCTAssertEqual(model.conversation(conversation.id)?.messages, [])
        XCTAssertEqual(model.drafts[conversation.id], "keep this draft")
        XCTAssertEqual(model.destination, beforeDestination)
        XCTAssertNil(model.runPreparationError(for: conversation.id))
        XCTAssertFalse(model.hasActiveRun)
        XCTAssertTrue(model.history.isEmpty, "recorded preview runs must be opt-in, never the default")
        XCTAssertTrue(
            model.calibrations.isEmpty,
            "recorded link measurements must be opt-in, never the product default")
    }

    /// The same gate, for a published container this build ships no runner for.
    /// A catalogue row plus fully verified bytes on disk still cannot become an
    /// executable runtime, and the attempt must not mutate a persisted byte.
    func testAPublishedModelWithNoRegisteredRuntimeCannotBeRun() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunH3RuntimeGate-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = ConversationStore(directory: directory)
        let conversation = Conversation(
            settings: ConversationSettings(
                model: .minimaxH3,
                memoryBudgetBytes: 4_000_000_000))
        try store.save(conversation)

        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: store,
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: AppModel.previewInstalledModels(
                model: .minimaxH3, snapshot: CatalogFixtures.snapshot),
            startDiscovery: false)
        model.defaults.model = .minimaxH3
        let loaded = try XCTUnwrap(model.conversation(conversation.id))
        let document = store.fileURL(for: conversation.id)
        let beforeDocument = try Data(contentsOf: document)
        let beforeFiles = try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        let beforeDestination = model.destination
        model.drafts[conversation.id] = "preserve this draft"

        XCTAssertEqual(model.modelAvailability(for: .minimaxH3), .runtimeUnavailable)
        XCTAssertNil(model.capabilities(for: .minimaxH3))
        XCTAssertNil(model.assembledPrompt(for: loaded))
        XCTAssertNil(model.makeRequest(for: loaded))
        XCTAssertNil(model.newConversation())
        model.send("must not be tokenized by a preview stand-in", in: conversation.id)

        XCTAssertEqual(try Data(contentsOf: document), beforeDocument)
        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted(), beforeFiles)
        XCTAssertEqual(model.conversation(conversation.id)?.messages, [])
        XCTAssertEqual(model.drafts[conversation.id], "preserve this draft")
        XCTAssertEqual(model.destination, beforeDestination)
        XCTAssertNil(model.runPreparationError(for: conversation.id))
        XCTAssertFalse(model.hasActiveRun)
        XCTAssertTrue(model.history.isEmpty)
        XCTAssertTrue(model.calibrations.isEmpty)
    }

    func testAnExplicitPreviewRegistryIsTheOnlyPathToTheStandIns() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunExplicitPreviewRuntime-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            runtimes: .preview(entries: CatalogFixtures.all),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: AppModel.previewInstalledModels(
                model: .kimiK3, snapshot: CatalogFixtures.snapshot),
            seedRecordedRuns: true,
            startDiscovery: false)

        XCTAssertEqual(model.modelAvailability(for: .kimiK3), .available)
        XCTAssertNotNil(model.capabilities(for: .kimiK3))
        XCTAssertFalse(model.history.isEmpty, "only the explicit preview path asks for archived records")
        XCTAssertFalse(model.calibrations.isEmpty)
        let id = try XCTUnwrap(model.newConversation())
        let conversation = try XCTUnwrap(model.conversation(id))
        let prompt = try XCTUnwrap(model.assembledPrompt(for: conversation))
        XCTAssertTrue(prompt.provenance.contains("preview stand-in"))
        XCTAssertFalse(prompt.appliesChatTemplate)
    }

    private func makeProductK3Model(index: ArtifactIndexIdentity) -> AppModel {
        let location = "/Volumes/PRODUCT-K3"
        let descriptor = CatalogFixtures.kimiK3.descriptor
        let now = Date()
        let artifact = DiscoveredArtifact(
            rootPath: "\(location)/k3-artifact", locationPath: location,
            index: index, model: .kimiK3, displayName: descriptor.displayName,
            bytesOnDisk: descriptor.totalBytes, fileCount: descriptor.totalFileCount,
            expectedFileCount: descriptor.totalFileCount,
            expectedBytes: descriptor.totalBytes,
            verification: .fullyVerified, verifiedAt: now, scannedAt: now)
        let installed = InstalledModels(
            storage: StorageManager(), catalog: CatalogFixtures.snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: location, displayName: "PRODUCT-K3", isMounted: true,
                        storageKey: nil, artifacts: [artifact], unreadable: [:],
                        scannedAt: now)
                ],
                scannedAt: now))
        return AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: installed,
            startDiscovery: false)
    }

    private func syntheticK3Vocabulary() throws -> Data {
        var out = Data()
        out.reserveCapacity(3_000_000)
        for rank in 0..<163_584 {
            let token: Data
            if rank < 256 {
                token = Data([UInt8(rank)])
            } else {
                let value = UInt32(rank).bigEndian
                token = withUnsafeBytes(of: value) { buffer in
                    var bytes: [UInt8] = [0xFE]
                    bytes.append(contentsOf: buffer)
                    return Data(bytes)
                }
            }
            out.append(Data(token.base64EncodedString().utf8))
            out.append(0x20)
            out.append(Data(String(rank).utf8))
            out.append(0x0A)
        }
        return out
    }

    private func verifiedFile(
        path: String, url: URL, isPayload: Bool
    ) throws -> ArtifactVerifiedFile {
        let descriptor = Darwin.open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard descriptor >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { _ = Darwin.close(descriptor) }
        let filesystem = try ArtifactFilesystemEvidence.identity(
            of: descriptor, path: path, expectedDirectory: false)
        return ArtifactVerifiedFile(
            path: path, expectedSizeBytes: filesystem.sizeBytes,
            digest: .sha256(hex: try FileDigestComputer.sha256(ofFileAt: url)),
            isPayload: isPayload,
            filesystem: filesystem)
    }
}

/// The prompt seam. It orders turns and says who tokenized them; it does not
/// invent a chat template.
final class PromptAssemblerTests: XCTestCase {

    func testEveryTurnReachesTheAssembledPromptInOrder() throws {
        var conversation = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 5_800_000_000))
        conversation.append(Message(role: .user, text: "one"))
        conversation.append(Message(role: .assistant, text: "two"))
        conversation.append(Message(role: .user, text: "three"))

        let assembled = try PromptAssembler.assemble(
            conversation: conversation, tokenizer: PreviewTokenizer())
        XCTAssertEqual(assembled.turns.map { $0.text }, ["one", "two", "three"])
        XCTAssertEqual(assembled.turns.map { $0.role }, [.user, .assistant, .user])
        XCTAssertFalse(
            assembled.appliesChatTemplate,
            "this build applies no chat template and must not claim to")
        XCTAssertFalse(assembled.provenance.isEmpty)
    }

    func testTheStandInTokenizerIsDeterministic() throws {
        var conversation = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 5_800_000_000))
        conversation.append(Message(role: .user, text: "北京是中国的首都"))
        let first = try PromptAssembler.assemble(
            conversation: conversation, tokenizer: PreviewTokenizer()).tokenIDs
        let second = try PromptAssembler.assemble(
            conversation: conversation, tokenizer: PreviewTokenizer()).tokenIDs
        XCTAssertEqual(first, second)
        XCTAssertFalse(first.isEmpty)
    }

    /// The runner produces the archived token on a fresh turn, and continues
    /// rather than repeating on the next one.
    func testThePreviewLadderContinuesInsteadOfRepeating() {
        XCTAssertEqual(
            PreviewReplies.tokens(model: .kimiK3, turnIndex: 0, count: 1).map { $0.tokenID },
            [3372])
        XCTAssertNotEqual(
            PreviewReplies.tokens(model: .kimiK3, turnIndex: 1, count: 1).map { $0.tokenID },
            [3372])
    }
}

// MARK: - Test support

extension AppModel {
    /// An app model over a scratch directory and a scratch defaults domain, so a
    /// test never reads or writes the reviewer's own conversations.
    static func freshForTests(
        installedModel: ModelID? = .kimiK3,
        verification: ArtifactVerification = .fullyVerified,
        runFault: MockDecodeRunner.Fault? = nil,
        runtimeCensus: ArtifactCensus? = nil,
        runtimeWorkingSetReserveBytes: (@Sendable (Int, Int) throws -> UInt64)? = nil,
        runtimePromptTokenCeiling: Int? = nil,
        userDefaults: UserDefaults? = nil,
        store: ConversationStore? = nil,
        now: Date = Date()
    ) -> AppModel {
        freshForTests(
            installedModels: installedModel.map { [$0] } ?? [],
            verification: verification,
            runFault: runFault,
            runtimeCensus: runtimeCensus,
            runtimeWorkingSetReserveBytes: runtimeWorkingSetReserveBytes,
            runtimePromptTokenCeiling: runtimePromptTokenCeiling,
            userDefaults: userDefaults,
            store: store,
            now: now)
    }

    static func freshForTests(
        installedModels: [ModelID],
        verification: ArtifactVerification = .fullyVerified,
        runFault: MockDecodeRunner.Fault? = nil,
        runtimeCensus: ArtifactCensus? = nil,
        runtimeWorkingSetReserveBytes: (@Sendable (Int, Int) throws -> UInt64)? = nil,
        runtimePromptTokenCeiling: Int? = nil,
        userDefaults injectedDefaults: UserDefaults? = nil,
        store injectedStore: ConversationStore? = nil,
        now: Date = Date(),
        device: DeviceProfile? = nil
    ) -> AppModel {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunTests-\(UUID().uuidString)", isDirectory: true)
        let defaults = injectedDefaults
            ?? UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let installed = installedModels.isEmpty
            ? InstalledModels(
                storage: storage,
                catalog: CatalogFixtures.snapshot,
                ledger: InMemoryVerificationLedger())
            : AppModel.previewInstalledModels(
                models: installedModels,
                snapshot: CatalogFixtures.snapshot,
                verification: verification,
                storage: storage)
        return AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            runtimes: .preview(
                entries: CatalogFixtures.all, fault: runFault,
                artifactCensus: runtimeCensus,
                workingSetReserveBytes: runtimeWorkingSetReserveBytes,
                promptTokenCeiling: runtimePromptTokenCeiling),
            store: injectedStore ?? ConversationStore(directory: directory),
            userDefaults: defaults,
            storage: storage,
            downloadServices: .preview(entries: CatalogFixtures.all),
            now: now,
            installed: installed,
            // Nil keeps the macOS suite's reference Mac. A test that means a
            // *phone* has to say so: on iOS there is no test-host profile, so
            // the plans would otherwise be computed against whichever simulator
            // or device happened to host the bundle.
            device: device,
            seedRecordedRuns: false,
            startDiscovery: false)
    }
}

private final class FailingRunScopeStorage: StorageManaging, @unchecked Sendable {
    static let key = StorageKey("artifact-location.failing-run-scope")
    let location: URL

    init(location: URL) { self.location = location }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url) }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        StorageBookmark(key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope {
        throw StorageError.volumeUnavailable(path: location.path)
    }
    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        guard key == Self.key else { return nil }
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: location.path, byteCount: 0)
    }
    func forget(_ key: StorageKey) {}
    func knownLocations() -> [StorageKey] { [Self.key] }
    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

// MARK: - New chat always lands on a page with something on it

/// Reported from an iPhone 16 Pro on 0.7: **New chat** on a verified DeepSeek
/// V4.1 page opened a screen with nothing on it but a back button, and the
/// chat that did open later was titled "Chat settings".
///
/// This walks the model side of that route for every model in the catalogue,
/// on every device the dial tests plan for: from the model page in Settings, a
/// verified model's New chat creates a conversation, the route survives the
/// Chats stack's first write, and the conversation it lands on has a plan that
/// either runs or names its refusal (which the composer then shows with the
/// budget control). A model the page offers no New chat for creates nothing
/// and leaves the App where it was.
@MainActor
final class NewChatDestinationTests: XCTestCase {

    private static func iOSDevice(processLimit: UInt64) -> DeviceProfile {
        MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: processLimit,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: processLimit))
    }

    private static func mac(memory: UInt64) -> DeviceProfile {
        DeviceProfile(
            platform: .macOS, processMemoryBudgetBytes: memory, hasMLXGPU: true,
            hasIncreasedMemoryLimitEntitlement: false)
    }

    static let devices: [(String, DeviceProfile)] = [
        ("8 GB iPhone", iOSDevice(processLimit: StatedDeviceCeiling.evidencedProcessLimitBytes)),
        ("iPad mini", iOSDevice(processLimit: StatedDeviceCeiling.measuredIPadMiniProcessLimitBytes)),
        ("16 GiB device", iOSDevice(processLimit: 16 << 30)),
        ("16 GB Mac", mac(memory: 17_179_869_184)),
        ("32 GB Mac", mac(memory: 34_359_738_368)),
        ("128 GB Mac", mac(memory: 137_438_953_472)),
    ]

    func testEveryVerifiedModelOpensANewChatWithSomethingOnItOnEveryDevice() throws {
        var walked = 0
        for (deviceName, device) in Self.devices {
            for entry in CatalogFixtures.all {
                let label = "\(entry.id.rawValue) on the \(deviceName)"
                let app = AppModel.freshForTests(installedModels: [entry.id], device: device)
                // Where the owner was: the model page, inside Settings.
                app.openSettings(.models)
                app.activatePendingSettingsNavigation()

                // The tests' runtimes are preview stand-ins, so "offered" is
                // the gate `newConversation` itself keeps: an available copy
                // and a runtime that states its capabilities.
                let offered = app.modelAvailability(for: entry.id).isAvailable
                    && app.capabilities(for: entry.id) != nil
                let created = app.newConversation(modelID: entry.id)
                guard offered else {
                    XCTAssertNil(created, "\(label): no New chat is offered, none is made")
                    XCTAssertEqual(app.destination, .settings, label)
                    continue
                }
                let id = try XCTUnwrap(created, "\(label): New chat created nothing")
                XCTAssertEqual(app.destination, .conversation(id), label)

                // The Chats stack introduces itself with an empty path, then
                // acknowledges the route; the chat must still be the page.
                app.setConversationNavigationPath([])
                app.activatePendingConversationNavigation()
                XCTAssertEqual(app.destination, .conversation(id), label)

                let conversation = try XCTUnwrap(app.conversation(id), label)
                XCTAssertEqual(conversation.settings.model, entry.id, label)
                XCTAssertGreaterThan(conversation.settings.maximumNewTokens, 0, label)
                let plan = try XCTUnwrap(
                    app.budgetPlan(for: conversation),
                    "\(label): no plan, so the composer could show neither a run nor a refusal")
                XCTAssertTrue(
                    plan.isRunnable || plan.refusal != nil || plan.readAheadRefusal != nil,
                    "\(label): a plan that neither runs nor says why")
                if plan.isRunnable {
                    XCTAssertLessThanOrEqual(
                        conversation.settings.memoryBudgetBytes, plan.deviceCeilingBytes,
                        "\(label): a runnable new chat starts inside the device's ceiling")
                } else {
                    // The fixtures carry the Mac's K3 floor (8.00 GB), which an
                    // 8 GB iPhone's 5.80 GB cannot give: the chat opens on the
                    // refusal card and its budget control, not on nothing.
                    print("[new-chat] \(label): opens on a refusal, \(plan.refusal.map { "\($0)" } ?? "read-ahead")")
                }
                walked += 1
            }
        }
        XCTAssertGreaterThan(walked, 0)
    }
}

/// The owner's phone after 0.7's verification: only DeepSeek V4.1 present and
/// verified, the catalogue's default still Kimi K3. Every New chat, from every
/// place that offers one and from either tab, lands on a V4.1 chat with a plan.
@MainActor
final class AbsentDefaultModelTests: XCTestCase {
    func testEveryNewChatUsesAVerifiedModelWhenTheDefaultIsNotHere() throws {
        let phone = MinirunDeviceProfile.resolve(
            base: DeviceProfile(
                platform: .iOS,
                processMemoryBudgetBytes: StatedDeviceCeiling.evidencedProcessLimitBytes,
                hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                processLimitBytes: StatedDeviceCeiling.evidencedProcessLimitBytes))
        let entries: [(String, (AppModel) -> UUID?)] = [
            ("the Chats list, the iPad's ⌘N and the empty state", { $0.newReadyConversation() }),
            ("the Mac's New chat and the defaults API", { $0.newConversation() }),
            ("the model page", { $0.newConversation(modelID: .deepseekV41Flash) }),
        ]
        for (place, create) in entries {
            for fromSettings in [false, true] {
                let app = AppModel.freshForTests(installedModels: [.deepseekV41Flash], device: phone)
                app.defaults.model = .kimiK3
                XCTAssertEqual(app.newChatModel, .deepseekV41Flash, place)
                XCTAssertTrue(app.canCreateConversation, place)
                if fromSettings {
                    app.openSettings(.models)
                    app.activatePendingSettingsNavigation()
                }
                let id = try XCTUnwrap(create(app), "\(place): New chat created nothing")
                app.setConversationNavigationPath([])
                app.activatePendingConversationNavigation()
                XCTAssertEqual(app.destination, .conversation(id), place)
                let conversation = try XCTUnwrap(app.conversation(id))
                XCTAssertEqual(conversation.settings.model, .deepseekV41Flash, place)
                XCTAssertNotNil(app.budgetPlan(for: conversation), place)
                XCTAssertEqual(app.defaults.model, .kimiK3, "\(place): the stated choice is kept")
            }
        }
    }
}

final class RelativeDateTests: XCTestCase {
    /// "1 days ago" sat under an iPad chat row.
    func testRelativeDatesAgreeWithTheirNumber() {
        let now = Date(timeIntervalSinceReferenceDate: 800_000_000)
        func ago(_ seconds: TimeInterval) -> String {
            MRFormat.relative(now.addingTimeInterval(-seconds), now: now)
        }
        XCTAssertEqual(ago(0), "just now")
        XCTAssertEqual(ago(-3_600), "just now", "a date ahead of the clock is not in the past")
        XCTAssertEqual(ago(60), "1 min ago")
        XCTAssertEqual(ago(3_600), "1 h ago")
        XCTAssertEqual(ago(86_400), "1 day ago")
        XCTAssertEqual(ago(86_400 * 2 - 1), "1 day ago")
        XCTAssertEqual(ago(86_400 * 2), "2 days ago")
        XCTAssertEqual(ago(86_400 * 30), "30 days ago")
    }
}

#if os(iOS)
    import SwiftUI
    import UIKit

    /// The iPhone's chat page, pushed the way the Chats tab pushes it, in a
    /// real window at an iPhone 16 Pro's size. Its navigation bar has to carry
    /// the chat's own title: on 0.7 a closed inspector attached to this page
    /// put "Chat settings" there, and the same confusion could leave the page
    /// with nothing but a back button.
    @MainActor
    final class CompactChatPageTests: XCTestCase {

        private struct PushedChat: View {
            let model: AppModel
            let target: UUID
            @State private var path: [UUID] = []

            var body: some View {
                NavigationStack(path: $path) {
                    Text("Chats")
                        .navigationDestination(for: UUID.self) { id in
                            ConversationView(conversationID: id)
                        }
                }
                .environment(model)
                .task {
                    await Task.yield()
                    path = [target]
                }
            }
        }

        private func navigationController(in controller: UIViewController)
            -> UINavigationController?
        {
            if let navigation = controller as? UINavigationController { return navigation }
            for child in controller.children {
                if let found = navigationController(in: child) { return found }
            }
            return nil
        }

        func testAPushedNewChatCarriesItsOwnTitleOnAnIPhone() async throws {
            let device = DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: 6 << 30, hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: true, processLimitBytes: 6 << 30)
            let app = AppModel.freshForTests(
                installedModels: [.deepseekV41Flash],
                device: MinirunDeviceProfile.resolve(base: device))
            let id = try XCTUnwrap(app.newConversation(modelID: .deepseekV41Flash))
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)

            for style in [UIUserInterfaceStyle.light, .dark] {
                let window = UIWindow(windowScene: scene)
                window.frame = CGRect(x: 0, y: 0, width: 402, height: 874)
                window.overrideUserInterfaceStyle = style
                let host = UIHostingController(rootView: PushedChat(model: app, target: id))
                window.rootViewController = host
                window.makeKeyAndVisible()

                var navigation: UINavigationController?
                for _ in 0..<100 {
                    try await Task.sleep(for: .milliseconds(30))
                    navigation = navigationController(in: host)
                    if (navigation?.viewControllers.count ?? 0) >= 2 { break }
                }
                try await Task.sleep(for: .milliseconds(400))
                let stack = try XCTUnwrap(navigation, "no navigation stack in the window")
                XCTAssertEqual(stack.viewControllers.count, 2, "the chat was not pushed")
                let title = stack.topViewController?.navigationItem.title
                XCTAssertEqual(title, Conversation.untitled, "the chat page names the chat")
                XCTAssertNotEqual(title, "Chat settings")

                let image = UIGraphicsImageRenderer(bounds: window.bounds).image { _ in
                    window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
                }
                let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                    .appendingPathComponent("minirun-new-chat", isDirectory: true)
                try? FileManager.default.createDirectory(
                    at: directory, withIntermediateDirectories: true)
                let name = "iphone-8gb-new-chat-\(style == .dark ? "dark" : "light")"
                let png = try XCTUnwrap(image.pngData())
                try png.write(to: directory.appendingPathComponent("\(name).png"))
                print("[new-chat] wrote \(directory.appendingPathComponent("\(name).png").path)")
                let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                attachment.name = "\(name).png"
                attachment.lifetime = .keepAlways
                add(attachment)

                window.isHidden = true
                window.rootViewController = nil
            }
        }
    }
#endif

/// A model page that offers New chat cannot also say its chat is "not in this
/// version": both read the same gate (`AppModel.hasVerifiedRuntime(for:)`).
@MainActor
final class ChatSupportAgreesWithNewChatTests: XCTestCase {
    func testThePageNeverOffersAChatItSaysThisVersionCannotRun() throws {
        #if DEBUG
            let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
            let review = AppModel.visualReviewPreview(
                arguments: ["Minirun", "-MinirunReviewModel", "deepseek-v41-flash"],
                userDefaults: defaults)
            let models: [(AppModel, String)] = [
                (review, "review fixture"),
                (AppModel.freshForTests(installedModels: [.deepseekV41Flash]), "test fixture"),
            ]
            for (app, label) in models {
                for entry in app.entries {
                    let offersChat = app.hasVerifiedRuntime(for: entry.id)
                    let saysNotInThisVersion =
                        app.effectiveProductFitness(for: entry).verdict == .noRunner
                    XCTAssertNotEqual(
                        offersChat, saysNotInThisVersion,
                        "\(label), \(entry.id.rawValue): the chat offer and the support line disagree")
                }
            }
            XCTAssertTrue(review.hasVerifiedRuntime(for: .deepseekV41Flash))
        #endif
    }
}

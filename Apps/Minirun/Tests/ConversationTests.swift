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
        XCTAssertEqual(message.bytesPerToken, 8_929_268_416)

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
        XCTAssertTrue(ReadAheadSetting.explicit(2).explanation.contains("no longer available"))
    }

    /// A failed reply says what happened and what to do in one line; the raw
    /// error is the notice's Copy Details and never its text.
    /// A failed reply shows the model layer's one notice under it; the raw
    /// error is its Copy Details and never its text.
    func testAFailedReplyHasOneNoticeAndKeepsTheRawErrorAsDetails() {
        let raw = "posix(pread, /Volumes/K3NVME/kimi-k3/layer17/w1.tile, EIO)"
        let reply = Message(
            role: .assistant, text: "Charles VI had no surviving sons", namedError: raw,
            failure: .retryAfterStorageReturns, failureDrive: "K3NVME")
        let notice = ConversationNotices.reply(
            reply, modelName: "Kimi K3", device: "iPhone", isLatest: true)
        XCTAssertEqual(notice?.text, "K3NVME was disconnected. Reconnect it and try again.")
        XCTAssertEqual(notice?.action, .tryAgain)
        XCTAssertEqual(notice?.details, raw)
        XCTAssertFalse(notice?.text.contains("/Volumes") ?? true)
    }

    /// Try Again writes the latest reply again, so only the latest reply
    /// offers it; an older one keeps its words and loses the button.
    func testOnlyTheLatestReplyOffersTryAgain() {
        let reply = Message(
            role: .assistant, text: "", namedError: "interrupted", failure: .interrupted)
        let latest = ConversationNotices.reply(
            reply, modelName: "Kimi K3", device: "Mac", isLatest: true)
        let older = ConversationNotices.reply(
            reply, modelName: "Kimi K3", device: "Mac", isLatest: false)
        XCTAssertEqual(latest?.action, .tryAgain)
        XCTAssertNil(older?.action)
        XCTAssertEqual(older?.text, latest?.text)

        // A button that is not Try Again stays on an older reply.
        let check = Message(
            role: .assistant, text: "", namedError: "short", failure: .verifyModelFiles)
        XCTAssertEqual(
            ConversationNotices.reply(check, modelName: "Kimi K3", device: "Mac", isLatest: false)?
                .action,
            .checkFiles)
    }

    func testAStoppedReplySaysStoppedAndNothingElse() {
        let reply = Message(
            role: .assistant, text: "Vienna", namedError: "cancelled", failure: .stopped)
        let notice = ConversationNotices.reply(
            reply, modelName: "Kimi K3", device: "iPhone", isLatest: true)
        XCTAssertEqual(notice?.text, "Stopped")
        XCTAssertEqual(notice?.kind, .plain)
        XCTAssertNil(notice?.action)
        XCTAssertNil(
            ConversationNotices.reply(
                Message(role: .assistant, text: "Vienna."), modelName: "Kimi K3",
                device: "iPhone", isLatest: true),
            "a reply that finished as it should has no notice")
    }

    /// One notice above the composer, the most blocking first.
    func testBlockingNoticesComeOneAtATimeMostBlockingFirst() {
        typealias Input = ConversationNotices.BlockingInput
        XCTAssertNil(ConversationNotices.blocking(Input(modelName: "Qwen4")))

        let loading = ConversationNotices.blocking(
            Input(awaitingCatalog: true, availability: .notFoundByScan, modelName: "Qwen4"))
        XCTAssertEqual(loading, .loadingModels)

        let away = ConversationNotices.blocking(
            Input(availability: .storageUnavailable, modelName: "Qwen4", driveName: "K3NVME"))
        XCTAssertEqual(away?.text, "Connect K3NVME to continue.")

        let below = ConversationNotices.blocking(
            Input(
                modelName: "Qwen4",
                budgetRefusal: .belowRequiredMinimum(minimum: 3_410_000_000, stated: 2_900_000_000)))
        XCTAssertEqual(below?.text, "This chat needs at least 3.41 GB of memory.")
        XCTAssertEqual(below?.action, .useMemory(3_410_000_000))

        let above = ConversationNotices.blocking(
            Input(
                modelName: "Qwen4",
                budgetRefusal: .aboveDeviceCeiling(ceiling: 5_800_000_000, stated: 7_000_000_000),
                device: "iPhone"))
        XCTAssertEqual(above?.text, "This iPhone has 5.80 GB available.")

        let busy = UserNotice("\u{201C}Plans\u{201D} is still writing a reply.", action: .show)
        let preparation = UserNotice("The reply couldn't start.", kind: .failure, action: .tryAgain)
        XCTAssertEqual(
            ConversationNotices.blocking(Input(modelName: "Qwen4", busy: busy, preparation: preparation)),
            busy, "another chat writing outranks why this one could not start")
        XCTAssertEqual(
            ConversationNotices.blocking(Input(modelName: "Qwen4", preparation: preparation)),
            preparation)

        let saving = ConversationNotices.blocking(
            Input(modelName: "Qwen4", writeError: "EACCES", storageError: "EROFS"))
        XCTAssertEqual(saving?.text, "This chat couldn't be saved.")
        XCTAssertEqual(saving?.details, "EACCES")

        // Availability outranks everything after it.
        let both = ConversationNotices.blocking(
            Input(
                availability: .unverifiedArtifact, modelName: "Qwen4",
                budgetRefusal: .belowRequiredMinimum(minimum: 1, stated: 0),
                preparation: preparation))
        XCTAssertEqual(both?.action, .checkFiles)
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

    func testSettingsIsASheetOverThePlaceThatOpenedIt() throws {
        let model = AppModel.freshForTests()
        let first = try XCTUnwrap(model.newConversation())
        _ = try XCTUnwrap(model.newConversation())
        model.destination = .conversation(first)

        model.openSettings(.storage)
        XCTAssertTrue(model.isSettingsPresented)
        XCTAssertEqual(model.destination, .conversation(first))
        model.closeSettings()

        XCTAssertFalse(model.isSettingsPresented)
        XCTAssertEqual(model.destination, .conversation(first))
    }

    /// A notice's Open Models, the download notification and every other
    /// route that names Models open Settings at Models, over the chat.
    func testARouteToModelsOpensSettingsAtModels() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        model.activatePendingConversationNavigation()

        model.openSettings(.models)
        XCTAssertTrue(model.isSettingsPresented, "Open Models does not open Settings")
        XCTAssertEqual(model.settingsNavigationPath, [.models])
        XCTAssertEqual(model.settingsSection, .models)
        XCTAssertEqual(model.destination, .conversation(id), "the chat stays behind Settings")
        XCTAssertTrue(SettingsSections.shown.contains(.models), "Settings lists no Models")
    }

    func testAppModelOwnsSettingsAndConversationNavigationPaths() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())

        model.openSettingsRoot()
        XCTAssertTrue(model.isSettingsPresented)
        XCTAssertTrue(model.settingsNavigationPath.isEmpty)

        model.setSettingsNavigationPath([.storage])
        XCTAssertEqual(model.settingsSection, .storage)
        XCTAssertEqual(model.settingsNavigationPath, [.storage])

        model.closeSettings()
        XCTAssertTrue(model.settingsNavigationPath.isEmpty)
        XCTAssertEqual(model.destination, .conversation(id))
        model.activatePendingConversationNavigation()

        model.setConversationNavigationPath([])
        XCTAssertEqual(model.destination, .chats)
        model.setConversationNavigationPath([id])
        XCTAssertEqual(model.destination, .conversation(id))

        let conversationMirror = model.sceneNavigationMirror
        XCTAssertEqual(conversationMirror.place, .conversation)
        model.setConversationNavigationPath([])
        model.restoreNavigation(from: conversationMirror)
        XCTAssertEqual(model.destination, .conversation(id))

        model.restoreNavigation(
            from: AppModel.SceneNavigationMirror(place: .conversation, conversationID: UUID()))
        XCTAssertEqual(
            model.destination, .chats,
            "a scene record cannot resurrect a conversation that is no longer durable")
    }

    /// 0.7 stored "settings" as the place of a scene left on its Settings
    /// tab, and the redesign's builds stored "models": a launch from either
    /// opens the chat that scene had open, or the list, with Settings closed.
    func testAStoredTabFromAnEarlierBuildOpensTheChats() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        model.activatePendingConversationNavigation()

        for place in ["settings", "models"] {
            model.setConversationNavigationPath([])
            model.openSettings(.storage)
            let withChat = try XCTUnwrap(
                AppModel.SceneNavigationMirror(
                    storedPlace: place, storedConversation: id.uuidString), place)
            model.restoreNavigation(from: withChat)
            model.activatePendingConversationNavigation()
            XCTAssertEqual(model.destination, .conversation(id), place)
            XCTAssertFalse(model.isSettingsPresented, place)
            XCTAssertEqual(model.sceneNavigationMirror.place, .conversation, place)

            let withoutChat = try XCTUnwrap(
                AppModel.SceneNavigationMirror(storedPlace: place, storedConversation: ""), place)
            model.restoreNavigation(from: withoutChat)
            XCTAssertEqual(model.destination, .chats, place)
            XCTAssertEqual(model.sceneNavigationMirror.place, .chats, place)
        }
        XCTAssertNil(
            AppModel.SceneNavigationMirror(storedPlace: "elsewhere", storedConversation: ""),
            "an unknown place is not restored")
    }

    func testFirstSettingsStackInitializationCannotEraseADirectRoute() {
        let model = AppModel.freshForTests()

        model.openSettings(.storage)
        XCTAssertEqual(model.settingsNavigationPath, [.storage])

        // A lazily created NavigationStack writes its empty initial value back
        // before the destination view appears. This is not a person pressing
        // Back.
        model.setSettingsNavigationPath([])
        XCTAssertEqual(model.settingsNavigationPath, [.storage])

        model.activatePendingSettingsNavigation()
        model.setSettingsNavigationPath([])
        XCTAssertTrue(
            model.settingsNavigationPath.isEmpty,
            "after activation, an ordinary Back gesture must still pop to Settings")
    }

    func testFirstStorageShortcutSurvivesLazyStackInitialization() {
        let model = AppModel.freshForTests()

        model.openSettings(.storage)
        model.setSettingsNavigationPath([])
        model.activatePendingSettingsNavigation()

        XCTAssertTrue(model.isSettingsPresented)
        XCTAssertEqual(model.settingsNavigationPath, [.storage])
        XCTAssertEqual(model.settingsSection, .storage)
    }

    func testSettingsListsItsPagesWithDevelopmentLast() {
        XCTAssertEqual(SettingsSections.shown.last, .development)
        XCTAssertTrue(SettingsSections.shown.contains(.models))
    }

    func testDatedSidebarGroups() throws {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Vienna"))
        let now = try XCTUnwrap(
            calendar.date(from: DateComponents(year: 2026, month: 12, day: 7, hour: 18)))
        func chat(daysAgo: Int) -> Conversation {
            var conversation = Conversation(settings: AppModel.freshForTests().defaults.settings(
                for: .kimiK3, fallbackBudget: 1, maximumNewTokens: 1, draftsAhead: false))
            conversation.updatedAt = calendar.date(byAdding: .day, value: -daysAgo, to: now)!
            return conversation
        }
        let chats = [chat(daysAgo: 0), chat(daysAgo: 1), chat(daysAgo: 3), chat(daysAgo: 20),
            chat(daysAgo: 400)]
        let groups = ConversationDateGroup.groups(chats, now: now, calendar: calendar)
        XCTAssertEqual(groups.map(\.conversationIDs.count), [1, 1, 1, 1, 1])
        XCTAssertEqual(Array(groups.map(\.title).prefix(3)), ["Today", "Yesterday", "Previous 7 Days"])
        XCTAssertFalse(groups[3].title.contains("2026"), "this year's months carry no year")
        XCTAssertTrue(groups[4].title.contains("2025"), "an earlier year's month names its year")
    }

    /// Reported from an iPhone 16 Pro: **New chat** on the model page created
    /// and saved the conversation, and the screen stayed where it was. One row
    /// appeared in Chats per tap, which is what a route that was written and
    /// then erased looks like from the list.
    func testANewChatRouteSurvivesTheLazyChatsStackInitialization() throws {
        let model = AppModel.freshForTests()
        model.openSettings(.models)
        XCTAssertTrue(model.isSettingsPresented)

        let activationBefore = model.conversationNavigationActivationID
        let id = try XCTUnwrap(model.newConversation())
        XCTAssertEqual(model.destination, .conversation(id))
        XCTAssertFalse(
            model.isSettingsPresented, "New Chat on a model page closes Settings over the chat")
        XCTAssertNotEqual(
            model.conversationNavigationActivationID, activationBefore,
            "a retained Chats stack needs a new task identity to acknowledge this route")

        // Closing Settings can build the Chats NavigationStack, and SwiftUI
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
        model.closeSettings()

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

    // The default of Show Instruments and its stored steps are tested in
    // `InstrumentsAfterReplyTests`.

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
        let deviceDefault: TelemetryDensity =
            AppModel.showsInstrumentsByDefault(on: MinirunDeviceClass.current) ? .cockpit : .strip
        XCTAssertEqual(migrated.defaults.telemetryDensity, deviceDefault)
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

    /// General's switch answers for every chat, the ones made before it was
    /// changed too: a chat's own stored value has no control on any screen.
    func testGeneralsSwitchStopsInstrumentsInChatsThatExist() throws {
        let suite = "minirun.instrument-switch-tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let model = AppModel.freshForTests(userDefaults: defaults)
        XCTAssertTrue(model.showsInstrumentsAfterReply)
        model.defaults.telemetryDensity = .strip
        XCTAssertFalse(model.showsInstrumentsAfterReply)
        XCTAssertFalse(
            AppModel.freshForTests(userDefaults: defaults).showsInstrumentsAfterReply)
        model.defaults.telemetryDensity = .cockpit
        XCTAssertTrue(model.showsInstrumentsAfterReply)
    }

    /// Decision D7: the app follows the system appearance. A Theme value an
    /// earlier build stored is removed at launch and changes nothing.
    func testAStoredThemeIsIgnoredAndRemoved() throws {
        let suite = "minirun.appearance-tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set("Dark", forKey: AppModel.retiredAppearanceKey)
        XCTAssertEqual(AppModel.retiredAppearanceKey, "minirun.appearance")

        let model = AppModel.freshForTests(userDefaults: defaults)
        XCTAssertEqual(model.appearance, .system)
        XCTAssertNil(defaults.object(forKey: AppModel.retiredAppearanceKey))
        // The rest of the stored defaults still load.
        let id = try XCTUnwrap(model.newConversation())
        XCTAssertNotNil(model.conversation(id))
    }

    #if DEBUG
        /// A review build reads nothing and removes nothing.
        func testReviewBuildLeavesAStoredThemeAlone() throws {
            let suite = "minirun.appearance-review-tests.\(UUID().uuidString)"
            let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
            defer { defaults.removePersistentDomain(forName: suite) }
            defaults.set("Dark", forKey: AppModel.retiredAppearanceKey)

            let review = AppModel.preview(userDefaults: defaults)
            XCTAssertEqual(review.appearance, .system)
            XCTAssertEqual(defaults.string(forKey: AppModel.retiredAppearanceKey), "Dark")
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
        XCTAssertEqual(reason, "This message needs 8.23 GB of memory.")
        let notice = try XCTUnwrap(model.runPreparationNotice(for: id))
        XCTAssertEqual(notice.action, .useMemory(8_229_307_136))
        XCTAssertEqual(notice.action?.title, "Use 8.23 GB")
        XCTAssertEqual(
            notice.details?.contains(
                MRFormat.exactBytes(K3ProductMemoryBudget.minimumBudgetBytes)), true)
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

    func testConversationDeletionConfirmationIsOneSentence() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        model.rename(id, to: "A careful title")
        let conversation = try XCTUnwrap(model.conversation(id))

        let request = ConversationDeletionRequest(conversation, isRunning: false)

        XCTAssertEqual(request.id, id)
        XCTAssertEqual(request.dialogTitle, "Delete \u{201C}A careful title\u{201D}?")
        XCTAssertEqual(request.message, "This can't be undone.")
        XCTAssertEqual(ConversationDeletionRequest.actionTitle, "Delete Chat")
    }

    func testRunningConversationDeletionSaysTheReplyStops() throws {
        let model = AppModel.freshForTests()
        let id = try XCTUnwrap(model.newConversation())
        let conversation = try XCTUnwrap(model.conversation(id))

        let request = ConversationDeletionRequest(conversation, isRunning: true)

        XCTAssertEqual(request.dialogTitle, "Delete \u{201C}New Chat\u{201D}?")
        XCTAssertEqual(request.message, "This can't be undone. This also stops the reply.")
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
        XCTAssertEqual(model.runBusyReason(for: second), "“owner chat” is still writing a reply.")
        XCTAssertEqual(model.runBusyNotice(for: second)?.action, .show)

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
            // Qwen4 when its publication was promoted (I.52 in docs/design/history).
            XCTAssertEqual(
                ModelRuntimeRegistry.product.registeredModelIDs,
                [
                    .kimiK3, .deepseekV4Flash, .deepseekV41Flash, .deepseekV41Flash_GSQRCO,
                    .qwen4_35BA3B, .qwen4_35BA3B_oQ3e, .qwen4_35BA3B_GSQRCO,
                ])
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B_oQ3e))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B_GSQRCO))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV4Flash))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash))
            XCTAssertNotNil(ModelRuntimeRegistry.product.runtime(for: .deepseekV41Flash_GSQRCO))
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
            oldCopy.modelAvailability(for: .kimiK3).productReason, "Needs an update")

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

    /// A sample reply longer than the ladder goes round it with a space
    /// after the full stop.
    func testTheSampleReplyKeepsItsSpaceWhenItGoesRoundAgain() {
        let text = PreviewReplies.tokens(model: .qwen4_35BA3B, turnIndex: 0, count: 20)
            .map(\.text).joined()
        XCTAssertTrue(text.hasPrefix("The weights"), text)
        XCTAssertTrue(text.contains("resident. The weights"), text)
        XCTAssertFalse(text.contains(".The"), text)
    }
}

// MARK: - Instruments after a reply

/// Instruments opens by itself when a reply has finished or was stopped, on
/// every platform and on by default, and its button breathes in colour while
/// a reply is written (owner, 2026-12-10, `DECISIONS.md`).
@MainActor
final class InstrumentsAfterReplyTests: XCTestCase {

    private typealias Rule = InstrumentsAutoOpen

    // MARK: When it opens

    /// Beside the chat and as a sheet alike: at the end of a reply that
    /// finished or was stopped, never at its start, never after a failure.
    func testItOpensWhenAReplyHasFinishedOrWasStoppedAndNotWhenItStarts() {
        for presentation in [Rule.Presentation.beside, .sheet] {
            let on = Rule.Context(isOn: true, presentation: presentation)
            let name = "\(presentation)"
            XCTAssertFalse(Rule.opens(at: .replyStarted, in: on), name)
            XCTAssertTrue(Rule.opens(at: .replyEnded(.finished), in: on), name)
            XCTAssertTrue(Rule.opens(at: .replyEnded(.stopped), in: on), name)
            XCTAssertFalse(Rule.opens(at: .replyEnded(.failed), in: on), name)
            XCTAssertFalse(Rule.opens(at: .replyEnded(.stoppedBeforeStart), in: on), name)

            let off = Rule.Context(isOn: false, presentation: presentation)
            for moment in [Rule.Moment.replyStarted, .replyEnded(.finished), .replyEnded(.stopped)] {
                XCTAssertFalse(Rule.opens(at: moment, in: off), "\(name) \(moment)")
            }
        }
    }

    /// A panel the person had on screen during the reply, and closed or left
    /// open, is theirs: the end of the reply does not open it again.
    func testAPanelShownDuringTheReplyIsLeftAsThePersonLeftIt() {
        for presentation in [Rule.Presentation.beside, .sheet] {
            let shown = Rule.Context(
                isOn: true, presentation: presentation, wasShownDuringReply: true)
            XCTAssertFalse(Rule.opens(at: .replyEnded(.finished), in: shown))
            XCTAssertFalse(Rule.opens(at: .replyEnded(.stopped), in: shown))
        }
    }

    /// A sheet does not open over the keyboard or over another sheet; beside
    /// the chat it covers nothing, so it opens.
    func testASheetWaitsForNobodyButDoesNotCoverWhatThePersonIsDoing() {
        let busySheet = Rule.Context(isOn: true, presentation: .sheet, isBusy: true)
        XCTAssertFalse(Rule.opens(at: .replyEnded(.finished), in: busySheet))
        let busyBeside = Rule.Context(isOn: true, presentation: .beside, isBusy: true)
        XCTAssertTrue(Rule.opens(at: .replyEnded(.finished), in: busyBeside))
    }

    func testHowAReplyEnded() {
        XCTAssertEqual(Rule.Ending(.finished, wasAccepted: true), .finished)
        XCTAssertEqual(Rule.Ending(.cancelled, wasAccepted: true), .stopped)
        XCTAssertEqual(Rule.Ending(.cancelled, wasAccepted: false), .stoppedBeforeStart)
        let fault = RunFault(
            kind: .thermal(.critical), at: Date(), bytesReadSoFar: nil, tokensCompleted: 3)
        XCTAssertEqual(Rule.Ending(.halted(fault), wasAccepted: true), .failed)
    }

    /// The end of a turn names its chat and how it ended, once a turn, after
    /// the reply is in the transcript.
    func testTheEndOfATurnNamesItsChat() async throws {
        let model = AppModel.freshForTests(runFault: .shortRead(atLayer: 0))
        let id = try XCTUnwrap(model.newConversation())
        XCTAssertNil(model.endedReply)
        model.send("first turn", in: id)
        for _ in 0..<400 where model.hasActiveRun {
            try await Task.sleep(for: .milliseconds(10))
        }
        let ended = try XCTUnwrap(model.endedReply)
        XCTAssertEqual(ended.conversationID, id)
        XCTAssertEqual(ended.ending, .failed)
        XCTAssertEqual(model.conversation(id)?.messages.last?.role, .assistant)
    }

    // MARK: The setting

    func testTheSettingReadsForWhatItDoes() {
        XCTAssertEqual(TelemetryDensity.toggleTitle, "Show Instruments when a reply finishes")
        XCTAssertEqual(GeneralSettingsCopy.showInstruments, TelemetryDensity.toggleTitle)
    }

    /// On by default on every device, and a new chat copies it.
    func testItIsOnByDefaultOnEveryDevice() throws {
        for device in [MinirunDeviceClass.phone, .pad, .mac] {
            XCTAssertTrue(AppModel.showsInstrumentsByDefault(on: device), "\(device)")
            let model = AppModel.freshForTests(installedModels: [.kimiK3], deviceClass: device)
            XCTAssertEqual(model.defaults.telemetryDensity, .cockpit, "\(device)")
            let id = try XCTUnwrap(model.newConversation())
            XCTAssertEqual(model.conversation(id)?.settings.telemetryDensity, .cockpit)
        }
    }

    /// Schema 3 turns an iPhone on once, whatever its earlier schema left;
    /// an iPad's and a Mac's stored value is a choice and stays; after
    /// schema 3 every stored value is a choice.
    func testEachStoredSettingMovesOnceToOn() {
        XCTAssertEqual(NewChatDefaults.currentInstrumentPanelSchemaVersion, 3)
        for device in [MinirunDeviceClass.phone, .pad, .mac] {
            XCTAssertEqual(
                AppModel.instrumentDensity(stored: nil, storedSchema: 3, on: device), .cockpit)
            for stored in TelemetryDensity.allCases {
                let name = "\(device) \(stored)"
                XCTAssertEqual(
                    AppModel.instrumentDensity(stored: stored, storedSchema: 0, on: device),
                    .cockpit, name)
                for schema in [1, 2] {
                    XCTAssertEqual(
                        AppModel.instrumentDensity(stored: stored, storedSchema: schema, on: device),
                        device == .phone ? .cockpit : stored, "\(name) schema \(schema)")
                }
                XCTAssertEqual(
                    AppModel.instrumentDensity(stored: stored, storedSchema: 3, on: device),
                    stored, name)
            }
        }
    }

    /// New-chat defaults as build 2026121001 (`0ca9a37a`) wrote them on an
    /// iPhone: `JSONEncoder()` over its `NewChatDefaults`, the setting off as
    /// D8's default left it, at instrument schema 2.
    static let defaultsOfBuild2026121001 = """
        {"model":"qwen4-35b-a3b","budgetBytes":{},"thinkingLevels":{"qwen4-35b-a3b":"high"},\
        "telemetryDensity":"strip","budgetSchemaVersion":7,"instrumentPanelSchemaVersion":2}
        """

    /// A chat document as build 2026121001 wrote it: `ConversationStore`'s
    /// encoder (sorted keys, ISO 8601 dates) over that build's
    /// `ConversationSettings`, which had no `draftsAhead`.
    static func chatOfBuild2026121001(id: UUID, density: TelemetryDensity) -> String {
        """
        {
          "createdAt" : "2026-12-10T08:12:05Z",
          "id" : "\(id.uuidString)",
          "messages" : [
            {
              "createdAt" : "2026-12-10T08:12:09Z",
              "id" : "\(UUID().uuidString)",
              "role" : "user",
              "text" : "What is the capital of Austria?",
              "tokenIDs" : [

              ]
            },
            {
              "createdAt" : "2026-12-10T08:12:20Z",
              "id" : "\(UUID().uuidString)",
              "role" : "assistant",
              "text" : "Vienna.",
              "tokenIDs" : [
                53,
                1119
              ]
            }
          ],
          "settings" : {
            "maximumNewTokens" : 4096,
            "memoryBudgetBytes" : 4670000000,
            "model" : "qwen4-35b-a3b",
            "reasoningEffort" : "high",
            "telemetryDensity" : "\(density.rawValue)"
          },
          "title" : "What is the capital of Austria?",
          "titleIsCustom" : false,
          "updatedAt" : "2026-12-10T08:12:20Z"
        }
        """
    }

    private struct StoredState {
        let defaults: UserDefaults
        let store: ConversationStore
        let directory: URL
        let chat: UUID
    }

    /// The state build 2026121001 leaves: one chat, and new-chat defaults
    /// unless `storesDefaults` is false (a phone on which nothing in General
    /// was ever changed stored none).
    private func stateOfBuild2026121001(
        storesDefaults: Bool = true, chatDensity: TelemetryDensity = .strip
    ) throws -> StoredState {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("InstrumentsAfterReply-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let chat = UUID()
        try Data(Self.chatOfBuild2026121001(id: chat, density: chatDensity).utf8).write(
            to: directory.appendingPathComponent("\(chat.uuidString).json"))
        let suite = "minirun.instruments-after-reply.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        addTeardownBlock { defaults.removePersistentDomain(forName: suite) }
        if storesDefaults {
            defaults.set(Data(Self.defaultsOfBuild2026121001.utf8), forKey: "minirun.newChatDefaults")
        }
        return StoredState(
            defaults: defaults, store: ConversationStore(directory: directory),
            directory: directory, chat: chat)
    }

    private func launch(_ state: StoredState, on device: MinirunDeviceClass) -> AppModel {
        AppModel.freshForTests(
            installedModels: [.kimiK3], userDefaults: state.defaults, store: state.store,
            deviceClass: device)
    }

    private func storedDensity(_ state: StoredState) throws -> TelemetryDensity {
        try XCTUnwrap(state.store.load().conversations.first { $0.id == state.chat })
            .settings.telemetryDensity
    }

    /// An iPhone on build 2026121001 has the setting off and its chats off.
    /// The first launch of this build turns both on, on disk too; a choice in
    /// General after that stays on the next launch, and the chats keep what
    /// they hold.
    func testAnIPhoneThatTheEarlierDefaultLeftOffIsTurnedOnOnceWithItsChats() throws {
        let state = try stateOfBuild2026121001()

        let first = launch(state, on: .phone)
        XCTAssertEqual(first.defaults.telemetryDensity, .cockpit)
        XCTAssertEqual(
            first.defaults.instrumentPanelSchemaVersion,
            NewChatDefaults.currentInstrumentPanelSchemaVersion)
        XCTAssertEqual(first.conversation(state.chat)?.settings.telemetryDensity, .cockpit)
        XCTAssertEqual(first.conversation(state.chat)?.messages.count, 2)
        XCTAssertEqual(try storedDensity(state), .cockpit)

        // The person turns it off in General, and a new chat copies that.
        first.defaults.telemetryDensity = .strip
        let later = try XCTUnwrap(first.newConversation())
        XCTAssertEqual(first.conversation(later)?.settings.telemetryDensity, .strip)

        let second = launch(state, on: .phone)
        XCTAssertEqual(second.defaults.telemetryDensity, .strip)
        XCTAssertEqual(second.conversation(state.chat)?.settings.telemetryDensity, .cockpit)
    }

    /// An iPhone on which General was never changed stored no defaults; its
    /// chats were made off all the same, and are turned on.
    func testAnIPhoneWithNoStoredDefaultsHasItsChatsTurnedOn() throws {
        let state = try stateOfBuild2026121001(storesDefaults: false)
        let model = launch(state, on: .phone)
        XCTAssertEqual(model.defaults.telemetryDensity, .cockpit)
        XCTAssertEqual(model.conversation(state.chat)?.settings.telemetryDensity, .cockpit)
        XCTAssertEqual(try storedDensity(state), .cockpit)
    }

    /// On an iPad and a Mac the earlier default was on: off there was the
    /// person's choice, and stays, in General and in the chat.
    func testAnIPadOrMacThatWasTurnedOffStaysOff() throws {
        for device in [MinirunDeviceClass.pad, .mac] {
            let state = try stateOfBuild2026121001()
            let model = launch(state, on: device)
            XCTAssertEqual(model.defaults.telemetryDensity, .strip, "\(device)")
            XCTAssertEqual(
                model.conversation(state.chat)?.settings.telemetryDensity, .strip, "\(device)")
            XCTAssertEqual(try storedDensity(state), .strip, "\(device)")
        }
    }

    // MARK: The button

    /// It moves while a reply is written, and only then; under Reduce Motion
    /// it is coloured and still.
    func testTheButtonBreathesOnlyWhileAReplyIsWritten() {
        typealias Motion = InstrumentsButtonMotion
        XCTAssertEqual(Motion.mode(isWriting: false, reduceMotion: false), .still)
        XCTAssertEqual(Motion.mode(isWriting: false, reduceMotion: true), .still)
        XCTAssertEqual(Motion.mode(isWriting: true, reduceMotion: false), .breathing)
        XCTAssertEqual(Motion.mode(isWriting: true, reduceMotion: true), .held)
    }

    /// The breath is a function of the time alone (owner, 2026-12-11): the
    /// symbol and its glow start at their low ends, the symbol at its own
    /// size; they are fullest half a breath in, 1.12 times the symbol, and
    /// back at the end; the hues turn once in two breaths, so the loop
    /// repeats every hue period.
    func testTheButtonBreathesWithItsGlowFromTheClockAlone() {
        typealias Motion = InstrumentsButtonMotion
        let breath = MRMotion.instrumentsBreathPeriod
        let hue = MRMotion.instrumentsHuePeriod
        let scale = MRMotion.instrumentsBreathScale
        let glow = MRMotion.instrumentsBreathGlow
        let glowScale = MRMotion.instrumentsBreathGlowScale
        XCTAssertGreaterThanOrEqual(MRColor.instrumentsBreath.count, 3, "more than one hue")
        XCTAssertEqual(breath, 2.4)
        XCTAssertEqual(hue, 2 * breath)
        XCTAssertEqual(scale, 1...1.12)

        let start = Motion.frame(at: 0)
        XCTAssertEqual(
            start,
            Motion.Frame(
                turn: 0, glow: glow.lowerBound, glowScale: glowScale.lowerBound, glyphScale: 1))
        let full = Motion.frame(at: breath / 2)
        XCTAssertEqual(full.glyphScale, scale.upperBound, accuracy: 1e-9)
        XCTAssertEqual(full.glow, glow.upperBound, accuracy: 1e-9)
        XCTAssertEqual(full.glowScale, glowScale.upperBound, accuracy: 1e-9)
        let end = Motion.frame(at: breath)
        XCTAssertEqual(end.glyphScale, 1, accuracy: 1e-9)
        XCTAssertEqual(end.glow, glow.lowerBound, accuracy: 1e-9)
        XCTAssertEqual(end.turn, 0.5, accuracy: 1e-9)
        XCTAssertEqual(Motion.frame(at: hue / 4).turn, 0.25, accuracy: 1e-9)

        for step in 0..<300 {
            let t = Double(step) * 0.093
            let frame = Motion.frame(at: t)
            XCTAssertTrue(scale.contains(frame.glyphScale), "\(t)")
            XCTAssertTrue(glow.contains(frame.glow), "\(t)")
            XCTAssertTrue(glowScale.contains(frame.glowScale), "\(t)")
            XCTAssertTrue((0..<1).contains(frame.turn), "\(t)")
            // The symbol and its glow rise and fall together.
            let rise = (frame.glyphScale - scale.lowerBound) / (scale.upperBound - scale.lowerBound)
            let glowRise = (frame.glow - glow.lowerBound) / (glow.upperBound - glow.lowerBound)
            XCTAssertEqual(rise, glowRise, accuracy: 1e-9, "\(t)")
            let later = Motion.frame(at: t + hue)
            XCTAssertEqual(later.glyphScale, frame.glyphScale, accuracy: 1e-9, "\(t)")
            XCTAssertEqual(later.glow, frame.glow, accuracy: 1e-9, "\(t)")
            let apart = abs(later.turn - frame.turn)
            XCTAssertLessThan(min(apart, 1 - apart), 1e-9, "\(t)")
        }
    }

    /// Under Reduce Motion one frame: coloured, the glow between its bounds,
    /// the symbol at its own size.
    func testUnderReduceMotionTheButtonHoldsOneFrameAtItsSize() {
        let held = InstrumentsButtonMotion.heldFrame
        XCTAssertEqual(held.glyphScale, 1)
        XCTAssertEqual(held.turn, 0)
        XCTAssertTrue(MRMotion.instrumentsBreathGlow.contains(held.glow))
        XCTAssertGreaterThan(held.glow, MRMotion.instrumentsBreathGlow.lowerBound)
        XCTAssertTrue(MRMotion.instrumentsBreathGlowScale.contains(held.glowScale))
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
        device: DeviceProfile? = nil,
        deviceClass: MinirunDeviceClass? = nil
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
        let model = AppModel(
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
            deviceClass: deviceClass,
            startDiscovery: false)
        // Preview installations carry no container on disk, so supply the
        // publication's Qwen4 ladder just as `AppModel.preview` does.
        if installedModels.contains(.qwen4_35BA3B),
            let ladder = try? CatalogFixtures.qwen4PreviewLadder()
        {
            model.previewQwen4Ladder(ladder, for: .qwen4_35BA3B)
        }
        if installedModels.contains(.qwen4_35BA3B_oQ3e),
            let ladder = try? CatalogFixtures.qwen4OQ3EPreviewLadder()
        {
            model.previewQwen4Ladder(ladder, for: .qwen4_35BA3B_oQ3e)
        }
        return model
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
/// on every device the dial tests plan for: from the model page in Models, a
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
                // Where the owner was: the model page, in Models.
                app.openSettings(.models)

                // The tests' runtimes are preview stand-ins, so "offered" is
                // the gate `newConversation` itself keeps: an available copy
                // and a runtime that states its capabilities.
                let offered = app.modelAvailability(for: entry.id).isAvailable
                    && app.capabilities(for: entry.id) != nil
                let created = app.newConversation(modelID: entry.id)
                guard offered else {
                    XCTAssertNil(created, "\(label): no New chat is offered, none is made")
                    XCTAssertTrue(app.isSettingsPresented, label)
                    continue
                }
                let id = try XCTUnwrap(created, "\(label): New chat created nothing")
                XCTAssertEqual(app.destination, .conversation(id), label)
                XCTAssertFalse(app.isSettingsPresented, label)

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

#if os(iOS)
    import SwiftUI
    import UIKit

    /// The iPhone's chat page, pushed the way the Chats list pushes it, in a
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
                XCTAssertEqual(title, ConversationTitle.newChat, "the chat page names the chat")
                XCTAssertNotEqual(title, "Chat Settings")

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

/// When the composer takes focus as a chat opens.
final class ComposerFocusOnOpenTests: XCTestCase {
    private func focuses(
        mac: Bool = false, empty: Bool = true, running: Bool = false, blocked: Bool = false,
        sheet: Bool = false
    ) -> Bool {
        ComposerFocusOnOpen.focuses(
            isMac: mac, isEmpty: empty, isRunning: running, isBlocked: blocked, isSheetOpen: sheet)
    }

    func testANewChatThatCanTakeAMessageFocusesTheField() {
        XCTAssertTrue(focuses())
    }

    func testAChatWithMessagesARunningReplyOrANoticeKeepsTheKeyboardDown() {
        XCTAssertFalse(focuses(empty: false))
        XCTAssertFalse(focuses(running: true))
        XCTAssertFalse(focuses(blocked: true), "the keyboard would cover the notice")
    }

    func testAnOpenSheetKeepsFocusWhereItIs() {
        XCTAssertFalse(focuses(sheet: true))
        XCTAssertFalse(focuses(mac: true, sheet: true))
    }

    func testTheMacAlwaysFocusesTheField() {
        XCTAssertTrue(focuses(mac: true, empty: false, running: true, blocked: true))
    }
}

/// The chat's status line under the composer field, in each state it has.
final class ChatStatusLineTests: XCTestCase {

    private let limit: UInt64 = 3_500_000_000

    private func line(
        live: ChatStatusLine.Live? = nil, lastReply: MessageTelemetry? = nil,
        context: Double? = nil, limit: UInt64? = nil
    ) -> ChatStatusLine {
        ChatStatusLine.resolve(
            modelName: "Qwen4 35B-A3B", limitBytes: limit ?? self.limit, live: live,
            lastReply: lastReply, contextFraction: context)
    }

    private func live(
        _ phase: ChatStatusLine.Live.Phase, rate: Double? = nil, used: UInt64? = nil
    ) -> ChatStatusLine.Live {
        ChatStatusLine.Live(phase: phase, tokensPerSecond: rate, usedBytes: used, limitBytes: limit)
    }

    private func reply(rate: Double?, peak: UInt64, limit: UInt64) -> MessageTelemetry {
        MessageTelemetry(
            wallSeconds: 30, tokensPerSecond: rate, bytesPerToken: nil,
            peakFootprintBytes: peak, declaredBudgetBytes: limit, budgetRespected: peak <= limit)
    }

    func testANewChatShowsTheLimitAlone() {
        let new = line(context: 0)
        XCTAssertEqual(new.modelName, "Qwen4 35B-A3B")
        XCTAssertNil(new.rate)
        XCTAssertEqual(new.memory, "3.5 GB")
        XCTAssertNil(new.context, "a chat with no reply has no context figure")
        XCTAssertEqual(new.spokenFigures, "3.5 gigabytes")
    }

    func testBeforeTheFirstTokenTheRatesPlaceSaysThePhase() {
        XCTAssertEqual(line(live: live(.preparing)).rate, "Preparing")
        XCTAssertEqual(line(live: live(.reading(part: 1, of: 1))).rate, "Reading")
        let parts = line(live: live(.reading(part: 2, of: 5)))
        XCTAssertEqual(parts.rate, "Reading 2 of 5")
        XCTAssertEqual(parts.spokenRate, "Reading, part 2 of 5")
        XCTAssertEqual(line(live: live(.restoring)).rate, "Restoring")
        // Memory is the limit alone until the run has measured some.
        XCTAssertEqual(line(live: live(.reading(part: 1, of: 1))).memory, "3.5 GB")
        XCTAssertEqual(
            line(live: live(.reading(part: 1, of: 1), used: 20_000_000)).memory, "3.5 GB",
            "a figure that rounds to 0.0 is not stated")
        XCTAssertEqual(
            line(live: live(.reading(part: 1, of: 1), used: 2_700_000_000)).memory,
            "2.7 of 3.5 GB")
    }

    func testWhileWritingTheRateAndMemoryAreLive() {
        let fast = line(live: live(.writing, rate: 1.84, used: 2_700_000_000), context: 0.12)
        XCTAssertEqual(fast.rate, "1.8 tok/s")
        XCTAssertEqual(fast.memory, "2.7 of 3.5 GB")
        XCTAssertEqual(fast.context, "12% context")
        XCTAssertFalse(fast.contextIsHigh)
        XCTAssertEqual(
            fast.spokenFigures,
            "1.8 tokens per second, 2.7 of 3.5 gigabytes, 12 percent of context used")

        let slow = line(live: live(.writing, rate: 1.0 / 12, used: 2_700_000_000))
        XCTAssertEqual(slow.rate, "12 s/token")
        XCTAssertEqual(slow.spokenRate, "12 seconds per token")

        // Text has arrived but no decode rate is measured yet.
        XCTAssertEqual(line(live: live(.writing)).rate, "Writing")
    }

    func testAtRestTheLastRepliesFiguresStay() {
        let rest = line(
            lastReply: reply(rate: 1.8, peak: 2_700_000_000, limit: limit), context: 0.2)
        XCTAssertEqual(rest.rate, "1.8 tok/s")
        XCTAssertEqual(rest.memory, "2.7 of 3.5 GB")
        XCTAssertEqual(rest.context, "20% context")

        // The chat's memory changed since: the line states the new limit.
        let changed = line(
            lastReply: reply(rate: 1.8, peak: 2_700_000_000, limit: limit),
            limit: 5_000_000_000)
        XCTAssertEqual(changed.rate, "1.8 tok/s")
        XCTAssertEqual(changed.memory, "5.0 GB")

        // A reply with no measured rate leaves the rate out.
        XCTAssertNil(line(lastReply: reply(rate: nil, peak: 1, limit: limit)).rate)
    }

    func testContextTakesTheWarningColourFromNinetyPercent() {
        let rest = reply(rate: 2, peak: 1, limit: limit)
        XCTAssertFalse(line(lastReply: rest, context: 0.89).contextIsHigh)
        XCTAssertTrue(line(lastReply: rest, context: 0.9).contextIsHigh)
        XCTAssertEqual(line(lastReply: rest, context: 0.9).context, "90% context")
        XCTAssertNil(line(lastReply: rest, context: nil).context, "no ceiling, no context")
    }

    /// "0% context" says nothing: the figure appears once it reads 1%.
    func testContextAppearsFromOnePercent() {
        let rest = reply(rate: 2, peak: 1, limit: limit)
        XCTAssertNil(line(lastReply: rest, context: 0).context)
        XCTAssertNil(line(lastReply: rest, context: 0.004).context)
        XCTAssertNil(line(lastReply: rest, context: 0.004).spokenContext)
        XCTAssertEqual(line(lastReply: rest, context: 0.006).context, "1% context")
    }

    func testContextCountsThePromptAndWhatWasWrittenSince() {
        XCTAssertEqual(
            ChatStatusLine.contextFraction(promptTokens: 900, generatedTokens: 100, ceiling: 10_000),
            0.1)
        XCTAssertNil(
            ChatStatusLine.contextFraction(promptTokens: nil, generatedTokens: 100, ceiling: 10_000))
        XCTAssertNil(
            ChatStatusLine.contextFraction(promptTokens: 900, generatedTokens: 100, ceiling: nil))
    }

    func testTheLivePhaseComesFromTheRunsOwnSnapshot() {
        var snapshot = RunSnapshot()
        snapshot.state = .running
        snapshot.phase = RunPhase(
            name: "prefill", generationStage: .prefill, fraction: 0.4, detail: "block 16/40",
            promptPass: RunPromptPassProgress(pass: 2, of: 5))
        XCTAssertEqual(
            ChatStatusLine.Live(snapshot: snapshot, limitBytes: limit).phase,
            .reading(part: 2, of: 5))

        snapshot.phase = RunPhase(
            name: "prefill", generationStage: .prefill,
            replay: RunReplayProgress(token: 10, of: 400))
        XCTAssertEqual(ChatStatusLine.Live(snapshot: snapshot, limitBytes: limit).phase, .restoring)

        snapshot.phase = RunPhase(name: "preparing", generationStage: .preparing)
        XCTAssertEqual(ChatStatusLine.Live(snapshot: snapshot, limitBytes: limit).phase, .preparing)

        snapshot.tokens = [
            TokenEvent(
                index: 0, tokenID: 785, text: nil, secondsSincePreviousToken: 3,
                isPrefillToken: true)
        ]
        XCTAssertEqual(ChatStatusLine.Live(snapshot: snapshot, limitBytes: limit).phase, .writing)
        XCTAssertEqual(
            PendingTurnView.visibleText(snapshot), "", "a token with no text shows nothing")
    }

    func testTheLineUpdatesAtMostTwiceASecond() {
        XCTAssertEqual(ChatStatusLineView.updateInterval, 0.5)
    }

    func testNoStatusTextCarriesALabelWordOrAMiddleDot() {
        let samples = [
            line(), line(live: live(.reading(part: 2, of: 5), used: 1)),
            line(live: live(.writing, rate: 1.8, used: 2), context: 0.95),
            line(lastReply: reply(rate: 0.2, peak: 3, limit: limit), context: 0.5),
        ]
        for sample in samples {
            let text = [sample.rate, sample.memory, sample.context].compactMap { $0 }
                .joined(separator: " ")
            for word in ["speed", "memory", "cache", "\u{00B7}", "\u{2014}"] {
                XCTAssertFalse(text.lowercased().contains(word), "\(text) carries \(word)")
            }
        }
    }
}

/// Chats in the list say when they last moved the way a list does, and the
/// sidebar groups them by date.
final class ChatListPresentationTests: XCTestCase {
    private var calendar: Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "Europe/Vienna")!
        return calendar
    }

    private let locale = Locale(identifier: "en_GB")

    private func date(_ text: String) -> Date {
        let formatter = ISO8601DateFormatter()
        formatter.timeZone = calendar.timeZone
        return formatter.date(from: text)!
    }

    func testARowSaysTheTimeTodayThenYesterdayThenTheDay() {
        let now = date("2026-12-07T18:00:00+01:00")
        func text(_ when: String) -> String {
            ChatRowTime.text(date(when), now: now, calendar: calendar, locale: locale)
        }
        XCTAssertEqual(text("2026-12-07T17:46:00+01:00"), "17:46")
        XCTAssertEqual(text("2026-12-06T09:05:00+01:00"), "Yesterday")
        XCTAssertEqual(text("2026-12-03T09:05:00+01:00"), "Thursday")
        XCTAssertEqual(text("2026-11-20T09:05:00+01:00"), "20 Nov")
        XCTAssertEqual(text("2025-11-20T09:05:00+01:00"), "20 Nov 2025")
    }

    func testAChatWithNoTitleYetIsANewChat() {
        let conversation = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 1))
        XCTAssertEqual(ConversationTitle.display(conversation), "New Chat")
    }
}

import SwiftUI
#if os(macOS)
    import AppKit
#endif
#if os(iOS)
    import UIKit
#endif

// MARK: - The chat's screens, drawn

/// The chat and the chats list in the states a person sees, drawn in a real
/// window in both appearances: a new chat, a long chat with a finished reply,
/// a reply that failed, a chat blocked from sending, and the list with
/// several chats and with none. The images are attached for review.
@MainActor
final class ChatScreenRenderTests: XCTestCase {

    static func fixture() throws -> (model: AppModel, chats: [String: UUID]) {
        #if os(iOS)
            let device = DeviceProfile(
                platform: .iOS, processMemoryBudgetBytes: 6 << 30, hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: true, processLimitBytes: 6 << 30)
            let model = AppModel.freshForTests(
                installedModels: [.deepseekV41Flash],
                device: MinirunDeviceProfile.resolve(base: device))
        #else
            let model = AppModel.freshForTests(installedModels: [.deepseekV41Flash])
        #endif
        var chats: [String: UUID] = [:]

        let error = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        model.update(error) { conversation in
            conversation.title = "Summarise the Habsburg succession"
            conversation.messages = [
                Message(role: .user, text: "Summarise the Habsburg succession in three lines."),
                Message(
                    role: .assistant,
                    text: "Charles VI had no surviving sons, so the Pragmatic Sanction of 1713",
                    namedError:
                        "posix(pread, /Volumes/K3NVME/deepseek-v41-flash/layer17/w1.tile, EIO)",
                    failure: .retryAfterStorageReturns, failureDrive: "K3NVME"),
            ]
        }
        chats["error"] = error

        let long = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        let limit = try XCTUnwrap(model.conversation(long)).settings.memoryBudgetBytes
        model.update(long) { conversation in
            conversation.title = "Why is the sky blue?"
            var messages: [Message] = []
            let exchanges: [(String, String)] = [
                (
                    "Why is the sky blue?",
                    "Sunlight is scattered by the molecules of the air. Shorter wavelengths "
                        + "scatter much more than longer ones, so blue light reaches your eyes "
                        + "from every part of the sky."
                ),
                (
                    "Then why are sunsets red?",
                    "At sunset the light crosses far more air before it reaches you. "
                        + "Most of the blue is scattered away on the way, and what is left is "
                        + "**orange and red**."
                ),
                (
                    "Can you show the formula?",
                    "Rayleigh scattering grows with the inverse fourth power of the "
                        + "wavelength:\n\n```\nI ∝ 1 / λ^4\n```\n\nSo light at 450 nm scatters "
                        + "about *4.4 times* as much as light at 650 nm."
                ),
                (
                    "Give me three facts to remember.",
                    "- The sky is blue because of Rayleigh scattering.\n"
                        + "- Sunsets are red because the path through the air is longer.\n"
                        + "- Clouds are white because their droplets scatter every colour alike."
                ),
            ]
            for (question, answer) in exchanges {
                messages.append(Message(role: .user, text: question))
                messages.append(
                    Message(
                        role: .assistant, text: answer,
                        telemetry: MessageTelemetry(
                            model: .deepseekV41Flash, wallSeconds: 42, tokensPerSecond: 1.8,
                            bytesPerToken: nil, peakFootprintBytes: limit * 4 / 5,
                            declaredBudgetBytes: limit, budgetRespected: true)))
            }
            conversation.messages = messages
        }
        chats["long"] = long

        let blocked = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        model.update(blocked) { conversation in
            conversation.title = "Plans for Saturday"
            conversation.settings.model = .kimiK3
            conversation.messages = [Message(role: .user, text: "What should we do on Saturday?")]
        }
        model.setDraft("Somewhere indoors, please", in: blocked)
        chats["blocked"] = blocked

        // Last: a chat with nothing in it is the one New Chat hands back.
        chats["new"] = try XCTUnwrap(model.newConversation(modelID: .deepseekV41Flash))
        return (model, chats)
    }

    #if os(iOS)
        private struct Pushed: View {
            let model: AppModel
            let target: UUID?
            @State private var path: [UUID] = []

            var body: some View {
                NavigationStack(path: $path) {
                    ConversationListView(openSettings: { _ in })
                        .navigationDestination(for: UUID.self) { id in
                            ConversationView(conversationID: id)
                        }
                }
                .environment(model)
                .task {
                    await Task.yield()
                    if let target { path = [target] }
                }
            }
        }

        private func draw(
            _ model: AppModel, target: UUID?, named name: String, size: CGSize, regular: Bool
        ) async throws {
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
            for style in [UIUserInterfaceStyle.light, .dark] {
                let window = UIWindow(windowScene: scene)
                window.frame = CGRect(origin: .zero, size: size)
                window.overrideUserInterfaceStyle = style
                let host = UIHostingController(rootView: Pushed(model: model, target: target))
                if regular { host.traitOverrides.horizontalSizeClass = .regular }
                window.rootViewController = host
                window.makeKeyAndVisible()
                try await Task.sleep(for: .milliseconds(1_200))
                let image = UIGraphicsImageRenderer(bounds: window.bounds).image { _ in
                    window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
                }
                let file = "\(name)-\(style == .dark ? "dark" : "light")"
                let png = try XCTUnwrap(image.pngData())
                let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                attachment.name = "\(file).png"
                attachment.lifetime = .keepAlways
                add(attachment)
                window.isHidden = true
                window.rootViewController = nil
            }
        }

        func testTheChatScreensDrawOnAnIPhoneAndAnIPad() async throws {
            let (model, chats) = try Self.fixture()
            let devices: [(String, CGSize, Bool)] = [
                ("iphone", CGSize(width: 402, height: 874), false),
                ("ipad", CGSize(width: 744, height: 1133), true),
            ]
            for (device, size, regular) in devices {
                for state in ["new", "long", "error", "blocked"] {
                    try await draw(
                        model, target: chats[state], named: "\(device)-chat-\(state)", size: size,
                        regular: regular)
                }
                try await draw(
                    model, target: nil, named: "\(device)-chats-list", size: size,
                    regular: regular)
            }
            let empty = AppModel.freshForTests(installedModels: [.deepseekV41Flash])
            try await draw(
                empty, target: nil, named: "iphone-chats-empty",
                size: CGSize(width: 402, height: 874), regular: false)
        }
    #endif

    #if os(macOS)
        func testTheChatDrawsAtMacWidth() throws {
            let (model, chats) = try Self.fixture()
            for state in ["new", "long", "error", "blocked"] {
                let id = try XCTUnwrap(chats[state])
                for scheme in [ColorScheme.light, .dark] {
                    let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
                    let host = NSHostingView(
                        rootView: NavigationStack {
                            ConversationView(conversationID: id)
                        }
                        .environment(model))
                    host.appearance = appearance
                    host.frame = NSRect(x: 0, y: 0, width: 960, height: 760)
                    let window = NSWindow(
                        contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                        defer: false)
                    window.appearance = appearance
                    window.contentView = host
                    host.layoutSubtreeIfNeeded()
                    RunLoop.main.run(until: Date().addingTimeInterval(0.8))
                    host.display()
                    let size = host.bounds.size
                    let rep = try XCTUnwrap(
                        NSBitmapImageRep(
                            bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                            pixelsHigh: Int(size.height * 2), bitsPerSample: 8,
                            samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
                    rep.size = size
                    host.cacheDisplay(in: host.bounds, to: rep)
                    window.contentView = nil
                    let png = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
                    let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                    attachment.name = "mac-chat-\(state)-\(scheme == .dark ? "dark" : "light").png"
                    attachment.lifetime = .keepAlways
                    add(attachment)
                }
            }
        }
    #endif
}

#if DEBUG
    /// The review fixture's finished chat: a whole sentence, finished at
    /// once, so a capture never depends on how fast the machine runs.
    @MainActor
    final class ReviewFinishedChatTests: XCTestCase {
        func testTheFinishedChatIsAWholeSentenceFinishedAtOnce() async throws {
            let started = Date()
            let model = AppModel.visualReviewPreview(
                arguments: ["-MinirunReviewPreview", "YES", "-MinirunReviewState", "chat-finished"])
            let id = try XCTUnwrap(model.conversations.first?.id)
            while model.isRunning(id) || model.conversation(id)?.messages.count != 2 {
                if Date().timeIntervalSince(started) > 30 { break }
                try await Task.sleep(for: .milliseconds(20))
            }
            let seconds = Date().timeIntervalSince(started)
            XCTAssertFalse(model.isRunning(id))
            XCTAssertEqual(
                model.conversation(id)?.messages.last?.text,
                "The weights stay on disk, and only the layer being computed is resident.")
            XCTAssertEqual(model.runSnapshot(for: id).state, .finished)
            // Under a second where the per-layer sleeps took about 20 s; the
            // bound leaves room for a loaded machine.
            XCTAssertLessThan(seconds, 3, "the finished chat took \(seconds) s")
        }
    }
#endif

/// The ring around Stop (owner, 2026-12-09: "和输出速度无关"). While a reply
/// is written, what the ring is given does not change from token to token,
/// so its motion cannot follow the rate.
final class ReplyRingTests: XCTestCase {

    /// A writing snapshot: `tokens` tokens done, `layer` layers of the next
    /// pass done.
    static func writing(tokens: Int, layer: Int, of layers: Int = 40) -> RunSnapshot {
        var snapshot = RunSnapshot()
        snapshot.state = .running
        snapshot.ladder = (0..<layers).map {
            LayerCell(
                index: $0, status: .pending, storedBytes: 1, widenedBytes: 2,
                wallSeconds: nil, wasStaged: false)
        }
        snapshot.tokens = (0..<tokens).map {
            TokenEvent(
                index: $0, tokenID: $0, text: "t", secondsSincePreviousToken: 0.1,
                isPrefillToken: $0 == 0)
        }
        snapshot.apply(
            RunPhase(
                name: "decode token \(tokens)", generationStage: .decode,
                fraction: Double(layer) / Double(layers), detail: "block \(layer)/\(layers)"))
        return snapshot
    }

    func testWhileAReplyIsWrittenTheRingIsGivenTheSameFromTokenToToken() {
        let first = ComposerProgress(snapshot: Self.writing(tokens: 3, layer: 10))
        for (tokens, layer) in [(3, 39), (4, 0), (4, 20), (9, 1), (120, 33)] {
            XCTAssertEqual(
                ComposerProgress(snapshot: Self.writing(tokens: tokens, layer: layer)), first,
                "token \(tokens), layer \(layer): the ring is given something new")
        }
    }

    /// Ten seconds of writing at an iPhone's 2 tokens a second and at an
    /// iPad's 8, every layer boundary fed to the ring's motion as the ring
    /// is fed: the angle is the same at every moment, one turn every
    /// `MRMotion.orbitPeriod`.
    func testTheRingTurnsAtOnePaceAt2And8TokensASecond() {
        let start = Date(timeIntervalSinceReferenceDate: 1_000)
        func turns(tokensPerSecond: Double) -> [Double] {
            var motion = ReplyRingMotion()
            motion.update(.reading(1), isStalled: false, at: start.addingTimeInterval(-0.5))
            var events = [(Date, ComposerProgress)]()
            let layers = 40
            let layerSeconds = 1 / tokensPerSecond / Double(layers)
            var t = 0.0
            var token = 1
            while t < 10 {
                for layer in 0...layers {
                    events.append(
                        (
                            start.addingTimeInterval(t + Double(layer) * layerSeconds),
                            ComposerProgress(snapshot: Self.writing(tokens: token, layer: layer, of: layers))
                        ))
                }
                t += 1 / tokensPerSecond
                token += 1
            }
            var shown = [Double]()
            var next = 0
            var last: ComposerProgress?
            for sample in stride(from: 0.25, through: 10, by: 0.25) {
                let now = start.addingTimeInterval(sample)
                while next < events.count, events[next].0 <= now {
                    // As the ring: only a change of what it is given reaches it.
                    if events[next].1 != last {
                        motion.update(events[next].1.stage, isStalled: false, at: events[next].0)
                        last = events[next].1
                    }
                    next += 1
                }
                shown.append(motion.turns(at: now) ?? -1)
            }
            return shown
        }
        let slow = turns(tokensPerSecond: 2)
        let fast = turns(tokensPerSecond: 8)
        XCTAssertEqual(slow.count, 40)
        for (index, (a, b)) in zip(slow, fast).enumerated() {
            let seconds = 0.25 * Double(index + 1)
            XCTAssertEqual(a, b, accuracy: 1e-9, "at \(seconds) s the two paces differ")
            XCTAssertEqual(a, seconds / MRMotion.orbitPeriod, accuracy: 1e-9, "at \(seconds) s")
        }
    }

    /// A stalled layer brings the orbit to rest over the glide, with no jump,
    /// and it holds still; when the layer ends it picks up from where it
    /// rests and is back at full pace after the glide.
    func testAStallBringsTheOrbitToRestAndItPicksUpWhereItRests() {
        let start = Date(timeIntervalSinceReferenceDate: 0)
        var motion = ReplyRingMotion()
        motion.update(.writing, isStalled: false, at: start)
        let at = { (seconds: Double) in start.addingTimeInterval(seconds) }
        let period = MRMotion.orbitPeriod
        let glide = MRMotion.orbitGlide
        XCTAssertEqual(motion.turns(at: at(3))!, 3 / period, accuracy: 1e-9)

        motion.update(.writing, isStalled: true, at: at(3))
        XCTAssertEqual(motion.turns(at: at(3))!, 3 / period, accuracy: 1e-9, "a jump when it stalls")
        let rest = (3 + glide / 2) / period
        XCTAssertEqual(motion.turns(at: at(3 + glide))!, rest, accuracy: 1e-9)
        XCTAssertEqual(motion.turns(at: at(9))!, rest, accuracy: 1e-9, "it moves while stalled")
        // Slower and slower: each tenth of the glide covers less.
        let steps = stride(from: 3.0, to: 3 + glide, by: glide / 10).map { motion.turns(at: at($0))! }
        let distances = zip(steps.dropFirst(), steps).map { $0 - $1 }
        XCTAssertEqual(distances, distances.sorted(by: >), "it does not slow evenly")

        motion.update(.writing, isStalled: false, at: at(9))
        XCTAssertEqual(motion.turns(at: at(9))!, rest, accuracy: 1e-9, "a jump when it picks up")
        XCTAssertEqual(
            motion.turns(at: at(11))! - motion.turns(at: at(10))!, 1 / period, accuracy: 1e-9,
            "not back at full pace after the glide")
    }

    /// Reading may show how far it is, and never runs backwards: across the
    /// prompt's passes the share only grows, and a share lower than one shown
    /// leaves the ring where it is.
    func testReadingFillsOnceOverThePassesAndNeverRunsBackwards() {
        var snapshot = RunSnapshot()
        snapshot.state = .running
        snapshot.ladder = (0..<4).map {
            LayerCell(
                index: $0, status: .pending, storedBytes: 1, widenedBytes: 2,
                wallSeconds: nil, wasStaged: false)
        }
        var shares = [Double]()
        for pass in 1...3 {
            for layer in 0...4 {
                snapshot.apply(
                    RunPhase(
                        name: "prefill", generationStage: .prefill, fraction: Double(layer) / 4,
                        detail: "", promptPass: RunPromptPassProgress(pass: pass, of: 3)))
                guard case .reading(let share) = ComposerProgress(snapshot: snapshot).stage else {
                    return XCTFail("pass \(pass), layer \(layer) is not reading")
                }
                shares.append(share)
            }
        }
        XCTAssertEqual(shares.first, 0)
        XCTAssertEqual(shares.last!, 1, accuracy: 1e-9)
        XCTAssertEqual(shares, shares.sorted(), "the share runs backwards across passes")

        var motion = ReplyRingMotion()
        let now = Date()
        motion.update(.reading(0.6), isStalled: false, at: now)
        motion.update(.reading(0.2), isStalled: false, at: now)
        XCTAssertEqual(motion.readShare, 0.6, "the ring ran backwards")
        motion.update(.writing, isStalled: false, at: now)
        XCTAssertNotNil(motion.turns(at: now), "writing does not turn the ring")
        motion.update(.stopping, isStalled: false, at: now.addingTimeInterval(1))
        XCTAssertNotNil(motion.orbit, "Stopping forgets the orbit")
    }
}

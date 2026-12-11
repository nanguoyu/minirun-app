import MinirunKit
import SwiftUI
import XCTest

@testable import MinirunApp

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

/// The summary at the top of Instruments keeps one height from the moment a
/// reply is prepared to the moment it ends, so nothing under it moves.
///
/// Build 2026120901 on an iPhone moved the whole panel up and down while a
/// reply was written: the stage's "Layer {a} of {b}" went away at the end of
/// every pass (no layer is being computed between two passes) and the bar's
/// row lost the caption's height, a half-second window that read nothing
/// turned the Disk tile into a placeholder without its trace, and at the end
/// the Speed and Disk tiles swapped their traces for captions.
@MainActor
final class InstrumentSummaryHeightTests: XCTestCase {
    typealias F = InstrumentFixtures

    /// Every moment of one reply the summary passes through, and the ends a
    /// reply can come to.
    static func moments(_ model: F.Model) -> [(String, RunSnapshot)] {
        let writing = F.snapshot(model, .writing)
        var passEnd = writing
        passEnd.apply(RunPhase(name: "decode token 15", generationStage: .decode, fraction: 1))
        var nextPass = writing
        nextPass.apply(RunPhase(name: "decode token 16", generationStage: .decode, fraction: 0))
        var quietWindow = writing
        if let last = writing.flow.last {
            quietWindow.flow.append(
                FlowSample(
                    sequence: (last.sequence ?? 0) + 1, at: last.at.addingTimeInterval(0.5),
                    deterministicBytesPerSecond: 0, expertBytesPerSecond: 0))
        }
        var firstToken = writing
        firstToken.tokens = Array(writing.tokens.prefix(2))
        return [
            ("preparing", F.preparing()),
            ("reading", F.snapshot(model, .reading)),
            ("writing", writing),
            ("the end of a pass", passEnd),
            ("the start of the next pass", nextPass),
            ("a window that read nothing", quietWindow),
            ("the first token", firstToken),
            ("a mismatch", F.snapshot(model, .mismatch)),
            ("done", F.snapshot(model, .done)),
            ("stopped", F.snapshot(model, .stopped)),
            ("over the limit", F.snapshot(model, .overshoot)),
        ]
    }

    /// The widths the summary is laid out at: an iPhone's list row, the
    /// narrowest inspector's and an iPad sheet's.
    static let widths: [CGFloat] = [330, 290, 560]

    func testTheSummaryKeepsOneHeightWhileAReplyIsWrittenAndWhenItEnds() {
        for model in F.Model.allCases {
            for width in Self.widths {
                let moments = Self.moments(model)
                let reference = Self.height(InstrumentSummary(snapshot: moments[0].1), width: width)
                XCTAssertGreaterThan(reference, 40, "\(model) at \(width)")
                for (name, snapshot) in moments {
                    let status = Self.height(
                        InstrumentStatusRow(status: InstrumentStatus(snapshot: snapshot)),
                        width: width)
                    let statusReference = Self.height(
                        InstrumentStatusRow(status: InstrumentStatus(snapshot: moments[0].1)),
                        width: width)
                    XCTAssertEqual(
                        status, statusReference, accuracy: 0.5,
                        "\(model) at \(width): the stage line at \(name)")
                    XCTAssertEqual(
                        Self.height(InstrumentSummary(snapshot: snapshot), width: width),
                        reference, accuracy: 0.5,
                        "\(model) at \(width): the summary at \(name)")
                }
            }
        }
    }

    /// The same at an accessibility text size, where the gauges stand two by
    /// two.
    func testTheSummaryKeepsOneHeightAtTheLargestTextSizes() {
        let moments = Self.moments(.qwen4)
        let heights = moments.map { name, snapshot in
            (
                name,
                Self.height(
                    InstrumentSummary(snapshot: snapshot)
                        .environment(\.dynamicTypeSize, .accessibility3),
                    width: 330)
            )
        }
        for (name, height) in heights {
            XCTAssertEqual(height, heights[0].1, accuracy: 0.5, name)
        }
    }

    static func height<V: View>(_ view: V, width: CGFloat) -> CGFloat {
        #if os(iOS)
            let host = UIHostingController(rootView: view)
            return host.sizeThatFits(in: CGSize(width: width, height: .greatestFiniteMagnitude))
                .height
        #else
            let host = NSHostingController(rootView: view)
            return host.sizeThatFits(in: CGSize(width: width, height: .greatestFiniteMagnitude))
                .height
        #endif
    }
}

/// Share Run Record sits with the reply's record, for the reply on screen:
/// the one just written, and an earlier one whose file is still on the
/// device. Build 2026120901 offered it only for the latest reply, from the
/// More menu.
@MainActor
final class InstrumentRecordShareTests: XCTestCase {
    typealias F = InstrumentFixtures

    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("instrument-share-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func writeTrace(conversation: UUID, startedAt: Date) throws -> URL {
        let url = directory.appendingPathComponent(
            RunTraceRecorder.filename(conversationID: conversation, startedAt: startedAt))
        try Data(#"{"kind":"start","format":2,"containsTokenIDs":false}"#.utf8).write(to: url)
        return url
    }

    func testAnEarlierReplyWhoseRecordIsOnTheDeviceOffersShare() throws {
        let conversation = UUID()
        let start = Date(timeIntervalSince1970: 1_796_600_000.4)
        let messages = [
            Message(role: .user, text: "Why is the sky blue?", createdAt: start),
            Message(
                role: .assistant, text: "Scattering.", createdAt: start.addingTimeInterval(14.2),
                telemetry: InstrumentReplyChoiceTests.telemetry(0)),
            Message(role: .user, text: "And red?", createdAt: start.addingTimeInterval(60.7)),
            Message(
                role: .assistant, text: "Longer path.", createdAt: start.addingTimeInterval(75.3),
                telemetry: InstrumentReplyChoiceTests.telemetry(1)),
        ]
        // Each run starts a moment after the message that asked for it; a
        // trace is named by that start, to the second.
        let first = try writeTrace(conversation: conversation, startedAt: start.addingTimeInterval(0.8))
        let second = try writeTrace(
            conversation: conversation, startedAt: start.addingTimeInterval(61.1))
        // Another chat's run, between the two.
        _ = try writeTrace(conversation: UUID(), startedAt: start.addingTimeInterval(30))

        func trace(_ message: Message) -> URL? {
            RunTraceRecorder.trace(
                forReply: message.id, in: messages, directory: directory,
                conversationID: conversation)
        }
        XCTAssertEqual(trace(messages[1])?.lastPathComponent, first.lastPathComponent)
        XCTAssertEqual(trace(messages[3])?.lastPathComponent, second.lastPathComponent)
        XCTAssertNil(trace(messages[0]), "a message the person wrote has no run")

        // The panel offers the earlier reply's record when that reply is on
        // screen, and the latest reply's once it has ended.
        let saved: (Message) -> RunRecordFile? = { message in
            trace(message).map { RunRecordFile(url: $0, containsTokenIDs: false) }
        }
        let finished = F.snapshot(.qwen4, .done)
        let live = RunRecordFile(url: second, containsTokenIDs: false)
        let latest = InstrumentReply.shown(chosen: nil, snapshot: finished, saved: messages)
        XCTAssertEqual(latest?.title, "Reply 2")
        let earlier = try XCTUnwrap(
            InstrumentReply.shown(chosen: messages[1].id, snapshot: finished, saved: messages))
        XCTAssertEqual(earlier.title, "Reply 1")
        XCTAssertEqual(
            InstrumentPanelView.recordToShare(
                for: earlier, snapshot: finished, liveRecord: live, savedRecord: saved)?
                .url.lastPathComponent,
            first.lastPathComponent, "the earlier reply offers its own record")
        XCTAssertEqual(
            InstrumentPanelView.recordToShare(
                for: latest, snapshot: finished, liveRecord: live, savedRecord: saved),
            live)

        // Once its file is gone, the earlier reply offers none.
        try FileManager.default.removeItem(at: first)
        XCTAssertNil(
            InstrumentPanelView.recordToShare(
                for: earlier, snapshot: finished, liveRecord: live, savedRecord: saved))

        // While a reply is written its record is still being written.
        let writing = F.snapshot(.qwen4, .writing)
        let whileWriting = InstrumentReply.shown(chosen: nil, snapshot: writing, saved: messages)
        XCTAssertNil(
            InstrumentPanelView.recordToShare(
                for: whileWriting, snapshot: writing, liveRecord: live, savedRecord: saved))
    }

    /// Record keeps Copy and All Runs and has no Share: Share is the share
    /// symbol in the panel's bar (owner, 2026-12-09). Build 2026120902 had
    /// it beside Copy at the foot of the panel, where it was hard to find.
    /// (A hosted view's accessibility tree is empty on the Mac without an
    /// assistive client, so the rows are read from their source.)
    func testRecordHasCopyAndAllRunsAndNoShare() throws {
        let panel = try InstrumentReplyChoiceTests.source("Screens/InstrumentPanelView.swift")
        let components = try InstrumentReplyChoiceTests.source(
            "DesignSystem/Components/Instruments.swift")
        let digestRow = try Self.declaration("struct DigestRow", in: components)
        let footer = try Self.declaration("struct RecordFooter", in: panel)
        for (name, body) in [("DigestRow", digestRow), ("RecordFooter", footer)] {
            for share in ["ShareLink", "RunRecordShareButton", "InstrumentShareButton", "square.and.arrow.up"] {
                XCTAssertFalse(body.contains(share), "\(name) still carries \(share)")
            }
        }
        XCTAssertTrue(digestRow.contains("MRSymbolButton(\"Copy\""), "the digest lost Copy")
        XCTAssertTrue(footer.contains("Text(\"All Runs\")"), "Record lost All Runs")
        XCTAssertFalse(components.contains("struct RunRecordShareButton"))
    }

    /// Share in the bar follows the reply on screen: live with that reply's
    /// record, dimmed (with a hint that says why) while the reply is
    /// written, once the record is gone, and before the first reply.
    func testShareFollowsTheReplyOnScreenAndSaysWhyItIsDimmed() throws {
        let conversation = UUID()
        let start = Date(timeIntervalSince1970: 1_796_600_000)
        let messages = [
            Message(role: .user, text: "Why is the sky blue?", createdAt: start),
            Message(
                role: .assistant, text: "Scattering.", createdAt: start.addingTimeInterval(14),
                telemetry: InstrumentReplyChoiceTests.telemetry(0)),
        ]
        let first = try writeTrace(conversation: conversation, startedAt: start.addingTimeInterval(1))
        let saved: (Message) -> RunRecordFile? = { message in
            RunTraceRecorder.trace(
                forReply: message.id, in: messages, directory: self.directory,
                conversationID: conversation
            ).map { RunRecordFile(url: $0, containsTokenIDs: false) }
        }
        let writing = F.snapshot(.qwen4, .writing)
        func share(chosen: UUID?, _ snapshot: RunSnapshot) -> InstrumentShare {
            InstrumentPanelView.share(
                for: InstrumentReply.shown(chosen: chosen, snapshot: snapshot, saved: messages),
                snapshot: snapshot, liveRecord: nil, savedRecord: saved)
        }

        // The reply being written: dimmed, and says why.
        let whileWriting = share(chosen: nil, writing)
        XCTAssertEqual(whileWriting, .writing)
        XCTAssertNil(whileWriting.record)
        XCTAssertEqual(whileWriting.dimmedHint, "Available when the reply is finished.")
        XCTAssertEqual(whileWriting.title, "Share Run Record")

        // The earlier reply opened from its own button while another is
        // written: its own record.
        let earlier = share(chosen: messages[1].id, writing)
        XCTAssertEqual(earlier.record?.url.lastPathComponent, first.lastPathComponent)
        XCTAssertNil(earlier.dimmedHint)

        // After a relaunch the last reply shows, with its record.
        XCTAssertEqual(
            share(chosen: nil, RunSnapshot()).record?.url.lastPathComponent,
            first.lastPathComponent)

        // The record removed while the panel is open: dimmed on the next
        // drawing, in the same place.
        try FileManager.default.removeItem(at: first)
        let gone = share(chosen: messages[1].id, writing)
        XCTAssertEqual(gone, .notOnDevice)
        XCTAssertEqual(gone.dimmedHint, "This reply's run record is no longer on this device.")

        // A chat with no reply.
        let none = InstrumentPanelView.share(
            for: nil, snapshot: RunSnapshot(), liveRecord: nil, savedRecord: saved)
        XCTAssertEqual(none, .noReply)
        XCTAssertNotNil(none.dimmedHint)
    }

    /// A launched review keeps run records, one for each earlier reply, and
    /// has Qwen4's past runs in All Runs; the fixture a test builds keeps
    /// none and writes no files.
    func testALaunchedReviewHasRecordsAndPastRuns() throws {
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let launched = AppModel.reviewFixture(
            .chats, arguments: [], userDefaults: defaults, keepsRunRecords: true)
        let directory = try XCTUnwrap(launched.reviewRunTraceDirectory)
        defer { try? FileManager.default.removeItem(at: directory) }
        XCTAssertTrue(directory.path.hasPrefix(FileManager.default.temporaryDirectory.path))
        XCTAssertGreaterThanOrEqual(launched.history(for: .qwen4_35BA3B).count, 3)
        XCTAssertFalse(launched.conversations.isEmpty)
        for conversation in launched.conversations {
            let reply = try XCTUnwrap(conversation.messages.last(where: { $0.role == .assistant }))
            let record = try XCTUnwrap(
                launched.runRecord(forReply: reply.id, in: conversation.id), conversation.title)
            XCTAssertFalse(record.containsTokenIDs)
        }

        let tested = AppModel.reviewFixture(.chats, arguments: [], userDefaults: defaults)
        XCTAssertNil(tested.reviewRunTraceDirectory)
        XCTAssertTrue(tested.history(for: .qwen4_35BA3B).isEmpty)
        let id = try XCTUnwrap(tested.conversations.first?.id)
        XCTAssertNil(tested.latestRunRecord(for: id))
    }

    /// One declaration of a source file: from its line to the next
    /// top-level declaration.
    static func declaration(_ start: String, in source: String) throws -> Substring {
        let head = try XCTUnwrap(source.range(of: start), "no \(start)")
        let rest = source[head.upperBound...]
        let ends = ["\nstruct ", "\nprivate struct ", "\nenum ", "\nextension ", "\n// MARK"]
            .compactMap { rest.range(of: $0)?.lowerBound }
        return source[head.lowerBound..<(ends.min() ?? rest.endIndex)]
    }

    /// A reply written again replaces the one before it; its record is the
    /// newer run's.
    func testAReplyWrittenAgainSharesTheNewerRun() throws {
        let conversation = UUID()
        let start = Date(timeIntervalSince1970: 1_796_600_000)
        let messages = [
            Message(role: .user, text: "Why is the sky blue?", createdAt: start),
            Message(role: .assistant, text: "Scattering.", createdAt: start.addingTimeInterval(90)),
        ]
        _ = try writeTrace(conversation: conversation, startedAt: start.addingTimeInterval(1))
        let again = try writeTrace(conversation: conversation, startedAt: start.addingTimeInterval(40))
        XCTAssertEqual(
            RunTraceRecorder.trace(
                forReply: messages[1].id, in: messages, directory: directory,
                conversationID: conversation)?.lastPathComponent,
            again.lastPathComponent)
    }
}

/// The panel shows one reply. An earlier reply opens from its own button in
/// the transcript, never from a list of replies: a chat of hundreds of
/// replies made build 2026120901's picker a menu of hundreds.
@MainActor
final class InstrumentReplyChoiceTests: XCTestCase {
    typealias F = InstrumentFixtures

    static func telemetry(_ index: Int) -> MessageTelemetry {
        MessageTelemetry(
            model: .qwen4_35BA3B, wallSeconds: 14, tokensPerSecond: 1.5 + Double(index % 7) / 10,
            bytesPerToken: 566_000_000, peakFootprintBytes: 2_230_000_000,
            declaredBudgetBytes: 3_480_000_000, budgetRespected: true,
            logitsDigest: F.digest, thermalState: "nominal")
    }

    /// Exchanges of a question and a reply, every reply with its figures.
    static func chat(replies: Int = 300) -> [Message] {
        (0..<replies).flatMap { index -> [Message] in
            let at = F.start.addingTimeInterval(Double(index) * 120 - 36_000)
            return [
                Message(role: .user, text: "Question \(index + 1)", createdAt: at),
                Message(
                    role: .assistant, text: "Answer \(index + 1)",
                    createdAt: at.addingTimeInterval(30), telemetry: telemetry(index)),
            ]
        }
    }

    /// The panel resolves one reply from 300 and its source draws no picker
    /// or menu. (A hosted view's accessibility tree is empty on the Mac
    /// without an assistive client, so the view is read from its source.)
    func testAChatOfThreeHundredRepliesBuildsNoMenuOfReplies() throws {
        let messages = Self.chat()
        let finished = F.snapshot(.qwen4, .done)
        let shown = try XCTUnwrap(
            InstrumentReply.shown(chosen: nil, snapshot: finished, saved: messages))
        XCTAssertEqual(shown.number, 300)
        XCTAssertEqual(shown.source, .live)
        let relaunched = try XCTUnwrap(
            InstrumentReply.shown(chosen: nil, snapshot: RunSnapshot(), saved: messages))
        XCTAssertEqual(relaunched.number, 300)
        XCTAssertEqual(relaunched.source, .saved(messages[599]))

        let source = try Self.source("Screens/InstrumentPanelView.swift")
        for menu in ["Picker(", "Menu {", "Menu(", "instruments-reply-picker", "instruments-more"] {
            XCTAssertFalse(source.contains(menu), "the panel builds \(menu)")
        }
    }

    static func source(_ path: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources")
        return try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8)
    }

    func testTheButtonOnReplyNOpensThePanelOnReplyN() async throws {
        let model = AppModel.reviewFixture(
            .chatFinished, arguments: [],
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!)
        let id = try XCTUnwrap(model.conversations.first?.id)
        for _ in 0..<200 where model.isRunning(id) {
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertFalse(model.isRunning(id))
        model.update(id) { conversation in
            for message in Self.chat(replies: 299) { conversation.append(message) }
        }
        let messages = try XCTUnwrap(model.conversation(id)?.messages)
        let replies = messages.filter { $0.role == .assistant }
        XCTAssertEqual(replies.count, 300)

        for n in [1, 17, 150, 299] {
            let reply = replies[n - 1]
            model.showReplyInInstruments(reply.id)
            XCTAssertEqual(model.conversationPanel, .instruments)
            let shown = try XCTUnwrap(
                InstrumentReply.shown(
                    chosen: model.instrumentsReplyID, snapshot: model.runSnapshot(for: id),
                    saved: messages))
            XCTAssertEqual(shown.number, n)
            XCTAssertEqual(shown.source, .saved(reply), "reply \(n)")
        }
    }

    /// A reply with figures has the button beside Copy; one without has none.
    /// The transcript gives the button its reply's own id, and the action
    /// row draws it after Copy.
    func testAReplyWithFiguresHasTheInstrumentsButtonBesideCopy() throws {
        let measured = Message(role: .assistant, text: "Answer", telemetry: Self.telemetry(0))
        XCTAssertTrue(MessageBlock.offersInstruments(measured))
        XCTAssertFalse(MessageBlock.offersInstruments(Message(role: .assistant, text: "Answer")))
        XCTAssertFalse(MessageBlock.offersInstruments(Message(role: .user, text: "Question")))

        let source = try Self.source("Screens/ConversationView.swift")
        XCTAssertTrue(
            source.contains("model.showReplyInInstruments(message.id)"),
            "the transcript's button does not open its own reply")
        let actions = try XCTUnwrap(source.range(of: "private var actions: some View {"))
        let row = source[actions.upperBound...].prefix(700)
        let copy = try XCTUnwrap(row.range(of: "MRSymbolButton(\"Copy\""))
        let gauge = try XCTUnwrap(
            row.range(of: "MRSymbolButton(\"Show in Instruments\""),
            "the action row has no Instruments button")
        XCTAssertLessThan(copy.lowerBound, gauge.lowerBound)
    }
}

/// Memory plan: each part's name, size and share on one line at an
/// iPhone's width, the largest text size short of the accessibility sizes
/// included, with the two short forms that make it fit.
@MainActor
final class MemoryPlanLayoutTests: XCTestCase {
    typealias F = InstrumentFixtures

    func testTheSmallestSizeAndShareHaveShortForms() {
        XCTAssertEqual(MemoryPlanText.size(999_999), "< 1 MB")
        XCTAssertEqual(MemoryPlanText.size(566_000_000), "566 MB")
        XCTAssertEqual(MemoryPlanText.percent(0.004), "< 1%")
        XCTAssertEqual(MemoryPlanText.percent(0.31), "31%")
        XCTAssertEqual(MemoryPlanText.percent(0), "0%")
    }

    /// A plan laid out at a phone's list width is exactly as tall as the
    /// same plan with all the room it wants: no part's line wraps.
    func testEachPartIsOneLineAtThePhonesWidth() {
        for model in F.Model.allCases {
            let plan = F.budgetPlan(model)
            XCTAssertFalse(MemoryPlanText.parts(plan).isEmpty, "\(model)")
            for size in [DynamicTypeSize.large, .xxxLarge] {
                let roomy = InstrumentSummaryHeightTests.height(
                    MemoryPlanParts(plan: plan).environment(\.dynamicTypeSize, size), width: 1200)
                for width: CGFloat in [303, 330] {
                    XCTAssertEqual(
                        InstrumentSummaryHeightTests.height(
                            MemoryPlanParts(plan: plan).environment(\.dynamicTypeSize, size),
                            width: width),
                        roomy, accuracy: 0.5, "\(model) at \(width), \(size)")
                }
            }
        }
    }
}

/// A reply with no figures (one restored from an earlier build, one whose
/// engine stopped or failed before its first sample) is shown as such, by
/// `DESIGN.md` section 8: never "Done" over an empty bar with no
/// gauges. Instruments opened from the toolbar or by itself after a reply
/// lands on the chat's last reply, whatever it kept.
@MainActor
final class InstrumentReplyWithoutFiguresTests: XCTestCase {
    typealias F = InstrumentFixtures

    /// A question and a reply with figures, then a question and a reply
    /// without.
    static func chat() -> [Message] {
        [
            Message(role: .user, text: "Why is the sky blue?", createdAt: F.start.addingTimeInterval(-300)),
            Message(
                role: .assistant, text: "Blue light scatters most.",
                createdAt: F.start.addingTimeInterval(-280),
                telemetry: InstrumentReplyChoiceTests.telemetry(0)),
            Message(role: .user, text: "And the sunset?", createdAt: F.start.addingTimeInterval(-120)),
            Message(
                role: .assistant, text: "The blue is scattered away.",
                createdAt: F.start.addingTimeInterval(-100)),
        ]
    }

    /// A reply the engine accepted that ended before its first sample.
    static func endedWithoutSamples(_ state: RunSnapshot.State) -> RunSnapshot {
        var snapshot = F.snapshot(.qwen4, .stopped)
        snapshot.state = state
        snapshot.telemetry = nil
        snapshot.phaseSummaries = []
        snapshot.flow = []
        snapshot.summary = nil
        snapshot.reproducibility = nil
        return snapshot
    }

    func testTheLastReplyWithoutFiguresShowsAsSuchAfterARelaunch() throws {
        let messages = Self.chat()
        let shown = try XCTUnwrap(
            InstrumentReply.shown(chosen: nil, snapshot: RunSnapshot(), saved: messages))
        XCTAssertEqual(shown.number, 2, "the panel stays on the chat's last reply")
        XCTAssertEqual(shown.source, .saved(messages[3]))
        XCTAssertFalse(shown.hasFigures)
        XCTAssertEqual(
            InstrumentPanelView.content(for: shown, snapshot: RunSnapshot()), .withoutFigures,
            "a reply without figures drew the summary of a finished one")

        // Its own button is not in the transcript; a choice of it lands on
        // the same state.
        XCTAssertFalse(MessageBlock.offersInstruments(messages[3]))
        let chosen = try XCTUnwrap(
            InstrumentReply.shown(chosen: messages[3].id, snapshot: RunSnapshot(), saved: messages))
        XCTAssertFalse(chosen.hasFigures)
        XCTAssertEqual(
            InstrumentPanelView.content(for: chosen, snapshot: RunSnapshot()), .withoutFigures)
    }

    func testAReplyWithFiguresIsUnchanged() throws {
        let messages = Self.chat()
        let earlier = try XCTUnwrap(
            InstrumentReply.shown(chosen: messages[1].id, snapshot: RunSnapshot(), saved: messages))
        XCTAssertTrue(earlier.hasFigures)
        XCTAssertTrue(MessageBlock.offersInstruments(messages[1]))
        XCTAssertEqual(
            InstrumentPanelView.content(for: earlier, snapshot: RunSnapshot()), .saved(messages[1]))

        let measured = Array(messages.prefix(2))
        let relaunched = try XCTUnwrap(
            InstrumentReply.shown(chosen: nil, snapshot: RunSnapshot(), saved: measured))
        XCTAssertTrue(relaunched.hasFigures)
        XCTAssertEqual(
            InstrumentPanelView.content(for: relaunched, snapshot: RunSnapshot()), .saved(measured[1]))

        for state in [F.State.done, .stopped, .writing, .reading] {
            let snapshot = F.snapshot(.qwen4, state)
            let live = try XCTUnwrap(
                InstrumentReply.shown(chosen: nil, snapshot: snapshot, saved: measured))
            XCTAssertEqual(live.source, .live, "\(state)")
            XCTAssertTrue(live.hasFigures, "\(state)")
            XCTAssertEqual(
                InstrumentPanelView.content(for: live, snapshot: snapshot), .live(.measurements),
                "\(state)")
        }
        // Accepted, before its first sample, while it is written: the
        // summary waits for its figures.
        var accepted = Self.endedWithoutSamples(.running)
        accepted.phase = RunPhase(name: "prefill", generationStage: .prefill, fraction: 0)
        XCTAssertEqual(InstrumentPanelPresentation(snapshot: accepted), .measurements)
        XCTAssertTrue(try XCTUnwrap(InstrumentReply.shown(chosen: nil, snapshot: accepted, saved: [])).hasFigures)
    }

    func testAReplyThatEndedBeforeItsFirstSampleShowsAsSuch() throws {
        let messages = Self.chat()
        let fault = RunFault(
            kind: .thermal(.critical), at: F.start, bytesReadSoFar: nil, tokensCompleted: 0)
        for state in [RunSnapshot.State.cancelled, .finished, .halted(fault)] {
            let snapshot = Self.endedWithoutSamples(state)
            XCTAssertEqual(InstrumentPanelPresentation(snapshot: snapshot), .withoutFigures, "\(state)")
            let shown = try XCTUnwrap(
                InstrumentReply.shown(chosen: nil, snapshot: snapshot, saved: messages))
            XCTAssertEqual(shown.source, .live)
            XCTAssertFalse(shown.hasFigures, "\(state)")
            XCTAssertEqual(
                InstrumentPanelView.content(for: shown, snapshot: snapshot), .withoutFigures,
                "\(state)")
        }
    }

    /// The review state the screens are driven in: the last reply has no
    /// figures and the one before has.
    func testTheReviewChatEndsWithAReplyWithoutFigures() throws {
        let model = AppModel.reviewFixture(
            .chatNoFigures, arguments: [],
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!)
        let id = try XCTUnwrap(model.selectedConversation?.id)
        let messages = try XCTUnwrap(model.conversation(id)?.messages)
        let replies = messages.filter { $0.role == .assistant }
        XCTAssertEqual(replies.count, 2)
        XCTAssertNotNil(replies[0].telemetry)
        XCTAssertNil(replies[1].telemetry)
        let snapshot = model.runSnapshot(for: id)
        let shown = try XCTUnwrap(
            InstrumentReply.shown(chosen: model.instrumentsReplyID, snapshot: snapshot, saved: messages))
        XCTAssertEqual(InstrumentPanelView.content(for: shown, snapshot: snapshot), .withoutFigures)
    }

    /// A finished reply's layer bar is whole: the live one's cells are all
    /// done at its end, and a saved one, whose layers were not kept, draws
    /// the whole bar. A stopped saved reply keeps the empty track.
    func testAFinishedReplyFillsTheLayerBar() async throws {
        let model = AppModel.reviewFixture(
            .chatFinished, arguments: [],
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!)
        let id = try XCTUnwrap(model.conversations.first?.id)
        for _ in 0..<200 where model.isRunning(id) {
            try await Task.sleep(for: .milliseconds(50))
        }
        let live = InstrumentStatus(snapshot: model.runSnapshot(for: id))
        XCTAssertEqual(live.stage, .done)
        XCTAssertFalse(live.cells.isEmpty)
        XCTAssertTrue(live.cells.allSatisfy { $0.status == .done })

        let saved = try XCTUnwrap(model.conversation(id)?.messages.last)
        XCTAssertNotNil(saved.telemetry)
        let relaunched = InstrumentStatus(message: saved)
        XCTAssertEqual(relaunched.stage, .done)
        XCTAssertTrue(relaunched.isWhole)
        XCTAssertEqual(relaunched.spokenValue, "Done, all layers")

        var stopped = saved
        stopped.failure = .stopped
        XCTAssertEqual(InstrumentStatus(message: stopped).stage, .stopped)
        XCTAssertFalse(InstrumentStatus(message: stopped).isWhole)
    }
}

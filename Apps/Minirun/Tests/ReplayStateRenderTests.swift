import MinirunKit
import MinirunRunners
import SwiftUI
import XCTest

@testable import MinirunApp

/// A conversation being replayed says so, in the two places prefill progress
/// already appears: the line under the pending reply, and the Instruments
/// stage. A message being read in, first or later, says that in the same
/// two places.
@MainActor
final class ReplayStateTests: XCTestCase {
    private func running(phase: RunPhase) -> RunSnapshot {
        var snapshot = RunSnapshot()
        snapshot.state = .running
        snapshot.phase = phase
        return snapshot
    }

    func testAReplayIsASentenceAndNothingElseIs() {
        let replay = running(
            phase: RunPhase(
                name: "prefill", generationStage: .prefill, fraction: 0.4,
                detail: "block 16/40", replay: RunReplayProgress(token: 12, of: 37)))
        XCTAssertEqual(replay.replaySentence, "Restoring this chat")
        XCTAssertEqual(replay.readingStatus, "Restoring this chat")
        XCTAssertEqual(InstrumentStatus(snapshot: replay).trailing, "Token 12 of 37")
        XCTAssertEqual(InstrumentStatus(snapshot: replay).word, "Reading")
        XCTAssertNil(
            replay.prefillRemainingSecondsEstimate,
            "a pass's layers say nothing about how many passes a replay has left")

        let prefill = running(
            phase: RunPhase(
                name: "prefill", generationStage: .prefill, fraction: 0.4,
                detail: "block 16/40"))
        XCTAssertNil(prefill.replaySentence)
        XCTAssertEqual(prefill.readingSentence, "Reading")
        XCTAssertEqual(InstrumentStatus(snapshot: prefill).word, "Reading")
        XCTAssertNil(InstrumentStatus(snapshot: prefill).trailing)

        var finished = replay
        finished.state = .finished
        XCTAssertNil(finished.replaySentence, "a finished run is not replaying")
        XCTAssertNil(finished.readingSentence)
    }

    /// While a message is read in, the line says so in the App's own words,
    /// for a first message and a later one alike, and counts its parts only
    /// when it takes several; it never names the stage or the block.
    func testAMessageBeingReadInIsASentence() {
        let onePass = running(
            phase: RunPhase(
                name: "prefill", generationStage: .prefill, fraction: 0.4,
                detail: "block 16/40", promptPass: RunPromptPassProgress(pass: 1, of: 1)))
        XCTAssertEqual(onePass.readingSentence, "Reading")
        XCTAssertNil(InstrumentStatus(snapshot: onePass).trailing)

        let parts = running(
            phase: RunPhase(
                name: "prefill", generationStage: .prefill, fraction: 0.4,
                detail: "block 16/40", promptPass: RunPromptPassProgress(pass: 2, of: 3)))
        XCTAssertEqual(parts.readingSentence, "Reading")
        XCTAssertEqual(parts.readingStatus, "Reading 2 of 3")
        XCTAssertNil(
            parts.prefillRemainingSecondsEstimate,
            "a pass's layers say nothing about the parts still to come")

        // A runner that states no stage and names its phase prefill.
        let unstaged = running(phase: RunPhase(name: "prefill", detail: "layer 3/61"))
        XCTAssertEqual(unstaged.readingSentence, "Reading")

        // Before the prompt (preparation) and during the reply there is no
        // reading sentence.
        let preparing = running(
            phase: RunPhase(name: "opening", generationStage: .preparing, detail: "61 layer streams"))
        XCTAssertNil(preparing.readingSentence)
        let decoding = running(
            phase: RunPhase(name: "decode token 2", generationStage: .decode, detail: "reading blocks"))
        XCTAssertNil(decoding.readingSentence)

        for sentence in [onePass.readingSentence, parts.readingSentence] {
            let text = sentence ?? ""
            XCTAssertFalse(text.lowercased().contains("prefill"), text)
            XCTAssertFalse(text.contains("block"), text)
            XCTAssertFalse(text.contains("\u{2014}"), text)
            XCTAssertFalse(text.contains("\u{00B7}"), text)
        }
    }
}

#if os(macOS)
    /// The replay state drawn, at the Mac inspector's and the phone's widths
    /// for Instruments and at the conversation column's and the phone's for
    /// the pending reply, in both appearances.
    @MainActor
    final class ReplayStateRenderTests: XCTestCase {

        private func liveSample() async -> RunSnapshot {
            let entry = CatalogFixtures.deepseekV41Flash
            let controller = RunController()
            let ended = expectation(description: "turn ended")
            controller.onTurnEnded = { _ in ended.fulfill() }
            controller.start(
                runner: MockDecodeRunner(entry: entry, reviewSeconds: 1),
                request: RunRequest(
                    model: entry.id,
                    artifact: ArtifactReference(root: URL(fileURLWithPath: "/tmp/model")),
                    prompt: .tokenIDs([17529]),
                    memoryBudgetBytes: 14_900_000_000,
                    maximumNewTokens: 2,
                    workingDirectory: URL(fileURLWithPath: NSTemporaryDirectory())),
                linkCeiling: 0.92e9,
                layerCount: 40, storedBytesPerLayer: 180_000_000,
                widenedBytesPerLayer: 180_000_000)
            await fulfillment(of: [ended], timeout: 60)
            let live = controller.snapshot
            controller.clear()
            return live
        }

        /// Twelve ids of thirty-seven, block 16 of 40 in flight.
        private func replaying(_ sample: RunTelemetry, acceptance: RunAcceptance?) -> RunSnapshot {
            var snapshot = RunSnapshot()
            snapshot.acceptance = acceptance
            snapshot.state = .running
            snapshot.startedAt = Date()
            snapshot.ladder = (0..<40).map {
                LayerCell(
                    index: $0, status: $0 < 16 ? .done : ($0 == 16 ? .computing : .pending),
                    storedBytes: 180_000_000, widenedBytes: 180_000_000, wallSeconds: nil,
                    wasStaged: false)
            }
            snapshot.phase = RunPhase(
                name: "prefill", generationStage: .prefill, fraction: 0.4,
                detail: "block 16/40", replay: RunReplayProgress(token: 12, of: 37))
            snapshot.telemetry = RunTelemetry(
                at: sample.at, elapsed: 64, phase: "prefill, replay token 12 of 37",
                tokensPerSecond: nil, generationStage: .prefill,
                bytes: ByteAccounting(
                    totalBytesRead: 21_400_000_000, deterministicBytesRead: 7_200_000_000,
                    expertBytesRead: 14_200_000_000),
                bytesPerSecond: 21_400_000_000 / 64,
                completedTokenBytes: nil, prefillBytes: nil, bytesPerToken: nil,
                prefillSeconds: nil, decodeSeconds: 0, decodeTokensCompleted: 0,
                byteAccountingReported: true,
                declaredBudgetBytes: 14_900_000_000,
                footprintBytes: 12_600_000_000, peakFootprintBytes: 12_900_000_000,
                entryFootprintBytes: nil,
                residentBytes: 12_600_000_000, availableBytes: sample.availableBytes,
                mlxActiveBytes: sample.mlxActiveBytes, mlxCacheBytes: sample.mlxCacheBytes,
                mlxPeakBytes: sample.mlxPeakBytes, thermalState: .nominal,
                lowPowerMode: false, batteryLevel: nil,
                instrumentation: nil)
            return snapshot
        }

        private func render<V: View>(_ content: V, width: CGFloat, scheme: ColorScheme) throws
            -> NSImage
        {
            let renderer = ImageRenderer(
                content: content
                    .padding(MRSpace.s4)
                    .frame(width: width)
                    .background(MRColor.background)
                    .environment(\.colorScheme, scheme))
            renderer.scale = 2
            return try XCTUnwrap(renderer.nsImage)
        }

        @discardableResult
        private func write(
            _ image: NSImage, named name: String, in folder: String = "minirun-replay-states"
        ) throws -> URL {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent(folder, isDirectory: true)
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            let tiff = try XCTUnwrap(image.tiffRepresentation)
            let png = try XCTUnwrap(
                NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]))
            let url = directory.appendingPathComponent("\(name).png")
            try png.write(to: url)
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = "\(name).png"
            attachment.lifetime = .keepAlways
            add(attachment)
            print("rendered \(name).png at \(url.path)")
            return url
        }

        /// A message being read in: a first message in one pass, a first
        /// message in two parts, and a later message, block 16 of 40 in
        /// flight in each.
        private func reading(
            _ sample: RunTelemetry, acceptance: RunAcceptance?, pass: RunPromptPassProgress
        ) -> RunSnapshot {
            var snapshot = replaying(sample, acceptance: acceptance)
            snapshot.phase = RunPhase(
                name: "prefill", generationStage: .prefill, fraction: 0.4,
                detail: "block 16/40", promptPass: pass)
            return snapshot
        }

        func testTheReadingStateDrawsUnderThePendingReplyAndInInstruments() async throws {
            let live = await liveSample()
            let sample = try XCTUnwrap(live.telemetry)
            let states: [(String, RunPromptPassProgress)] = [
                ("first-turn", RunPromptPassProgress(pass: 1, of: 1)),
                ("first-turn-in-parts", RunPromptPassProgress(pass: 1, of: 2)),
                ("later-turn", RunPromptPassProgress(pass: 1, of: 1)),
            ]
            var drawn = 0
            for scheme in [ColorScheme.light, ColorScheme.dark] {
                for (state, pass) in states {
                    let snapshot = reading(sample, acceptance: live.acceptance, pass: pass)
                    for (width, device) in [(CGFloat(620), "mac"), (CGFloat(390), "iphone")] {
                        let image = try render(
                            PendingTurnView(snapshot: snapshot, isRunning: true),
                            width: width, scheme: scheme)
                        let url = try write(
                            image, named: "reading-turn-\(state)-\(device)-\(scheme)",
                            in: "minirun-reading-states")
                        XCTAssertGreaterThan(image.size.height, 20, url.path)
                        drawn += 1
                    }
                }
                let later = reading(
                    sample, acceptance: live.acceptance,
                    pass: RunPromptPassProgress(pass: 1, of: 1))
                for (width, device) in [(CGFloat(360), "mac"), (CGFloat(402), "iphone")] {
                    let picture = try await InstrumentRender.draw(
                        InstrumentPanelView(snapshot: later, messages: [], allRuns: []),
                        width: width, dark: scheme == .dark)
                    let url = try InstrumentRender.keep(
                        picture, named: "reading-panel-later-turn-\(device)-\(scheme)", in: self)
                    XCTAssertGreaterThan(picture.size.height, 300, url.path)
                    drawn += 1
                }
            }
            XCTAssertEqual(drawn, 16)
        }

        func testTheReplayStateDrawsInInstrumentsAndUnderThePendingReply() async throws {
            let live = await liveSample()
            let sample = try XCTUnwrap(live.telemetry)
            let snapshot = replaying(sample, acceptance: live.acceptance)
            var drawn = 0
            for scheme in [ColorScheme.light, ColorScheme.dark] {
                for (width, device) in [(CGFloat(360), "mac"), (CGFloat(402), "phone")] {
                    let picture = try await InstrumentRender.draw(
                        InstrumentPanelView(snapshot: snapshot, messages: [], allRuns: []),
                        width: width, dark: scheme == .dark)
                    let url = try InstrumentRender.keep(
                        picture, named: "replay-panel-\(device)-\(scheme)", in: self)
                    XCTAssertGreaterThan(picture.size.height, 300, url.path)
                    drawn += 1
                }
                for (width, device) in [(CGFloat(620), "mac"), (CGFloat(390), "phone")] {
                    let image = try render(
                        PendingTurnView(snapshot: snapshot, isRunning: true),
                        width: width, scheme: scheme)
                    let url = try write(image, named: "replay-turn-\(device)-\(scheme)")
                    XCTAssertGreaterThan(image.size.height, 20, url.path)
                    drawn += 1
                }
            }
            XCTAssertEqual(drawn, 8)
        }
    }
#endif

#if os(macOS)
    import MinirunKit
    import MinirunRunners
    import SwiftUI
    import XCTest

    @testable import MinirunApp

    /// The whole Instruments panel from replies run through the controller and
    /// the preview engine, live and finished, on both memory bases, and the
    /// footer under a finished reply.
    ///
    /// A figure row that wraps mid-figure at the inspector's width is only
    /// visible in a picture. The PNGs land where a reviewer can look at them,
    /// in both appearances, at the Mac inspector's width and at the phone's.
    @MainActor
    final class InstrumentPanelStatesRenderTests: XCTestCase {

        private func finishedSnapshot() async -> RunSnapshot {
            let entry = CatalogFixtures.deepseekV4Flash
            let controller = RunController()
            let ended = expectation(description: "turn ended")
            controller.onTurnEnded = { _ in ended.fulfill() }
            controller.start(
                runner: MockDecodeRunner(entry: entry, reviewSeconds: 1),
                request: RunRequest(
                    model: entry.id,
                    artifact: ArtifactReference(root: URL(fileURLWithPath: "/tmp/model")),
                    prompt: .tokenIDs([17529]),
                    memoryBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
                    maximumNewTokens: min(3, DeepSeekV4ProductMemoryBudget.maximumNewTokens),
                    workingDirectory: URL(fileURLWithPath: NSTemporaryDirectory())),
                linkCeiling: 0.92e9,
                layerCount: 43, storedBytesPerLayer: 1_200_000_000,
                widenedBytesPerLayer: 2_400_000_000)
            await fulfillment(of: [ended], timeout: 60)
            let snapshot = controller.snapshot
            controller.clear()
            return snapshot
        }

        /// The same sample at another stage and on another basis. Every other
        /// field is carried across, so the four panels differ only in what the
        /// row has to decide.
        private func restaged(
            _ sample: RunTelemetry, stage: RunGenerationStage, entryFootprintBytes: UInt64?
        ) -> RunTelemetry {
            // The peak is on the budget's basis; the footprint is the absolute
            // process figure, which on the added basis includes the entry floor.
            let peak = sample.declaredBudgetBytes / 100 * 85
            let footprint: UInt64 =
                stage == .terminal
                ? 161_000_000 : (entryFootprintBytes ?? 0) + sample.declaredBudgetBytes / 100 * 78
            return RunTelemetry(
                at: sample.at, elapsed: sample.elapsed, phase: sample.phase,
                tokensPerSecond: sample.tokensPerSecond, generationStage: stage,
                bytes: sample.bytes, bytesPerSecond: sample.bytesPerSecond,
                completedTokenBytes: sample.completedTokenBytes,
                prefillBytes: sample.prefillBytes, bytesPerToken: sample.bytesPerToken,
                prefillSeconds: sample.prefillSeconds, decodeSeconds: sample.decodeSeconds,
                decodeTokensCompleted: sample.decodeTokensCompleted,
                byteAccountingReported: sample.byteAccountingReported,
                declaredBudgetBytes: sample.declaredBudgetBytes,
                footprintBytes: footprint, peakFootprintBytes: peak,
                entryFootprintBytes: entryFootprintBytes,
                residentBytes: footprint, availableBytes: sample.availableBytes,
                mlxActiveBytes: sample.mlxActiveBytes, mlxCacheBytes: sample.mlxCacheBytes,
                mlxPeakBytes: sample.mlxPeakBytes, thermalState: sample.thermalState,
                lowPowerMode: sample.lowPowerMode, batteryLevel: sample.batteryLevel,
                instrumentation: sample.instrumentation)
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
        private func write(_ image: NSImage, named name: String) throws -> URL {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-panel-states", isDirectory: true)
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

        func testThePanelDrawsLiveAndFinishedOnBothBases() async throws {
            let finished = await finishedSnapshot()
            let sample = try XCTUnwrap(finished.telemetry)
            let states: [(String, RunGenerationStage, UInt64?)] = [
                ("live-absolute", .decode, nil),
                ("live-added", .decode, 10_800_000_000),
                ("finished-absolute", .terminal, nil),
                ("finished-added", .terminal, 10_800_000_000),
            ]
            var heights: [String: CGFloat] = [:]
            for (name, stage, entry) in states {
                var snapshot = finished
                snapshot.telemetry = restaged(sample, stage: stage, entryFootprintBytes: entry)
                if stage != .terminal { snapshot.state = .running }
                for (width, device) in [(CGFloat(360), "mac"), (CGFloat(402), "phone")] {
                    for dark in [false, true] {
                        let look = dark ? "dark" : "light"
                        let drawn = try await InstrumentRender.draw(
                            InstrumentPanelView(snapshot: snapshot, messages: [], allRuns: []),
                            width: width, dark: dark)
                        let url = try InstrumentRender.keep(
                            drawn, named: "panel-\(name)-\(device)-\(look)", in: self)
                        XCTAssertGreaterThan(drawn.size.height, 400, "\(name) \(url.path)")
                        heights["\(name)-\(device)-\(look)"] = drawn.size.height
                    }
                }
            }
            XCTAssertEqual(heights.count, 16)
        }

        /// A Qwen4 run's panel, in flight and finished: the strip naming the
        /// layer in flight and then every layer done, the split, the data
        /// flow, and no card without content.
        func testAQwen4RunDrawsLiveAndFinished() async throws {
            let controller = RunController()
            let ended = expectation(description: "turn ended")
            controller.onTurnEnded = { _ in ended.fulfill() }
            let runner = MockDecodeRunner(entry: CatalogFixtures.qwen4)
            runner.qwen4Shape.decodeTokens = 6
            runner.qwen4Shape.wallScale = 0.2
            controller.start(
                runner: runner,
                request: RunRequest(
                    model: .qwen4_35BA3B,
                    artifact: ArtifactReference(root: URL(fileURLWithPath: "/tmp/model")),
                    prompt: .tokenIDs(Array(1...30)), memoryBudgetBytes: 3_480_000_000,
                    maximumNewTokens: 7,
                    workingDirectory: URL(fileURLWithPath: NSTemporaryDirectory())),
                linkCeiling: nil, layerCount: 40, storedBytesPerLayer: 40_000_000,
                widenedBytesPerLayer: 40_000_000)
            // In flight: a decode pass part way through its layers.
            var live: RunSnapshot?
            for _ in 0..<600 {
                let snapshot = controller.snapshot
                if snapshot.tokens.count >= 3, snapshot.generationStage == .decode,
                    let progress = snapshot.passLayerProgress, progress.completed >= 10,
                    progress.completed < 30
                {
                    live = snapshot
                    break
                }
                try await Task.sleep(for: .milliseconds(5))
            }
            await fulfillment(of: [ended], timeout: 60)
            let finished = controller.snapshot
            controller.clear()
            let running = try XCTUnwrap(live, "no snapshot in the middle of a decode pass")
            XCTAssertNotNil(InstrumentStatus(snapshot: running).layerCaption)
            XCTAssertEqual(InstrumentStatus(snapshot: running).word, "Writing")
            XCTAssertEqual(InstrumentStatus(snapshot: finished).word, "Done")
            XCTAssertEqual(InstrumentStatus(snapshot: finished).spokenValue, "Done, 40 of 40 layers")
            for (name, snapshot) in [("running", running), ("finished", finished)] {
                for (width, device) in [(CGFloat(360), "mac"), (CGFloat(402), "phone")] {
                    for dark in [false, true] {
                        let drawn = try await InstrumentRender.draw(
                            InstrumentPanelView(snapshot: snapshot, messages: [], allRuns: []),
                            width: width, dark: dark)
                        let url = try InstrumentRender.keep(
                            drawn, named: "qwen4-panel-\(name)-\(device)-\(dark ? "dark" : "light")",
                            in: self)
                        XCTAssertGreaterThan(drawn.size.height, 400, "\(name) \(url.path)")
                    }
                }
            }
        }

        /// Time for a Qwen4 pass and a V4.1 pass, drawn: the bar's slices and
        /// the table's rows are counted against each other, and the rows sum to
        /// the pass.
        func testEverySliceOfWhereTheTimeWentHasARow() throws {
            let splits = [
                ("qwen4", InstrumentEvidenceTests.qwen4DecodeSplit),
                ("v41", InstrumentEvidenceTests.v41DecodeSplit),
            ]
            for (name, summary) in splits {
                let bar = PhaseSplitBar(summary: summary)
                XCTAssertEqual(bar.slices.count, bar.rows.count, name)
                XCTAssertEqual(
                    bar.rows.reduce(0) { $0 + $1.seconds }, summary.passSeconds,
                    accuracy: 1e-9, name)
                for (width, device) in [(CGFloat(372), "mac"), (CGFloat(390), "phone")] {
                    for scheme in [ColorScheme.light, ColorScheme.dark] {
                        let drawn = try render(bar, width: width, scheme: scheme)
                        try write(drawn, named: "time-split-\(name)-\(device)-\(scheme)")
                    }
                }
            }
        }

        /// A finished reply carries no figures: the text, and for the reply
        /// over its limit one notice under it. The figures are in the
        /// status line and in Instruments.
        func testAFinishedReplyDrawsNoFooter() throws {
            var reply = Message(
                role: .assistant, text: "The capital of Austria is **Vienna**.")
            reply.telemetry = MessageTelemetry(
                wallSeconds: 265, tokensPerSecond: 0.21, bytesPerToken: 4_510_000_000,
                peakFootprintBytes: 14_700_000_000, declaredBudgetBytes: 14_900_000_000,
                budgetRespected: true,
                logitsDigest: "afb7ac5e2c63b5e17713636053e65aacde7e8bfa4377b9dd16507bc66b3c3a0d")
            var breached = reply
            breached.telemetry?.peakFootprintBytes = 15_200_000_000
            breached.telemetry?.budgetRespected = false
            let turn = VStack(alignment: .leading, spacing: MRSpace.s5) {
                MessageBlock(message: reply, modelName: "DeepSeek V4.1")
                MessageBlock(
                    message: breached, modelName: "DeepSeek V4.1",
                    notice: ConversationNotices.reply(
                        breached, modelName: "DeepSeek V4.1", device: "Mac", isLatest: true))
            }
            for (width, device) in [(CGFloat(620), "mac"), (CGFloat(390), "phone")] {
                for scheme in [ColorScheme.light, ColorScheme.dark] {
                    let drawn = try render(turn, width: width, scheme: scheme)
                    let url = try write(drawn, named: "reply-no-footer-\(device)-\(scheme)")
                    XCTAssertGreaterThan(drawn.size.height, 40, "\(device) \(url.path)")
                }
            }
        }
    }
#endif

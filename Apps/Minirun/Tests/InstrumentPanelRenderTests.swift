import MinirunKit
import MinirunRunners
import SwiftUI
import XCTest

@testable import MinirunApp

#if canImport(AppKit)
    import AppKit
#endif
#if canImport(UIKit)
    import UIKit
#endif

// MARK: - Drawing a panel

/// Draws a view the way it appears on screen, in a window of the given width
/// grown to the height of its content, so a system `List` draws its rows (an
/// `ImageRenderer` draws a list as an empty box).
///
/// The PNGs go to `MINIRUN_SCREENS` when the runner sets it
/// (`TEST_RUNNER_MINIRUN_SCREENS=… xcodebuild test`), otherwise to
/// `minirun-instruments` in the temporary directory, and are attached.
@MainActor
enum InstrumentRender {
    static var directory: URL {
        if let path = ProcessInfo.processInfo.environment["MINIRUN_SCREENS"], !path.isEmpty {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-instruments", isDirectory: true)
    }

    struct Picture {
        let png: Data
        let size: CGSize
    }

    @discardableResult
    static func keep(_ picture: Picture, named name: String, in test: XCTestCase) throws -> URL {
        // A sandboxed test host cannot write outside its container; it
        // writes to its own temporary directory then.
        var url = directory.appendingPathComponent("\(name).png")
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try picture.png.write(to: url)
        } catch {
            let fallback = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-instruments", isDirectory: true)
            try? FileManager.default.createDirectory(at: fallback, withIntermediateDirectories: true)
            url = fallback.appendingPathComponent("\(name).png")
            try picture.png.write(to: url)
        }
        let attachment = XCTAttachment(data: picture.png, uniformTypeIdentifier: "public.png")
        attachment.name = "\(name).png"
        attachment.lifetime = .keepAlways
        test.add(attachment)
        print("[instruments] wrote \(url.path)")
        return url
    }

    #if os(iOS)
        static func draw<V: View>(_ view: V, width: CGFloat, dark: Bool) async throws -> Picture {
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
            let window = UIWindow(windowScene: scene)
            window.frame = CGRect(x: 0, y: 0, width: width, height: 874)
            window.overrideUserInterfaceStyle = dark ? .dark : .light
            let host = UIHostingController(rootView: view)
            window.rootViewController = host
            window.makeKeyAndVisible()
            try await Task.sleep(for: .milliseconds(400))
            if let scroll = firstScrollView(in: host.view) {
                for _ in 0..<3 {
                    let height =
                        scroll.contentSize.height + scroll.adjustedContentInset.top
                        + scroll.adjustedContentInset.bottom
                    window.frame.size.height = min(2_700, max(300, ceil(height)))
                    window.layoutIfNeeded()
                    try await Task.sleep(for: .milliseconds(250))
                }
                scroll.setContentOffset(
                    CGPoint(x: 0, y: -scroll.adjustedContentInset.top), animated: false)
                try await Task.sleep(for: .milliseconds(200))
            }
            let image = UIGraphicsImageRenderer(bounds: window.bounds).image { _ in
                window.drawHierarchy(in: window.bounds, afterScreenUpdates: true)
            }
            window.isHidden = true
            window.rootViewController = nil
            return Picture(png: try XCTUnwrap(image.pngData()), size: image.size)
        }

        private static func firstScrollView(in view: UIView) -> UIScrollView? {
            if let scroll = view as? UIScrollView { return scroll }
            for subview in view.subviews {
                if let found = firstScrollView(in: subview) { return found }
            }
            return nil
        }
    #else
        static func draw<V: View>(_ view: V, width: CGFloat, dark: Bool) async throws -> Picture {
            try drawNow(view, width: width, dark: dark)
        }

        /// Synchronous, on the main run loop, as the component gallery draws.
        private static func drawNow<V: View>(_ view: V, width: CGFloat, dark: Bool) throws -> Picture {
            let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            let host = NSHostingView(rootView: view)
            host.appearance = appearance
            host.frame = NSRect(x: 0, y: 0, width: width, height: 700)
            let window = NSWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.appearance = appearance
            window.contentView = host
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.3))
            if let scroll = firstScrollView(in: host) {
                // Overlay scrollers, so the list's width does not change as
                // the window grows past its content: a scroller that comes
                // and goes changes the width every row is laid out at.
                scroll.scrollerStyle = .overlay
                for _ in 0..<3 {
                    let content = scroll.documentView?.frame.height ?? 700
                    let height = min(4_000, max(300, ceil(content + scroll.contentInsets.top)))
                    window.setContentSize(NSSize(width: width, height: height))
                    host.frame = NSRect(x: 0, y: 0, width: width, height: height)
                    host.layoutSubtreeIfNeeded()
                    RunLoop.main.run(until: Date().addingTimeInterval(0.25))
                }
            }
            host.display()
            let size = host.bounds.size
            let rep = try XCTUnwrap(
                NSBitmapImageRep(
                    bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                    pixelsHigh: Int(size.height * 2), bitsPerSample: 8, samplesPerPixel: 4,
                    hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                    bytesPerRow: 0, bitsPerPixel: 0))
            rep.size = size
            host.cacheDisplay(in: host.bounds, to: rep)
            window.contentView = nil
            return Picture(
                png: try XCTUnwrap(rep.representation(using: .png, properties: [:])), size: size)
        }

        private static func firstScrollView(in view: NSView) -> NSScrollView? {
            if let scroll = view as? NSScrollView { return scroll }
            for subview in view.subviews {
                if let found = firstScrollView(in: subview) { return found }
            }
            return nil
        }
    #endif

    /// The widths a panel is drawn at on this platform; the first is the
    /// main one.
    static var widths: [(CGFloat, String)] {
        #if os(iOS)
            [(402, "iphone"), (360, "ipad-inspector"), (600, "ipad-sheet")]
        #else
            [(360, "mac-inspector"), (320, "mac-inspector-narrow"), (520, "mac-inspector-wide")]
        #endif
    }
}

// MARK: - Replies to draw

/// Replies of the three product models in every state the panel draws,
/// built from figures of the shapes the engines report.
enum InstrumentFixtures {
    enum Model: String, CaseIterable {
        case v41, qwen4, k3
    }

    enum State: String, CaseIterable {
        case reading, writing, done, stopped, overshoot, mismatch
    }

    static let digest = "afb7ac5e2c63b5e17713636053e65aacde7e8bfa4377b9dd16507bc66b3c3a0d"
    static let start = Date(timeIntervalSinceReferenceDate: 800_000_000)

    struct Shape {
        let id: ModelID
        let layers: Int
        let budget: UInt64
        let entry: UInt64?
        let footprint: UInt64
        let peak: UInt64
        let compressed: UInt64?
        let secondsPerToken: Double
        let bytesPerToken: UInt64
        let prefillSeconds: Double
        let readRate: Double
        let expertShare: Double
        let decodeSplit: RunPhaseSummary
    }

    static func shape(_ model: Model) -> Shape {
        switch model {
        case .v41:
            return Shape(
                id: .deepseekV41Flash, layers: 43, budget: 14_900_000_000,
                entry: 10_800_000_000, footprint: 23_700_000_000, peak: 14_700_000_000,
                compressed: nil, secondsPerToken: 12, bytesPerToken: 11_700_000_000,
                prefillSeconds: 72, readRate: 1_040_000_000, expertShare: 0.55,
                decodeSplit: InstrumentEvidenceTests.v41DecodeSplit)
        case .qwen4:
            return Shape(
                id: .qwen4_35BA3B, layers: 40, budget: 3_480_000_000, entry: nil,
                footprint: 2_670_000_000, peak: 2_770_000_000, compressed: 2_430_000_000,
                secondsPerToken: 0.287, bytesPerToken: 566_000_000, prefillSeconds: 7,
                readRate: 1_970_000_000, expertShare: 0.8,
                decodeSplit: InstrumentEvidenceTests.qwen4DecodeSplit)
        case .k3:
            return Shape(
                id: .kimiK3, layers: 93,
                budget: CatalogFixtures.k3ProductMinimumBudget + 4_000_000_000,
                entry: nil, footprint: CatalogFixtures.k3ProductMinimumBudget + 2_900_000_000,
                peak: CatalogFixtures.k3ProductMinimumBudget + 3_300_000_000, compressed: nil,
                secondsPerToken: 178, bytesPerToken: 181_000_000_000, prefillSeconds: 610,
                readRate: 1_020_000_000, expertShare: 0.7,
                decodeSplit: k3DecodeSplit)
        }
    }

    /// A K3 decode pass's terms, 178 s of wall time.
    static let k3DecodeSplit = RunPhaseSummary(
        passKind: .decode, passIndex: 1, passSeconds: 178,
        terms: [
            RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 61),
            RunPhaseTerm(name: RunPhaseTermName.deterministicRead, seconds: 52),
            RunPhaseTerm(name: RunPhaseTermName.expertGatherCompute, seconds: 24),
            RunPhaseTerm(name: RunPhaseTermName.stagerWait, seconds: 13),
            RunPhaseTerm(name: RunPhaseTermName.attentionBarrier, seconds: 9),
            RunPhaseTerm(name: RunPhaseTermName.expertOther, seconds: 4),
            RunPhaseTerm(name: RunPhaseTermName.reclaim, seconds: 1),
        ])

    static func prefillSplit(_ decode: RunPhaseSummary, seconds: Double) -> RunPhaseSummary {
        let scale = seconds / max(0.0001, decode.passSeconds)
        return RunPhaseSummary(
            passKind: .prefill, passIndex: 0, passSeconds: seconds,
            terms: decode.terms.map {
                RunPhaseTerm(name: $0.name, seconds: $0.seconds * scale, count: $0.count)
            })
    }

    /// The chat's plan at the fixture's limit, as Chat Settings draws it.
    static func budgetPlan(_ model: Model) -> BudgetPlan {
        let shape = shape(model)
        let entry: CatalogEntry
        switch model {
        case .v41: entry = CatalogFixtures.deepseekV41Flash
        case .k3: entry = CatalogFixtures.kimiK3
        case .qwen4: entry = CatalogFixtures.qwen4
        }
        return BudgetPlan(
            model: shape.id, modelName: entry.descriptor.displayName, profile: entry.memory,
            budgetBytes: shape.budget, maximumNewTokens: 64,
            deviceCeilingBytes: 64_000_000_000, readAheadDepth: 1)
    }

    static func acceptance(_ model: Model) -> RunAcceptance {
        let shape = shape(model)
        return RunAcceptance(
            handle: RunHandleID(), model: shape.id, declaredBudgetBytes: shape.budget,
            pinPlan: budgetPlan(model).pinPlan, effectiveKnobs: RunKnobs(), artifactRoot: "/tmp/model",
            startedAt: start,
            residency: model == .qwen4
                ? RunResidency(
                    plan: "layer-dense-and-head",
                    residentBytes: ["layerDense": 1_620_000_000, "head": 508_000_000],
                    streams: ["experts"], requiredBytes: 3_200_000_000,
                    heldExpertsPerLayer: 8, heldExpertBytes: 300_000_000)
                : nil)
    }

    static func flow(_ shape: Shape, count: Int) -> [FlowSample] {
        (0..<count).map { index in
            let wave = 0.75 + 0.25 * sin(Double(index) / 6)
            let total = shape.readRate * wave
            return FlowSample(
                sequence: UInt64(index), at: start.addingTimeInterval(Double(index) * 0.5),
                deterministicBytesPerSecond: total * (1 - shape.expertShare),
                expertBytesPerSecond: total * shape.expertShare)
        }
    }

    static func ladder(_ shape: Shape) -> [LayerCell] {
        (0..<shape.layers).map {
            LayerCell(
                index: $0, status: .pending, storedBytes: 1_200_000_000,
                widenedBytes: 2_400_000_000, wallSeconds: 0.42, wasStaged: $0 % 2 == 0)
        }
    }

    static func snapshot(_ model: Model, _ state: State) -> RunSnapshot {
        let shape = shape(model)
        let running = state == .reading || state == .writing || state == .mismatch
        let writing = state != .reading
        let decodeTokens = state == .stopped ? 6 : 13

        var snapshot = RunSnapshot()
        snapshot.state = running ? .running : (state == .stopped ? .cancelled : .finished)
        snapshot.startedAt = start
        snapshot.acceptance = acceptance(model)
        snapshot.ladder = ladder(shape)

        if writing {
            snapshot.tokens =
                [
                    TokenEvent(
                        index: 0, tokenID: 785, text: "The",
                        secondsSincePreviousToken: shape.prefillSeconds, isPrefillToken: true)
                ]
                + (1...decodeTokens).map {
                    TokenEvent(
                        index: $0, tokenID: 4_128 + $0, text: " word",
                        secondsSincePreviousToken: shape.secondsPerToken * (0.85 + 0.03 * Double($0)),
                        isPrefillToken: false)
                }
            let decodes = (1...decodeTokens).map { index in
                RunPhaseSummary(
                    passKind: .decode, passIndex: index,
                    passSeconds: shape.decodeSplit.passSeconds, terms: shape.decodeSplit.terms)
            }
            snapshot.phaseSummaries =
                [prefillSplit(shape.decodeSplit, seconds: shape.prefillSeconds)] + decodes
        }

        let decodeSeconds = writing ? Double(decodeTokens) * shape.secondsPerToken : nil
        let elapsed = shape.prefillSeconds * (writing ? 1 : 0.4) + (decodeSeconds ?? 0)
        let read = UInt64(shape.readRate * elapsed)
        let expert = UInt64(Double(read) * shape.expertShare)
        var bytes = ByteAccounting(
            totalBytesRead: read, deterministicBytesRead: read - expert, expertBytesRead: expert)
        if state == .mismatch {
            bytes = ByteAccounting(
                totalBytesRead: read, deterministicBytesRead: read - expert,
                expertBytesRead: expert + 4_096)
        }
        let prefillRead = UInt64(shape.readRate * shape.prefillSeconds)
        let prefillExpert = UInt64(Double(prefillRead) * shape.expertShare)
        let prefillBytes = ByteAccounting(
            totalBytesRead: prefillRead, deterministicBytesRead: prefillRead - prefillExpert,
            expertBytesRead: prefillExpert)
        let overshoot = state == .overshoot
        let peak = overshoot ? shape.budget + 300_000_000 : shape.peak
        let stage: RunGenerationStage = running ? (writing ? .decode : .prefill) : .terminal

        let instrumentation: RunInstrumentationTelemetry
        switch model {
        case .k3:
            instrumentation = RunInstrumentationTelemetry(
                expert: RunExpertTelemetry(
                    phaseSeconds: 341, ioWaitSeconds: 41, bytesRead: expert,
                    cachePolicy: "no-cache", cacheHits: 0, cacheMisses: 132_960,
                    cacheEvictions: 0, cacheRejectedAdmissions: 0, pinnedExpertCount: 0),
                readAhead: RunReadAheadTelemetry(
                    depth: 1, stagedBytes: 96_000_000_000, peakStagedBytes: 2_400_000_000,
                    materialisedStagedBytes: 94_000_000_000, discardedStagedBytes: 0,
                    outstandingStagedBytes: 2_000_000_000, prefetchWaitSeconds: 0.9,
                    stageReadSeconds: 90, nonFreeSlots: running ? nil : 0))
        case .qwen4:
            instrumentation = RunInstrumentationTelemetry(
                expert: RunExpertTelemetry(
                    phaseSeconds: 0, ioWaitSeconds: 0, bytesRead: expert,
                    cachePolicy: "per-layer-lru", cacheHits: 1_840, cacheMisses: 9_120,
                    cacheEvictions: 640, cacheRejectedAdmissions: 0, pinnedExpertCount: 320))
        case .v41:
            instrumentation = RunInstrumentationTelemetry(
                budgetSentry: RunBudgetSentryTelemetry(
                    checks: 4_200, worstOvershootBytes: overshoot ? 300_000_000 : 0,
                    allowanceBytes: 64_000_000))
        }

        let telemetry = RunTelemetry(
            at: start.addingTimeInterval(elapsed), elapsed: elapsed,
            phase: running ? (writing ? "decode token 15" : "prefill") : "finished",
            tokensPerSecond: writing ? 1 / shape.secondsPerToken : nil,
            generationStage: stage, bytes: bytes, bytesPerSecond: shape.readRate,
            completedTokenBytes: writing ? bytes : nil, prefillBytes: writing ? prefillBytes : nil,
            bytesPerToken: writing ? shape.bytesPerToken : nil,
            prefillSeconds: writing ? shape.prefillSeconds : nil, decodeSeconds: decodeSeconds,
            decodeTokensCompleted: writing ? decodeTokens : nil,
            declaredBudgetBytes: shape.budget,
            footprintBytes: running ? shape.footprint : 161_000_000,
            peakFootprintBytes: peak, entryFootprintBytes: shape.entry,
            residentBytes: shape.footprint, compressedBytes: shape.compressed,
            availableBytes: nil, mlxActiveBytes: 0, mlxCacheBytes: 0, mlxPeakBytes: 0,
            thermalState: running ? .nominal : (model == .k3 ? .serious : .nominal),
            lowPowerMode: false, batteryLevel: nil, instrumentation: instrumentation)
        snapshot.apply(telemetry)
        snapshot.budgetBreached = overshoot
        snapshot.flow = flow(shape, count: running && !writing ? 40 : 120)

        if running {
            let phase =
                writing
                ? RunPhase(name: "decode token 15", generationStage: .decode, fraction: 0.42)
                : RunPhase(name: "prefill", generationStage: .prefill, fraction: 0.4)
            snapshot.apply(phase)
        } else {
            snapshot.completeLadder()
            snapshot.reproducibility = ReproducibilityFooter(
                samplingMode: "greedy", tokenID: 2_299, top1Top2Gap: 0.0412, logitsDigest: digest)
        }
        snapshot.thermalTrail =
            model == .k3 && !running
            ? [
                ThermalTransition(state: .nominal, atSeconds: 0, phase: "prefill"),
                ThermalTransition(state: .fair, atSeconds: 178, phase: "prefill"),
                ThermalTransition(state: .serious, atSeconds: 1_480, phase: "decode token 6"),
            ]
            : [ThermalTransition(state: .nominal, atSeconds: 0, phase: "prefill")]
        return snapshot
    }

    static func preparing() -> RunSnapshot {
        var snapshot = RunSnapshot()
        snapshot.state = .running
        snapshot.startedAt = start
        snapshot.phase = RunPhase(name: "preparing", generationStage: .preparing)
        return snapshot
    }

    /// Two earlier replies of a chat, for the picker.
    static func messages(_ model: Model) -> [Message] {
        let shape = shape(model)
        let telemetry = MessageTelemetry(
            model: shape.id, wallSeconds: 265, tokensPerSecond: 1 / shape.secondsPerToken,
            bytesPerToken: shape.bytesPerToken, peakFootprintBytes: shape.peak,
            declaredBudgetBytes: shape.budget, budgetRespected: true, logitsDigest: digest,
            thermalState: "nominal",
            prefillPhase: prefillSplit(shape.decodeSplit, seconds: shape.prefillSeconds),
            decodePhaseAggregate: RunPhaseSummary.aggregate(
                Array(repeating: shape.decodeSplit, count: 12)))
        return [
            Message(role: .user, text: "Why is the sky blue?", createdAt: start.addingTimeInterval(-3_700)),
            Message(
                role: .assistant, text: "Sunlight is scattered by the air.",
                createdAt: start.addingTimeInterval(-3_600), telemetry: telemetry),
            Message(role: .user, text: "Shorter?", createdAt: start.addingTimeInterval(-120)),
            Message(
                role: .assistant, text: "Blue light scatters most.",
                createdAt: start.addingTimeInterval(-60), telemetry: telemetry),
        ]
    }

    static func runs(_ model: Model) -> [RunRecord] {
        let shape = shape(model)
        return (0..<4).map { index in
            RunRecord(
                model: shape.id, at: start.addingTimeInterval(-Double(index) * 86_400),
                declaredBudgetBytes: shape.budget, peakFootprintBytes: shape.peak,
                tokensPerSecond: 1 / shape.secondsPerToken, thermalState: .nominal, readAheadDepth: 1,
                tokenID: 2_299, tokenText: nil, logitsDigest: digest, budgetRespected: true)
        }
    }
}

// MARK: - The panel, drawn

/// The panel for V4.1 (a 16-term pass on the added basis), Qwen4 (compressed
/// memory, the expert cache, a rung plan) and K3 (93 layers, waiting on
/// disk, read ahead, a hot device), in every state, in both appearances, at
/// this platform's widths.
@MainActor
final class InstrumentPanelRenderTests: XCTestCase {

    private func panel(
        _ snapshot: RunSnapshot, model: InstrumentFixtures.Model, header: Bool
    ) -> InstrumentPanelView {
        InstrumentPanelView(
            snapshot: snapshot,
            messages: header ? InstrumentFixtures.messages(model) : [],
            allRuns: header ? InstrumentFixtures.runs(model) : [],
            memoryPlan: InstrumentFixtures.budgetPlan(model))
    }

    func testThePanelDrawsEveryStateOfEveryModel() async throws {
        let (width, place) = InstrumentRender.widths[0]
        var drawn = 0
        for dark in [false, true] {
            let look = dark ? "dark" : "light"
            for model in InstrumentFixtures.Model.allCases {
                for state in InstrumentFixtures.State.allCases {
                    let snapshot = InstrumentFixtures.snapshot(model, state)
                    let picture = try await InstrumentRender.draw(
                        panel(snapshot, model: model, header: state == .done),
                        width: width, dark: dark)
                    let url = try InstrumentRender.keep(
                        picture, named: "\(place)-instruments-\(model)-\(state)-\(look)", in: self)
                    XCTAssertGreaterThan(picture.size.height, 400, url.path)
                    drawn += 1
                }
            }
            for (name, snapshot) in [
                ("idle", RunSnapshot()), ("preparing", InstrumentFixtures.preparing()),
            ] {
                let picture = try await InstrumentRender.draw(
                    panel(snapshot, model: .qwen4, header: false), width: width, dark: dark)
                try InstrumentRender.keep(
                    picture, named: "\(place)-instruments-\(name)-\(look)", in: self)
                drawn += 1
            }
            // After a relaunch: no live reply, so the last saved one shows.
            let saved = try await InstrumentRender.draw(
                InstrumentPanelView(
                    snapshot: RunSnapshot(), messages: InstrumentFixtures.messages(.v41), allRuns: []),
                width: width, dark: dark)
            try InstrumentRender.keep(
                saved, named: "\(place)-instruments-saved-reply-\(look)", in: self)
            drawn += 1
            // A last reply that kept no figures (section 8).
            let withoutFigures = try await InstrumentRender.draw(
                InstrumentPanelView(
                    snapshot: RunSnapshot(), messages: InstrumentReplyWithoutFiguresTests.chat(),
                    allRuns: []),
                width: width, dark: dark)
            try InstrumentRender.keep(
                withoutFigures, named: "\(place)-instruments-no-figures-\(look)", in: self)
            drawn += 1
        }
        XCTAssertEqual(drawn, 2 * (3 * 6 + 4))
    }

    func testThePanelDrawsAtTheOtherWidths() async throws {
        for (width, place) in InstrumentRender.widths.dropFirst() {
            for dark in [false, true] {
                for model in InstrumentFixtures.Model.allCases {
                    for state in [InstrumentFixtures.State.writing, .done] {
                        let picture = try await InstrumentRender.draw(
                            panel(
                                InstrumentFixtures.snapshot(model, state), model: model,
                                header: true),
                            width: width, dark: dark)
                        let url = try InstrumentRender.keep(
                            picture,
                            named: "\(place)-instruments-\(model)-\(state)-\(dark ? "dark" : "light")",
                            in: self)
                        XCTAssertGreaterThan(picture.size.height, 400, url.path)
                    }
                }
            }
        }
    }

    /// All Runs gives each reply the rate the status line showed for it, in
    /// the status line's form: a list on a phone, a table on a Mac.
    func testAllRunsShowsTheStatusLineRate() async throws {
        let records = InstrumentFixtures.Model.allCases.flatMap(InstrumentFixtures.runs)
        for record in records {
            XCTAssertEqual(
                AllRunsView.speed(record), MRFormat.statusRate(record.tokensPerSecond))
        }
        XCTAssertEqual(
            Set(records.map(AllRunsView.speed)), ["12 s/token", "3.5 tok/s", "178 s/token"])
        #if os(iOS)
            let (width, place): (CGFloat, String) = (402, "iphone")
        #else
            let (width, place): (CGFloat, String) = (640, "mac")
        #endif
        for dark in [false, true] {
            let picture = try await InstrumentRender.draw(
                AllRunsView(records: records), width: width, dark: dark)
            try InstrumentRender.keep(
                picture, named: "\(place)-all-runs-\(dark ? "dark" : "light")", in: self)
        }
    }

    /// At an accessibility text size, values keep their place.
    func testThePanelDrawsAtTheLargestTextSizes() async throws {
        let (width, place) = InstrumentRender.widths[0]
        let picture = try await InstrumentRender.draw(
            panel(InstrumentFixtures.snapshot(.qwen4, .writing), model: .qwen4, header: false)
                .environment(\.dynamicTypeSize, .accessibility3),
            width: width, dark: false)
        try InstrumentRender.keep(
            picture, named: "\(place)-instruments-qwen4-writing-ax3-light", in: self)
    }
}

// MARK: - What the panel says

/// The panel's words and which parts show, read from the values it draws.
@MainActor
final class InstrumentPanelContentTests: XCTestCase {
    typealias F = InstrumentFixtures

    func testTheStageIsOneWord() {
        XCTAssertEqual(InstrumentStatus(snapshot: F.snapshot(.v41, .reading)).word, "Reading")
        XCTAssertEqual(InstrumentStatus(snapshot: F.snapshot(.v41, .writing)).word, "Writing")
        XCTAssertEqual(InstrumentStatus(snapshot: F.snapshot(.v41, .done)).word, "Done")
        XCTAssertEqual(InstrumentStatus(snapshot: F.snapshot(.v41, .stopped)).word, "Stopped")
        XCTAssertEqual(InstrumentStatus(snapshot: F.preparing()).word, "Preparing")

        let writing = InstrumentStatus(snapshot: F.snapshot(.qwen4, .writing))
        XCTAssertEqual(writing.trailing, "Token 15")
        XCTAssertEqual(writing.layerCaption, "Layer 18 of 40")
        XCTAssertEqual(writing.spokenValue, "Writing, Token 15, 17 of 40 layers")

        let reading = InstrumentStatus(snapshot: F.snapshot(.k3, .reading))
        XCTAssertEqual(reading.trailing?.hasPrefix("About "), true, reading.trailing ?? "")
        XCTAssertEqual(reading.trailing?.hasSuffix(" left"), true)

        let done = InstrumentStatus(snapshot: F.snapshot(.k3, .done))
        XCTAssertNil(done.trailing)
        XCTAssertNil(done.layerCaption, "a finished reply's bar says nothing beside it")
        XCTAssertEqual(done.spokenValue, "Done, 93 of 93 layers")
    }

    func testEachModelShowsTheTilesItsEngineReports() throws {
        let v41 = InstrumentTile.tiles(for: F.snapshot(.v41, .done))
        XCTAssertEqual(v41.map(\.kind), [.speed, .memory, .disk, .temperature])
        XCTAssertEqual(v41[0].value, "12 s/token")
        XCTAssertEqual(v41[0].caption, "13 tokens")
        XCTAssertEqual(v41[1].value, "14.7 GB", "a finished reply states its peak")
        XCTAssertEqual(v41[1].caption, "of 14.9 GB")
        XCTAssertEqual(v41[2].value, "1.04 GB/s")
        XCTAssertEqual(v41[2].caption, "11.7 GB/token")
        XCTAssertEqual(v41[3].value, "Normal")

        let writing = F.snapshot(.qwen4, .writing)
        let live = InstrumentTile.tiles(for: writing)
        XCTAssertEqual(live[0].value, "3.5 tok/s")
        XCTAssertGreaterThanOrEqual(live[0].samples.count, 2, "a live speed gauge has its trace")
        XCTAssertEqual(live[0].caption, MRFormat.tokens(writing.decodeTokensCompleted))
        XCTAssertEqual(live[0].spokenValue?.hasPrefix("3.5 tokens per second, "), true)

        let k3 = InstrumentTile.tiles(for: F.snapshot(.k3, .done))
        XCTAssertEqual(k3.last?.value, "Hot")
        XCTAssertEqual(k3.last?.tone, .attention)

        // Before the first token the speed tile is a placeholder.
        let reading = InstrumentTile.tiles(for: F.snapshot(.v41, .reading))
        XCTAssertEqual(reading.first?.kind, .speed)
        XCTAssertEqual(reading.first?.isPending, true)

        // With no temperature reported there is no tile for it.
        var unknown = F.snapshot(.qwen4, .done)
        unknown.telemetry = nil
        XCTAssertFalse(InstrumentTile.tiles(for: unknown).contains { $0.kind == .temperature })

        // An engine that does not count its reads has no Disk tile.
        let quiet = RunTelemetry(
            at: Date(), elapsed: 1, phase: "finished", tokensPerSecond: 2,
            generationStage: .terminal, bytes: ByteAccounting(totalBytesRead: 0),
            bytesPerSecond: nil, bytesPerToken: nil, byteAccountingReported: false,
            declaredBudgetBytes: 1, footprintBytes: 1, peakFootprintBytes: 1, residentBytes: 1,
            availableBytes: nil, mlxActiveBytes: 0, mlxCacheBytes: 0, mlxPeakBytes: 0,
            thermalState: .unknown, lowPowerMode: false, batteryLevel: nil)
        var snapshot = RunSnapshot()
        snapshot.state = .finished
        snapshot.apply(quiet)
        XCTAssertEqual(InstrumentTile.tiles(for: snapshot).map(\.kind), [.speed, .memory])

        XCTAssertTrue(InstrumentTile.preparing.allSatisfy(\.isPending))
    }

    func testAnOvershootIsAStateOfTheReply() throws {
        let snapshot = F.snapshot(.v41, .overshoot)
        let memory = InstrumentMemory(
            telemetry: try XCTUnwrap(snapshot.telemetry), latchedBreach: snapshot.budgetBreached)
        XCTAssertTrue(memory.breached)
        XCTAssertEqual(memory.overText, "Over the limit by 300 MB")
        XCTAssertEqual(memory.tileCaption, "over by 300 MB")
        XCTAssertEqual(
            InstrumentTile.tiles(for: snapshot).first { $0.kind == .memory }?.tone, .failure)
        XCTAssertTrue(memory.figures.contains { $0.label == "Peak" && $0.isFailure })
        XCTAssertNil(InstrumentMemory(
            telemetry: try XCTUnwrap(F.snapshot(.v41, .done).telemetry), latchedBreach: false
        ).overText)
    }

    func testAMismatchIsAStateOfTheReply() {
        let snapshot = F.snapshot(.qwen4, .mismatch)
        guard case .failed(let identity) = snapshot.accountingStatus else {
            return XCTFail("the fixture's bytes do not add up, and the check missed it")
        }
        XCTAssertFalse(identity.isEmpty)
        XCTAssertEqual(ByteAccountingRow.word(snapshot.accountingStatus), "Mismatch")
        XCTAssertEqual(ByteAccountingRow.word(.valid), "Balanced")
        XCTAssertEqual(ByteAccountingRow.word(.notReported), "Pending")
        XCTAssertEqual(F.snapshot(.qwen4, .done).accountingStatus, .valid)
    }

    func testTheSectionsShowWhenTheirEngineReportsThem() throws {
        // V4.1: no expert cache and no wait on disk.
        let v41 = F.snapshot(.v41, .done)
        XCTAssertFalse(ExpertCacheFigures.shows(v41.cache))
        XCTAssertTrue(DiskRows.rows(stalls: v41.stalls, readAhead: v41.readAhead).isEmpty)
        XCTAssertTrue(InstrumentPanelView.showsTime(v41))
        XCTAssertTrue(InstrumentPanelView.showsDisk(v41))

        // Qwen4: the cache, a rung plan with no next step, no wait on disk.
        let qwen4 = F.snapshot(.qwen4, .done)
        let cache = try XCTUnwrap(qwen4.cache)
        XCTAssertEqual(
            ExpertCacheFigures.figures(cache).map(\.label),
            ["Hit rate", "Reused", "Loaded", "Evicted", "Held"])
        XCTAssertEqual(ExpertCacheFigures.figures(cache).first?.value, "16.8%")
        XCTAssertTrue(DiskRows.rows(stalls: qwen4.stalls, readAhead: qwen4.readAhead).isEmpty)
        // The chat's plan shows while it is the reply's: same model, same limit.
        let rung = try XCTUnwrap(
            InstrumentPanelView.plan(F.budgetPlan(.qwen4), describes: qwen4),
            "the Qwen4 plan at the reply's limit")
        XCTAssertFalse(MemoryPlanText.parts(rung).isEmpty)
        XCTAssertNil(
            InstrumentPanelView.plan(F.budgetPlan(.k3), describes: qwen4), "another model's plan")
        var changed = qwen4
        changed.acceptance = RunAcceptance(
            handle: RunHandleID(), model: .qwen4_35BA3B, declaredBudgetBytes: 4_000_000_000,
            effectiveKnobs: RunKnobs(), artifactRoot: "/tmp/model", startedAt: F.start)
        XCTAssertNil(
            InstrumentPanelView.plan(F.budgetPlan(.qwen4), describes: changed),
            "a plan at another limit is not the reply's")

        // K3: the cache off, waiting on disk, read ahead, a change of temperature.
        let k3 = F.snapshot(.k3, .done)
        XCTAssertEqual(
            ExpertCacheFigures.figures(try XCTUnwrap(k3.cache)).map(\.value), ["Off", "132,960"])
        let rows = DiskRows.rows(stalls: k3.stalls, readAhead: k3.readAhead)
        XCTAssertEqual(
            rows.map(\.label), ["Waiting on disk", "Read ahead", "Largest read-ahead buffer"])
        XCTAssertEqual(rows[1].value, "99% of reads finished early")
        XCTAssertEqual(rows[2].value, "2.40 GB")
        XCTAssertEqual(
            TemperatureHistory.lines(k3.thermalTrail),
            ["Warm at 2:58, while reading", "Hot at 24:40, while writing"])
        XCTAssertTrue(TemperatureHistory.lines(v41.thermalTrail).isEmpty)

        // An idle panel has none of them.
        XCTAssertFalse(InstrumentPanelView.showsTime(RunSnapshot()))
        XCTAssertFalse(InstrumentPanelView.showsDisk(RunSnapshot()))
    }

    func testThePanelShowsTheReplyBeingWrittenOrTheLast() {
        let messages = F.messages(.v41)
        let writing = InstrumentReply.shown(
            chosen: nil, snapshot: F.snapshot(.v41, .writing), saved: messages)
        XCTAssertEqual(writing?.title, "Reply 3")
        XCTAssertEqual(writing?.source, .live)

        let done = InstrumentReply.shown(chosen: nil, snapshot: F.snapshot(.v41, .done), saved: messages)
        XCTAssertEqual(done?.title, "Reply 2", "the live reply is the last saved one")
        XCTAssertEqual(done?.source, .live)

        let relaunched = InstrumentReply.shown(chosen: nil, snapshot: RunSnapshot(), saved: messages)
        XCTAssertEqual(relaunched?.title, "Reply 2")
        guard case .saved = relaunched?.source else {
            return XCTFail("after a relaunch the last saved reply shows")
        }
        XCTAssertNil(InstrumentReply.shown(chosen: nil, snapshot: RunSnapshot(), saved: []))
    }

    func testShareRunRecordNamesTheTokenIDs() {
        let url = URL(fileURLWithPath: "/tmp/run.jsonl")
        XCTAssertEqual(
            InstrumentPanelView.shareTitle(RunRecordFile(url: url, containsTokenIDs: false)),
            "Share Run Record…")
        XCTAssertEqual(
            InstrumentPanelView.shareTitle(RunRecordFile(url: url, containsTokenIDs: true)),
            "Share Run Record with Token IDs…")
    }

    func testTheLayerBarFillsItsWidth() {
        let narrow = LayerLadderGeometry.metrics(availableWidth: 288, cellCount: 93)
        XCTAssertEqual(narrow.spacing, 1)
        XCTAssertEqual(narrow.occupiedWidth(cellCount: 93), 288, accuracy: 0.001)
        XCTAssertGreaterThanOrEqual(narrow.cellWidth, 2)
        let wide = LayerLadderGeometry.metrics(availableWidth: 360, cellCount: 40)
        XCTAssertEqual(wide.spacing, 2)
        XCTAssertEqual(wide.occupiedWidth(cellCount: 40), 360, accuracy: 0.001)
    }

    /// Instruments' two files carry none of the old panel's devices: no chips,
    /// no info buttons, no capitals, no dash standing for a value, no em dash
    /// and no middle dot.
    func testThePanelSourcesCarryNoneOfTheOldDevices() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources")
        for path in [
            "Screens/InstrumentPanelView.swift", "DesignSystem/Components/Instruments.swift",
        ] {
            let source = try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8)
            for banned in [
                "StatusChip(", "HelpTip(", "mrLabel(", ".textCase(.uppercase)", "MRType.",
                "\"\u{2014}\"", "\u{2014}", "\u{00B7}", "Byte counts", "mrCard(",
            ] {
                XCTAssertFalse(source.contains(banned), "\(path) contains \(banned)")
            }
        }
    }
}

#if os(macOS)
    /// A two-sided chat turn whose model half is Markdown, drawn.
    @MainActor
    final class FootprintAndAnswerRenderTests: XCTestCase {

        @discardableResult
        private func write(_ image: NSImage, named name: String) throws -> URL {
            let directory = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("minirun-v41-footprint", isDirectory: true)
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

        func testAChatTurnDrawsItsMarkdown() throws {
            let answer = """
                The capital of Austria is **Vienna** (German: *Wien*).

                A few notes:

                - It has been the capital since **1920**
                - The endonym is `Wien`

                ```swift
                let capital = "Vienna"
                ```
                """
            let turn = VStack(alignment: .leading, spacing: MRSpace.s5) {
                MessageBlock(
                    message: Message(
                        role: .user,
                        text: "What is the capital of Austria? Keep the **asterisks** I typed."),
                    modelName: "DeepSeek V4.1")
                MessageBlock(
                    message: Message(role: .assistant, text: answer),
                    modelName: "DeepSeek V4.1")
                StreamingText(
                    text: "The capital of Austria is **Vien", isStreaming: true)
            }

            for scheme in [ColorScheme.light, ColorScheme.dark] {
                let drawn = try render(turn, width: 620, scheme: scheme)
                let url = try write(drawn, named: "chat-turn-\(scheme)")
                XCTAssertGreaterThan(drawn.size.width, 0, "\(scheme) \(url.path)")
                XCTAssertGreaterThan(
                    drawn.size.height, 240,
                    "\(scheme): the turn drew almost nothing")

                // The same source through the old path. The two pictures must
                // not be the same picture: that is the whole of the defect,
                // and pixels are the only place it showed.
                let flat = try render(
                    Text(answer).font(MRTextStyle.body.font)
                        .fixedSize(horizontal: false, vertical: true),
                    width: 620, scheme: scheme)
                let drawnAnswer = try render(
                    ReplyText(source: answer), width: 620, scheme: scheme)
                XCTAssertNotEqual(
                    drawnAnswer.tiffRepresentation, flat.tiffRepresentation,
                    "\(scheme): the answer rendered as one flat run of source text")
            }
        }
    }
#endif

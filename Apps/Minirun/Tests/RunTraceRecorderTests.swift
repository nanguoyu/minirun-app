import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import SwiftUI
import XCTest

#if canImport(UIKit)
    import UIKit
#endif

@testable import MinirunApp

/// The flight recorder: what it writes, when it writes it, and what it keeps.
///
/// Every assertion here is about a file that survives the process, because that
/// is the whole of the feature. A Jetsam kill produces no terminal event and no
/// chance to flush, so a trace is only worth having if the line that returned
/// is the line the kernel has.
final class RunTraceRecorderTests: XCTestCase {

    private var directory = URL(fileURLWithPath: NSTemporaryDirectory())

    override func setUpWithError() throws {
        directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-run-traces-\(UUID().uuidString)", isDirectory: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func start(at date: Date = Date()) -> RunTraceRecorder.Start {
        RunTraceRecorder.Start(
            at: date, conversation: UUID().uuidString, model: "deepseek-v41-flash",
            scale: "product", declaredBudgetBytes: 1_900_000_000, maximumNewTokens: 64,
            promptTokenCount: 11, policy: nil, pinPlan: nil,
            footprintBytes: 1_000, residentBytes: 2_000, availableBytes: 5_000_000_000,
            gitRevision: "abcdef")
    }

    private func sample(elapsed: TimeInterval, block: Int?) -> RunTraceRecorder.Sample {
        RunTraceRecorder.Sample(
            elapsed: elapsed, stage: "prefill", phase: "prefill", block: block,
            blockCount: 40, footprintBytes: 3_000, residentBytes: 4_000,
            budgetedFootprintBytes: 1_500, peakFootprintBytes: 1_600,
            entryFootprintBytes: 900, declaredBudgetBytes: 1_900_000_000,
            availableBytes: 4_000_000_000, mlxActiveBytes: 10, mlxCacheBytes: 20,
            sentryChecks: 7, sentryWorstOvershootBytes: 0, tokens: 0)
    }

    private func lines(in url: URL) throws -> [[String: Any]] {
        let text = try String(contentsOf: url, encoding: .utf8)
        return try text.split(separator: "\n").map { line in
            let object = try JSONSerialization.jsonObject(
                with: Data(line.utf8), options: [])
            return try XCTUnwrap(object as? [String: Any])
        }
    }

    /// A trace is NDJSON: one object per line, `start`, then samples, then
    /// `end`, and each of them readable on its own.
    func testATraceIsOneJSONObjectPerLineInTheOrderTheRunProducedThem() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        recorder.record(sample(elapsed: 0.5, block: 3))
        recorder.record(sample(elapsed: 1.5, block: 14))
        recorder.record(
            RunTraceRecorder.End(
                at: Date(), elapsed: 2, outcome: "finished", tokens: 1,
                peakFootprintBytes: 1_600, budgetRespected: true, namedError: nil))

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, [
            "start", "sample", "sample", "end",
        ])
        XCTAssertEqual(objects[0]["model"] as? String, "deepseek-v41-flash")
        XCTAssertEqual(objects[0]["scale"] as? String, "product")
        XCTAssertEqual(objects[1]["block"] as? Int, 3)
        // Both footprints, on every sample: `phys_footprint` is what iOS
        // enforces against and `resident_size` is roughly what a Jetsam report
        // prints, and a trace that carried one of them could not say which grew.
        XCTAssertEqual(objects[2]["footprintBytes"] as? UInt64, 3_000)
        XCTAssertEqual(objects[2]["residentBytes"] as? UInt64, 4_000)
        XCTAssertEqual(objects[2]["budgetedFootprintBytes"] as? UInt64, 1_500)
        XCTAssertEqual(objects[2]["sentryChecks"] as? UInt64, 7)
        XCTAssertEqual(objects[3]["outcome"] as? String, "finished")
    }

    /// **A killed run leaves the lines it had already written.**
    ///
    /// Checked by reading the file from a second handle while the recorder is
    /// still open, which is the closest a test can stand to `SIGKILL`: if a
    /// line were buffered in the process, it would not be there.
    func testEveryLineIsOnDiskBeforeTheCallReturns() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        XCTAssertEqual(try lines(in: recorder.url).count, 1)
        recorder.record(sample(elapsed: 0.5, block: 1))
        XCTAssertEqual(try lines(in: recorder.url).count, 2)
        recorder.record(sample(elapsed: 0.9, block: 2))
        let midRun = try lines(in: recorder.url)
        XCTAssertEqual(midRun.count, 3)
        XCTAssertEqual(midRun.last?["kind"] as? String, "sample")
        XCTAssertNil(
            midRun.last?["outcome"],
            "a trace with no end line is what a kill looks like, and that is the point")
    }

    /// The newest twenty stay. An app container a person has to copy off a
    /// phone is not a place to accumulate a file per chat forever.
    func testOnlyTheNewestTracesAreKept() throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        var written: [URL] = []
        for index in 0..<25 {
            let url = directory.appendingPathComponent("trace-\(index).ndjson")
            try Data("{}\n".utf8).write(to: url)
            try manager.setAttributes(
                [.modificationDate: Date(timeIntervalSince1970: Double(index))], ofItemAtPath: url.path)
            written.append(url)
        }
        // A recorder prunes to `keep - 1` before opening its own file, so the
        // directory holds exactly `keep` traces once the new one exists.
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())

        let remaining = try manager.contentsOfDirectory(atPath: directory.path)
            .filter { $0.hasSuffix(".ndjson") }
        XCTAssertEqual(remaining.count, RunTraceRecorder.Retention.keep)
        XCTAssertTrue(remaining.contains(recorder.url.lastPathComponent))
        XCTAssertTrue(
            remaining.contains("trace-24.ndjson"), "the newest of the old traces stays")
        XCTAssertFalse(
            remaining.contains("trace-0.ndjson"), "the oldest does not")
    }

    /// The name a `devicectl` pull produces: the conversation, then when the
    /// run started, with no colon in it.
    func testTheFilenameNamesTheConversationAndTheStart() {
        let id = UUID(uuidString: "3F2504E0-4F89-11D3-9A0C-0305E82C3301")!
        let name = RunTraceRecorder.filename(
            conversationID: id, startedAt: Date(timeIntervalSince1970: 1_789_000_000))
        XCTAssertTrue(name.hasPrefix("3F2504E0-4F89-11D3-9A0C-0305E82C3301-"))
        XCTAssertTrue(name.hasSuffix(".ndjson"))
        XCTAssertFalse(name.contains(":"))
        XCTAssertTrue(name.contains("T"), "the timestamp is ISO 8601's basic form")
    }

    // MARK: The heartbeat

    /// **The silence this closes.**
    ///
    /// The recorder used to write a `sample` per telemetry event, and a V4.1
    /// runner published its first telemetry after the first block of the first
    /// pass — after the artifact was opened, forty-one manifests reconciled and
    /// the model built. On 2026-09-11 the owner's iPhone was killed three times
    /// inside that silence and left traces with a start line and nothing else.
    /// The heartbeat samples whether or not the runner has said anything.
    func testTheHeartbeatWritesSamplesWithNoRunnerEventAtAll() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        var footprint: UInt64 = 1_000_000
        recorder.beginHeartbeat(
            declaredBudgetBytes: 1_900_000_000,
            startedAt: Date(timeIntervalSince1970: 100),
            interval: 3_600,  // never fires on its own; the body is driven below
            memory: {
                footprint += 268_435_456
                return (footprint: footprint, resident: footprint / 2, available: 6_000_000_000)
            },
            now: { Date(timeIntervalSince1970: 100.4) })

        // Three heartbeats, all of them before the runner has produced one
        // event: this is exactly the stretch the phone died in.
        for _ in 0..<3 { recorder.recordHeartbeatSample() }

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, [
            "start", "sample", "sample", "sample",
        ])
        XCTAssertEqual(
            objects.dropFirst().map { $0["source"] as? String },
            ["timer", "timer", "timer"])
        // The stage nobody had told it yet, which is the truthful one.
        XCTAssertEqual(objects[1]["stage"] as? String, "preparing")
        XCTAssertEqual(objects[1]["phase"] as? String, "submitted")
        XCTAssertEqual(objects[1]["footprintBytes"] as? UInt64, 269_435_456)
        XCTAssertEqual(objects[3]["footprintBytes"] as? UInt64, 806_306_368)
        XCTAssertEqual(objects[2]["residentBytes"] as? UInt64, 268_935_456)
        XCTAssertEqual(
            try XCTUnwrap(objects[1]["elapsed"] as? Double), 0.4, accuracy: 1e-6)
        XCTAssertEqual(objects[1]["declaredBudgetBytes"] as? UInt64, 1_900_000_000)
        XCTAssertNil(objects[1]["block"], "preparation is not inside a block")
    }

    /// A shared record carries what the Instruments panel showed for each
    /// pass, and how much of the process the system held compressed, so the
    /// next device run answers "where did a token go" without a screenshot.
    func testARecordCarriesEachPassesSplitAndTheCompressedPages() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        recorder.beginHeartbeat(
            declaredBudgetBytes: 6_733_862_242,
            startedAt: Date(timeIntervalSince1970: 0),
            interval: 3_600,
            memory: { (footprint: 4_500_000_000, resident: 800_000_000, available: nil) },
            compressed: { 2_100_000_000 },
            now: { Date(timeIntervalSince1970: 1) })
        recorder.recordHeartbeatSample()
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(
                    passKind: .decode, passIndex: 3, passSeconds: 16.9,
                    terms: [
                        RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 10.1, count: 40),
                        RunPhaseTerm(name: RunPhaseTermName.deterministicRead, seconds: 2.6),
                        RunPhaseTerm(name: RunPhaseTermName.deterministicRead, seconds: 0.1),
                        RunPhaseTerm(
                            name: RunPhaseTermName.stagedRead, seconds: 5.4,
                            isInsidePass: false),
                    ])))
        recorder.endHeartbeat()

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "sample", "pass"])
        XCTAssertEqual(objects[1]["compressedBytes"] as? UInt64, 2_100_000_000)
        let pass = objects[2]
        XCTAssertEqual(pass["index"] as? Int, 3)
        XCTAssertEqual(pass["prefill"] as? Bool, false)
        XCTAssertEqual(try XCTUnwrap(pass["seconds"] as? Double), 16.9, accuracy: 1e-9)
        let terms = try XCTUnwrap(pass["terms"] as? [String: Double])
        XCTAssertEqual(try XCTUnwrap(terms["expertIOWait"]), 10.1, accuracy: 1e-9)
        XCTAssertEqual(
            try XCTUnwrap(terms["deterministicRead"]), 2.7, accuracy: 1e-9,
            "a term the runner named twice is summed")
        XCTAssertNil(terms["stagedRead"], "work beside the pass is not inside it")
        let beside = try XCTUnwrap(pass["beside"] as? [String: Double])
        XCTAssertEqual(try XCTUnwrap(beside["stagedRead"]), 5.4, accuracy: 1e-9)
        XCTAssertEqual(
            RunTraceRecorder.contents(of: recorder.url), .noTokenIDs,
            "a pass line holds no token id")
    }

    /// A pass line of Qwen4's native pass carries the GPU's seconds executing
    /// its layers and the command buffers the host waited for, beside the
    /// pass under `nativeLayerGPU`; a pass line of MLX's pass has neither,
    /// and a line written before the field still reads.
    func testANativePassLineCarriesTheGPUSecondsAndTheWaits() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        let inside = [
            RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.094, count: 40),
            RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.031),
        ]
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(
                    passKind: .decode, passIndex: 4, passSeconds: 0.2,
                    terms: inside + [
                        RunPhaseTerm(
                            name: "nativeLayerGPU", seconds: 0.071, count: 40,
                            isInsidePass: false)
                    ])))
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(passKind: .decode, passIndex: 5, passSeconds: 0.2, terms: inside)))

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "pass", "pass"])
        let native = objects[1]
        let beside = try XCTUnwrap(native["beside"] as? [String: Double])
        XCTAssertEqual(try XCTUnwrap(beside["nativeLayerGPU"]), 0.071, accuracy: 1e-9)
        let counts = try XCTUnwrap(native["besideCounts"] as? [String: Int])
        XCTAssertEqual(counts, ["nativeLayerGPU": 40])
        let terms = try XCTUnwrap(native["terms"] as? [String: Double])
        XCTAssertEqual(Set(terms.keys), ["gpuWait", "expertIOWait"])
        XCTAssertNil(objects[2]["beside"], "MLX's pass measures no GPU seconds")
        XCTAssertNil(objects[2]["besideCounts"])

        // A pass line written before the field.
        let older = """
            {"kind":"pass","index":7,"prefill":false,"seconds":0.51,\
            "terms":{"gpuWait":0.231},"beside":{"stagedRead":0.1}}
            """
        let decoded = try JSONDecoder().decode(RunTraceRecorder.Pass.self, from: Data(older.utf8))
        XCTAssertEqual(decoded.beside, ["stagedRead": 0.1])
    }

    /// A reply's first native decode pass carries one layer of each kind
    /// dispatch by dispatch, each dispatch's name, GPU seconds and bytes
    /// read; the reply's other passes carry none, and a line written before
    /// the field still reads.
    func testAProfiledPassLineCarriesItsLayersDispatches() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        let terms = [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.094, count: 42)]
        let profiles = [
            RunDispatchProfile(
                layer: 20, kind: "gatedDeltaNet",
                dispatches: [
                    .init(name: "Gated DeltaNet in", gpuSeconds: 0.000_098, readBytes: 26_900_000),
                    .init(name: "top k", gpuSeconds: 0.000_012, readBytes: 512),
                ]),
            RunDispatchProfile(
                layer: 23, kind: "sparseAttention",
                dispatches: [.init(name: "QSA attention", gpuSeconds: 0.000_021, readBytes: 65_536)]),
        ]
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(
                    passKind: .decode, passIndex: 1, passSeconds: 0.2, terms: terms,
                    dispatchProfiles: profiles)))
        recorder.record(
            RunTraceRecorder.Pass(RunPhaseSummary(passKind: .decode, passIndex: 2, passSeconds: 0.2, terms: terms)))

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "pass", "pass"])
        let written = try XCTUnwrap(objects[1]["dispatchProfiles"] as? [[String: Any]])
        XCTAssertEqual(written.map { $0["layer"] as? Int }, [20, 23])
        XCTAssertEqual(written.map { $0["kind"] as? String }, ["gatedDeltaNet", "sparseAttention"])
        let dispatches = try XCTUnwrap(written[0]["dispatches"] as? [[String: Any]])
        XCTAssertEqual(dispatches.map { $0["name"] as? String }, ["Gated DeltaNet in", "top k"])
        XCTAssertEqual(try XCTUnwrap(dispatches[0]["gpuSeconds"] as? Double), 0.000_098, accuracy: 1e-12)
        XCTAssertEqual(dispatches[0]["readBytes"] as? Int, 26_900_000)
        XCTAssertNil(objects[2]["dispatchProfiles"], "only the profiled pass carries a profile")
        let decoded = try JSONDecoder().decode(
            RunTraceRecorder.Pass.self, from: JSONSerialization.data(withJSONObject: objects[1]))
        XCTAssertEqual(decoded.dispatchProfiles, profiles)

        let older = """
            {"kind":"pass","index":7,"prefill":false,"seconds":0.51,"terms":{"gpuWait":0.231}}
            """
        XCTAssertNil(try JSONDecoder().decode(RunTraceRecorder.Pass.self, from: Data(older.utf8)).dispatchProfiles)
    }

    /// A decode pass line carries the FMA sample run after the pass: its
    /// FMAs, GPU seconds, rate and host seconds; a pass without one has no
    /// such key, and a
    /// line written before the field reads with none.
    func testADecodePassLineCarriesItsFMASample() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        let terms = [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.04, count: 40)]
        let sample = RunFMASample(fmas: 335_544_320, gpuSeconds: 0.000_1, hostSeconds: 0.000_3)
        recorder.record(
            RunTraceRecorder.Pass(RunPhaseSummary(passKind: .prefill, passIndex: 0, passSeconds: 1.5, terms: terms)))
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(passKind: .decode, passIndex: 1, passSeconds: 0.045, terms: terms, fmaSample: sample)))

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "pass", "pass"])
        XCTAssertNil(objects[1]["fmaSample"])
        let written = try XCTUnwrap(objects[2]["fmaSample"] as? [String: Any])
        XCTAssertEqual(written["fmas"] as? Int, 335_544_320)
        XCTAssertEqual(try XCTUnwrap(written["gpuSeconds"] as? Double), 0.000_1, accuracy: 1e-15)
        XCTAssertEqual(try XCTUnwrap(written["gigaFMAsPerSecond"] as? Double), 3_355.443_2, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(written["hostSeconds"] as? Double), 0.000_3, accuracy: 1e-15)
        let decoded = try JSONDecoder().decode(
            RunTraceRecorder.Pass.self, from: JSONSerialization.data(withJSONObject: objects[2]))
        XCTAssertEqual(decoded.fmaSample, sample)

        let older = """
            {"kind":"pass","index":7,"prefill":false,"seconds":0.51,"terms":{"gpuWait":0.231}}
            """
        XCTAssertNil(try JSONDecoder().decode(RunTraceRecorder.Pass.self, from: Data(older.utf8)).fmaSample)
    }

    /// A pass line says how the pass's experts were read when the runner
    /// counted it, and has no such key when it did not; a pass line written
    /// before the field existed still reads.
    func testAPassLineCarriesHowItsExpertsWereRead() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        let reads = RunExpertReads(
            tileReads: 0, bundleReads: 190, missedExperts: 190, bytes: 339_000_000,
            readSeconds: 0.74, queueSeconds: 0.11, maxInFlight: 18)
        let terms = [RunPhaseTerm(name: RunPhaseTermName.expertIOWait, seconds: 0.23)]
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(
                    passKind: .decode, passIndex: 5, passSeconds: 0.51, terms: terms,
                    expertReads: reads)))
        recorder.record(
            RunTraceRecorder.Pass(
                RunPhaseSummary(passKind: .decode, passIndex: 6, passSeconds: 0.5, terms: terms)))

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "pass", "pass"])
        let written = try XCTUnwrap(objects[1]["expertReads"] as? [String: Any])
        XCTAssertEqual(written["bundleReads"] as? Int, 190)
        XCTAssertEqual(written["tileReads"] as? Int, 0)
        XCTAssertEqual(written["missedExperts"] as? Int, 190)
        XCTAssertEqual(written["bytes"] as? Int, 339_000_000)
        XCTAssertEqual(try XCTUnwrap(written["readSeconds"] as? Double), 0.74, accuracy: 1e-9)
        XCTAssertEqual(try XCTUnwrap(written["queueSeconds"] as? Double), 0.11, accuracy: 1e-9)
        XCTAssertEqual(written["maxInFlight"] as? Int, 18)
        XCTAssertNil(objects[2]["expertReads"], "not counted is absent")
        XCTAssertEqual(RunTraceRecorder.contents(of: recorder.url), .noTokenIDs)

        // The pass line of the 2026-12-11 phone record, before the field.
        let older = """
            {"kind":"pass","index":7,"prefill":false,"seconds":0.51,\
            "terms":{"expertIOWait":0.231},"drafted":1,"accepted":1}
            """
        let decoded = try JSONDecoder().decode(RunTraceRecorder.Pass.self, from: Data(older.utf8))
        XCTAssertEqual(decoded.index, 7)
        XCTAssertNil(decoded.expertReads)
        let roundTrip = try JSONDecoder().decode(
            RunTraceRecorder.Pass.self,
            from: JSONSerialization.data(withJSONObject: objects[1]))
        XCTAssertEqual(roundTrip.expertReads, reads)
    }

    /// The knobs a run was accepted with, the dense read-ahead among them, so
    /// a record says whether the read-ahead ran.
    func testARecordSaysWhatReadAheadTheRunWasAcceptedWith() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        var knobs = RunKnobs()
        knobs.queueDepth = 4
        knobs.deterministicReadAheadLayers = 1
        knobs.readAheadReserveBytes = 344_010_968
        recorder.record(
            RunTraceRecorder.Accepted(
                elapsed: 6.2, declaredBudgetBytes: 2_033_000_000, knobs: knobs))
        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "accepted"])
        let stated = try XCTUnwrap(objects[1]["knobs"] as? [String: Any])
        XCTAssertEqual(stated["deterministicReadAheadLayers"] as? Int, 1)
        XCTAssertEqual(stated["readAheadReserveBytes"] as? UInt64, 344_010_968)
        XCTAssertEqual(stated["queueDepth"] as? Int, 4)
        XCTAssertEqual(RunTraceRecorder.contents(of: recorder.url), .noTokenIDs)
    }

    /// A timer line repeats the run-basis numbers the runner last published,
    /// and says so with `source`, so a reader is never left joining lines to
    /// find out what a footprint should be compared against.
    func testATimerLineCarriesTheBasisTheRunnerLastPublished() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        recorder.beginHeartbeat(
            declaredBudgetBytes: 1_900_000_000,
            startedAt: Date(timeIntervalSince1970: 0),
            interval: 3_600,
            memory: { (footprint: 7_000, resident: 8_000, available: nil) },
            now: { Date(timeIntervalSince1970: 2) })

        recorder.noteStage(.prefill, phase: "prefill", block: (block: 12, count: 40))
        recorder.noteRunnerState(
            telemetry(stage: .prefill, phase: "prefill"),
            block: (block: 12, count: 40), tokens: 0)
        let line = try XCTUnwrap(recorder.recordHeartbeatSample())

        XCTAssertEqual(line.source, "timer")
        XCTAssertEqual(line.stage, "prefill")
        XCTAssertEqual(line.block, 12)
        XCTAssertEqual(line.blockCount, 40)
        // Measured by the recorder itself.
        XCTAssertEqual(line.footprintBytes, 7_000)
        XCTAssertEqual(line.residentBytes, 8_000)
        // Carried from the runner: 3,000 absolute less a 900-byte floor.
        XCTAssertEqual(line.budgetedFootprintBytes, 2_100)
        XCTAssertEqual(line.peakFootprintBytes, 1_600)
        XCTAssertEqual(line.entryFootprintBytes, 900)
        XCTAssertEqual(line.elapsed, 2)
        // Not visible from the App, and a zero that looked measured would be
        // worse than one `source` tells a reader to skip.
        XCTAssertEqual(line.mlxActiveBytes, 0)
        XCTAssertEqual(line.mlxCacheBytes, 0)
    }

    /// A real `DispatchSourceTimer`, actually firing, on a queue that is not the
    /// main one — because the main actor is exactly what is blocked when this
    /// matters.
    func testTheHeartbeatFiresOnItsOwnQueueWithoutBeingDriven() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        let fired = expectation(description: "the heartbeat sampled on its own")
        // Four, so that three of them have certainly finished writing by the
        // time the wait returns: the reading is taken before the line is
        // appended, not after.
        fired.expectedFulfillmentCount = 4
        fired.assertForOverFulfill = false
        recorder.beginHeartbeat(
            declaredBudgetBytes: 1_900_000_000,
            interval: 0.02,
            memory: {
                fired.fulfill()
                return (footprint: 1, resident: 2, available: nil)
            })
        wait(for: [fired], timeout: 5)

        recorder.endHeartbeat()
        // Let whatever reading was already in flight finish its line.
        Thread.sleep(forTimeInterval: 0.15)
        let afterStopping = try lines(in: recorder.url).count
        XCTAssertGreaterThanOrEqual(
            afterStopping, 4, "a start line and at least three heartbeats")

        // Nothing more is written once it is stopped, and stopping twice is not
        // an error: the terminal path may reach it from either direction.
        recorder.endHeartbeat()
        Thread.sleep(forTimeInterval: 0.15)
        XCTAssertEqual(try lines(in: recorder.url).count, afterStopping)
    }

    /// The end line stops the heartbeat, so a trace that has said how the run
    /// ended cannot grow another sample after it.
    func testTheEndLineStopsTheHeartbeat() throws {
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        recorder.beginHeartbeat(
            declaredBudgetBytes: 1_900_000_000,
            interval: 0.01,
            memory: { (footprint: 1, resident: 2, available: nil) })
        recorder.record(
            RunTraceRecorder.End(
                at: Date(), elapsed: 1, outcome: "finished", tokens: 1,
                peakFootprintBytes: 10, budgetRespected: true, namedError: nil))
        Thread.sleep(forTimeInterval: 0.2)

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.last?["kind"] as? String, "end")
        XCTAssertEqual(
            objects.filter { ($0["kind"] as? String) == "end" }.count, 1)
    }

    private func telemetry(
        stage: RunGenerationStage, phase: String
    ) -> RunTelemetry {
        RunTelemetry(
            at: Date(), elapsed: 1, phase: phase, tokensPerSecond: nil,
            generationStage: stage,
            bytes: ByteAccounting(totalBytesRead: 0), bytesPerSecond: nil,
            bytesPerToken: nil,
            declaredBudgetBytes: 1_900_000_000,
            footprintBytes: 3_000, peakFootprintBytes: 1_600,
            entryFootprintBytes: 900,
            residentBytes: 4_000, availableBytes: nil,
            mlxActiveBytes: 10, mlxCacheBytes: 20, mlxPeakBytes: 30,
            thermalState: .nominal, lowPowerMode: false, batteryLevel: nil)
    }

    // MARK: The run record

    private struct RecordedRun {
        let url: URL
        let objects: [[String: Any]]
        let ids: [Int]
        let text: String
    }

    /// A real controller drives a mock run into a real recorder, and the file
    /// it leaves is read back as a person on a Mac would read it.
    @MainActor
    private func recordARun(recordsTokenIDs: Bool) async throws -> RecordedRun {
        let entry = CatalogFixtures.deepseekV4Flash
        let conversationID = UUID()
        let startedAt = Date()
        let recorder = try XCTUnwrap(
            RunTraceRecorder(
                directory: directory, conversationID: conversationID, startedAt: startedAt,
                recordsTokenIDs: recordsTokenIDs))
        let runner = MockDecodeRunner(entry: entry, reviewSeconds: 1)
        let request = RunRequest(
            model: entry.id,
            artifact: ArtifactReference(root: URL(fileURLWithPath: "/tmp/model")),
            prompt: .tokenIDs(Self.promptIDs),
            memoryBudgetBytes: DeepSeekV4ProductMemoryBudget.minimumBudgetBytes,
            maximumNewTokens: min(3, DeepSeekV4ProductMemoryBudget.maximumNewTokens),
            workingDirectory: URL(fileURLWithPath: NSTemporaryDirectory()))
        let controller = RunController()
        let ended = expectation(description: "turn ended")
        controller.onTurnEnded = { _ in ended.fulfill() }
        controller.start(
            runner: runner, request: request, linkCeiling: nil,
            layerCount: 43, storedBytesPerLayer: 1_200_000_000,
            widenedBytesPerLayer: 2_400_000_000,
            trace: recorder,
            traceStart: AppModel.traceStart(
                conversationID: conversationID, startedAt: startedAt, request: request,
                runner: runner, recordsTokenIDs: recordsTokenIDs, pinPlan: nil,
                statedBudgetBytes: 2_500_000_000, deviceCeilingBytes: 36_000_000_000))
        await fulfillment(of: [ended], timeout: 60)
        let ids = controller.snapshot.tokens.map(\.tokenID)
        let pieces = controller.snapshot.tokens.compactMap(\.text)
        controller.clear()
        XCTAssertFalse(ids.isEmpty)
        XCTAssertEqual(
            RunTraceRecorder.latestTrace(in: directory, conversationID: conversationID),
            recorder.url, "the file the panel shares is this one")
        let text = try String(contentsOf: recorder.url, encoding: .utf8)
        // Never text: no line carries a token's text, whichever kind of trace.
        for piece in pieces where piece.count > 2 {
            XCTAssertFalse(text.contains("\"\(piece)\""), "a token's text is not recorded")
        }
        return RecordedRun(
            url: recorder.url, objects: try lines(in: recorder.url), ids: ids, text: text)
    }

    private static let promptIDs = [17529, 8448, 1997]

    /// **What a shared run record holds by default**: everything an
    /// experiment record needs, and of the conversation only counts and a
    /// SHA-256 of each id sequence. Ids decode to the text, so none is here.
    @MainActor
    func testAFinishedRunLeavesARecordWithDigestsAndNoIds() async throws {
        let run = try await recordARun(recordsTokenIDs: false)
        let start = try XCTUnwrap(run.objects.first)
        XCTAssertEqual(start["kind"] as? String, "start")
        XCTAssertEqual(start["format"] as? Int, RunTraceRecorder.format)
        XCTAssertEqual(start["containsTokenIDs"] as? Bool, false)
        XCTAssertNil(start["promptTokenIDs"])
        XCTAssertEqual(start["promptTokenCount"] as? Int, 3)
        XCTAssertEqual(
            start["promptTokenIDsSHA256"] as? String,
            RunTraceRecorder.digest(of: Self.promptIDs))
        XCTAssertEqual(
            start["declaredBudgetBytes"] as? UInt64,
            DeepSeekV4ProductMemoryBudget.minimumBudgetBytes)
        XCTAssertEqual(start["statedBudgetBytes"] as? UInt64, 2_500_000_000)
        XCTAssertEqual(start["deviceCeilingBytes"] as? UInt64, 36_000_000_000)
        let build = try XCTUnwrap(start["build"] as? [String: Any])
        XCTAssertEqual(build["gitRevision"] as? String, BuildInfo.gitRevision)
        XCTAssertNotNil(build["version"] as? String, "the host App's marketing version")
        let device = try XCTUnwrap(start["device"] as? [String: Any])
        XCTAssertNotNil(device["model"] as? String)
        XCTAssertNotNil(device["osVersion"] as? String)
        #if os(iOS)
            XCTAssertEqual(device["osName"] as? String, "iOS")
        #else
            XCTAssertEqual(device["osName"] as? String, "macOS")
        #endif
        // A reference with no verification authority has no publication to name.
        XCTAssertNil(start["publication"])

        let tokens = run.objects.filter { ($0["kind"] as? String) == "token" }
        XCTAssertEqual(tokens.count, run.ids.count)
        XCTAssertTrue(tokens.allSatisfy { $0["id"] == nil }, "no id on a token line")
        XCTAssertEqual(tokens.first?["prefill"] as? Bool, true)
        XCTAssertTrue(tokens.allSatisfy { $0["seconds"] is Double })

        let end = try XCTUnwrap(run.objects.last)
        XCTAssertEqual(end["kind"] as? String, "end")
        XCTAssertEqual(end["outcome"] as? String, "finished")
        XCTAssertNil(end["tokenIDs"])
        XCTAssertEqual(end["tokens"] as? Int, run.ids.count)
        XCTAssertEqual(end["tokenIDsSHA256"] as? String, RunTraceRecorder.digest(of: run.ids))
        XCTAssertEqual(
            end["declaredBudgetBytes"] as? UInt64,
            DeepSeekV4ProductMemoryBudget.minimumBudgetBytes)
        XCTAssertNotNil(end["peakFootprintBytes"] as? UInt64)
        XCTAssertNotNil(end["budgetRespected"] as? Bool)
        XCTAssertNotNil(end["prefillSeconds"] as? Double)
        XCTAssertNotNil(end["decodeSeconds"] as? Double)
        XCTAssertNotNil(end["thermalState"] as? String)
        XCTAssertNotNil(end["thermalTrail"] as? [Any])
        XCTAssertFalse(run.objects.contains { $0["text"] != nil })
        XCTAssertFalse(RunTraceRecorder.containsTokenIDs(run.url))
        XCTAssertEqual(
            RunRecordFile(url: run.url, containsTokenIDs: false).shareTitle, "Share Run Record…")
    }

    /// With the development setting on, for a gate run, the ids are recorded
    /// as well as their digests, and the start line says so.
    @MainActor
    func testWithTheDevelopmentSettingOnTheRecordCarriesTheIds() async throws {
        let run = try await recordARun(recordsTokenIDs: true)
        let start = try XCTUnwrap(run.objects.first)
        XCTAssertEqual(start["containsTokenIDs"] as? Bool, true)
        XCTAssertEqual(start["promptTokenIDs"] as? [Int], Self.promptIDs)
        XCTAssertEqual(
            start["promptTokenIDsSHA256"] as? String,
            RunTraceRecorder.digest(of: Self.promptIDs))
        let tokens = run.objects.filter { ($0["kind"] as? String) == "token" }
        XCTAssertEqual(tokens.compactMap { $0["id"] as? Int }, run.ids)
        let end = try XCTUnwrap(run.objects.last)
        XCTAssertEqual(end["tokenIDs"] as? [Int], run.ids)
        XCTAssertEqual(end["tokenIDsSHA256"] as? String, RunTraceRecorder.digest(of: run.ids))
        XCTAssertTrue(RunTraceRecorder.containsTokenIDs(run.url))
        XCTAssertEqual(
            RunRecordFile(url: run.url, containsTokenIDs: true).shareTitle,
            "Share Run Record with Token IDs…")
    }

    // MARK: Deciding from the contents, failing closed

    private func writeTrace(_ lines: [String], named name: String? = nil) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(
            name ?? RunTraceRecorder.filename(conversationID: UUID(), startedAt: Date()))
        try Data((lines.joined(separator: "\n") + "\n").utf8).write(to: url)
        return url
    }

    private static let legacyStart =
        #"{"at":"2026-12-05T13:00:00Z","conversation":"C","declaredBudgetBytes":1900000000,"#
        + #""footprintBytes":1,"format":2,"kind":"start","maximumNewTokens":64,"#
        + #""model":"deepseek-v41-flash","promptTokenCount":3,"promptTokenIDs":[17529,8448,1997],"#
        + #""residentBytes":2,"scale":"product"}"#
    private static let sampleLine =
        #"{"budgetedFootprintBytes":1,"declaredBudgetBytes":1900000000,"elapsed":0.5,"#
        + #""footprintBytes":3,"kind":"sample","mlxActiveBytes":0,"mlxCacheBytes":0,"#
        + #""peakFootprintBytes":1,"phase":"prefill","residentBytes":4,"source":"timer","#
        + #""stage":"prefill","tokens":0}"#
    private static let legacyTokens = [
        #"{"id":11,"index":0,"kind":"token","prefill":true,"seconds":31.5}"#,
        #"{"id":22,"index":1,"kind":"token","prefill":false,"seconds":20.5}"#,
    ]
    private static let legacyEnd =
        #"{"at":"2026-12-05T13:01:00Z","elapsed":52,"kind":"end","outcome":"finished","#
        + #""tokenIDs":[11,22],"tokens":2}"#

    /// A trace from the first format 2 build: ids on every kind of line and no
    /// flag. It holds ids, whatever the missing flag would have said, and the
    /// upgrade rewrites it without them.
    func testALegacyTraceWithIdsAndNoFlagHoldsIdsAndIsRewrittenWithout() throws {
        let url = try writeTrace(
            [Self.legacyStart, Self.sampleLine] + Self.legacyTokens + [Self.legacyEnd])
        XCTAssertEqual(RunTraceRecorder.contents(of: url), .tokenIDs(flagged: false))
        XCTAssertTrue(RunTraceRecorder.containsTokenIDs(url))

        RunTraceRecorder.removeUnrequestedTokenIDs(in: directory)

        XCTAssertEqual(RunTraceRecorder.contents(of: url), .noTokenIDs)
        XCTAssertFalse(RunTraceRecorder.containsTokenIDs(url))
        let objects = try lines(in: url)
        XCTAssertEqual(
            objects.map { $0["kind"] as? String },
            ["start", "sample", "token", "token", "end"], "nothing but the ids is lost")
        XCTAssertEqual(objects[0]["containsTokenIDs"] as? Bool, false)
        XCTAssertEqual(
            objects[0]["promptTokenIDsSHA256"] as? String,
            RunTraceRecorder.digest(of: [17529, 8448, 1997]))
        XCTAssertEqual(objects[0]["promptTokenCount"] as? Int, 3)
        XCTAssertEqual(objects[3]["seconds"] as? Double, 20.5)
        XCTAssertEqual(
            objects[4]["tokenIDsSHA256"] as? String, RunTraceRecorder.digest(of: [11, 22]))
        let text = try String(contentsOf: url, encoding: .utf8)
        for field in RunTraceRecorder.tokenIDFields {
            XCTAssertFalse(text.contains("\"\(field)\""), field)
        }
    }

    /// A flag that says false does not outrank an id on a line.
    func testAFalseFlagWithIdsPresentStillHoldsIds() throws {
        let start = Self.legacyStart.replacingOccurrences(
            of: #""conversation""#, with: #""containsTokenIDs":false,"conversation""#)
        let url = try writeTrace([start] + Self.legacyTokens)
        XCTAssertEqual(RunTraceRecorder.contents(of: url), .tokenIDs(flagged: false))
        XCTAssertTrue(RunTraceRecorder.containsTokenIDs(url))
        RunTraceRecorder.removeUnrequestedTokenIDs(in: directory)
        XCTAssertEqual(RunTraceRecorder.contents(of: url), .noTokenIDs)
    }

    /// A trace whose run had the setting on keeps its ids through the upgrade.
    func testARequestedTraceKeepsItsIds() throws {
        let start = Self.legacyStart.replacingOccurrences(
            of: #""conversation""#, with: #""containsTokenIDs":true,"conversation""#)
        let url = try writeTrace([start] + Self.legacyTokens + [Self.legacyEnd])
        let before = try Data(contentsOf: url)
        RunTraceRecorder.removeUnrequestedTokenIDs(in: directory)
        XCTAssertEqual(try Data(contentsOf: url), before)
        XCTAssertEqual(RunTraceRecorder.contents(of: url), .tokenIDs(flagged: true))
    }

    /// Malformed, missing its start line, of a newer format, or unreadable:
    /// its contents are unknown and it is treated as holding ids. The upgrade
    /// deletes one that shows unrequested ids it cannot rewrite, and leaves
    /// the rest as they are.
    func testAMalformedTraceIsTreatedAsHoldingIds() throws {
        let cutWithIDs = try writeTrace(
            [Self.legacyStart, Self.legacyTokens[0], #"{"id":22,"index":1,"ki"#])
        let cutWithout = try writeTrace(
            [#"{"at":"2026-12-05T13:00:00Z","containsTokenIDs":false,"format":2,"kind":"start"}"#,
             #"{"index":0,"kind":"tok"#])
        let noStart = try writeTrace([Self.sampleLine])
        let newer = try writeTrace(
            [#"{"format":3,"kind":"start"}"#, Self.sampleLine])
        let unreadable = directory.appendingPathComponent("absent.ndjson")

        for url in [cutWithIDs, cutWithout, noStart, newer, unreadable] {
            XCTAssertEqual(RunTraceRecorder.contents(of: url), .unknown, url.lastPathComponent)
            XCTAssertTrue(RunTraceRecorder.containsTokenIDs(url), url.lastPathComponent)
        }
        XCTAssertEqual(
            RunRecordFile(
                url: cutWithout, containsTokenIDs: RunTraceRecorder.containsTokenIDs(cutWithout)
            ).shareTitle,
            "Share Run Record with Token IDs…")

        RunTraceRecorder.removeUnrequestedTokenIDs(in: directory)
        let manager = FileManager.default
        XCTAssertFalse(manager.fileExists(atPath: cutWithIDs.path), "unrequested ids, deleted")
        XCTAssertTrue(manager.fileExists(atPath: cutWithout.path))
        XCTAssertTrue(manager.fileExists(atPath: noStart.path))
        XCTAssertTrue(manager.fileExists(atPath: newer.path))
    }

    /// A clean default trace is left exactly as it was.
    func testADefaultTraceIsLeftAlone() throws {
        let start = #"{"containsTokenIDs":false,"format":2,"kind":"start","promptTokenCount":3}"#
        let url = try writeTrace(
            [start, Self.sampleLine,
             #"{"index":0,"kind":"token","prefill":true,"seconds":31.5}"#])
        let before = try Data(contentsOf: url)
        XCTAssertEqual(RunTraceRecorder.contents(of: url), .noTokenIDs)
        RunTraceRecorder.removeUnrequestedTokenIDs(in: directory)
        XCTAssertEqual(try Data(contentsOf: url), before)
    }

    /// The setting is a `UserDefaults` key, off unless set, and the key the
    /// iOS Settings app's switch writes.
    func testTheTokenIDsSettingIsOffUnlessSet() throws {
        let suite = "minirun-run-record-setting-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertFalse(RunTraceRecorder.TokenIDsSetting.isEnabled(in: defaults))
        defaults.set(true, forKey: RunTraceRecorder.TokenIDsSetting.defaultsKey)
        XCTAssertTrue(RunTraceRecorder.TokenIDsSetting.isEnabled(in: defaults))
        XCTAssertEqual(
            RunTraceRecorder.TokenIDsSetting.defaultsKey,
            "minirun.development.recordTokenIDsInRunRecords")
    }

    /// The digest a reader on the Mac recomputes: SHA-256 of the decimal ids
    /// joined by commas.
    func testTheDigestIsOfTheCommaJoinedIds() {
        XCTAssertEqual(
            RunTraceRecorder.digest(of: []),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        // printf '8448,1997,1924' | shasum -a 256
        XCTAssertEqual(
            RunTraceRecorder.digest(of: [8448, 1997, 1924]),
            "d64626b1439c2af33db35614486422d14db8e9e1544022fcf5ad1e43b030d1fd")
    }

    /// Deleting a chat deletes its traces; a launch deletes the traces of
    /// chats that are gone, so clearing every chat clears every trace.
    @MainActor
    func testDeletingAConversationDeletesItsRunRecords() throws {
        let root = directory
        let store = ConversationStore(
            directory: root.appendingPathComponent("Conversations", isDirectory: true))
        try store.createDirectoryIfNeeded()
        let kept = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 8_000_000_000))
        let deleted = Conversation(
            settings: ConversationSettings(model: .kimiK3, memoryBudgetBytes: 8_000_000_000))
        try store.save(kept)
        try store.save(deleted)
        let traces = root.appendingPathComponent("RunTraces", isDirectory: true)
        try FileManager.default.createDirectory(at: traces, withIntermediateDirectories: true)
        let orphan = UUID()
        for (id, seconds) in [
            (kept.id, 1.0), (deleted.id, 2.0), (deleted.id, 3.0), (orphan, 4.0),
        ] {
            let name = RunTraceRecorder.filename(
                conversationID: id, startedAt: Date(timeIntervalSince1970: seconds))
            try Data("{}\n".utf8).write(to: traces.appendingPathComponent(name))
        }
        func remaining() throws -> [String] {
            try FileManager.default.contentsOfDirectory(atPath: traces.path).sorted()
        }

        let model = AppModel.freshForTests(store: store)
        XCTAssertEqual(try remaining().count, 3, "a launch removes the gone chat's trace")
        XCTAssertNil(RunTraceRecorder.latestTrace(in: traces, conversationID: orphan))

        model.delete(deleted.id)
        XCTAssertNil(RunTraceRecorder.latestTrace(in: traces, conversationID: deleted.id))
        XCTAssertNotNil(RunTraceRecorder.latestTrace(in: traces, conversationID: kept.id))

        model.delete(kept.id)
        XCTAssertEqual(try remaining(), [], "no chats, no traces")
    }

    #if os(iOS)
        /// Protected until the device is first unlocked after a restart; see
        /// `RunTraceRecorder.fileProtection` for why not `.complete`.
        func testATraceIsWrittenWithFileProtection() throws {
            XCTAssertEqual(
                RunTraceRecorder.fileProtection, .completeUntilFirstUserAuthentication)
            // The simulator's file system keeps no protection class, so the
            // attribute below is read back only on a device.
            #if targetEnvironment(simulator)
                let onSimulator = true
            #else
                let onSimulator = false
            #endif
            try XCTSkipIf(onSimulator, "data protection classes exist on a device only")
            let recorder = try XCTUnwrap(
                RunTraceRecorder(
                    directory: directory, conversationID: UUID(), startedAt: Date()))
            recorder.record(start())
            let attributes = try FileManager.default.attributesOfItem(atPath: recorder.url.path)
            XCTAssertEqual(
                attributes[.protectionKey] as? FileProtectionType,
                .completeUntilFirstUserAuthentication)
        }
    #endif

    /// The panel shares a conversation's newest trace, and only that
    /// conversation's.
    func testTheLatestTraceIsTheConversationsNewestStart() throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        let mine = UUID()
        let other = UUID()
        for (id, seconds) in [(mine, 1_789_000_000.0), (mine, 1_789_000_600), (other, 1_789_009_000)] {
            let name = RunTraceRecorder.filename(
                conversationID: id, startedAt: Date(timeIntervalSince1970: seconds))
            try Data("{}\n".utf8).write(to: directory.appendingPathComponent(name))
        }
        let latest = try XCTUnwrap(
            RunTraceRecorder.latestTrace(in: directory, conversationID: mine))
        XCTAssertEqual(
            latest.lastPathComponent,
            RunTraceRecorder.filename(
                conversationID: mine, startedAt: Date(timeIntervalSince1970: 1_789_000_600)))
        XCTAssertNil(RunTraceRecorder.latestTrace(in: directory, conversationID: UUID()))
        XCTAssertNil(
            RunTraceRecorder.latestTrace(
                in: directory.appendingPathComponent("absent"), conversationID: mine))
    }

    /// **What Share Run Record does**: in Instruments' bar, live after a
    /// finished reply, named for the token ids when the record has them, and
    /// dimmed while a reply is written or with no record. The panel under the
    /// bar is drawn at this platform's widths, in both appearances; its
    /// Record section has Copy and All Runs and no Share
    /// (`InstrumentRecordShareTests`).
    @MainActor
    func testShareRunRecordIsLiveForAFinishedReplyWithARecord() async throws {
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
        let finished = controller.snapshot
        controller.clear()

        let url = directory.appendingPathComponent(
            RunTraceRecorder.filename(conversationID: UUID(), startedAt: Date()))
        let record = RunRecordFile(url: url, containsTokenIDs: false)
        let withIDs = RunRecordFile(url: url, containsTokenIDs: true)
        XCTAssertTrue(InstrumentPanelView.offersRunRecord(finished, record))
        XCTAssertFalse(InstrumentPanelView.offersRunRecord(finished, nil))
        var running = finished
        running.state = .running
        XCTAssertFalse(
            InstrumentPanelView.offersRunRecord(running, record), "a running reply offers no record")
        XCTAssertEqual(InstrumentPanelView.shareTitle(record), "Share Run Record…")
        XCTAssertEqual(InstrumentPanelView.shareTitle(withIDs), "Share Run Record with Token IDs…")

        func share(_ snapshot: RunSnapshot, _ live: RunRecordFile?) -> InstrumentShare {
            InstrumentPanelView.share(
                for: InstrumentReply.shown(chosen: nil, snapshot: snapshot, saved: []),
                snapshot: snapshot, liveRecord: live, savedRecord: { _ in nil })
        }
        XCTAssertEqual(share(finished, record), .record(record))
        XCTAssertEqual(share(finished, record).title, "Share Run Record")
        XCTAssertEqual(share(finished, withIDs).title, "Share Run Record with Token IDs")
        XCTAssertEqual(share(running, record), .writing)
        XCTAssertEqual(share(finished, nil), .notOnDevice)
        XCTAssertEqual(share(RunSnapshot(), record), .noReply)

        var drawn = 0
        for (width, place) in InstrumentRender.widths.prefix(2) {
            for dark in [false, true] {
                let picture = try await InstrumentRender.draw(
                    InstrumentPanelView(snapshot: finished, messages: [], allRuns: []),
                    width: width, dark: dark)
                let url = try InstrumentRender.keep(
                    picture, named: "share-run-record-finished-\(place)-\(dark ? "dark" : "light")",
                    in: self)
                XCTAssertGreaterThan(picture.size.height, 300, url.path)
                drawn += 1
            }
        }
        XCTAssertEqual(drawn, 4)
    }

    /// A format 1 trace, written before the record fields, still decodes and
    /// says which format it is by having none.
    func testAFormatOneStartLineStillDecodes() throws {
        let line = """
            {"at":"2026-09-11T10:00:00Z","availableBytes":5000000000,"conversation":"C",\
            "declaredBudgetBytes":1900000000,"footprintBytes":1,"gitRevision":"abc",\
            "kind":"start","maximumNewTokens":64,"model":"deepseek-v41-flash",\
            "promptTokenCount":11,"residentBytes":2,"scale":"product"}
            """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let start = try decoder.decode(RunTraceRecorder.Start.self, from: Data(line.utf8))
        XCTAssertNil(start.format)
        XCTAssertNil(start.build)
        XCTAssertEqual(start.promptTokenCount, 11)
        XCTAssertEqual(self.start().format, 2)
    }

    /// The block index comes out of the phase detail the runners already
    /// publish, so a trace line can say where in the pass a footprint was taken.
    func testTheBlockIndexIsReadFromThePhaseDetail() {
        XCTAssertEqual(
            RunTraceRecorder.blockProgress(in: "block 12/40")?.block, 12)
        XCTAssertEqual(
            RunTraceRecorder.blockProgress(in: "block 12/40")?.count, 40)
        XCTAssertNil(RunTraceRecorder.blockProgress(in: "reading prompt"))
        XCTAssertNil(RunTraceRecorder.blockProgress(in: "block twelve/40"))
        XCTAssertNil(RunTraceRecorder.blockProgress(in: ""))
    }

    /// Run records capture held-expert pool residency, expert reuse stats, and
    /// decode expert bytes per token when reported by the runner.
    @MainActor
    func testEndLineRecordsHeldExpertsAndExpertCacheStats() throws {
        var snapshot = RunSnapshot()
        snapshot.elapsed = 12.5
        snapshot.tokens = [
            TokenEvent(
                index: 0, tokenID: 10, text: nil, secondsSincePreviousToken: 2.0,
                isPrefillToken: true),
            TokenEvent(
                index: 1, tokenID: 11, text: nil, secondsSincePreviousToken: 0.5,
                isPrefillToken: false),
            TokenEvent(
                index: 2, tokenID: 12, text: nil, secondsSincePreviousToken: 0.5,
                isPrefillToken: false),
        ]
        var knobs = RunKnobs()
        knobs.readAheadReserveBytes = 0
        snapshot.acceptance = RunAcceptance(
            handle: RunHandleID(),
            model: .qwen4_35BA3B,
            declaredBudgetBytes: 5_800_000_000,
            effectiveKnobs: knobs,
            artifactRoot: "/tmp/qwen4",
            startedAt: Date(timeIntervalSince1970: 100),
            residency: RunResidency(
                plan: "layer-dense-and-head",
                residentBytes: ["layerDense": 1_600_000_000, "head": 508_000_000],
                streams: ["experts"],
                requiredBytes: 5_700_000_000,
                heldExpertsPerLayer: 34,
                heldExpertBytes: 2_310_000_000))
        snapshot.telemetry = RunTelemetry(
            at: Date(timeIntervalSince1970: 112),
            elapsed: 12.5,
            phase: "finished",
            tokensPerSecond: 2.0,
            generationStage: .terminal,
            bytes: ByteAccounting(
                totalBytesRead: 2_000_000_000, deterministicBytesRead: 500_000_000,
                expertBytesRead: 1_500_000_000),
            bytesPerSecond: 160_000_000,
            completedTokenBytes: ByteAccounting(
                totalBytesRead: 2_000_000_000, deterministicBytesRead: 500_000_000,
                expertBytesRead: 1_500_000_000),
            prefillBytes: ByteAccounting(
                totalBytesRead: 1_200_000_000, deterministicBytesRead: 490_000_000,
                expertBytesRead: 710_000_000),
            bytesPerToken: 400_000_000,
            prefillSeconds: 2.0,
            decodeSeconds: 1.0,
            decodeTokensCompleted: 2,
            byteAccountingReported: true,
            declaredBudgetBytes: 5_800_000_000,
            footprintBytes: 4_800_000_000,
            peakFootprintBytes: 4_900_000_000,
            residentBytes: 4_700_000_000,
            availableBytes: 1_000_000_000,
            mlxActiveBytes: 3_000_000_000,
            mlxCacheBytes: 100_000_000,
            mlxPeakBytes: 4_000_000_000,
            thermalState: .nominal,
            lowPowerMode: false,
            batteryLevel: nil,
            instrumentation: RunInstrumentationTelemetry(
                expert: RunExpertTelemetry(
                    phaseSeconds: 0,
                    ioWaitSeconds: 0,
                    bytesRead: 1_500_000_000,
                    cachePolicy: "per-layer-lru",
                    cacheHits: 600,
                    cacheMisses: 400,
                    cacheEvictions: 50,
                    cacheRejectedAdmissions: 0,
                    pinnedExpertCount: 1_360,
                    decodeCacheHits: 550,
                    decodeCacheMisses: 250)))

        let end = RunController.traceEnd(
            from: snapshot, outcome: "finished", budgetRespected: true, namedError: nil,
            recordsTokenIDs: false, at: Date(timeIntervalSince1970: 113))
        XCTAssertEqual(end.heldExpertsPerLayer, 34)
        XCTAssertEqual(end.heldExpertBytes, 2_310_000_000)
        XCTAssertEqual(end.expertCachePolicy, "per-layer-lru")
        XCTAssertEqual(end.expertCacheHits, 600)
        XCTAssertEqual(end.expertCacheMisses, 400)
        XCTAssertEqual(end.decodeExpertCacheHits, 550)
        XCTAssertEqual(end.decodeExpertCacheMisses, 250)
        XCTAssertEqual(end.expertBytesPerToken, 395_000_000)

        let recorder = try XCTUnwrap(
            RunTraceRecorder(directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        recorder.record(
            RunTraceRecorder.Accepted(
                elapsed: 0.1, declaredBudgetBytes: 5_800_000_000, knobs: knobs,
                residency: snapshot.acceptance?.residency))
        recorder.record(end)
        let objects = try lines(in: recorder.url)
        let recordedAcceptedResidency = try XCTUnwrap(objects[1]["residency"] as? [String: Any])
        XCTAssertEqual(recordedAcceptedResidency["heldExpertsPerLayer"] as? Int, 34)
        XCTAssertEqual(objects[2]["heldExpertsPerLayer"] as? Int, 34)
        XCTAssertEqual(objects[2]["expertCachePolicy"] as? String, "per-layer-lru")
        XCTAssertEqual(objects[2]["expertBytesPerToken"] as? UInt64, 395_000_000)
    }

    /// The end line names the pass a Qwen4 reply's decode steps took, as
    /// the run's summary states it: native or MLX's, this reply's native
    /// steps and those left to MLX, the verify passes, and the native pass's
    /// bytes against its plan's. A run whose summary states none writes none.
    @MainActor
    func testTheEndLineNamesTheDecodePassAndItsSteps() throws {
        func snapshot(_ pass: RunDecodePass?) -> RunSnapshot {
            var snapshot = RunSnapshot()
            snapshot.elapsed = 3
            let telemetry = telemetry(stage: .terminal, phase: "finished")
            snapshot.telemetry = telemetry
            var summary = RunSummary(
                handle: RunHandleID(), model: .qwen4_35BA3B, tokenIDs: [10, 11, 12], text: nil,
                wallSeconds: 3, tokensPerSecond: 2, finalTelemetry: telemetry,
                peakFootprintBytes: 1_600, budgetRespected: true, thermalTrail: [],
                resultJSON: nil, resultJSONFilename: nil, headline: "Qwen4 generated 3 token(s)",
                lines: [], gitRevision: "test", finishReason: "length")
            summary.decodePass = pass
            snapshot.summary = summary
            return snapshot
        }
        let native = RunDecodePass(
            pass: .native, nativeSteps: 37, fallbackSteps: 2, verifyPasses: 5,
            nativeBytes: 81_920_000, plannedNativeBytes: 96_000_000)
        let end = RunController.traceEnd(
            from: snapshot(native), outcome: "finished", budgetRespected: true, namedError: nil,
            recordsTokenIDs: false)
        XCTAssertEqual(end.decodePass, native)
        let none = RunController.traceEnd(
            from: snapshot(nil), outcome: "finished", budgetRespected: true, namedError: nil,
            recordsTokenIDs: false)
        XCTAssertNil(none.decodePass)

        let recorder = try XCTUnwrap(
            RunTraceRecorder(directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        recorder.record(end)
        let objects = try lines(in: recorder.url)
        let pass = try XCTUnwrap(objects[1]["decodePass"] as? [String: Any])
        XCTAssertEqual(pass["pass"] as? String, "native")
        XCTAssertEqual(pass["nativeSteps"] as? Int, 37)
        XCTAssertEqual(pass["fallbackSteps"] as? Int, 2)
        XCTAssertEqual(pass["verifyPasses"] as? Int, 5)
        XCTAssertEqual(pass["nativeBytes"] as? UInt64, 81_920_000)
        XCTAssertEqual(pass["plannedNativeBytes"] as? UInt64, 96_000_000)
        let written = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(none)) as? [String: Any])
        XCTAssertNil(written["decodePass"])
    }

    /// A reply whose steps took the native pass carries, once, on its end
    /// line's decode pass, the read probe it made after its last decode
    /// step: the bytes each repeat read, each repeat's GPU seconds and GB/s,
    /// and the FMA rates in FP32, FP16 and both, with each round's ratios
    /// over FP32. The pass lines carry none,
    /// and an end line written before the field reads with none.
    @MainActor
    func testTheEndLineCarriesTheReadProbeOnce() throws {
        var native = RunDecodePass(
            pass: .native, nativeSteps: 36, fallbackSteps: 0, verifyPasses: 0,
            nativeBytes: 81_920_000, plannedNativeBytes: 96_000_000)
        native.readProbe = RunReadProbe(
            bytes: 67_108_864, gpuSeconds: [0.002_1, 0.001_9, 0.002], fmaWarmUpSeconds: 0.02,
            fma: RunReadProbe.FMA.Precision.allCases.map {
                RunReadProbe.FMA(precision: $0, fmas: 1 << 31, gpuSeconds: [0.000_45, 0.000_41, 0.000_42])
            })
        var snapshot = RunSnapshot()
        snapshot.elapsed = 3
        let telemetry = telemetry(stage: .terminal, phase: "finished")
        snapshot.telemetry = telemetry
        var summary = RunSummary(
            handle: RunHandleID(), model: .qwen4_35BA3B, tokenIDs: [10, 11, 12], text: nil,
            wallSeconds: 3, tokensPerSecond: 2, finalTelemetry: telemetry,
            peakFootprintBytes: 1_600, budgetRespected: true, thermalTrail: [],
            resultJSON: nil, resultJSONFilename: nil, headline: "Qwen4 generated 3 token(s)",
            lines: [], gitRevision: "test", finishReason: "length")
        summary.decodePass = native
        snapshot.summary = summary
        let end = RunController.traceEnd(
            from: snapshot, outcome: "finished", budgetRespected: true, namedError: nil,
            recordsTokenIDs: false)

        let recorder = try XCTUnwrap(
            RunTraceRecorder(directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(start())
        let terms = [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.094, count: 42)]
        for index in 1...2 {
            recorder.record(
                RunTraceRecorder.Pass(
                    RunPhaseSummary(passKind: .decode, passIndex: index, passSeconds: 0.2, terms: terms)))
        }
        recorder.record(end)
        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "pass", "pass", "end"])
        let probes = objects.compactMap { ($0["decodePass"] as? [String: Any])?["readProbe"] as? [String: Any] }
        XCTAssertEqual(probes.count, 1, "the end line carries the probe, once")
        XCTAssertEqual(probes[0]["bytes"] as? Int, 67_108_864)
        let repeats = try XCTUnwrap(probes[0]["repeats"] as? [[String: Any]])
        XCTAssertEqual(repeats.compactMap { $0["gpuSeconds"] as? Double }, [0.002_1, 0.001_9, 0.002])
        let rates = repeats.compactMap { $0["gigabytesPerSecond"] as? Double }
        XCTAssertEqual(rates.count, 3)
        XCTAssertEqual(rates[0], 67_108_864 / 0.002_1 / 1e9, accuracy: 1e-9)
        let fma = try XCTUnwrap(probes[0]["fma"] as? [[String: Any]])
        XCTAssertEqual(fma.map { $0["precision"] as? String }, ["float", "half", "floatAndHalf"])
        let fmaRepeats = try XCTUnwrap(fma[0]["repeats"] as? [[String: Any]])
        XCTAssertEqual(
            try XCTUnwrap(fmaRepeats[1]["gigaFMAsPerSecond"] as? Double), Double(1 << 31) / 0.000_41 / 1e9,
            accuracy: 1e-6)
        let rounds = try XCTUnwrap(probes[0]["fmaRounds"] as? [[String: Any]])
        XCTAssertEqual(rounds.compactMap { $0["halfOverFloat"] as? Double }, [1, 1, 1])
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(
            RunTraceRecorder.End.self, from: JSONSerialization.data(withJSONObject: objects[3]))
        XCTAssertEqual(decoded.decodePass?.readProbe, native.readProbe)

        let older = """
            {"kind":"end","at":"2026-12-12T10:00:00Z","elapsed":3,"outcome":"finished","tokens":3,\
            "decodePass":{"pass":"native","nativeSteps":36,"fallbackSteps":0,"verifyPasses":0,\
            "nativeBytes":81920000,"plannedNativeBytes":96000000}}
            """
        let olderEnd = try decoder.decode(RunTraceRecorder.End.self, from: Data(older.utf8))
        XCTAssertEqual(olderEnd.decodePass?.nativeSteps, 36)
        XCTAssertNil(olderEnd.decodePass?.readProbe)
    }

    @MainActor
    func testTraceLinesCarryWalkGapsUBCVictimCacheAndMetalCapabilities() throws {
        let gpu = MetalCapabilities(
            gpuName: "Apple M3 Max", supportsApple9: true, supportsApple10: false,
            recommendedMaxWorkingSetBytes: 48 << 30, architectureName: "applegpu_g15s")
        let ubc = RunUBCVictimCacheStats(
            enabled: true, ghostHits: 9, cachedReads: 8, nocacheReads: 12,
            breakerTrips: 0, circuitBreakerActive: false, cachedFileOpens: 3,
            peakCompressedBytes: 64 << 20)
        let walk1 = RunWalkGaps(buffers: 40, gaps: 39, gpuIdleSeconds: 0.011, waits: 40)
        let walk2 = RunWalkGaps(buffers: 40, gaps: 39, gpuIdleSeconds: 0.009, waits: 40)

        var startLine = start()
        startLine.gpuCapabilities = gpu

        var snapshot = RunSnapshot()
        snapshot.elapsed = 2.5
        let finalTelemetry = telemetry(stage: .terminal, phase: "finished")
        snapshot.telemetry = finalTelemetry
        let terms = [RunPhaseTerm(name: RunPhaseTermName.gpuWait, seconds: 0.094, count: 40)]
        let pass1 = RunPhaseSummary(
            passKind: .decode, passIndex: 1, passSeconds: 0.2, terms: terms, walkGaps: walk1)
        let pass2 = RunPhaseSummary(
            passKind: .decode, passIndex: 2, passSeconds: 0.2, terms: terms, walkGaps: walk2)
        snapshot.phaseSummaries = [pass1, pass2]
        var summary = RunSummary(
            handle: RunHandleID(), model: .qwen4_35BA3B, tokenIDs: [10, 11, 12], text: nil,
            wallSeconds: 2.5, tokensPerSecond: 2, finalTelemetry: finalTelemetry,
            peakFootprintBytes: 1_600, budgetRespected: true, thermalTrail: [],
            resultJSON: nil, resultJSONFilename: nil, headline: "Qwen4 generated 3 token(s)",
            lines: [], gitRevision: "test", finishReason: "length")
        summary.ubcVictimCache = ubc
        summary.walkGaps = walk1.adding(walk2)
        summary.gpuCapabilities = gpu
        snapshot.summary = summary

        let endLine = RunController.traceEnd(
            from: snapshot, outcome: "finished", budgetRespected: true, namedError: nil,
            recordsTokenIDs: false)
        XCTAssertEqual(endLine.ubcVictimCache, ubc)
        XCTAssertEqual(endLine.walkGaps, walk1.adding(walk2))
        XCTAssertEqual(endLine.gpuCapabilities, gpu)

        let recorder = try XCTUnwrap(
            RunTraceRecorder(directory: directory, conversationID: UUID(), startedAt: Date()))
        recorder.record(startLine)
        recorder.record(RunTraceRecorder.Pass(pass1))
        recorder.record(RunTraceRecorder.Pass(pass2))
        recorder.record(endLine)

        let objects = try lines(in: recorder.url)
        XCTAssertEqual(objects.map { $0["kind"] as? String }, ["start", "pass", "pass", "end"])
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decodedStart = try decoder.decode(
            RunTraceRecorder.Start.self, from: JSONSerialization.data(withJSONObject: objects[0]))
        let decodedPass1 = try decoder.decode(
            RunTraceRecorder.Pass.self, from: JSONSerialization.data(withJSONObject: objects[1]))
        let decodedEnd = try decoder.decode(
            RunTraceRecorder.End.self, from: JSONSerialization.data(withJSONObject: objects[3]))
        XCTAssertEqual(decodedStart.gpuCapabilities, gpu)
        XCTAssertEqual(decodedPass1.walkGaps, walk1)
        XCTAssertEqual(decodedEnd.ubcVictimCache, ubc)
        XCTAssertEqual(decodedEnd.walkGaps, walk1.adding(walk2))
        XCTAssertEqual(decodedEnd.gpuCapabilities, gpu)
    }
}

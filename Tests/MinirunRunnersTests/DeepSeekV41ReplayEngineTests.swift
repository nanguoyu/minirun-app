import Foundation
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// The engine's side of ADR 0023: a prompt is a block and then one pass per
/// id, and every one of those passes is a pass the engine sees.
///
/// The arithmetic is the model's and is held bit for bit on the mini checkpoint
/// (`DeepSeekV41SessionContinuationTests`) and on the container
/// (`DeepSeekV41ConversationGateTests`). What is held here is the plumbing: the
/// engine issues exactly the schedule's calls, says which id of how many a
/// replay is on, stops between passes, and records the path.
final class DeepSeekV41ReplayEngineTests: XCTestCase {
    private var root: URL!
    private var working: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "v41-replay-\(UUID().uuidString)", isDirectory: true)
        working = root.appendingPathComponent("work", isDirectory: true)
        try FileManager.default.createDirectory(
            at: working, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: - The engine

    func testAReplayIsTheBlockThenOnePassPerIdAndSaysWhichIdItIsOn() async throws {
        let prompt = [1, 2, 3, 4, 5, 6, 7]
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 3, restored: nil,
                unusableReason: "no session state was found"))
        let events = try await run(fake, prompt: prompt, newTokens: 2)

        XCTAssertEqual(fake.prefills, [[1, 2, 3]])
        XCTAssertEqual(fake.decodes, [4, 5, 6, 7, ReplayFakeWorkload.generated])
        let replays = events.compactMap { event -> RunReplayProgress? in
            if case .phase(let phase) = event { return phase.replay }
            return nil
        }
        let distinct = replays.map(\.token).reduce(into: [Int]()) { seen, token in
            if seen.last != token { seen.append(token) }
        }
        XCTAssertEqual(distinct, [3, 4, 5, 6, 7])
        XCTAssertTrue(replays.allSatisfy { $0.of == 7 })
        // The phase events of the decode that follows carry no replay.
        let lastPhase = events.last { if case .phase = $0 { return true } else { return false } }
        if case .phase(let phase) = lastPhase { XCTAssertNil(phase.replay) }
        XCTAssertTrue(
            events.contains {
                if case .telemetry(let sample) = $0 {
                    return sample.phase == "prefill, replay token 7 of 7"
                }
                return false
            })

        let tokens = events.compactMap { event -> TokenEvent? in
            if case .token(let token) = event { return token }
            return nil
        }
        XCTAssertEqual(tokens.count, 2, "replay passes are not generated tokens")
        XCTAssertTrue(tokens[0].isPrefillToken)
        XCTAssertFalse(tokens[1].isPrefillToken)
        XCTAssertTrue(
            events.contains {
                if case .log(let line) = $0 { return line.hasPrefix("V4.1 replay: 3-id first block") }
                return false
            })
    }

    func testAContinuedTurnRunsOnlyItsNewIds() async throws {
        let prompt = [1, 2, 3, 4, 5]
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 2, restored: ([1, 2, 3], 2)))
        let events = try await run(fake, prompt: prompt, newTokens: 1)
        XCTAssertEqual(fake.prefills, [])
        XCTAssertEqual(fake.decodes, [4, 5])
        XCTAssertFalse(
            events.contains {
                if case .phase(let phase) = $0 { return phase.replay != nil }
                return false
            },
            "a continued turn is not a replay and does not say it is")
    }

    /// The block shape (ADR 0023, amendment of 2026-12-05): a continued
    /// turn's ids are one extension in the plan's passes, and every phase
    /// while the prompt is read says which of its passes is running.
    func testABlockShapedTurnIsOneExtensionAndSaysWhichPassItIsOn() async throws {
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 3, restored: ([1, 2, 3, 4], 3),
                laterTurns: .block, laterTurnBlocks: [4..<8]))
        let events = try await run(fake, prompt: prompt, newTokens: 2, firstTurn: 3)
        XCTAssertEqual(fake.prefills, [])
        XCTAssertEqual(fake.extensions.map { $0.ids }, [[5, 6, 7, 8]])
        // The stated scale with no census prefills in passes of the first
        // block, so the four ids take two passes of three.
        XCTAssertEqual(fake.extensions.map { $0.pass }, [3])
        XCTAssertEqual(fake.decodes, [ReplayFakeWorkload.generated])
        let passes = events.compactMap { event -> RunPromptPassProgress? in
            if case .phase(let phase) = event { return phase.promptPass }
            return nil
        }.reduce(into: [RunPromptPassProgress]()) { seen, pass in
            if seen.last != pass { seen.append(pass) }
        }
        XCTAssertEqual(
            passes, [RunPromptPassProgress(pass: 1, of: 2), RunPromptPassProgress(pass: 2, of: 2)])
        let lastPhase = events.last { if case .phase = $0 { return true } else { return false } }
        if case .phase(let phase) = lastPhase { XCTAssertNil(phase.promptPass, "the reply") }
        XCTAssertTrue(
            events.contains {
                if case .log(let line) = $0 {
                    return line == "V4.1 continued: 4 positions restored, then 0 one-id passes "
                        + "and later-turn blocks of 4 ids (block)"
                }
                return false
            })
        let tokens = events.compactMap { event -> TokenEvent? in
            if case .token(let token) = event { return token }
            return nil
        }
        XCTAssertEqual(tokens.count, 2)
        XCTAssertTrue(tokens[0].isPrefillToken)
    }

    /// The same turn one id a pass, the gate's shape: four decodes, four
    /// passes counted.
    func testAOneIdTurnCountsEachIdAsAPass() async throws {
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 3, restored: ([1, 2, 3, 4], 3)))
        let events = try await run(fake, prompt: prompt, newTokens: 1, firstTurn: 3)
        XCTAssertEqual(fake.extensions.count, 0)
        XCTAssertEqual(fake.decodes, [5, 6, 7, 8])
        let last = events.compactMap { event -> RunPromptPassProgress? in
            if case .phase(let phase) = event { return phase.promptPass }
            return nil
        }.last
        XCTAssertEqual(last, RunPromptPassProgress(pass: 4, of: 4))
    }

    func testARunWithoutAConversationIsOnePrefillAsBefore() async throws {
        let prompt = [1, 2, 3]
        let fake = ReplayFakeState(schedule: nil)
        _ = try await run(fake, prompt: prompt, newTokens: 2)
        XCTAssertEqual(fake.prefills, [prompt])
        XCTAssertEqual(fake.decodes, [ReplayFakeWorkload.generated])
    }

    /// Stop during a replay: the engine stops between two of its passes like
    /// any decode, and no token is produced.
    func testAReplayStopsBetweenPasses() async throws {
        let prompt = Array(1...20)
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 2, restored: nil),
            blockSeconds: 0.01)
        let runner = DeepSeekV41DecodeRunner(
            scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: 4),
            factory: ReplayFakeFactory(state: fake))
        let session = try runner.start(request(prompt: prompt, newTokens: 2))
        var cancelled = false
        var sawToken = false
        for try await event in session.events {
            switch event {
            case .phase(let phase):
                if phase.replay?.token == 6 { session.cancel() }
            case .token: sawToken = true
            case .cancelled: cancelled = true
            default: break
            }
        }
        XCTAssertTrue(cancelled)
        XCTAssertFalse(sawToken)
        XCTAssertLessThan(fake.decodes.count, prompt.count - 2)
    }

    // MARK: - The logits dump sees every pass

    /// A replay's passes are the positions a teacher-forced arm compares, so
    /// each one writes its vector, named by the prompt id it consumed.
    func testAReplayDumpsEveryPromptPassByThePromptIdItConsumed() async throws {
        let prompt = [1, 2, 3, 4, 5, 6, 7]
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 3, restored: nil))
        let dumped = try await dumpedFiles(fake, prompt: prompt, newTokens: 2)
        XCTAssertEqual(
            dumped,
            [
                "logits-0", "logits-1",
                "prompt-2", "prompt-3", "prompt-4", "prompt-5",
            ])
        let block = try sidecar("prompt-2")
        XCTAssertEqual(block.promptPass, true)
        XCTAssertTrue(block.isPrefillToken, "the block's own pass")
        XCTAssertEqual(block.position, 2)
        let pass = try sidecar("prompt-5")
        XCTAssertFalse(pass.isPrefillToken)
        XCTAssertEqual(pass.tokenID, ReplayFakeWorkload.generated)
        XCTAssertNil(try sidecar("logits-0").promptPass)
    }

    func testAContinuedTurnDumpsOnlyThePassesItRan() async throws {
        let prompt = [1, 2, 3, 4, 5]
        let fake = ReplayFakeState(
            schedule: try DeepSeekV41PromptSchedule.make(
                prompt: prompt, firstBlockTokens: 2, restored: ([1, 2, 3], 2)))
        let dumped = try await dumpedFiles(fake, prompt: prompt, newTokens: 1)
        XCTAssertEqual(dumped, ["logits-0", "prompt-3"])
    }

    func testAOneBlockPrefillDumpsNoPromptPass() async throws {
        let fake = ReplayFakeState(schedule: nil)
        let dumped = try await dumpedFiles(fake, prompt: [1, 2, 3], newTokens: 2)
        XCTAssertEqual(dumped, ["logits-0", "logits-1"])
    }

    // MARK: - The one-pass switch

    /// No runner refuses a prompt or a first block for its length: both are
    /// what the run's plan admits at its budget, and a block longer than the
    /// pass the plan takes is prefilled in several. The internal switch an
    /// arm held to a reference uses only asks for one pass, and changes
    /// nothing else that is validated.
    func testNoRunnerRefusesAFirstBlockForItsLength() throws {
        let policy = DeepSeekV41ProductMemoryBudget.currentPolicy
        let fake = ReplayFakeState(schedule: nil)
        func product(_ onePass: Bool) -> DeepSeekV41DecodeRunner {
            DeepSeekV41DecodeRunner(
                scale: .product, factory: ReplayFakeFactory(state: fake),
                prefillsFirstBlockInOnePass: onePass)
        }
        func request(promptCount: Int, newTokens: Int) -> RunRequest {
            RunRequest(
                model: .deepseekV41Flash,
                artifact: ArtifactReference(root: root),
                prompt: .tokenIDs(Array(repeating: 1, count: promptCount)),
                memoryBudgetBytes: policy.minimumBudgetBytes,
                maximumNewTokens: newTokens,
                knobs: RunKnobs(),
                workingDirectory: working)
        }
        let longReply = request(promptCount: 19, newTokens: policy.floorNewTokens + 1)
        let longPrompt = request(promptCount: policy.envelopePassTokens * 4, newTokens: 1)
        for onePass in [false, true] {
            XCTAssertNoThrow(try product(onePass).validate(longReply))
            XCTAssertNoThrow(try product(onePass).validate(longPrompt))
            XCTAssertThrowsError(
                try product(onePass).validate(
                    RunRequest(
                        model: .deepseekV41Flash, artifact: ArtifactReference(root: root),
                        prompt: .tokenIDs([1]),
                        memoryBudgetBytes: policy.minimumBudgetBytes - 1,
                        maximumNewTokens: 1, knobs: RunKnobs(), workingDirectory: working)),
                "the floor still binds")
        }
        XCTAssertEqual(
            DeepSeekV41DecodeRunner(scale: .product).capabilities.maximumNewTokens,
            DeepSeekV41ProductMemoryBudget.replyCeiling(
                declaredBudgetBytes: DeepSeekV41ProductMemoryBudget.deviceMemoryBytes))
    }

    private var dumpDirectory: URL { root.appendingPathComponent("dump", isDirectory: true) }

    private func dumpedFiles(
        _ fake: ReplayFakeState, prompt: [Int], newTokens: Int
    ) async throws -> [String] {
        let dump = try XCTUnwrap(
            DeepSeekV4LogitsDump(directoryPath: dumpDirectory.path, environment: [:]))
        let runner = DeepSeekV41DecodeRunner(
            scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: 4),
            factory: ReplayFakeFactory(state: fake), logitsDump: dump)
        let session = try runner.start(request(prompt: prompt, newTokens: newTokens))
        for try await _ in session.events {}
        let names = try FileManager.default.contentsOfDirectory(atPath: dumpDirectory.path)
        XCTAssertEqual(
            Set(names.filter { $0.hasSuffix(".bin") }.map { String($0.dropLast(4)) }),
            Set(names.filter { $0.hasSuffix(".json") }.map { String($0.dropLast(5)) }),
            "every vector has its sidecar")
        return names.filter { $0.hasSuffix(".bin") }.map { String($0.dropLast(4)) }.sorted()
    }

    private func sidecar(_ name: String) throws -> DeepSeekV4LogitsDump.Sidecar {
        try JSONDecoder().decode(
            DeepSeekV4LogitsDump.Sidecar.self,
            from: Data(contentsOf: dumpDirectory.appendingPathComponent("\(name).json")))
    }

    private func request(prompt: [Int], newTokens: Int) -> RunRequest {
        RunRequest(
            model: .deepseekV41Flash,
            artifact: ArtifactReference(root: root),
            prompt: .tokenIDs(prompt),
            memoryBudgetBytes: 2 << 30,
            maximumNewTokens: newTokens,
            knobs: RunKnobs(),
            workingDirectory: working)
    }

    private func run(
        _ fake: ReplayFakeState, prompt: [Int], newTokens: Int, firstTurn: Int? = nil
    ) async throws -> [RunEvent] {
        let runner = DeepSeekV41DecodeRunner(
            scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: 4),
            factory: ReplayFakeFactory(state: fake, firstTurnTokenCount: firstTurn),
            logitsDump: nil)
        let session = try runner.start(request(prompt: prompt, newTokens: newTokens))
        var events: [RunEvent] = []
        for try await event in session.events { events.append(event) }
        XCTAssertTrue(
            events.contains { if case .finished = $0 { return true } else { return false } })
        return events
    }

    // MARK: - The record

    /// An instrument a run claimed is in its record; a run that claimed none
    /// has no `instruments` at all, which is every product run.
    func testTheRecordSaysWhichInstrumentsTheRunClaimed() async throws {
        func record(_ dump: DeepSeekV4LogitsDump?) async throws -> [String: Any] {
            let fake = ReplayFakeState(schedule: nil)
            let runner = DeepSeekV41DecodeRunner(
                scale: .stated(minimumBudgetBytes: 1 << 20, maximumNewTokens: 4),
                factory: ReplayFakeFactory(state: fake), logitsDump: dump)
            let session = try runner.start(request(prompt: [1, 2, 3], newTokens: 2))
            var summary: RunSummary?
            for try await event in session.events {
                if case .finished(let finished) = event { summary = finished }
            }
            let json = try XCTUnwrap(XCTUnwrap(summary).resultJSON)
            return try XCTUnwrap(JSONSerialization.jsonObject(with: json) as? [String: Any])
        }
        let plain = try await record(nil)
        XCTAssertNil(plain["instruments"], "a run that claimed nothing names no instrument")
        let dump = try XCTUnwrap(
            DeepSeekV4LogitsDump(directoryPath: dumpDirectory.path, environment: [:]))
        let dumped = try await record(dump)
        let instruments = try XCTUnwrap(dumped["instruments"] as? [String: Any])
        XCTAssertEqual(instruments["logitsDump"] as? String, dumpDirectory.path)
    }

    func testTheRecordNamesThePath() throws {
        var record = DeepSeekV41SessionRecord()
        record.record(
            try .make(prompt: [1, 2, 3], firstBlockTokens: 3, restored: nil),
            statedFirstTurn: true, passTokens: 768)
        XCTAssertEqual(record.path, .firstTurn)
        XCTAssertEqual(record.firstBlockTokens, 3)

        record = DeepSeekV41SessionRecord()
        record.record(
            try .make(prompt: [1, 2, 3], firstBlockTokens: 3, restored: nil),
            statedFirstTurn: false, passTokens: 768)
        XCTAssertEqual(record.path, .fullPrefill)

        record = DeepSeekV41SessionRecord()
        record.record(
            try .make(
                prompt: [1, 2, 3, 4, 5], firstBlockTokens: 2, restored: nil,
                unusableReason: "no session state was found"),
            statedFirstTurn: true, passTokens: 768)
        XCTAssertEqual(record.path, .replayed)
        XCTAssertEqual(record.replayedPasses, 3)
        XCTAssertEqual(record.fallbackReason, "no session state was found")

        record = DeepSeekV41SessionRecord()
        record.record(
            try .make(prompt: [1, 2, 3, 4, 5], firstBlockTokens: 2, restored: ([1, 2, 3], 2)),
            statedFirstTurn: true, passTokens: 768)
        XCTAssertEqual(record.path, .continued)
        XCTAssertEqual(record.reusedPositions, 3)
        XCTAssertEqual(record.newTokens, 2)
        XCTAssertNil(record.firstBlockTokens)
    }

    /// ADR 0024 decision 4: the weights come from the container's release and
    /// the arithmetic from the original repository's inference code, and the
    /// record names each. For 1017 the two are different repositories.
    func testTheRecordNamesTheWeightsAndTheInferenceSourceSeparately() async throws {
        for release in DeepSeekV41Release.known {
            let fake = ReplayFakeState(schedule: nil, release: release)
            let events = try await run(fake, prompt: [1, 2, 3], newTokens: 1)
            let summary = try XCTUnwrap(
                events.lazy.compactMap { event -> RunSummary? in
                    if case .finished(let summary) = event { return summary }
                    return nil
                }.first)
            let record = try JSONSerialization.jsonObject(
                with: try XCTUnwrap(summary.resultJSON)) as? [String: Any]
            XCTAssertEqual(record?["sourceRepository"] as? String, release.sourceRepository)
            XCTAssertEqual(record?["sourceRevision"] as? String, release.sourceRevision)
            XCTAssertEqual(
                record?["inferenceRepository"] as? String, "deepseek-ai/DeepSeek-V4.1-Flash")
            XCTAssertEqual(
                record?["inferenceRevision"] as? String,
                "314113f8a7dadb388215396ba5fbee2c610a04d6")
        }
    }

    // MARK: - Checkpoint cadence

    func testTheDefaultCadenceIsEveryPassOnAPhoneAndAtReleaseOnAMac() {
        XCTAssertEqual(
            DeepSeekV41SessionOptions().checkpoint,
            DeepSeekV41SessionOptions.Checkpoint.capabilityDefault())
        XCTAssertEqual(
            DeepSeekV41SessionOptions.Checkpoint.capabilityDefault(
                processLimitBytes: 6 << 30),
            .everyPass)
        XCTAssertEqual(
            DeepSeekV41SessionOptions.Checkpoint.capabilityDefault(
                processLimitBytes: nil),
            .atRelease)
        XCTAssertEqual(
            DeepSeekV41SessionOptions.Checkpoint.capabilityDefault(
                processLimitBytes: nil, underMemoryPressure: true),
            .everyPass)
        XCTAssertEqual(
            DeepSeekV41SessionOptions(checkpoint: .everyPass).checkpoint, .everyPass)
    }

    func testEveryPassWritesAfterEachPassAndNotAgainAtRelease() throws {
        let url = root.appendingPathComponent("a.v41session")
        let checkpointer = DeepSeekV41SessionCheckpointer(url: url, cadence: .everyPass)
        var written: [Int] = []
        func writer(_ positions: Int) -> DeepSeekV41SessionCheckpointer.Write {
            { _ in
                written.append(positions)
                let index = written.count - 1
                let isDelta = index > 0
                let deltaBytes: UInt64 = isDelta ? 2 : 10
                return DeepSeekV41SessionSnapshotSummary(
                    fileBytes: 10 + UInt64(index) * 2,
                    writtenBytes: deltaBytes,
                    tensorBytes: deltaBytes - 1,
                    positions: positions,
                    tokenSHA256: "x",
                    isDelta: isDelta,
                    deltaFrameCount: index)
            }
        }
        for positions in [11, 12, 13] {
            checkpointer.passCompleted(positions: positions, write: writer(positions))
        }
        checkpointer.released(positions: 13, write: writer(13))
        XCTAssertEqual(written, [11, 12, 13])

        // A pass that threw drops its state; the last finished pass stays.
        checkpointer.released(positions: nil, write: writer(-1))
        var record = DeepSeekV41SessionRecord()
        checkpointer.fill(&record)
        XCTAssertEqual(record.snapshotPositions, 13)
        XCTAssertNil(record.snapshotRefusal)
        XCTAssertEqual(record.snapshotWrites, 3)
        XCTAssertEqual(record.snapshotBytes, 14)
        XCTAssertEqual(record.snapshotWriteBytes, [10, 2, 2])
        XCTAssertEqual(record.snapshotTotalWrittenBytes, 14)
        XCTAssertEqual(record.snapshotDeltaWrites, 2)
        XCTAssertEqual(record.snapshotDeltaFrames, 2)
        XCTAssertEqual(record.checkpoint, .everyPass)

        // Legacy JSON without the new delta fields decodes cleanly.
        let legacyJSON = Data(#"{"path":"continued","snapshotBytes":1024,"snapshotWrites":2}"#.utf8)
        let legacy = try JSONDecoder().decode(DeepSeekV41SessionRecord.self, from: legacyJSON)
        XCTAssertEqual(legacy.path, .continued)
        XCTAssertEqual(legacy.snapshotBytes, 1024)
        XCTAssertEqual(legacy.snapshotWrites, 2)
        XCTAssertNil(legacy.snapshotWriteBytes)
        XCTAssertNil(legacy.snapshotTotalWrittenBytes)
        XCTAssertNil(legacy.snapshotDeltaWrites)
        XCTAssertNil(legacy.snapshotDeltaFrames)
    }

    func testAtReleaseWritesOnceAndSaysWhenThereIsNothingToWrite() {
        let url = root.appendingPathComponent("b.v41session")
        var written = 0
        let write: DeepSeekV41SessionCheckpointer.Write = { _ in
            written += 1
            return DeepSeekV41SessionSnapshotSummary(
                fileBytes: 10, tensorBytes: 8, positions: 20, tokenSHA256: "x")
        }
        let checkpointer = DeepSeekV41SessionCheckpointer(url: url, cadence: .atRelease)
        checkpointer.passCompleted(positions: 19, write: write)
        checkpointer.passCompleted(positions: 20, write: write)
        XCTAssertEqual(written, 0)
        checkpointer.released(positions: 20, write: write)
        XCTAssertEqual(written, 1)

        let nothing = DeepSeekV41SessionCheckpointer(url: url, cadence: .atRelease)
        nothing.released(positions: nil, write: write)
        var record = DeepSeekV41SessionRecord()
        nothing.fill(&record)
        XCTAssertEqual(record.snapshotRefusal, "no complete generation state to write")
        XCTAssertNil(record.snapshotWrittenTo)
    }
}

// MARK: - A workload that records what it was asked to run

private final class ReplayFakeState: @unchecked Sendable {
    let schedule: DeepSeekV41PromptSchedule?
    let blockSeconds: Double
    let release: DeepSeekV41Release
    private let lock = NSLock()
    private var prefillCalls: [[Int]] = []
    private var decodeCalls: [Int] = []
    private var extendCalls: [(ids: [Int], pass: Int)] = []

    init(
        schedule: DeepSeekV41PromptSchedule?, blockSeconds: Double = 0,
        release: DeepSeekV41Release = .original
    ) {
        self.schedule = schedule
        self.blockSeconds = blockSeconds
        self.release = release
    }

    var prefills: [[Int]] { lock.withLock { prefillCalls } }
    var decodes: [Int] { lock.withLock { decodeCalls } }
    var extensions: [(ids: [Int], pass: Int)] { lock.withLock { extendCalls } }
    func extended(_ ids: [Int], pass: Int) { lock.withLock { extendCalls.append((ids, pass)) } }
    func prefilled(_ ids: [Int]) { lock.withLock { prefillCalls.append(ids) } }
    func decoded(_ id: Int) { lock.withLock { decodeCalls.append(id) } }
}

private struct ReplayFakeFactory: DeepSeekV41RunWorkloadFactory {
    let state: ReplayFakeState
    let requiresRuntimeAuthority = false
    var firstTurnTokenCount: Int? = nil

    func prepare(
        request: RunRequest, knobs: DeepSeekV41EffectiveKnobs,
        cancellation: DeepSeekV4RunCancellation,
        sentry: DeepSeekV41BudgetSentry,
        preparation: @escaping DeepSeekV41PreparationReporter
    ) throws -> any DeepSeekV41RunWorkload {
        try cancellation.check()
        return ReplayFakeWorkload(state: state)
    }
}

private final class ReplayFakeWorkload: DeepSeekV41RunWorkload {
    static let generated = 9
    private let state: ReplayFakeState

    init(state: ReplayFakeState) { self.state = state }

    let blockCount = 2
    let vocabularySize = 32
    let eosTokenIDs: Set<Int> = [31]
    let maximumPositionCount = 64
    var sourceRepository: String { state.release.sourceRepository }
    var sourceRevision: String { state.release.sourceRevision }
    let expertPoolBudgetBytes: UInt64 = 1 << 20
    var readAccountingSnapshot: DeepSeekV4ReadAccountingSnapshot? { nil }

    func productMemoryPlan(
        declaredBudgetBytes: UInt64,
        promptTokenCount: Int,
        maximumNewTokens: Int,
        mlxCacheBytes: UInt64,
        pinnedDeterministicBytes: UInt64,
        firstBlockTokenCount: Int,
        prefillPassTokens: Int?,
        laterBlockTokenCount: Int
    ) throws -> DeepSeekV41ProductMemoryPlan {
        throw RunError.artifactNotReady("this fake runs at the stated scale only")
    }

    func schedulePrompt(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int
    ) throws -> DeepSeekV41PromptSchedule {
        if let schedule = state.schedule { return schedule }
        return try DeepSeekV41PromptSchedule.make(
            prompt: tokenIDs, firstBlockTokens: tokenIDs.count, restored: nil)
    }

    func prefill(
        tokenIDs: [Int], decodePositionLimit: Int, passTokens: Int,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        state.prefilled(tokenIDs)
        return try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
    }

    func decode(
        tokenID: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        state.decoded(tokenID)
        return try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
    }

    func extend(
        tokenIDs: [Int], passTokens: Int, cancellationCheck: () throws -> Void,
        onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        state.extended(tokenIDs, pass: passTokens)
        var step: DeepSeekV41WorkloadStep?
        for _ in stride(from: 0, to: tokenIDs.count, by: max(1, passTokens)) {
            step = try pass(cancellationCheck: cancellationCheck, onBlockCompleted: onBlockCompleted)
        }
        return step!
    }

    private func pass(
        cancellationCheck: () throws -> Void, onBlockCompleted: (Int, Int) -> Void
    ) throws -> DeepSeekV41WorkloadStep {
        for block in 1...blockCount {
            try cancellationCheck()
            if state.blockSeconds > 0 { Thread.sleep(forTimeInterval: state.blockSeconds) }
            onBlockCompleted(block, blockCount)
        }
        var logits = [Float](repeating: 0, count: vocabularySize)
        logits[Self.generated] = 1
        return DeepSeekV41WorkloadStep(
            tokenID: Self.generated, logits: logits, completedBlocks: blockCount)
    }

    func validateTerminalBinding() throws {}
    func shutdown() {}
}

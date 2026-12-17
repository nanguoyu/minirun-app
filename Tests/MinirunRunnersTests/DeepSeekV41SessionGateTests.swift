import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// A two-turn conversation over the real container, run the way the app runs
/// it, one arm per process.
///
/// Every arm except `scratch` passes the options the app's
/// `DeepSeekV41ProductRuntimeProvider` builds for a conversation: the first
/// turn's length (the chat encoding of the first user turn alone, with its
/// generation prefix), a restore file and a write file that are the same file,
/// and a checkpoint cadence. Each arm copies the state it starts from into its
/// own file first, so the first turn's state is never written over.
///
/// Chosen by `MINIRUN_V41_SESSION_ARM`:
///
/// | arm | what it does |
/// | --- | --- |
/// | `turn1` | runs the first user turn, writes the state to `MINIRUN_V41_SESSION_FILE` and the turn's ids beside it (`<file>.turn1.json`) |
/// | `scratch` | runs turn 2 over the whole conversation in one prefill from position 0, with no options: the path ADR 0023 rejected, kept for comparison |
/// | `continued` | runs turn 2 from a copy of the first turn's state |
/// | `replayed` | runs turn 2 with no state on disk, which replays: the first turn's block, then one pass per id |
/// | `interrupt` | runs turn 2 like `continued`, writing the state after every pass, and kills its own process with `SIGKILL` after `MINIRUN_V41_SESSION_INTERRUPT_AFTER` reply tokens (default 3), leaving `<file>.interrupted.json` and `<file>.interrupted.v41session` |
/// | `resume` | a new process: turn 2's prompt plus the interrupted reply's tokens, continued from what `interrupt` left, finishing the reply |
/// | `forced` | teacher-forced: a reference run's prompt as the first block, then its generated ids one pass each, so every pass's logits are the reference's position's |
///
/// The `forced` arm reads `MINIRUN_V41_SESSION_FORCED_IDS`, a reference run's
/// `generated.json` (`prompt_token_ids`, `generated_token_ids`), and checks
/// that the product encoding of `MINIRUN_V41_PRODUCT_PROMPT` is that prompt.
/// It runs the prompt and the first `MINIRUN_V41_SESSION_FORCED_COUNT`
/// generated ids but the last (default: all of them) as one replayed
/// conversation with no state on disk, asking for one token.
/// `MINIRUN_V41_SESSION_FORCED_FIRST_BLOCK` makes the block only the prompt's
/// first ids, and the rest of the prompt goes one id a pass. With
/// `MINIRUN_V41_DUMP_LOGITS` the pass that consumed prompt id `p` writes
/// `prompt-<p>.bin` and the last pass `logits-0.bin`, so reference position
/// `n` is `prompt-<n + prompt count - 1>.bin`, and the last one `logits-0.bin`.
/// `MINIRUN_V41_PRODUCT_PREFILL_PASS=block` prefills the first block in one
/// pass, the reference's shape, which an arm held to a reference run needs; its
/// plan prices that pass and refuses a budget that cannot hold it. The default,
/// `plan`, takes the longest pass the budget holds.
///
/// With `MINIRUN_V41_SESSION_FORCED_REFERENCE` naming the reference run's
/// directory (`streaming_reference.py --forced`: its `positions.json`, and its
/// `trace/` when it ran with the trace on), the forced arm compares as it
/// goes: after each pass, the Mac's argmax against the reference's at that
/// position, and, with `MINIRUN_V41_DUMP_TRACE` set, every selecting block's
/// Top-K against the reference trace's, the block's rows included. It stops
/// the run at the first divergence and fails with the margin there: an argmax
/// that differs where the reference's top-1 margin is at least
/// `MINIRUN_V41_SESSION_FORCED_MARGIN` (default 3.0, above the 2.57 the
/// 700-position record's largest disagreement had), or a Top-K row that
/// differs in more than `MINIRUN_V41_SESSION_FORCED_SLACK` entries (default
/// 4). Smaller differences are printed and counted, not stopped at.
/// `Tools/v41_flash/run_long_context_arm.sh` arms it.
///
/// `MINIRUN_V41_SESSION_SECOND_TURN` is the second user message.
/// `MINIRUN_V41_SESSION_CHECKPOINT` (`every-pass` or `at-release`) overrides
/// an arm's cadence. `MINIRUN_V41_SESSION_LATER_TURN` is the shape a later
/// turn's ids go in: `one-id` (the default here, ADR 0023's canonical shape)
/// or `block` (the App's: the turn's ids as one block at their offset, with
/// the blocks the App derives from the transcript); the run record's
/// `session.laterTurns` names which ran. The `forced` arm is one id a pass
/// whatever this says, since it compares every pass with a reference
/// position. Everything else is
/// ``DeepSeekV41ProductGateConfiguration``'s, and the arm verifies the whole
/// container first exactly as the product gate does. Per-position logits come
/// from `MINIRUN_V41_DUMP_LOGITS`, one directory per arm;
/// `MINIRUN_V41_SESSION_COMPARE_WITH` names another arm's directory, and the
/// arm then prints the comparison, position `p` here against position
/// `p + MINIRUN_V41_SESSION_COMPARE_OFFSET` there.
/// `Tools/v41_flash/run_session_arm.sh` runs it.
final class DeepSeekV41SessionGateTests: XCTestCase {
    /// The two fields of a reference run's `generated.json` the forced arm reads.
    struct ForcedSequence: Decodable {
        let promptTokenIDs: [Int]
        let generatedTokenIDs: [Int]
        enum CodingKeys: String, CodingKey {
            case promptTokenIDs = "prompt_token_ids"
            case generatedTokenIDs = "generated_token_ids"
        }
    }

    struct TurnOne: Codable {
        let promptTokenIDs: [Int]
        let generatedTokenIDs: [Int]
        let text: String
        let logitsSHA256: String?
    }

    func testTwoTurnConversationFromScratchAndContinued() async throws {
        #if !arch(arm64)
            throw XCTSkip("the V4.1 MLX runtime requires Apple silicon")
        #else
            let environment = ProcessInfo.processInfo.environment
            guard let arm = environment["MINIRUN_V41_SESSION_ARM"], !arm.isEmpty else {
                throw XCTSkip("set MINIRUN_V41_SESSION_ARM to turn1, scratch or continued")
            }
            let arms = [
                "turn1", "scratch", "continued", "replayed", "interrupt", "resume", "forced",
            ]
            guard arms.contains(arm) else {
                throw V41ProductGateConfigurationError.invalid("MINIRUN_V41_SESSION_ARM", arm)
            }
            let configuration = try DeepSeekV41ProductGateConfiguration.load()
            guard let rawFile = environment["MINIRUN_V41_SESSION_FILE"], !rawFile.isEmpty else {
                throw V41ProductGateConfigurationError.missing("MINIRUN_V41_SESSION_FILE")
            }
            let stateFile = URL(fileURLWithPath: rawFile)
            let turnOneFile = URL(fileURLWithPath: rawFile + ".turn1.json")
            let interruptedIDsFile = URL(fileURLWithPath: rawFile + ".interrupted.json")
            let interruptedStateFile = URL(fileURLWithPath: rawFile + ".interrupted.v41session")
            let ownStateFile = configuration.outputDirectory.appendingPathComponent(
                "session-\(arm).v41session")
            let interruptAfter = environment["MINIRUN_V41_SESSION_INTERRUPT_AFTER"]
                .flatMap(Int.init) ?? 3
            let cadenceOverride = environment["MINIRUN_V41_SESSION_CHECKPOINT"].flatMap {
                DeepSeekV41SessionOptions.Checkpoint(rawValue: $0)
            }
            let laterTurns = try Self.laterTurnShape(environment)

            let verified = try await DeepSeekV41GateArtifact.verify(
                configuration, label: "v41-session-gate")
            let authority = verified.authority
            let vocabulary = verified.vocabulary
            let expectedTurnOne = try configuration.expectedTokenIDs(for: verified.release)
            let firstTurn = DeepSeekV41NoThinkingChatPrompt.Message(
                role: .user, content: configuration.prompt)
            // The app's own count: the first user turn alone, encoded with its
            // generation prefix (`DeepSeekV41ProductTokenizer.encode`).
            let firstTurnTokens = try DeepSeekV41NoThinkingChatPrompt(
                messages: [firstTurn], addAssistantGenerationPrefix: true
            ).encode(using: vocabulary).count
            var promptIDs: [Int]
            let options: DeepSeekV41SessionOptions?
            var newTokens = configuration.newTokenCount
            var resumedIDs: [Int] = []
            var forcedCount = 0
            var forcedCheck: ForcedReferenceCheck?
            let fileManager = FileManager.default
            func ownCopy(of source: URL) throws -> URL {
                try? fileManager.removeItem(at: ownStateFile)
                try fileManager.copyItem(at: source, to: ownStateFile)
                return ownStateFile
            }
            if arm == "turn1" {
                promptIDs = try DeepSeekV41NoThinkingChatPrompt(messages: [firstTurn])
                    .encode(using: vocabulary)
                XCTAssertEqual(promptIDs.count, firstTurnTokens)
                try? fileManager.removeItem(at: stateFile)
                options = DeepSeekV41SessionOptions(
                    restoreFrom: stateFile, writeTo: stateFile,
                    firstTurnTokenCount: firstTurnTokens,
                    checkpoint: cadenceOverride ?? .atRelease, laterTurns: laterTurns)
            } else if arm == "forced" {
                guard let rawForced = environment["MINIRUN_V41_SESSION_FORCED_IDS"],
                    !rawForced.isEmpty
                else {
                    throw V41ProductGateConfigurationError.missing(
                        "MINIRUN_V41_SESSION_FORCED_IDS")
                }
                let forced = try JSONDecoder().decode(
                    ForcedSequence.self, from: Data(contentsOf: URL(fileURLWithPath: rawForced)))
                let encoded = try DeepSeekV41NoThinkingChatPrompt(messages: [firstTurn])
                    .encode(using: vocabulary)
                XCTAssertEqual(
                    encoded, forced.promptTokenIDs,
                    "the product encoding of the prompt is not the reference's prompt")
                XCTAssertEqual(firstTurnTokens, forced.promptTokenIDs.count)
                forcedCount = forced.generatedTokenIDs.count
                if let raw = environment["MINIRUN_V41_SESSION_FORCED_COUNT"], !raw.isEmpty {
                    guard let value = Int(raw), (1...forcedCount).contains(value) else {
                        throw V41ProductGateConfigurationError.invalid(
                            "MINIRUN_V41_SESSION_FORCED_COUNT", raw)
                    }
                    forcedCount = value
                }
                // The last forced id is never consumed: the pass before it is
                // the one that predicts it.
                promptIDs =
                    forced.promptTokenIDs + forced.generatedTokenIDs.prefix(forcedCount - 1)
                newTokens = 1
                // The reference's prompt is one block unless
                // `MINIRUN_V41_SESSION_FORCED_FIRST_BLOCK` takes only its
                // first ids as the block; the rest of the prompt then goes one
                // id a pass like the forced ids, through the decode pass.
                var firstBlock = forced.promptTokenIDs.count
                if let raw = environment["MINIRUN_V41_SESSION_FORCED_FIRST_BLOCK"],
                    !raw.isEmpty
                {
                    guard let value = Int(raw), (1...firstBlock).contains(value) else {
                        throw V41ProductGateConfigurationError.invalid(
                            "MINIRUN_V41_SESSION_FORCED_FIRST_BLOCK", raw)
                    }
                    firstBlock = value
                }
                try? fileManager.removeItem(at: ownStateFile)
                options = DeepSeekV41SessionOptions(
                    restoreFrom: ownStateFile, writeTo: ownStateFile,
                    firstTurnTokenCount: firstBlock,
                    checkpoint: cadenceOverride ?? .atRelease, laterTurns: .oneIDPerPass)
                print(
                    "[v41-session-gate] forced: \(firstBlock)-id block, then "
                        + "\(forced.promptTokenIDs.count - firstBlock) prompt ids and "
                        + "\(forcedCount - 1) of the reference's "
                        + "\(forced.generatedTokenIDs.count) ids, one pass each")
                if let rawReference = environment["MINIRUN_V41_SESSION_FORCED_REFERENCE"],
                    !rawReference.isEmpty
                {
                    forcedCheck = try ForcedReferenceCheck(
                        reference: URL(fileURLWithPath: rawReference),
                        block: forced.promptTokenIDs.count,
                        count: forcedCount,
                        logits: environment["MINIRUN_V41_DUMP_LOGITS"].flatMap {
                            $0.isEmpty ? nil : URL(fileURLWithPath: $0)
                        },
                        trace: environment["MINIRUN_V41_DUMP_TRACE"].flatMap {
                            $0.isEmpty ? nil : URL(fileURLWithPath: $0)
                        },
                        margin: environment["MINIRUN_V41_SESSION_FORCED_MARGIN"]
                            .flatMap(Float.init) ?? 3.0,
                        slack: environment["MINIRUN_V41_SESSION_FORCED_SLACK"]
                            .flatMap(Int.init) ?? 4)
                }
            } else {
                guard let second = environment["MINIRUN_V41_SESSION_SECOND_TURN"],
                    !second.isEmpty
                else {
                    throw V41ProductGateConfigurationError.missing(
                        "MINIRUN_V41_SESSION_SECOND_TURN")
                }
                let turnOne = try JSONDecoder().decode(
                    TurnOne.self, from: Data(contentsOf: turnOneFile))
                // The product's own encoding of the whole conversation, with
                // the first answer as text, exactly as a chat would hold it.
                let messages: [DeepSeekV41NoThinkingChatPrompt.Message] = [
                    firstTurn,
                    .init(role: .assistant, content: turnOne.text),
                    .init(role: .user, content: second),
                ]
                promptIDs = try DeepSeekV41NoThinkingChatPrompt(messages: messages)
                    .encode(using: vocabulary)
                let blocks = try Self.laterTurnBlocks(messages, vocabulary: vocabulary)
                let carried = turnOne.promptTokenIDs + turnOne.generatedTokenIDs
                let agreeing = zip(carried, promptIDs).prefix { $0 == $1 }.count
                print(
                    "[v41-session-gate] conversation ids \(promptIDs); turn 1 carried "
                        + "\(carried.count) ids, of which the re-encoded conversation "
                        + "repeats the first \(agreeing)")
                switch arm {
                case "scratch":
                    options = nil
                case "continued":
                    let own = try ownCopy(of: stateFile)
                    options = DeepSeekV41SessionOptions(
                        restoreFrom: own, writeTo: own, firstTurnTokenCount: firstTurnTokens,
                        checkpoint: cadenceOverride ?? .atRelease, laterTurns: laterTurns,
                        laterTurnBlocks: blocks)
                case "replayed":
                    try? fileManager.removeItem(at: ownStateFile)
                    options = DeepSeekV41SessionOptions(
                        restoreFrom: ownStateFile, writeTo: ownStateFile,
                        firstTurnTokenCount: firstTurnTokens,
                        checkpoint: cadenceOverride ?? .atRelease, laterTurns: laterTurns,
                        laterTurnBlocks: blocks)
                case "interrupt":
                    try? fileManager.removeItem(at: interruptedStateFile)
                    try? fileManager.removeItem(at: interruptedIDsFile)
                    try fileManager.copyItem(at: stateFile, to: interruptedStateFile)
                    options = DeepSeekV41SessionOptions(
                        restoreFrom: interruptedStateFile, writeTo: interruptedStateFile,
                        firstTurnTokenCount: firstTurnTokens,
                        checkpoint: cadenceOverride ?? .everyPass, laterTurns: laterTurns,
                        laterTurnBlocks: blocks)
                default:  // resume
                    resumedIDs = try JSONDecoder().decode(
                        [Int].self, from: Data(contentsOf: interruptedIDsFile))
                    promptIDs += resumedIDs
                    newTokens -= resumedIDs.count
                    let own = try ownCopy(of: interruptedStateFile)
                    options = DeepSeekV41SessionOptions(
                        restoreFrom: own, writeTo: own, firstTurnTokenCount: firstTurnTokens,
                        checkpoint: cadenceOverride ?? .everyPass, laterTurns: laterTurns,
                        laterTurnBlocks: blocks)
                    print(
                        "[v41-session-gate] resume after \(resumedIDs) with "
                            + "\(newTokens) tokens to go")
                }
            }
            print("[v41-session-gate] \(arm) prompt ids \(promptIDs)")

            let runner = DeepSeekV41DecodeRunner(
                scale: configuration.runnerScale, session: options,
                prefillsFirstBlockInOnePass: configuration.prefillsFirstBlockInOnePass,
                instruments: .fromEnvironment)
            let session = try runner.start(
                RunRequest(
                    model: .deepseekV41Flash,
                    artifact: ArtifactReference(
                        root: configuration.artifactRoot, runtimeAuthority: authority),
                    prompt: .tokenIDs(promptIDs),
                    memoryBudgetBytes: configuration.memoryBudgetBytes,
                    maximumNewTokens: newTokens,
                    knobs: configuration.knobs,
                    workingDirectory: configuration.outputDirectory))
            var finished: RunSummary?
            var received: [Int] = []
            var lastReplay: RunReplayProgress?
            for try await event in session.events {
                switch event {
                case .finished(let summary): finished = summary
                case .cancelled:
                    if forcedCheck?.divergence == nil {
                        XCTFail("the \(arm) arm was cancelled")
                    }
                case .log(let line): print("[v41-session-gate] \(line)")
                case .phase(let phase):
                    if let replay = phase.replay, replay != lastReplay {
                        lastReplay = replay
                        print("[v41-session-gate] replay token \(replay.token) of \(replay.of)")
                        // Token `t` starts once the pass that consumed prompt
                        // id `t - 2` has written its logits and its trace.
                        if let check = forcedCheck, check.divergence == nil,
                            try check.compare(promptPosition: replay.token - 2) != nil
                        {
                            session.cancel()
                        }
                    }
                case .token(let token):
                    received.append(token.tokenID)
                    if arm == "interrupt", received.count == interruptAfter {
                        // A kill, not a stop: no release, no terminal event, no
                        // write at the end. What survives is what the last
                        // finished pass wrote.
                        try JSONEncoder().encode(received).write(
                            to: interruptedIDsFile, options: .atomic)
                        let positions = try? DeepSeekV41SessionStateProbe.positions(
                            interruptedStateFile)
                        print(
                            "[v41-session-gate] interrupt after \(received); state on disk "
                                + "holds \(positions.map(String.init) ?? "?") positions; "
                                + "SIGKILL")
                        fflush(stdout)
                        kill(getpid(), SIGKILL)
                    }
                default: break
                }
            }
            if let check = forcedCheck {
                if check.divergence == nil, finished != nil {
                    // The last pass wrote `logits-0.bin`, and no later event
                    // asked for it.
                    _ = try check.compare(promptPosition: promptIDs.count - 1)
                }
                print(check.report())
                if let divergence = check.divergence {
                    XCTFail("forced arm stopped at the first divergence: \(divergence)")
                    return
                }
            }
            let summary = try XCTUnwrap(finished)
            let json = try XCTUnwrap(summary.resultJSON)
            try configuration.write(json, filename: configuration.resultFilename("session-\(arm)"))
            try verified.assertRecordNamesItsSources(json)
            let record = try JSONDecoder().decode(Record.self, from: json)
            let text = productText(summary.tokenIDs, vocabulary: vocabulary)
            print(
                "[v41-session-gate] \(arm) generated \(summary.tokenIDs); text \"\(text)\"; "
                    + "digest \(record.logitsSHA256 ?? "none"); prefill "
                    + "\(record.telemetry.prefillSeconds.map { String(format: "%.1f s", $0) } ?? "-"), "
                    + "\(record.telemetry.prefillBytes?.totalBytesRead ?? 0) B read "
                    + "(\(record.telemetry.prefillBytes?.expertBytesRead ?? 0) B experts)")
            if let sessionRecord = record.session {
                print("[v41-session-gate] \(arm) session \(sessionRecord)")
                if let writes = sessionRecord.snapshotWriteSeconds, !writes.isEmpty {
                    let bytesNote: String
                    if let writeBytes = sessionRecord.snapshotWriteBytes, !writeBytes.isEmpty {
                        let total = sessionRecord.snapshotTotalWrittenBytes
                            ?? writeBytes.reduce(0, +)
                        let deltas = sessionRecord.snapshotDeltaWrites ?? 0
                        let deltaFrames = sessionRecord.snapshotDeltaFrames ?? 0
                        bytesNote =
                            ", \(total) B written (\(deltas) delta writes, \(deltaFrames) "
                            + "chained, per-write \(writeBytes), \(sessionRecord.snapshotBytes ?? 0) B file)"
                    } else {
                        bytesNote = ", \(sessionRecord.snapshotBytes ?? 0) B last"
                    }
                    print(
                        "[v41-session-gate] \(arm) \(writes.count) state writes, "
                            + String(
                                format: "mean %.4f s, max %.4f s, min %.4f s",
                                writes.reduce(0, +) / Double(writes.count),
                                writes.max() ?? 0, writes.min() ?? 0)
                            + bytesNote)
                }
            }
            print(
                "[v41-session-gate] \(arm) whole-run bytes "
                    + "\(record.telemetry.bytes.totalBytesRead) "
                    + "(\(record.telemetry.bytes.expertBytesRead) B experts)")
            XCTAssertTrue(record.budgetRespected)

            switch arm {
            case "turn1":
                if let expected = expectedTurnOne {
                    XCTAssertEqual(Array(summary.tokenIDs.prefix(expected.count)), expected)
                }
                let written = try XCTUnwrap(record.session?.snapshotWrittenTo)
                XCTAssertEqual(written, stateFile.path)
                XCTAssertEqual(
                    record.session?.snapshotPositions,
                    promptIDs.count + summary.tokenIDs.count - 1,
                    "the state holds the prompt and every generated token but the last")
                let turnOne = TurnOne(
                    promptTokenIDs: promptIDs,
                    // The last generated id was never fed back, so it is the
                    // first id a continued turn runs.
                    generatedTokenIDs: summary.tokenIDs,
                    text: text, logitsSHA256: record.logitsSHA256)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(turnOne).write(to: turnOneFile, options: .atomic)
                XCTAssertEqual(record.session?.path, .firstTurn)
            case "continued", "resume":
                XCTAssertEqual(
                    record.session?.path, .continued,
                    "fell back: \(record.session?.fallbackReason ?? "no session record")")
                if arm == "resume" {
                    print(
                        "[v41-session-gate] resume whole reply "
                            + "\(resumedIDs + summary.tokenIDs)")
                }
            case "forced":
                XCTAssertEqual(record.session?.path, .replayed)
                XCTAssertEqual(lastReplay?.of, promptIDs.count)
                print(
                    "[v41-session-gate] forced over \(promptIDs.count) prompt ids; "
                        + "\(forcedCount) reference positions, the last one generated id "
                        + "\(summary.tokenIDs.first ?? -1)")
            case "replayed":
                XCTAssertEqual(record.session?.path, .replayed)
                XCTAssertEqual(record.session?.firstBlockTokens, firstTurnTokens)
                XCTAssertEqual(lastReplay?.of, promptIDs.count)
            case "interrupt":
                XCTFail("the interrupt arm reached the end of its reply without being killed")
            default:
                XCTAssertNil(record.session)
            }

            if let own = environment["MINIRUN_V41_DUMP_LOGITS"], !own.isEmpty,
                let other = environment["MINIRUN_V41_SESSION_COMPARE_WITH"], !other.isEmpty
            {
                try compareDumps(
                    URL(fileURLWithPath: own), URL(fileURLWithPath: other),
                    positions: summary.tokenIDs.count,
                    offset: environment["MINIRUN_V41_SESSION_COMPARE_OFFSET"]
                        .flatMap(Int.init) ?? 0)
            }
        #endif
    }

    /// `MINIRUN_V41_SESSION_LATER_TURN`: `one-id` unless it says `block`.
    static func laterTurnShape(
        _ environment: [String: String]
    ) throws -> DeepSeekV41LaterTurnShape {
        let raw = environment["MINIRUN_V41_SESSION_LATER_TURN"].flatMap {
            $0.isEmpty ? nil : $0
        } ?? DeepSeekV41LaterTurnShape.oneIDPerPass.rawValue
        guard let shape = DeepSeekV41LaterTurnShape(rawValue: raw) else {
            throw V41ProductGateConfigurationError.invalid("MINIRUN_V41_SESSION_LATER_TURN", raw)
        }
        return shape
    }

    /// The App's later-turn blocks for a conversation
    /// (``DeepSeekV41SessionOptions/laterTurnBlocks(isUser:encodedLength:)``),
    /// with the product's own chat encoding.
    static func laterTurnBlocks(
        _ messages: [DeepSeekV41NoThinkingChatPrompt.Message],
        vocabulary: DeepSeekV4Vocabulary
    ) throws -> [Range<Int>] {
        try DeepSeekV41SessionOptions.laterTurnBlocks(
            isUser: messages.map { $0.role == .user }
        ) { count in
            try DeepSeekV41NoThinkingChatPrompt(messages: Array(messages.prefix(count)))
                .encode(using: vocabulary).count
        }
    }

    #if arch(arm64)
        /// Max, RMS, and both over the other run's standard deviation, for
        /// every position both dumps hold: position `p` here against `p +
        /// offset` there.
        private func compareDumps(
            _ own: URL, _ other: URL, positions: Int, offset: Int
        ) throws {
            var identical = 0
            for position in 0..<positions {
                let name = "logits-\(position).bin"
                guard let a = try? Data(contentsOf: own.appendingPathComponent(name)),
                    let b = try? Data(
                        contentsOf: other.appendingPathComponent(
                            "logits-\(position + offset).bin")),
                    a.count == b.count, !a.isEmpty
                else {
                    print("[v41-session-compare] position \(position): not in both dumps")
                    continue
                }
                let x = Self.floats(a)
                let y = Self.floats(b)
                var worst = 0.0
                var squares = 0.0
                var mean = 0.0
                for (p, q) in zip(x, y) {
                    let difference = Double(p) - Double(q)
                    worst = max(worst, abs(difference))
                    squares += difference * difference
                    mean += Double(q)
                }
                mean /= Double(y.count)
                let std = (y.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) }
                    / Double(y.count)).squareRoot()
                let rms = (squares / Double(x.count)).squareRoot()
                if a == b { identical += 1 }
                print(
                    "[v41-session-compare] position \(position) against "
                        + "\(position + offset): "
                        + (a == b
                            ? "bit-identical"
                            : String(
                                format: "max %.4e rms %.4e std %.4e max/std %.4e rms/std %.4e",
                                worst, rms, std, worst / std, rms / std))
                        + " argmax \(Self.argmax(x))/\(Self.argmax(y))")
            }
            print("[v41-session-compare] \(identical) of \(positions) positions bit-identical")
        }

        private static func floats(_ data: Data) -> [Float] {
            data.withUnsafeBytes { raw in
                (0..<(data.count / 4)).map {
                    Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(
                        fromByteOffset: $0 * 4, as: UInt32.self)))
                }
            }
        }

        private static func argmax(_ values: [Float]) -> Int {
            values.indices.max { values[$0] < values[$1] } ?? -1
        }

        private func productText(
            _ tokenIDs: [Int], vocabulary: DeepSeekV4Vocabulary
        ) -> String {
            let terminalIDs = Set(
                DeepSeekV41ChatControl.allCases.compactMap {
                    try? vocabulary.id(for: $0.rawValue)
                })
            return vocabulary.decode(Array(tokenIDs.prefix { !terminalIDs.contains($0) }))
        }

        private struct Record: Decodable {
            struct Telemetry: Decodable {
                let prefillSeconds: Double?
                let prefillBytes: ByteAccounting?
                let bytes: ByteAccounting
            }
            let budgetRespected: Bool
            let logitsSHA256: String?
            let telemetry: Telemetry
            let session: DeepSeekV41SessionRecord?
        }
    #endif
}

/// How many positions a state file on disk holds, read from its header alone,
/// for a log line printed in the instant before a kill.
enum DeepSeekV41SessionStateProbe {
    static func positions(_ url: URL) throws -> Int {
        try DeepSeekV41SessionState.inspectedPositions(at: url)
    }
}

/// The forced arm's position-by-position comparison with a forced reference
/// run, as the run goes. See ``DeepSeekV41SessionGateTests``.
final class ForcedReferenceCheck {
    struct Position: Decodable {
        let n: Int
        let position: Int
        let argmax: Int
        let margin: Float
    }
    private struct Positions: Decodable { let positions: [Position] }

    let reference: URL
    let block: Int
    let logits: URL?
    let trace: URL?
    let margin: Float
    let slack: Int
    let positions: [Position]
    private(set) var compared = 0
    private(set) var selectionRowsCompared = 0
    private(set) var argmaxDisagreements: [String] = []
    private(set) var selectionDifferences: [String] = []
    private(set) var divergence: String?
    private var next = 0

    /// `count` is how many reference positions the arm reaches
    /// (`MINIRUN_V41_SESSION_FORCED_COUNT`; nil for all of them): the last of
    /// those is the arm's final pass, which writes `logits-0.bin` rather than
    /// a `prompt-<p>.bin`.
    init(
        reference: URL, block: Int, count: Int? = nil, logits: URL?, trace: URL?, margin: Float,
        slack: Int
    ) throws {
        self.reference = reference
        self.block = block
        self.logits = logits
        self.trace = trace
        self.margin = margin
        self.slack = slack
        let all = try JSONDecoder().decode(
            Positions.self,
            from: Data(contentsOf: reference.appendingPathComponent("positions.json"))
        ).positions
        positions = count.map { Array(all.prefix($0)) } ?? all
    }

    /// Compare every reference position up to the pass that consumed prompt
    /// id `promptPosition`. Returns the divergence, if this found one.
    func compare(promptPosition: Int) throws -> String? {
        let last = promptPosition - (block - 1)
        while divergence == nil, next <= last, next < positions.count {
            try compareOne(next, finalPass: next == positions.count - 1)
            compared += 1
            next += 1
        }
        return divergence
    }

    private func compareOne(_ n: Int, finalPass: Bool) throws {
        let want = positions[n]
        if let logits {
            let name =
                finalPass && !FileManager.default.fileExists(
                    atPath: logits.appendingPathComponent("prompt-\(want.position).bin").path)
                ? "logits-0.bin" : "prompt-\(want.position).bin"
            let data = try Data(contentsOf: logits.appendingPathComponent(name))
            let (argmax, mine) = Self.topTwo(data)
            if argmax != want.argmax {
                let line =
                    "position \(want.position): Mac \(argmax), reference \(want.argmax), "
                    + "reference margin \(want.margin), Mac margin \(mine)"
                argmaxDisagreements.append(line)
                print("[v41-forced-check] argmax differs at \(line)")
                if want.margin >= margin {
                    divergence = "argmax at \(line)"
                    return
                }
            }
        }
        if let trace {
            let pass = DeepSeekV41TraceWriter.passName(n)
            let mine = try Self.selections(trace.appendingPathComponent(pass))
            let theirs = try Self.selections(
                reference.appendingPathComponent("trace").appendingPathComponent(pass))
            for (block, rows) in theirs.sorted(by: { $0.key < $1.key }) {
                guard let ours = mine[block], ours.count == rows.count else {
                    divergence = "pass \(n) block \(block): \(mine[block]?.count ?? 0) rows "
                        + "against the reference's \(rows.count)"
                    return
                }
                for (row, (a, b)) in zip(rows, ours).enumerated() {
                    selectionRowsCompared += 1
                    let differing = a.symmetricDifference(b).count
                    guard differing > 0 else { continue }
                    let position = n == 0 ? row : want.position
                    let line =
                        "position \(position) block \(block): \(differing) of \(a.count) "
                        + "entries differ"
                    selectionDifferences.append(line)
                    if differing > slack {
                        divergence = "Top-K at \(line)"
                        print("[v41-forced-check] \(divergence!)")
                        return
                    }
                }
            }
        }
    }

    func report() -> String {
        "[v41-forced-check] compared \(compared) of \(positions.count) reference positions "
            + "(\(selectionRowsCompared) Top-K rows); \(argmaxDisagreements.count) argmax "
            + "disagreements below a margin of \(margin), \(selectionDifferences.count) Top-K rows "
            + "within \(slack) entries; first divergence: \(divergence ?? "none")"
    }

    /// Per selecting block, every row's compressed entries, offset removed.
    static func selections(_ pass: URL) throws -> [Int: [Set<Int>]] {
        let data = try Data(contentsOf: pass.appendingPathComponent("index.json"))
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let blocks = object["blocks"] as? [String: Any]
        else { return [:] }
        var result: [Int: [Set<Int>]] = [:]
        for (key, value) in blocks {
            guard let block = Int(key), let record = value as? [String: Any],
                let offset = record["offset"] as? Int,
                let indices = record["indices"] as? [[Int]]
            else { continue }
            result[block] = indices.map { Set($0.filter { $0 >= offset }.map { $0 - offset }) }
        }
        return result
    }

    static func topTwo(_ data: Data) -> (argmax: Int, margin: Float) {
        let values: [Float] = data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map {
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(
                    fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
        var first = 0
        for index in values.indices where values[index] > values[first] { first = index }
        var second = first == 0 ? 1 : 0
        for index in values.indices where index != first && values[index] > values[second] {
            second = index
        }
        return (first, values[first] - values[second])
    }
}

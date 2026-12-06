import Foundation
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// A conversation's second turn over the real container, as one block and as
/// one id a pass, in one process and one build (ADR 0023, amendment of
/// 2026-12-05).
///
/// Armed by `MINIRUN_V41_SESSION_ARM=turn-shapes` beside the product gate's
/// configuration (``DeepSeekV41ProductGateConfiguration``), so any run of
/// the product gate runs it once that variable is added to its environment.
/// The container is verified once; then, at the run's budget and scale:
///
/// 1. the first turn (`MINIRUN_V41_PRODUCT_PROMPT`), its state written, its
///    record named `completion` so the run's summary reads it;
/// 2. the second turn (`MINIRUN_V41_SESSION_SECOND_TURN`, default
///    `and of germany?`) continued from a copy of that state with its ids as
///    one block, the App's shape;
/// 3. the same from another copy, one id a pass, the gate's shape;
/// 4. the block shape again, so the first block arm's seconds can be read
///    against a page cache the one-id arm warmed.
///
/// Each second turn is timed from the runner's start to its first reply
/// token, which is what a person waits for after sending the message. Each
/// dumps its logits, and the two shapes are compared position by position up
/// to the first id that differs (the inputs differ after it): bit-identical
/// or not, the largest difference over the logits' spread, both argmaxes and
/// both top-two margins. Everything lands in `turn-shapes.json` beside the
/// run records.
final class DeepSeekV41TurnShapeGateTests: XCTestCase {
    struct Arm: Codable {
        let name: String
        let laterTurns: String
        let secondsToFirstToken: Double
        let wallSeconds: Double
        let promptPasses: Int?
        let laterBlocks: [DeepSeekV41SessionRecord.Block]?
        let sessionPath: String?
        let prefillBytes: UInt64?
        let prefillExpertBytes: UInt64?
        let prefillSeconds: Double?
        let decodeSecondsPerToken: Double?
        let generatedTokenIDs: [Int]
        let text: String
        let peakFootprintBytes: UInt64
        let requiredBudgetBytes: UInt64?
        let prefillPassTokens: Int?
        let budgetRespected: Bool
        let logitsSHA256: String?
    }

    struct Position: Codable {
        let position: Int
        let bitIdentical: Bool
        let maxDifferenceOverSpread: Double
        let blockArgmax: Int
        let oneIDArgmax: Int
        let blockMargin: Float
        let oneIDMargin: Float
    }

    struct Report: Codable {
        let firstTurnPrompt: String
        let secondTurn: String
        let promptTokenIDs: [Int]
        let laterTurnBlocks: [[Int]]
        let firstTurn: Arm
        let arms: [Arm]
        let positions: [Position]
        let firstDifferingPosition: Int?
    }

    func testASecondTurnAsABlockAndAsOneIdAPass() async throws {
        #if !arch(arm64)
            throw XCTSkip("the V4.1 MLX runtime requires Apple silicon")
        #else
            let environment = ProcessInfo.processInfo.environment
            guard environment["MINIRUN_V41_SESSION_ARM"] == "turn-shapes" else {
                throw XCTSkip("set MINIRUN_V41_SESSION_ARM=turn-shapes for this arm")
            }
            let configuration = try DeepSeekV41ProductGateConfiguration.load()
            let second = environment["MINIRUN_V41_SESSION_SECOND_TURN"].flatMap {
                $0.isEmpty ? nil : $0
            } ?? "and of germany?"
            let output = configuration.outputDirectory
            let firstState = output.appendingPathComponent("turn1.v41session")

            let verified = try await DeepSeekV41GateArtifact.verify(
                configuration, label: "v41-turn-shapes")
            let vocabulary = verified.vocabulary
            let firstTurn = DeepSeekV41NoThinkingChatPrompt.Message(
                role: .user, content: configuration.prompt)
            let firstPrompt = try DeepSeekV41NoThinkingChatPrompt(messages: [firstTurn])
                .encode(using: vocabulary)

            try? FileManager.default.removeItem(at: firstState)
            let one = try await run(
                name: "completion", configuration: configuration, verified: verified,
                prompt: firstPrompt, newTokens: configuration.newTokenCount,
                options: DeepSeekV41SessionOptions(
                    restoreFrom: firstState, writeTo: firstState,
                    firstTurnTokenCount: firstPrompt.count, checkpoint: .atRelease,
                    laterTurns: .block),
                dump: nil)
            if let expected = try configuration.expectedTokenIDs(for: verified.release) {
                XCTAssertEqual(Array(one.arm.generatedTokenIDs.prefix(expected.count)), expected)
            }
            XCTAssertTrue(FileManager.default.fileExists(atPath: firstState.path))

            let messages: [DeepSeekV41NoThinkingChatPrompt.Message] = [
                firstTurn, .init(role: .assistant, content: one.arm.text),
                .init(role: .user, content: second),
            ]
            let prompt = try DeepSeekV41NoThinkingChatPrompt(messages: messages)
                .encode(using: vocabulary)
            let blocks = try DeepSeekV41SessionGateTests.laterTurnBlocks(
                messages, vocabulary: vocabulary)
            print(
                "[v41-turn-shapes] second turn \"\(second)\": \(prompt.count) prompt ids, "
                    + "later-turn blocks \(blocks.map { [$0.lowerBound, $0.upperBound] })")

            var arms = [Arm]()
            var dumps = [String: URL]()
            for (name, shape) in [
                ("turn2-block", DeepSeekV41LaterTurnShape.block),
                ("turn2-one-id", .oneIDPerPass),
                ("turn2-block-again", .block),
            ] {
                let copy = output.appendingPathComponent("\(name).v41session")
                try? FileManager.default.removeItem(at: copy)
                try FileManager.default.copyItem(at: firstState, to: copy)
                let dump = output.appendingPathComponent("logits-\(name)", isDirectory: true)
                try? FileManager.default.removeItem(at: dump)
                let result = try await run(
                    name: name, configuration: configuration, verified: verified,
                    prompt: prompt, newTokens: configuration.newTokenCount,
                    options: DeepSeekV41SessionOptions(
                        restoreFrom: copy, writeTo: copy,
                        firstTurnTokenCount: firstPrompt.count, checkpoint: .atRelease,
                        laterTurns: shape, laterTurnBlocks: blocks),
                    dump: dump)
                XCTAssertEqual(result.arm.sessionPath, "continued", name)
                XCTAssertEqual(result.arm.laterTurns, shape.rawValue, name)
                arms.append(result.arm)
                dumps[name] = dump
            }

            let block = arms[0]
            let stepwise = arms[1]
            var positions = [Position]()
            var firstDiffering: Int?
            let compared = min(block.generatedTokenIDs.count, stepwise.generatedTokenIDs.count)
            for position in 0..<compared {
                let name = "logits-\(position).bin"
                let a = try Data(contentsOf: dumps["turn2-block"]!.appendingPathComponent(name))
                let b = try Data(contentsOf: dumps["turn2-one-id"]!.appendingPathComponent(name))
                let x = Self.floats(a)
                let y = Self.floats(b)
                var worst = 0.0
                for (p, q) in zip(x, y) { worst = max(worst, abs(Double(p) - Double(q))) }
                let spread = Double((y.max() ?? 0) - (y.min() ?? 0))
                let left = ForcedReferenceCheck.topTwo(a)
                let right = ForcedReferenceCheck.topTwo(b)
                let row = Position(
                    position: position, bitIdentical: a == b,
                    maxDifferenceOverSpread: spread > 0 ? worst / spread : worst,
                    blockArgmax: left.argmax, oneIDArgmax: right.argmax,
                    blockMargin: left.margin, oneIDMargin: right.margin)
                positions.append(row)
                print(
                    "[v41-turn-shapes] reply position \(position): "
                        + (row.bitIdentical
                            ? "bit-identical"
                            : String(format: "max difference %.4e of the spread", row.maxDifferenceOverSpread))
                        + "; argmax \(row.blockArgmax)/\(row.oneIDArgmax), margins "
                        + String(format: "%.4f/%.4f", row.blockMargin, row.oneIDMargin))
                if block.generatedTokenIDs[position] != stepwise.generatedTokenIDs[position] {
                    firstDiffering = position
                    break
                }
            }
            if firstDiffering == nil, block.generatedTokenIDs != stepwise.generatedTokenIDs {
                firstDiffering = compared
            }
            for arm in [one.arm] + arms {
                print(
                    "[v41-turn-shapes] \(arm.name) (\(arm.laterTurns)): "
                        + String(format: "%.1f s to the first reply token", arm.secondsToFirstToken)
                        + ", \(arm.promptPasses.map(String.init) ?? "?") prompt passes, "
                        + "\(arm.prefillBytes.map(String.init) ?? "?") B read before it "
                        + "(\(arm.prefillExpertBytes.map(String.init) ?? "?") B experts), peak "
                        + "\(arm.peakFootprintBytes) B against the plan's "
                        + "\(arm.requiredBudgetBytes.map(String.init) ?? "?") B; ids "
                        + "\(arm.generatedTokenIDs)")
            }
            print(
                "[v41-turn-shapes] ids "
                    + (firstDiffering.map { "first differ at reply position \($0)" }
                        ?? "equal for all \(block.generatedTokenIDs.count)"))

            let report = Report(
                firstTurnPrompt: configuration.prompt, secondTurn: second,
                promptTokenIDs: prompt,
                laterTurnBlocks: blocks.map { [$0.lowerBound, $0.upperBound] },
                firstTurn: one.arm, arms: arms, positions: positions,
                firstDifferingPosition: firstDiffering)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(report).write(
                to: output.appendingPathComponent("turn-shapes.json"), options: .atomic)
            for arm in [one.arm] + arms { XCTAssertTrue(arm.budgetRespected, arm.name) }
        #endif
    }

    #if arch(arm64)
        private struct Record: Decodable {
            struct Telemetry: Decodable {
                let prefillSeconds: Double?
                let prefillBytes: ByteAccounting?
                let decodeSeconds: Double
                let decodeTokensCompleted: Int
            }
            struct Plan: Decodable { let requiredBudgetBytes: UInt64 }
            let budgetRespected: Bool
            let logitsSHA256: String?
            let peakFootprintBytes: UInt64
            let prefillPassTokens: Int?
            let productMemoryPlan: Plan?
            let telemetry: Telemetry
            let session: DeepSeekV41SessionRecord?
        }

        private func run(
            name: String, configuration: DeepSeekV41ProductGateConfiguration,
            verified: DeepSeekV41GateArtifact, prompt: [Int], newTokens: Int,
            options: DeepSeekV41SessionOptions, dump: URL?
        ) async throws -> (arm: Arm, record: Data) {
            let runner = DeepSeekV41DecodeRunner(
                scale: configuration.runnerScale, session: options,
                prefillsFirstBlockInOnePass: configuration.prefillsFirstBlockInOnePass,
                logitsDump: dump.flatMap {
                    DeepSeekV4LogitsDump(directoryPath: $0.path, environment: [:])
                }, instruments: .fromEnvironment)
            let started = MonotonicClock.now()
            let session = try runner.start(
                RunRequest(
                    model: .deepseekV41Flash,
                    artifact: ArtifactReference(
                        root: configuration.artifactRoot, runtimeAuthority: verified.authority),
                    prompt: .tokenIDs(prompt),
                    memoryBudgetBytes: configuration.memoryBudgetBytes,
                    maximumNewTokens: newTokens,
                    knobs: configuration.knobs,
                    workingDirectory: configuration.outputDirectory))
            var firstToken: Double?
            var finished: RunSummary?
            for try await event in session.events {
                switch event {
                case .token:
                    if firstToken == nil { firstToken = MonotonicClock.seconds(since: started) }
                case .finished(let summary): finished = summary
                case .cancelled: XCTFail("the \(name) run was cancelled")
                case .log(let line): print("[v41-turn-shapes] \(name): \(line)")
                default: break
                }
            }
            let wall = MonotonicClock.seconds(since: started)
            let summary = try XCTUnwrap(finished, name)
            let json = try XCTUnwrap(summary.resultJSON, name)
            try configuration.write(json, filename: configuration.resultFilename(name))
            try verified.assertRecordNamesItsSources(json)
            let record = try JSONDecoder().decode(Record.self, from: json)
            let terminal = Set(
                DeepSeekV41ChatControl.allCases.compactMap {
                    try? verified.vocabulary.id(for: $0.rawValue)
                })
            let text = verified.vocabulary.decode(
                Array(summary.tokenIDs.prefix { !terminal.contains($0) }))
            let decodeTokens = record.telemetry.decodeTokensCompleted
            return (
                Arm(
                    name: name,
                    laterTurns: record.session?.laterTurns?.rawValue ?? "none",
                    secondsToFirstToken: firstToken ?? wall,
                    wallSeconds: wall,
                    promptPasses: record.session?.promptPasses,
                    laterBlocks: record.session?.laterBlocks,
                    sessionPath: record.session?.path.rawValue,
                    prefillBytes: record.telemetry.prefillBytes?.totalBytesRead,
                    prefillExpertBytes: record.telemetry.prefillBytes?.expertBytesRead,
                    prefillSeconds: record.telemetry.prefillSeconds,
                    decodeSecondsPerToken: decodeTokens > 0
                        ? record.telemetry.decodeSeconds / Double(decodeTokens) : nil,
                    generatedTokenIDs: summary.tokenIDs,
                    text: text,
                    peakFootprintBytes: record.peakFootprintBytes,
                    requiredBudgetBytes: record.productMemoryPlan?.requiredBudgetBytes,
                    prefillPassTokens: record.prefillPassTokens,
                    budgetRespected: record.budgetRespected,
                    logitsSHA256: record.logitsSHA256),
                json
            )
        }

        private static func floats(_ data: Data) -> [Float] {
            data.withUnsafeBytes { raw in
                (0..<(data.count / 4)).map {
                    Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(
                        fromByteOffset: $0 * 4, as: UInt32.self)))
                }
            }
        }
    #endif
}

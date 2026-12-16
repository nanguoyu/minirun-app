import Darwin
import Foundation
import MLX
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunKit
@testable import MinirunRunners

/// A two-turn chat over a real Qwen4 container through the entry the App
/// calls: ``Qwen4DecodeRunner`` with a ``Qwen4ChatContext``, over a rooted
/// authority, the second turn continuing the state the first left.
///
/// Armed from `Qwen4StatedRunTests/testARealContainerRun` by
/// `MINIRUN_QWEN4_PRODUCT_CHAT=1`, so it runs wherever the stated run runs,
/// with the same variables:
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_PRODUCT_CHAT` | `1` arms this chat in place of the stated run |
/// | `MINIRUN_QWEN4_ARTIFACT` | container root (a model cache's, which is not written) |
/// | `MINIRUN_QWEN4_PROMPT_IDS` | the first turn's ids |
/// | `MINIRUN_QWEN4_NEW_TOKENS` | the first turn's limit, default 64 |
/// | `MINIRUN_QWEN4_TURN2_IDS` | the second turn's continuation ids. Required |
/// | `MINIRUN_QWEN4_TURN2_NEW_TOKENS` | the second turn's limit, default 64 |
/// | `MINIRUN_QWEN4_EXPECTED_IDS` / `_TURN2_EXPECTED_IDS` | ids each turn is compared with; a difference is reported, not failed |
/// | `MINIRUN_QWEN4_RUNG` | the rung whose budget the chat states: the plan of that rung at the whole conversation, which is the budget at which the runner takes it |
/// | `MINIRUN_QWEN4_PRODUCT_BUDGET_BYTES` | a budget to state instead |
/// | `MINIRUN_QWEN4_PRODUCT_HELD_EXPERTS` | routed experts each layer holds, by hand, as the Development page sets it (`0` streams them); unset, the platform's default (held on iOS, streamed on a Mac) |
/// | `MINIRUN_QWEN4_OUT` | where the record lands |
///
/// The cache's container has no `LICENSE`, which the publication carries and
/// the runtime opens; it gets one in a copy: every file is an APFS clone
/// (`clonefile`) in a scratch directory on the same volume, so the cache's
/// directory is not written and no byte is copied. Refused, not copied, where
/// clones are not possible.
enum Qwen4ProductChatArm {
    struct Configuration {
        var container: URL
        var prompt: [Int]
        var newTokens: Int
        var turn2: [Int]
        var turn2NewTokens: Int
        var expected: [Int]?
        var turn2Expected: [Int]?
        var rung: Qwen4MemoryRung
        var budgetBytes: UInt64?
        var heldExperts: Int?
        var out: URL?

        /// The positions the whole chat reaches at most.
        var positions: Int { prompt.count + newTokens + 2 + turn2.count + turn2NewTokens - 2 }
    }

    static func load(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Configuration? {
        guard environment["MINIRUN_QWEN4_PRODUCT_CHAT"] == "1" else { return nil }
        func ids(_ key: String) throws -> [Int]? {
            guard let text = environment[key], !text.isEmpty else { return nil }
            let values = text.split(separator: ",").map { Int($0.trimmingCharacters(in: .whitespaces)) }
            guard values.allSatisfy({ $0 != nil }) else {
                throw Qwen4ModelFixture.Failure("\(key) is not a comma-separated list of ids")
            }
            return values.map { $0! }
        }
        func count(_ key: String) throws -> Int {
            guard let value = Int(environment[key] ?? "64"), value >= 1 else {
                throw Qwen4ModelFixture.Failure("\(key) must be a positive integer")
            }
            return value
        }
        guard let root = environment["MINIRUN_QWEN4_ARTIFACT"], !root.isEmpty else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_ARTIFACT is required")
        }
        guard let prompt = try ids("MINIRUN_QWEN4_PROMPT_IDS") else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_PROMPT_IDS is required")
        }
        guard let turn2 = try ids("MINIRUN_QWEN4_TURN2_IDS") else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_TURN2_IDS is required for a chat")
        }
        let rungName = environment["MINIRUN_QWEN4_RUNG"] ?? "floor"
        guard let rung = Qwen4MemoryRung(rawValue: rungName), rung != .mtpDense else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RUNG '\(rungName)'")
        }
        var budget: UInt64?
        if let text = environment["MINIRUN_QWEN4_PRODUCT_BUDGET_BYTES"], !text.isEmpty {
            guard let value = UInt64(text) else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_PRODUCT_BUDGET_BYTES '\(text)'")
            }
            budget = value
        }
        var held: Int?
        if let text = environment["MINIRUN_QWEN4_PRODUCT_HELD_EXPERTS"], !text.isEmpty {
            guard let value = Int(text), value >= 0 else {
                throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_PRODUCT_HELD_EXPERTS '\(text)'")
            }
            held = value
        }
        return Configuration(
            container: URL(fileURLWithPath: root, isDirectory: true), prompt: prompt,
            newTokens: try count("MINIRUN_QWEN4_NEW_TOKENS"), turn2: turn2,
            turn2NewTokens: try count("MINIRUN_QWEN4_TURN2_NEW_TOKENS"),
            expected: try ids("MINIRUN_QWEN4_EXPECTED_IDS"),
            turn2Expected: try ids("MINIRUN_QWEN4_TURN2_EXPECTED_IDS"), rung: rung,
            budgetBytes: budget, heldExperts: held,
            out: environment["MINIRUN_QWEN4_OUT"].map { URL(fileURLWithPath: $0, isDirectory: true) })
    }

    /// Clone every file of `container` under `scratch`, on the same volume.
    static func cloneContainer(_ container: URL, into scratch: URL) throws -> URL {
        let target = scratch.appendingPathComponent(container.lastPathComponent, isDirectory: true)
        let manager = FileManager.default
        try? manager.removeItem(at: target)
        let enumerator = try XCTUnwrap(
            manager.enumerator(
                at: container, includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
                options: [.skipsHiddenFiles]))
        let rootPath = container.standardizedFileURL.path
        try manager.createDirectory(at: target, withIntermediateDirectories: true)
        for case let url as URL in enumerator {
            let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey])
            let relative = String(url.standardizedFileURL.path.dropFirst(rootPath.count + 1))
            // The cache's stamp is the cache's, not the container's.
            if relative == "verified.json" { continue }
            let destination = target.appendingPathComponent(relative)
            if values.isDirectory == true {
                try manager.createDirectory(at: destination, withIntermediateDirectories: true)
            } else if values.isRegularFile == true {
                guard clonefile(url.path, destination.path, 0) == 0 else {
                    throw Qwen4ModelFixture.Failure(
                        "\(relative) cannot be cloned into \(scratch.path) (errno \(errno)); the "
                            + "arm copies no bytes")
                }
            }
        }
        return target
    }

    struct Turn {
        var tokens = [Int]()
        var seconds = [Double]()
        var summary: RunSummary?
        var error: Error?
        var accepted: RunAcceptance?
        /// Every phase the run published, in order.
        var phases = [RunPhase]()
        var passSummaries = [RunPhaseSummary]()
        /// The payload flow's windows, summed.
        var flowDeterministicBytes: UInt64 = 0
        var flowExpertBytes: UInt64 = 0
        var flowWindows = 0
    }

    final class Box: @unchecked Sendable {
        var turn = Turn()
    }

    /// Drive one run to its end on this thread's behalf.
    static func drive(_ session: RunSession) -> Turn {
        let box = Box()
        let done = DispatchSemaphore(value: 0)
        let flowDone = DispatchSemaphore(value: 0)
        let flowBox = Box()
        Task.detached {
            if let flow = session.payloadFlow {
                for await sample in flow {
                    flowBox.turn.flowDeterministicBytes += sample.deterministicBytes
                    flowBox.turn.flowExpertBytes += sample.expertBytes
                    flowBox.turn.flowWindows += 1
                }
            }
            flowDone.signal()
        }
        Task.detached {
            do {
                for try await event in session.events {
                    switch event {
                    case .token(let token):
                        box.turn.tokens.append(token.tokenID)
                        box.turn.seconds.append(token.secondsSincePreviousToken)
                    case .finished(let summary), .cancelled(let summary):
                        box.turn.summary = summary
                    case .log(let line):
                        print("qwen4-product-chat: \(line)")
                    case .accepted(let acceptance):
                        box.turn.accepted = acceptance
                    case .phase(let phase):
                        box.turn.phases.append(phase)
                    case .phaseSummary(let summary):
                        box.turn.passSummaries.append(summary)
                    default:
                        break
                    }
                }
            } catch {
                box.turn.error = error
            }
            done.signal()
        }
        done.wait()
        flowDone.wait()
        box.turn.flowDeterministicBytes = flowBox.turn.flowDeterministicBytes
        box.turn.flowExpertBytes = flowBox.turn.flowExpertBytes
        box.turn.flowWindows = flowBox.turn.flowWindows
        return box.turn
    }

    /// What the layer grid was told, checked against the passes the turn
    /// ran: every pass publishes its layers' boundaries in order, `block 1/L`
    /// to `block L/L`, each after a phase at fraction zero, so the count is
    /// `L` times the passes (the prefill's and one a decode step).
    static func layerCheck(_ turn: Turn, layers: Int) -> [String: Any] {
        var boundaries = 0
        var passes = 0
        var expectedNext = 1
        var inOrder = true
        for phase in turn.phases where phase.generationStage == .prefill
            || phase.generationStage == .decode
        {
            if phase.detail.hasPrefix("block ") {
                boundaries += 1
                if phase.detail != "block \(expectedNext)/\(layers)"
                    || phase.fraction != Double(expectedNext) / Double(layers)
                {
                    inOrder = false
                }
                expectedNext = expectedNext == layers ? 1 : expectedNext + 1
            } else if phase.fraction == 0 {
                passes += 1
                if expectedNext != 1 { inOrder = false }
            }
        }
        return [
            "layerBoundaries": boundaries, "passesStarted": passes,
            "layerBoundariesExpected": layers * passes, "layerBoundariesInOrder": inOrder,
        ]
    }

    /// One pass's summary as its JSON object, the encoding a record carries.
    static func passObject(_ summary: RunPhaseSummary) -> Any {
        guard let data = try? JSONEncoder().encode(summary),
            let object = try? JSONSerialization.jsonObject(with: data)
        else { return NSNull() }
        return object
    }

    /// `value` as one line of JSON with sorted keys; `null` when absent.
    static func compactJSON<T: Encodable>(_ value: T?) -> String {
        guard let value else { return "null" }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return (try? encoder.encode(value)).map { String(decoding: $0, as: UTF8.self) } ?? "null"
    }

    /// The decode passes' split, summed, and the prefill's: seconds by term.
    static func splitRecord(_ turn: Turn) -> [String: Any] {
        func sum(_ summaries: [RunPhaseSummary]) -> [String: Any] {
            var terms = [String: Double]()
            for summary in summaries {
                for term in summary.insideTerms { terms[term.name, default: 0] += term.seconds }
            }
            let seconds = summaries.reduce(0) { $0 + $1.passSeconds }
            return [
                "passes": summaries.count, "seconds": seconds, "terms": terms,
                "unattributedSeconds": seconds - terms.values.reduce(0, +),
                "balanced": summaries.allSatisfy(\.isBalanced),
            ]
        }
        return [
            "prefill": sum(turn.passSummaries.filter { $0.passKind == .prefill }),
            "decode": sum(turn.passSummaries.filter { $0.passKind == .decode }),
        ]
    }

    @discardableResult
    static func run(_ configuration: Configuration) throws -> [String: Any] {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "qwen4-product-chat-\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let opened = MonotonicClock.now()
        let container = try cloneContainer(configuration.container, into: scratch)
        let source = try Qwen4AuthorityFixture.source(of: container)
        XCTAssertEqual(source, .artifactA, "the product runs artifact A only")
        let index = try Qwen4AuthorityFixture.identity(of: container, source: source)
        let authority = try Qwen4AuthorityFixture.authority(
            for: container, beneath: scratch, index: index,
            sealed: try Qwen4AuthorityFixture.sealedDigests(of: container))
        // The arm's own explicit authority: the cache's container, cloned and
        // given the publication's licence, verified here rather than against
        // the Hub's tree, so the runner is told which evidence to accept.
        let publication = Qwen4AuthorityFixture.publication(of: authority)
        // The App's tokenizer, through the same authority.
        let tokenizer = try Qwen4ProductArtifact.loadTokenizer(
            authority, publication: publication)
        let stops = Set(Qwen4Conversation.endOfTurnTokenIDs)
        let decode: @Sendable ([Int]) -> String = {
            tokenizer.decode(Array($0.prefix { !stops.contains($0) }))
        }
        let ladder = try Qwen4DialLadder(
            container: try Qwen4ProductArtifact.openContainer(
                authority, publication: publication),
            residencyCeilingBytes: GPUResidencyLimits.current().residencyCeilingBytes)
        let budget = try configuration.budgetBytes
            ?? XCTUnwrap(
                ladder.snapPoints(positions: configuration.positions)
                    .first { $0.rung == configuration.rung }?.bytes,
                "the device does not offer \(configuration.rung.rawValue)")
        let plan = try XCTUnwrap(ladder.choice(budgetBytes: budget, positions: configuration.positions))
        let layers = try Qwen4ProductArtifact.openContainer(authority, publication: publication)
            .config.numberOfLayers
        let openSeconds = MonotonicClock.seconds(since: opened)
        print(
            "qwen4-product-chat: budget \(budget) B, plan \(plan.rung.rawValue) requires "
                + "\(plan.requiredBytes) B, \(plan.contextPositions) positions")

        func request(_ prompt: [Int], _ newTokens: Int) -> RunRequest {
            RunRequest(
                model: .qwen4_35BA3B,
                artifact: ArtifactReference(root: container, runtimeAuthority: authority),
                prompt: .tokenIDs(prompt), memoryBudgetBytes: budget, maximumNewTokens: newTokens,
                workingDirectory: scratch)
        }
        func runner(_ chat: Qwen4ChatContext) -> Qwen4DecodeRunner {
            guard let held = configuration.heldExperts else {
                return Qwen4DecodeRunner(chat: chat, publication: publication)
            }
            return Qwen4DecodeRunner(
                chat: chat, publication: publication, holdsRoutedExperts: held > 0,
                heldExpertsByHand: held > 0 ? held : nil)
        }
        let conversation = "product-chat-\(UUID().uuidString)"
        let start = Qwen4ChatHistory.start(template: "off")
        let through1 = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let first = drive(
            try runner(
                Qwen4ChatContext(
                    conversationID: conversation, historyKeyBeforeUser: start,
                    historyKeyThroughUser: through1, continuationTokenIDs: [],
                    decodeAnswer: decode)
            ).start(request(configuration.prompt, configuration.newTokens)))
        if let error = first.error { throw error }
        let before2 = Qwen4ChatHistory.adding(
            role: "assistant", text: decode(first.tokens), to: through1)
        let through2 = Qwen4ChatHistory.adding(role: "user", text: "turn 2", to: before2)
        let second = drive(
            try runner(
                Qwen4ChatContext(
                    conversationID: conversation, historyKeyBeforeUser: before2,
                    historyKeyThroughUser: through2, continuationTokenIDs: configuration.turn2,
                    decodeAnswer: decode)
            ).start(
                request(
                    configuration.prompt + first.tokens + [Qwen4Tokenizer.imEnd]
                        + configuration.turn2, configuration.turn2NewTokens)))
        Qwen4HeldConversations.releaseAll()
        if let error = second.error { throw error }
        let summary2 = try XCTUnwrap(second.summary)
        let footprint = ProcessFootprint.current()

        func turnRecord(_ index: Int, _ input: [Int], _ turn: Turn, _ expected: [Int]?) -> [String: Any] {
            var record: [String: Any] = [
                "index": index, "inputTokenIDs": input, "generatedTokenIDs": turn.tokens,
                "finishReason": turn.tokens.last.map { stops.contains($0) } == true ? "eos" : "length",
                "decodeSeconds": Array(turn.seconds.dropFirst()),
                "prefillSeconds": turn.seconds.first ?? 0,
                "text": decode(turn.tokens),
                "lines": turn.summary?.lines ?? [],
            ]
            record.merge(layerCheck(turn, layers: layers)) { $1 }
            record["passSplit"] = splitRecord(turn)
            // Each pass as the runner published it: what the App's record
            // writes on a pass line, its expert reads among it.
            record["passes"] = turn.passSummaries.map(passObject)
            if let residency = turn.accepted?.residency {
                record["residency"] = [
                    "plan": residency.plan, "residentBytes": residency.residentBytes,
                    "streams": residency.streams,
                ]
            }
            record["logitsDigest"] = turn.summary?.logitsDigest?.hex ?? NSNull()
            record["summaryFinishReason"] = turn.summary?.finishReason ?? NSNull()
            let bytes = turn.summary?.finalTelemetry.bytes
            record["payloadFlow"] = [
                "windows": turn.flowWindows,
                "deterministicBytes": turn.flowDeterministicBytes,
                "expertBytes": turn.flowExpertBytes,
                "matchesRunBytes": bytes.map {
                    $0.deterministicBytesRead == turn.flowDeterministicBytes
                        && $0.expertBytesRead == turn.flowExpertBytes
                } ?? false,
            ]
            if let expected {
                record["expectedTokenIDs"] = expected
                record["matchesExpected"] = expected == turn.tokens
                record["firstDifference"] =
                    zip(expected, turn.tokens).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                    ?? NSNull()
            }
            return record
        }
        let turn1 = turnRecord(0, configuration.prompt, first, configuration.expected)
        let turn2 = turnRecord(1, configuration.turn2, second, configuration.turn2Expected)
        for (index, turn) in [first, second].enumerated() {
            for summary in turn.passSummaries {
                print(
                    "qwen4-product-chat: turn \(index + 1) pass \(summary.passIndex ?? -1) "
                        + "\(String(format: "%.3f", summary.passSeconds)) s, expert wait "
                        + "\(String(format: "%.3f", summary.seconds(of: RunPhaseTermName.expertIOWait) ?? 0)) s, "
                        + "expertReads \(compactJSON(summary.expertReads))")
            }
        }
        for (index, turn) in [turn1, turn2].enumerated() {
            print(
                "qwen4-product-chat: turn \(index + 1) layer boundaries "
                    + "\(turn["layerBoundaries"]!) of \(turn["layerBoundariesExpected"]!) "
                    + "(\(layers) layers x \(turn["passesStarted"]!) passes), in order "
                    + "\(turn["layerBoundariesInOrder"]!); split \(turn["passSplit"]!)")
        }
        let peak = footprint?.peakFootprintBytes ?? 0
        var record: [String: Any] = [
            "arm": "product-chat",
            "codeRevision": BuildInfo.gitRevision,
            "containerPath": configuration.container.path,
            "sourceRepository": source.repository,
            "sourceRevision": source.revision,
            "rung": plan.rung.rawValue,
            "device": "gpu",
            "activationDType": "bfloat16",
            "declaredBudgetBytes": budget,
            "promptTokenIDs": configuration.prompt,
            "generatedTokenIDs": first.tokens,
            "finishReason": turn1["finishReason"]!,
            "decodeSeconds": turn1["decodeSeconds"]!,
            "prefillSeconds": turn1["prefillSeconds"]!,
            "openSeconds": openSeconds,
            "prefillPasses": [plan.passTokens],
            "turns": [turn1, turn2],
            "planRequiredBytes": plan.requiredBytes,
            "planContextPositions": plan.contextPositions,
            "peakFootprintBytes": peak,
            "peakWithinPlan": peak <= plan.requiredBytes,
            "addedPeakBytes": summary2.finalTelemetry.peakFootprintBytes,
            "entryFootprintBytes": summary2.finalTelemetry.entryFootprintBytes ?? 0,
            "budgetSentryChecks": summary2.finalTelemetry.instrumentation?.budgetSentry?.checks ?? 0,
            "mlxPeakBytes": max(0, MLX.Memory.peakMemory),
        ]
        if let matches = turn1["matchesExpected"] { record["matchesExpected"] = matches }
        let data = try JSONSerialization.data(
            withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
        if let out = configuration.out {
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            try data.write(
                to: out.appendingPathComponent(
                    "qwen4-product-chat-\(plan.rung.rawValue)-\(first.tokens.count)tok-"
                        + "\(second.tokens.count)tok.json"))
        }
        print(String(decoding: data, as: UTF8.self))
        return record
    }
}

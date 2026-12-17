import CryptoKit
import Foundation
import MLX
import StorageCore
import XCTest

@testable import MinirunKit
@testable import MinirunRunners
@testable import ModelAdapters

/// Real-container verification arms for `.qwen4session` disk persistence
/// (`MINIRUN_QWEN4_SESSION_ARM=1`) and opt-in mid-chat thinking-level
/// continuation (`MINIRUN_QWEN4_THINKING_SWITCH_ARM=1`).
///
/// Armed from `Qwen4StatedRunTests/testARealContainerRun` so they run wherever
/// the stated run runs, reusing the same container, rung, and output directory
/// environment variables.
enum Qwen4SessionPersistenceArm {

    // MARK: - Persistence Arm (Next #6)

    struct PersistenceConfig {
        var container: URL
        var rung: Qwen4MemoryRung
        var heldExperts: Int
        var turn1Tokens: Int
        var turn2Tokens: Int
        var out: URL?
    }

    static func loadPersistence(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> PersistenceConfig? {
        guard environment["MINIRUN_QWEN4_SESSION_ARM"] == "1" else { return nil }
        guard let root = environment["MINIRUN_QWEN4_ARTIFACT"], !root.isEmpty else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_ARTIFACT is required")
        }
        let rungName = environment["MINIRUN_QWEN4_RUNG"] ?? "layer-dense-and-head"
        guard let rung = Qwen4MemoryRung(rawValue: rungName), rung.residency != nil else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RUNG '\(rungName)'")
        }
        let held = Int(environment["MINIRUN_QWEN4_HELD_EXPERTS"] ?? "74") ?? 74
        let turn1 = Int(environment["MINIRUN_QWEN4_NEW_TOKENS"] ?? "24") ?? 24
        let turn2 = Int(environment["MINIRUN_QWEN4_SESSION_TURN2_TOKENS"] ?? "16") ?? 16
        return PersistenceConfig(
            container: URL(fileURLWithPath: root, isDirectory: true),
            rung: rung,
            heldExperts: held,
            turn1Tokens: Swift.max(2, turn1),
            turn2Tokens: Swift.max(2, turn2),
            out: environment["MINIRUN_QWEN4_OUT"].map { URL(fileURLWithPath: $0, isDirectory: true) })
    }

    static func runPersistence(_ config: PersistenceConfig) throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-session-arm-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        let opened = MonotonicClock.now()
        let tokenizer = try loadContainerTokenizer(config.container)
        let container = try Qwen4Container(directory: config.container)
        let binding = Qwen4SessionBinding.forContainer(container)
        let openSeconds = MonotonicClock.seconds(since: opened)

        let turn1Text =
            "Explain why the sky is blue during the day and mention Rayleigh scattering in three concise sentences."
        let turn2Text =
            "Now explain why sunsets look red or orange using the same physical principle in two sentences."
        let prompt1 = try Qwen4ChatEncoding(
            messages: [.user(turn1Text)], reasoningEffort: .off
        ).encode(using: tokenizer)
        let cont2 = try Qwen4ChatEncoding.continuation(
            user: turn2Text, reasoningEffort: .off, using: tokenizer)
        let stops = Qwen4Conversation.endOfTurnTokenIDs

        func makeModel(native: Bool) throws -> Qwen4Model {
            var options = Qwen4ModelOptions()
            options.residency = config.rung.residency ?? .layerDenseAndHead
            options.heldExpertsPerLayer = config.rung == .layerDenseAndHead ? config.heldExperts : 0
            options.verifiesTileDigests = false
            options.mapsCleanResidentTensors = container.isOnInternalNonRemovableStorage
            options.nativeDecode = native
            return try Qwen4Model(container: container, options: options)
        }

        func logitsDigest(_ stepLogits: [[Float]]) -> String {
            var hasher = CryptoKit.SHA256()
            for row in stepLogits {
                hasher.update(data: DeepSeekV4LogitsDump.rawBytes(row))
            }
            return hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }

        func runMode(name: String, native: Bool) throws -> [String: Any] {
            MLX.Memory.clearCache()
            let file = scratch.appendingPathComponent("session-\(name).qwen4session")

            // 1. Model A: Turn 1 -> snapshot -> in-memory Turn 2.
            var turn1Tokens = [Int]()
            var turn1PrefillSec = 0.0
            var turn1DecodeSec = [Double]()
            var inMemTokens = [Int]()
            var inMemDigest = ""
            var inMemPrefillSec = 0.0
            var inMemFedCount = 0
            var snapSummary: Qwen4SessionSnapshotSummary!
            var snapSec = 0.0
            var wrapsBeforeSnap = 0
            var wrapsAfterSnap = 0
            var materializedAfterSnap = 0
            var nativeStepsTurn1 = 0
            var nativeStepsTurn2InMem = 0

            do {
                let modelA = try makeModel(native: native)
                if native {
                    try modelA.prepareNativeDecode(withMTP: false, startPosition: prompt1.count)
                }
                let sessionA = try Qwen4ChatSession(model: modelA, stopTokenIDs: stops)
                let t1 = try sessionA.respond(
                    model: modelA, to: prompt1, maxNewTokens: config.turn1Tokens, passTokens: 512)
                turn1Tokens = t1.generatedTokenIDs
                turn1PrefillSec = t1.prefillSeconds
                turn1DecodeSec = t1.decodeSeconds
                nativeStepsTurn1 = modelA.nativeDecodeSteps

                wrapsBeforeSnap = modelA.nativePass?.pool.wrapCount ?? 0
                let tSnap = MonotonicClock.now()
                snapSummary = try Qwen4SessionState.snapshot(
                    state: sessionA.state,
                    consumedTokenIDs: sessionA.consumedTokenIDs,
                    pendingTokenID: sessionA.pendingTokenID,
                    turnCount: sessionA.turnCount,
                    historyKey: "arm-\(name)",
                    transcriptHistoryKey: "tx-\(name)",
                    reasoningEffort: "off",
                    model: modelA,
                    binding: binding,
                    to: file)
                snapSec = MonotonicClock.seconds(since: tSnap)
                wrapsAfterSnap = modelA.nativePass?.pool.wrapCount ?? 0
                for entry in sessionA.state.layers {
                    if case .gatedDeltaNet(let gdn?) = entry, let handle = gdn.nativeHandle,
                        handle.isMaterialized
                    {
                        materializedAfterSnap += 1
                    }
                }

                var memLogits = [[Float]]()
                let t2Mem = try sessionA.respond(
                    model: modelA, to: cont2, maxNewTokens: config.turn2Tokens, passTokens: 512,
                    observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                        memLogits.append(logits)
                    }))
                inMemTokens = t2Mem.generatedTokenIDs
                inMemDigest = logitsDigest(memLogits)
                inMemPrefillSec = t2Mem.prefillSeconds
                inMemFedCount = t2Mem.fedTokenIDs.count
                nativeStepsTurn2InMem = modelA.nativeDecodeSteps - nativeStepsTurn1
            }
            MLX.Memory.clearCache()

            // 2. Cold Model B: restore `.qwen4session` -> continue Turn 2.
            var restoredTokens = [Int]()
            var restoredDigest = ""
            var restoredPrefillSec = 0.0
            var restoredDecodeSec = [Double]()
            var restoredFedCount = 0
            var restoreSec = 0.0
            var nativeStepsTurn2Restored = 0

            do {
                let modelB = try makeModel(native: native)
                let tRestore = MonotonicClock.now()
                let restored = try Qwen4SessionState.restore(
                    from: file, model: modelB, binding: binding)
                restoreSec = MonotonicClock.seconds(since: tRestore)
                let sessionB = try Qwen4ChatSession(restored: restored, stopTokenIDs: stops)
                if native {
                    let startPos = sessionB.state.position + sessionB.fedTokenIDs(for: cont2).count
                    try modelB.prepareNativeDecode(withMTP: false, startPosition: startPos)
                }
                var coldLogits = [[Float]]()
                let t2Cold = try sessionB.respond(
                    model: modelB, to: cont2, maxNewTokens: config.turn2Tokens, passTokens: 512,
                    observer: Qwen4ChatSession.Observer(passCompleted: { _, _, _, _, logits in
                        coldLogits.append(logits)
                    }))
                restoredTokens = t2Cold.generatedTokenIDs
                restoredDigest = logitsDigest(coldLogits)
                restoredPrefillSec = t2Cold.prefillSeconds
                restoredDecodeSec = t2Cold.decodeSeconds
                restoredFedCount = t2Cold.fedTokenIDs.count
                nativeStepsTurn2Restored = modelB.nativeDecodeSteps
            }
            MLX.Memory.clearCache()

            // 3. Cold Model C: baseline full-history Turn-2 prefill from position 0.
            let answer1Text = tokenizer.decode(
                Array(turn1Tokens.prefix { !stops.contains($0) }))
            let fullPrompt2 = try Qwen4ChatEncoding(
                messages: [.user(turn1Text), .assistant(answer1Text), .user(turn2Text)],
                reasoningEffort: .off
            ).encode(using: tokenizer)
            var fullPrefillSec = 0.0
            do {
                let modelC = try makeModel(native: native)
                let sessionC = try Qwen4ChatSession(model: modelC, stopTokenIDs: stops)
                let t2Full = try sessionC.respond(
                    model: modelC, to: fullPrompt2, maxNewTokens: 1, passTokens: 512)
                fullPrefillSec = t2Full.prefillSeconds
            }
            MLX.Memory.clearCache()

            let idsMatch = restoredTokens == inMemTokens
            let logitsMatch = restoredDigest == inMemDigest
            let zeroWraps = wrapsAfterSnap == wrapsBeforeSnap && materializedAfterSnap == 0
            print(
                "qwen4-session-arm [\(name)]: turn1=\(turn1Tokens.count)tok "
                    + "(nativeSteps=\(nativeStepsTurn1)), snap=\(String(format: "%.3f", snapSec))s "
                    + "(\(snapSummary.fileBytes) B, wraps \(wrapsBeforeSnap)->\(wrapsAfterSnap), "
                    + "mat=\(materializedAfterSnap)), restore=\(String(format: "%.3f", restoreSec))s; "
                    + "turn2 prefill: full \(fullPrompt2.count)tok=\(String(format: "%.3f", fullPrefillSec))s "
                    + "vs restored \(restoredFedCount)tok=\(String(format: "%.3f", restoredPrefillSec))s "
                    + "(inMem=\(String(format: "%.3f", inMemPrefillSec))s); "
                    + "idsMatch=\(idsMatch), logitsMatch=\(logitsMatch)")
            XCTAssertTrue(idsMatch, "[\(name)] restored turn 2 token IDs differ from in-memory")
            XCTAssertTrue(logitsMatch, "[\(name)] restored turn 2 logits SHA-256 differs from in-memory")
            if native {
                XCTAssertGreaterThan(nativeStepsTurn1, 0, "native mode must execute native decode steps")
                XCTAssertTrue(zeroWraps, "native snapshot must perform 0 wraps and 0 materializations")
            }

            return [
                "mode": name,
                "nativeDecode": native,
                "turn1GeneratedCount": turn1Tokens.count,
                "turn1PrefillSeconds": turn1PrefillSec,
                "turn1DecodeSeconds": turn1DecodeSec,
                "nativeStepsTurn1": nativeStepsTurn1,
                "nativeStepsTurn2InMemory": nativeStepsTurn2InMem,
                "nativeStepsTurn2Restored": nativeStepsTurn2Restored,
                "snapshotSeconds": snapSec,
                "snapshotFileBytes": snapSummary.fileBytes,
                "snapshotTensorBytes": snapSummary.tensorBytes,
                "snapshotPositions": snapSummary.positions,
                "wrapsBeforeSnapshot": wrapsBeforeSnap,
                "wrapsAfterSnapshot": wrapsAfterSnap,
                "materializedGDNHandlesAfterSnapshot": materializedAfterSnap,
                "restoreSeconds": restoreSec,
                "fullHistoryPrefillTokens": fullPrompt2.count,
                "fullHistoryPrefillSeconds": fullPrefillSec,
                "inMemoryContinuationTokens": inMemFedCount,
                "inMemoryPrefillSeconds": inMemPrefillSec,
                "restoredContinuationTokens": restoredFedCount,
                "restoredPrefillSeconds": restoredPrefillSec,
                "restoredDecodeSeconds": restoredDecodeSec,
                "inMemoryTurn2TokenIDs": inMemTokens,
                "restoredTurn2TokenIDs": restoredTokens,
                "inMemoryLogitsSHA256": inMemDigest,
                "restoredLogitsSHA256": restoredDigest,
                "idsMatch": idsMatch,
                "logitsMatch": logitsMatch,
            ]
        }

        let mlxResult = try runMode(name: "mlx", native: false)
        let nativeResult = try runMode(name: "native", native: true)
        let footprint = ProcessFootprint.current()

        let record: [String: Any] = [
            "arm": "session-persistence",
            "codeRevision": BuildInfo.gitRevision,
            "containerPath": config.container.path,
            "sourceRepository": container.manifest.sourceRepository,
            "sourceRevision": container.manifest.sourceRevision,
            "rung": config.rung.rawValue,
            "heldExpertsPerLayer": config.heldExperts,
            "device": "gpu",
            "activationDType": "bfloat16",
            "openSeconds": openSeconds,
            "promptTokenIDs": prompt1,
            "generatedTokenIDs": nativeResult["restoredTurn2TokenIDs"]!,
            "finishReason": "length",
            "prefillSeconds": nativeResult["restoredPrefillSeconds"]!,
            "prefillPasses": [nativeResult["restoredContinuationTokens"]!],
            "decodeSeconds": nativeResult["restoredDecodeSeconds"]!,
            "peakFootprintBytes": footprint?.peakFootprintBytes ?? 0,
            "mlxPeakBytes": Swift.max(0, MLX.Memory.peakMemory),
            "mlx": mlxResult,
            "native": nativeResult,
        ]
        try writeRecord(record, name: "qwen4-session-persistence-arm.json", to: config.out)
    }

    // MARK: - 4-Level Thinking-Switch Arm (Next #7)

    struct ThinkingSwitchConfig {
        var container: URL
        var rung: Qwen4MemoryRung
        var heldExperts: Int
        var nativeDecode: Bool
        var maxTokens: Int
        var out: URL?
    }

    static func loadThinkingSwitch(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> ThinkingSwitchConfig? {
        guard environment["MINIRUN_QWEN4_THINKING_SWITCH_ARM"] == "1" else { return nil }
        guard let root = environment["MINIRUN_QWEN4_ARTIFACT"], !root.isEmpty else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_ARTIFACT is required")
        }
        let rungName = environment["MINIRUN_QWEN4_RUNG"] ?? "layer-dense-and-head"
        guard let rung = Qwen4MemoryRung(rawValue: rungName), rung.residency != nil else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_RUNG '\(rungName)'")
        }
        let held = Int(environment["MINIRUN_QWEN4_HELD_EXPERTS"] ?? "74") ?? 74
        let native = (environment["MINIRUN_QWEN4_NATIVE"] ?? "1") == "1"
        let maxTokens = Int(environment["MINIRUN_QWEN4_NEW_TOKENS"] ?? "200") ?? 200
        return ThinkingSwitchConfig(
            container: URL(fileURLWithPath: root, isDirectory: true),
            rung: rung,
            heldExperts: held,
            nativeDecode: native,
            maxTokens: Swift.max(32, maxTokens),
            out: environment["MINIRUN_QWEN4_OUT"].map { URL(fileURLWithPath: $0, isDirectory: true) })
    }

    static func runThinkingSwitch(_ config: ThinkingSwitchConfig) throws {
        let opened = MonotonicClock.now()
        let tokenizer = try loadContainerTokenizer(config.container)
        let container = try Qwen4Container(directory: config.container)
        let openSeconds = MonotonicClock.seconds(since: opened)

        let stops = Qwen4Conversation.endOfTurnTokenIDs
        let thinkCloseID = Qwen4Tokenizer.thinkClose

        let script: [(effort: Qwen4ReasoningEffort, user: String)] = [
            (.off, "Why is the sky blue? Answer in two sentences."),
            (.low, "How does the same scattering explain why sunsets are red? Answer in two sentences."),
            (.high, "If Earth's atmosphere were twice as dense, how would sky and sunset colors change? Answer in two sentences."),
            (.xhigh, "Compare Mars's daytime sky and sunset colors with Earth's and explain why they reverse. Answer in three sentences."),
            (.off, "Summarize the key difference between Earth and Mars sunsets in one sentence."),
        ]

        func makeModel() throws -> Qwen4Model {
            var options = Qwen4ModelOptions()
            options.residency = config.rung.residency ?? .layerDenseAndHead
            options.heldExpertsPerLayer = config.rung == .layerDenseAndHead ? config.heldExperts : 0
            options.verifiesTileDigests = false
            options.mapsCleanResidentTensors = container.isOnInternalNonRemovableStorage
            options.nativeDecode = config.nativeDecode
            return try Qwen4Model(container: container, options: options)
        }

        func analyzeReply(_ ids: [Int], effort: Qwen4ReasoningEffort) -> (
            hasThinkClose: Bool, thinkTokens: Int, answerTokens: Int, text: String
        ) {
            let trimmed = Array(ids.prefix { !stops.contains($0) })
            let text = tokenizer.decode(trimmed)
            if effort == .off {
                return (false, 0, trimmed.count, text)
            }
            if let closeIndex = trimmed.firstIndex(of: thinkCloseID) {
                return (true, closeIndex, trimmed.count - closeIndex - 1, text)
            }
            return (false, trimmed.count, 0, text)
        }

        func assistantMessage(from text: String) -> Qwen4ChatMessage {
            let marker = "</think>"
            if let range = text.range(of: marker) {
                return .assistant(
                    String(text[range.upperBound...]),
                    reasoning: String(text[..<range.lowerBound]))
            }
            return .assistant(text)
        }

        func runSequence(optInContinuation: Bool) throws -> [[String: Any]] {
            MLX.Memory.clearCache()
            let model = try makeModel()
            if config.nativeDecode {
                try model.prepareNativeDecode(withMTP: false, startPosition: 64)
            }
            var session: Qwen4ChatSession?
            var messages = [Qwen4ChatMessage]()
            var previousEffort: Qwen4ReasoningEffort?
            var results = [[String: Any]]()

            for (turnIdx, item) in script.enumerated() {
                messages.append(.user(item.user))
                let inputIDs: [Int]
                let pathKind: String
                if optInContinuation, let existing = session, let prev = previousEffort {
                    let switched = prev != item.effort
                    inputIDs = try Qwen4ChatEncoding.continuation(
                        user: item.user, reasoningEffort: item.effort,
                        injectEffortSystemTurn: switched, using: tokenizer)
                    pathKind = switched ? "thinking-switch-continuation" : "same-level-continuation"
                    _ = existing
                } else {
                    session = try Qwen4ChatSession(model: model, stopTokenIDs: stops)
                    inputIDs = try Qwen4ChatEncoding(
                        messages: messages, reasoningEffort: item.effort
                    ).encode(using: tokenizer)
                    pathKind = turnIdx == 0 ? "first-turn" : "full-reprefill"
                }
                let turn = try session!.respond(
                    model: model, to: inputIDs, maxNewTokens: config.maxTokens, passTokens: 512)
                let stats = analyzeReply(turn.generatedTokenIDs, effort: item.effort)
                messages.append(assistantMessage(from: stats.text))
                previousEffort = item.effort

                let decodeMean = turn.decodeSeconds.isEmpty
                    ? 0.0 : turn.decodeSeconds.reduce(0, +) / Double(turn.decodeSeconds.count)
                print(
                    "qwen4-thinking-switch [\(optInContinuation ? "opt-in" : "baseline")] "
                        + "turn \(turnIdx + 1) (\(item.effort.rawValue), \(pathKind)): "
                        + "fed=\(turn.fedTokenIDs.count)tok prefill=\(String(format: "%.3f", turn.prefillSeconds))s "
                        + "gen=\(turn.generatedTokenIDs.count)tok (\(turn.finishReason)) "
                        + "think=\(stats.thinkTokens) answer=\(stats.answerTokens) "
                        + "closed=\(stats.hasThinkClose) decodeMean=\(String(format: "%.3f", decodeMean))s")
                results.append([
                    "turn": turnIdx + 1,
                    "effort": item.effort.rawValue,
                    "path": pathKind,
                    "fedTokens": turn.fedTokenIDs.count,
                    "prefillSeconds": turn.prefillSeconds,
                    "decodeSeconds": turn.decodeSeconds,
                    "decodeTotalSeconds": turn.decodeSeconds.reduce(0, +),
                    "generatedCount": turn.generatedTokenIDs.count,
                    "finishReason": turn.finishReason,
                    "hasThinkClose": stats.hasThinkClose,
                    "thinkTokens": stats.thinkTokens,
                    "answerTokens": stats.answerTokens,
                    "tokenSHA256": Qwen4SessionState.tokenSHA256(turn.generatedTokenIDs),
                    "text": stats.text,
                ])
            }
            MLX.Memory.clearCache()
            return results
        }

        let baselineTurns = try runSequence(optInContinuation: false)
        let optInTurns = try runSequence(optInContinuation: true)
        let baselinePrefillTotal = baselineTurns.dropFirst().reduce(0.0) {
            $0 + (($1["prefillSeconds"] as? Double) ?? 0)
        }
        let optInPrefillTotal = optInTurns.dropFirst().reduce(0.0) {
            $0 + (($1["prefillSeconds"] as? Double) ?? 0)
        }
        let prefillSaved = baselinePrefillTotal - optInPrefillTotal
        print(
            "qwen4-thinking-switch summary: turns 2..5 prefill baseline="
                + "\(String(format: "%.3f", baselinePrefillTotal))s vs opt-in="
                + "\(String(format: "%.3f", optInPrefillTotal))s "
                + "(saved \(String(format: "%.3f", prefillSaved))s)")

        let footprint = ProcessFootprint.current()
        let firstPrompt = try Qwen4ChatEncoding(
            messages: [.user(script[0].user)], reasoningEffort: .off
        ).encode(using: tokenizer)
        let record: [String: Any] = [
            "arm": "thinking-switch",
            "codeRevision": BuildInfo.gitRevision,
            "containerPath": config.container.path,
            "sourceRepository": container.manifest.sourceRepository,
            "sourceRevision": container.manifest.sourceRevision,
            "rung": config.rung.rawValue,
            "heldExpertsPerLayer": config.heldExperts,
            "nativeDecode": config.nativeDecode,
            "device": "gpu",
            "activationDType": "bfloat16",
            "openSeconds": openSeconds,
            "promptTokenIDs": firstPrompt,
            "generatedTokenIDs": [Int](),
            "finishReason": "eos",
            "prefillSeconds": optInPrefillTotal,
            "prefillPasses": [firstPrompt.count],
            "decodeSeconds": optInTurns.first?["decodeSeconds"] ?? [Double](),
            "peakFootprintBytes": footprint?.peakFootprintBytes ?? 0,
            "mlxPeakBytes": Swift.max(0, MLX.Memory.peakMemory),
            "baselineTurns": baselineTurns,
            "optInTurns": optInTurns,
            "baselineLaterTurnsPrefillSeconds": baselinePrefillTotal,
            "optInLaterTurnsPrefillSeconds": optInPrefillTotal,
            "prefillSecondsSaved": prefillSaved,
        ]
        try writeRecord(record, name: "qwen4-thinking-switch-arm.json", to: config.out)
    }

    // MARK: - Helpers

    private static func loadContainerTokenizer(_ containerDirectory: URL) throws -> Qwen4Tokenizer {
        let data = try Data(contentsOf: containerDirectory.appendingPathComponent("tiktoken.model"))
        guard data.count == Qwen4Tokenizer.tiktokenModelBytes,
            FileDigestComputer.sha256(of: data) == Qwen4Tokenizer.tiktokenModelSHA256
        else {
            throw Qwen4ModelFixture.Failure("the container's tiktoken.model is not the pinned file")
        }
        return try Qwen4Tokenizer(data: data)
    }

    private static func writeRecord(
        _ record: [String: Any], name: String, to out: URL?
    ) throws {
        let data = try JSONSerialization.data(
            withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
        if let out {
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            try data.write(to: out.appendingPathComponent(name))
        }
        print(String(decoding: data, as: UTF8.self))
    }
}

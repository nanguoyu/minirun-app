import Foundation
import MLX
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Stage 1 of `docs/design/qwen4-mtp.md`: a forced-draft, row-invariant
/// verify pass with replay rollback, measured against MTP off on one model.
///
/// No MTP head: the drafts are the MTP-off run's own greedy ids, kept or
/// replaced by a wrong id according to an acceptance pattern, so every
/// accepted run length is exercised and nothing depends on a drafter. For
/// each verify width `K` and mode (``Qwen4VerifyMode``) it walks the same
/// answer the MTP-off decode loop produced: one verify pass over the pending
/// token and `K - 1` drafts, the greedy walk, a rollback when a draft is
/// rejected, until the answer is emitted. The gate: every emitted token's
/// logits and step score are bit-identical to the decode loop's, and so are
/// its ids. The seconds of each pass give `V(K) / V(1)`.
///
/// Armed from `Qwen4StatedRunTests/testARealContainerRun` after its stated
/// run (whose record the workflow reads), with the stated run's variables
/// and these:
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_VERIFY` | `1` arms it |
/// | `MINIRUN_QWEN4_VERIFY_ROWS` | the widths `K`, comma-separated; default `1,2,3,4,5` |
/// | `MINIRUN_QWEN4_VERIFY_MODES` | `rows`, `batched` or both, comma-separated; default both |
/// | `MINIRUN_QWEN4_VERIFY_PATTERNS` | `all`, `none`, `measured`, comma-separated; default `all,measured` |
/// | `MINIRUN_QWEN4_VERIFY_TOKENS` | the answer's length, default the stated run's `MINIRUN_QWEN4_NEW_TOKENS` |
///
/// The record lands in `<MINIRUN_QWEN4_OUT>/verify/`, beside the stated
/// run's, so the workflow's summary still reads the stated run's.
enum Qwen4VerifyArm {
    enum Pattern: String, Codable, CaseIterable {
        /// Every draft right: each pass emits `K` tokens, no rollback.
        case all
        /// Every draft wrong: each pass emits one token and rolls back `K - 1`.
        case none
        /// Accepted run lengths drawn from the MTP study's pooled histogram
        /// at thinking off for `k = K - 1` drafts (job 4255841).
        case measured
    }

    struct Configuration {
        var rows: [Int]
        var modes: [Qwen4VerifyMode]
        var patterns: [Pattern]
        var tokens: Int
    }

    /// The study's accepted-run-length histograms, thinking off, k = 1, 2, 3
    /// (`docs/experiments/2026-12-05-qwen4-mtp-study/README.md`).
    static let measuredHistograms: [Int: [Int]] = [
        1: [380, 1116], 2: [357, 452, 451], 3: [342, 429, 300, 129],
    ]

    static func load(
        _ environment: [String: String] = ProcessInfo.processInfo.environment, defaultTokens: Int
    ) throws -> Configuration? {
        guard environment["MINIRUN_QWEN4_VERIFY"] == "1" else { return nil }
        func list<T>(_ key: String, _ fallback: [T], _ parse: (String) -> T?) throws -> [T] {
            guard let text = environment[key], !text.isEmpty else { return fallback }
            let values = text.split(separator: ",").map { parse(String($0)) }
            guard !values.isEmpty, values.allSatisfy({ $0 != nil }) else {
                throw Qwen4ModelFixture.Failure("\(key) '\(text)'")
            }
            return values.map { $0! }
        }
        let rows = try list("MINIRUN_QWEN4_VERIFY_ROWS", [1, 2, 3, 4, 5]) { Int($0) }
        guard rows.allSatisfy({ (1...8).contains($0) }) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_VERIFY_ROWS: widths from 1 to 8")
        }
        let tokens = Int(environment["MINIRUN_QWEN4_VERIFY_TOKENS"] ?? "\(defaultTokens)") ?? -1
        guard tokens >= 2 else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_VERIFY_TOKENS must be at least 2")
        }
        return Configuration(
            rows: rows,
            modes: try list("MINIRUN_QWEN4_VERIFY_MODES", Qwen4VerifyMode.allCases) {
                Qwen4VerifyMode(rawValue: $0)
            },
            patterns: try list("MINIRUN_QWEN4_VERIFY_PATTERNS", [.all, .measured]) {
                Pattern(rawValue: $0)
            },
            tokens: tokens)
    }

    /// One walk of the answer at one width, mode and pattern.
    struct Walk: Codable {
        let mode: Qwen4VerifyMode
        let rows: Int
        let pattern: Pattern
        /// Every pass's rows and seconds, the accepted drafts, and the
        /// rollback's seconds (0 when every row was accepted).
        let passRows: [Int]
        let passSeconds: [Double]
        let accepted: [Int]
        let rollbackSeconds: [Double]
        /// Full-width passes' mean split: storage (dense, head and expert
        /// reads, the read-ahead's wait), the GPU wait at each layer's end,
        /// and the rest (dispatch, host work).
        let meanFullPassSplit: [String: Double]?
        /// Distinct routed experts a layer read, the mean over full-width passes.
        let meanUnionExperts: Double?
        /// Emitted tokens whose logits, score and id equal the decode loop's,
        /// and those that do not.
        let identicalSteps: Int
        let differentSteps: Int
        let firstDifference: String?
        /// Full-width passes' mean seconds against the decode loop's mean.
        let meanFullPassSeconds: Double?
        let ratioToDecode: Double?
        /// Seconds an emitted token: every pass and rollback over the tokens.
        let secondsPerEmittedToken: Double
    }

    struct Record: Codable {
        let codeRevision: String
        let containerPath: String
        let rung: String
        let activationDType: String
        let verifiesTileDigests: Bool
        let expertPoolSlots: Int?
        let rollbackWindow: Int
        let streamSchedule: String
        let promptTokens: Int
        let answerTokenIDs: [Int]
        /// The stated run's ids, which the decode loop here must repeat.
        let statedRunTokenIDs: [Int]?
        /// The decode loop's seconds a token, before and after the walks.
        let decodeSecondsBefore: [Double]
        let decodeSecondsAfter: [Double]
        let walks: [Walk]
        /// Every walk of every mode identical to the decode loop.
        let identical: [String: Bool]
        let peakFootprintBytes: UInt64?
        let mlxPeakBytes: Int
    }

    /// The deterministic pattern of accepted drafts for one walk.
    struct Draws {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        mutating func next(_ histogram: [Int]) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let total = histogram.reduce(0, +)
            var pick = Int((state >> 33) % UInt64(total))
            for (count, weight) in histogram.enumerated() {
                if pick < weight { return count }
                pick -= weight
            }
            return histogram.count - 1
        }
    }

    /// The MTP-off decode loop from `state`: `tokens` ids (the first from
    /// `first`, the prefill's step), each step's logits and seconds.
    static func decodeLoop(
        model: Qwen4Model, state start: Qwen4ModelState, first: Qwen4Step, tokens: Int
    ) throws -> (ids: [Int], logits: [[Float]], seconds: [Double]) {
        var state = start
        var ids = [first.greedyTokenID]
        var logits = [first.logits]
        var seconds = [Double]()
        while ids.count < tokens {
            let step = try model.decode(ids.last!, state: &state)
            ids.append(step.greedyTokenID)
            logits.append(step.logits)
            seconds.append(step.seconds)
        }
        return (ids, logits, seconds)
    }

    static func sameBits(_ a: [Float], _ b: [Float]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { $0.bitPattern == $1.bitPattern }
    }

    /// Walk the answer `ids` (whose decode-loop logits are `logits`, row `i`
    /// predicting `ids[i]`) from `start`, where `ids[0]` is pending.
    static func walk(
        model: Qwen4Model, from start: Qwen4ModelState, ids: [Int], logits: [[Float]],
        rows width: Int, mode: Qwen4VerifyMode, pattern: Pattern, decodeMean: Double
    ) throws -> Walk {
        let vocabulary = model.config.vocabularySize
        let dtype = model.options.activationDType
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var draws = Draws()
        var state = start
        var cursor = 0
        var passRows = [Int](), passSeconds = [Double](), accepted = [Int](), rollbackSeconds = [Double]()
        var splits = [[String: Double]]()
        var unions = [Double]()
        var identical = 0, different = 0
        var firstDifference: String?
        let last = ids.count - 1
        while cursor < last {
            let room = last - cursor
            let drafts = Swift.min(width - 1, room - 1)
            let planned: Int
            switch pattern {
            case .all: planned = drafts
            case .none: planned = 0
            case .measured:
                planned = Swift.min(drafts, draws.next(measuredHistograms[Swift.max(1, width - 1)] ?? [0, 1]))
            }
            var tokens = [ids[cursor]]
            for i in 1...Swift.max(1, drafts) where drafts >= 1 {
                let truth = ids[cursor + i]
                tokens.append(i <= planned ? truth : (truth + 1) % vocabulary)
            }
            let step = try model.verify(tokens, state: &state, mode: mode)
            passRows.append(tokens.count)
            passSeconds.append(step.seconds)
            if tokens.count == width {
                unions.append(Double(step.unionExperts.reduce(0, +)) / Double(step.unionExperts.count))
                let t = step.timings
                let storage = t.denseReadSeconds + t.headReadSeconds + t.readAheadWaitSeconds
                    + t.expertWaitSeconds + t.expertCopySeconds + t.ngramSeconds
                splits.append([
                    "storage": storage, "gpuWait": t.layerEvalSeconds, "router": t.routerSeconds,
                    "rest": step.seconds - storage - t.layerEvalSeconds - t.routerSeconds,
                ])
            }
            var taken = 0
            while taken < tokens.count - 1, tokens[taken + 1] == step.greedy[taken] { taken += 1 }
            accepted.append(taken)
            for j in 0...taken {
                let index = cursor + 1 + j
                let rowScore = try Qwen4StepScore.score(
                    index: index, logits: step.logits[j], dtype: dtype, greedy: step.greedy[j],
                    fed: ids[index], forced: nil)
                let loopScore = try Qwen4StepScore.score(
                    index: index, logits: logits[index], dtype: dtype,
                    greedy: try Qwen4Head.greedy(logits[index], rows: 1)[0], fed: ids[index], forced: nil)
                let sameScore = try encoder.encode(rowScore) == encoder.encode(loopScore)
                let same = sameBits(step.logits[j], logits[index]) && step.greedy[j] == ids[index]
                    && sameScore
                if same {
                    identical += 1
                } else {
                    different += 1
                    if firstDifference == nil {
                        let gap = zip(step.logits[j], logits[index]).map { abs($0 - $1) }.max() ?? 0
                        firstDifference =
                            "token \(index) (pass at \(cursor), row \(j)): greedy \(step.greedy[j]) "
                            + "against \(ids[index]), largest logit difference \(gap)"
                    }
                }
            }
            let rolledBack = MonotonicClock.now()
            try model.rollback(&state, keeping: taken + 1, after: step)
            rollbackSeconds.append(taken + 1 < tokens.count ? MonotonicClock.seconds(since: rolledBack) : 0)
            cursor += taken + 1
        }
        var meanSplit: [String: Double]?
        if !splits.isEmpty {
            meanSplit = [:]
            for key in splits[0].keys {
                meanSplit![key] = splits.map { $0[key] ?? 0 }.reduce(0, +) / Double(splits.count)
            }
        }
        let full = zip(passRows, passSeconds).filter { $0.0 == width }.map(\.1)
        let meanFull = full.isEmpty ? nil : full.reduce(0, +) / Double(full.count)
        let total = passSeconds.reduce(0, +) + rollbackSeconds.reduce(0, +)
        return Walk(
            mode: mode, rows: width, pattern: pattern, passRows: passRows, passSeconds: passSeconds,
            accepted: accepted, rollbackSeconds: rollbackSeconds, meanFullPassSplit: meanSplit,
            meanUnionExperts: unions.isEmpty ? nil : unions.reduce(0, +) / Double(unions.count),
            identicalSteps: identical, differentSteps: different, firstDifference: firstDifference,
            meanFullPassSeconds: meanFull, ratioToDecode: meanFull.map { $0 / decodeMean },
            secondsPerEmittedToken: total / Double(Swift.max(1, last)))
    }

    /// Everything on one model: prefill, the decode loop, every walk, the
    /// decode loop again.
    static func measure(
        model: Qwen4Model, prompt: [Int], passTokens: Int?, configuration: Configuration,
        statedRunTokenIDs: [Int]?, describe: (Qwen4Model) -> (rung: String, path: String, schedule: String)
    ) throws -> Record {
        var state = try model.makeState()
        let first = try model.prefill(prompt, state: &state, passTokens: passTokens)
        let before = try decodeLoop(model: model, state: state, first: first, tokens: configuration.tokens)
        let decodeMean = before.seconds.reduce(0, +) / Double(Swift.max(1, before.seconds.count))
        var walks = [Walk]()
        for mode in configuration.modes {
            for rows in configuration.rows {
                for pattern in configuration.patterns {
                    if rows == 1, pattern != configuration.patterns.first { continue }
                    let walk = try walk(
                        model: model, from: state, ids: before.ids, logits: before.logits, rows: rows,
                        mode: mode, pattern: pattern, decodeMean: decodeMean)
                    print(
                        "Qwen4 verify \(mode.rawValue) K=\(rows) \(pattern.rawValue): "
                            + "\(walk.identicalSteps) identical, \(walk.differentSteps) different; "
                            + "full pass \(walk.meanFullPassSeconds.map { String(format: "%.4f", $0) } ?? "-") s, "
                            + "x\(walk.ratioToDecode.map { String(format: "%.3f", $0) } ?? "-") of decode "
                            + "\(String(format: "%.4f", decodeMean)) s; "
                            + "\(String(format: "%.4f", walk.secondsPerEmittedToken)) s an emitted token"
                            + (walk.firstDifference.map { "; first difference: \($0)" } ?? ""))
                    walks.append(walk)
                }
            }
        }
        let after = try decodeLoop(model: model, state: state, first: first, tokens: configuration.tokens)
        var identical = [String: Bool]()
        for mode in configuration.modes {
            identical[mode.rawValue] = walks.filter { $0.mode == mode }.allSatisfy { $0.differentSteps == 0 }
        }
        identical["decodeRepeats"] = after.ids == before.ids
            && zip(after.logits, before.logits).allSatisfy { sameBits($0, $1) }
        let described = describe(model)
        return Record(
            codeRevision: BuildInfo.gitRevision, containerPath: described.path, rung: described.rung,
            activationDType: "\(model.options.activationDType)",
            verifiesTileDigests: model.options.verifiesTileDigests,
            expertPoolSlots: model.options.expertPoolSlots, rollbackWindow: model.options.rollbackWindow,
            streamSchedule: described.schedule, promptTokens: prompt.count, answerTokenIDs: before.ids,
            statedRunTokenIDs: statedRunTokenIDs, decodeSecondsBefore: before.seconds,
            decodeSecondsAfter: after.seconds, walks: walks, identical: identical,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes,
            mlxPeakBytes: MLX.GPU.peakMemory)
    }

    /// On a real container, with the stated run's configuration: the model
    /// at its rung and plan, a pool wide enough for the union of the widest
    /// pass, a rollback window as wide as the widest pass.
    static func run(
        _ configuration: Configuration, stated: Qwen4StatedRun.Configuration,
        statedRunTokenIDs: [Int]?
    ) throws -> Record {
        let container = try Qwen4Container(directory: stated.containerDirectory)
        let plan = try Qwen4StatedRun.plan(for: stated, container: container)
        guard let residency = stated.rung.residency else {
            throw Qwen4ModelFixture.Failure("rung \(stated.rung.rawValue) is not one this runner takes")
        }
        let widest = configuration.rows.max() ?? 1
        var options = stated.options
        options.residency = residency
        options.streamSchedule = plan.streamSchedule
        options.rollbackWindow = 0
        options.verifyRows = widest
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.profile = .off
        if !residency.pinsExperts, plan.heldExpertsPerLayer == 0 {
            options.expertPoolSlots = Swift.max(
                plan.expertPoolSlots, 3 * container.config.expertsPerToken * widest)
        }
        MLX.GPU.set(cacheLimit: Int(plan.mlxCacheBytes))
        MLX.Memory.clearCache()
        let model = try Qwen4Model(container: container, options: options)
        if options.nativeDecode {
            try model.prepareNativeDecode(
                withMTP: widest > 1, startPosition: stated.promptTokenIDs.count)
        }
        let record = try measure(
            model: model, prompt: stated.promptTokenIDs, passTokens: plan.passTokens,
            configuration: configuration, statedRunTokenIDs: statedRunTokenIDs
        ) { model in
            (
                stated.rung.rawValue, stated.containerDirectory.lastPathComponent,
                "read-ahead \(model.streamSchedule.readAheadBytes) B, head windows of "
                    + "\(model.streamSchedule.headWindowTiles) tiles"
            )
        }
        if let directory = stated.outputDirectory?.appendingPathComponent("verify", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(record).write(
                to: directory.appendingPathComponent(
                    "qwen4-verify-\(stated.rung.rawValue)-\(record.answerTokenIDs.count)tok.json"))
        }
        return record
    }
}

import Foundation
import MLX
import Metal
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// MLX's decode pass and the native one, each teacher-forced on a recorded
/// reference run made with the publisher's own code, each held to that
/// reference at every step (`DECISIONS.md` entry 5: the native pass must be
/// no farther from it than MLX).
///
/// The reference is a `reference_run.py` record under
/// `docs/experiments/data/2026-12-05-qwen4-first-real-weight-runs/reference/`
/// (default `a-cuda-4247339`, `MINIRUN_QWEN4_REFERENCE_RECORD`), one of its
/// prompts (`MINIRUN_QWEN4_REFERENCE_CHECK=<prompt>`), every turn of it. Its
/// first turn's input must be the stated run's prompt. A model of its own at
/// the stated rung and held width feeds each turn as a conversation does
/// (the previous answer's last id, then the turn's input, the last id alone,
/// `Qwen4Conversation`), then the turn's recorded answer one id at a time,
/// first with MLX's pass and then, from a fresh state, with the native pass.
/// A turn's first distribution is the prefill's, which both take from MLX's
/// pass; every later one is a decode step.
///
/// At each step each pass's log-softmax over the vocabulary (float64 on the
/// host, from its float32 logits) gives: its own top two; the log
/// probabilities of the reference's top two against the reference's own; and
/// the reference token's margin as the pass sees it, `lp[ref top1] - max of
/// lp over every other id`, against the reference's margin. The reference
/// records only its top two, so no KL divergence is computed.
///
/// | variable | meaning |
/// | --- | --- |
/// | `MINIRUN_QWEN4_REFERENCE_CHECK` | a prompt of the record, `standing`, `chat` |
/// | `MINIRUN_QWEN4_REFERENCE_RECORD` | the record's file name without `.json`, default `a-cuda-4247339` |
///
/// Budget: the stated plan with the native pass priced, plus 1 GB; refuses
/// unless that plus 4 GB is available, stops on 512 MB of swap growth. The
/// record lands in `<MINIRUN_QWEN4_OUT>/reference-check/`.
enum Qwen4ReferenceCheckArm {
    static let headroom: UInt64 = 4 << 30
    static let extraBytes: UInt64 = 1 << 30

    struct Configuration {
        let prompt: String
        let record: String
    }

    static func load(_ environment: [String: String] = ProcessInfo.processInfo.environment) throws
        -> Configuration?
    {
        guard let prompt = environment["MINIRUN_QWEN4_REFERENCE_CHECK"], !prompt.isEmpty else { return nil }
        let record = environment["MINIRUN_QWEN4_REFERENCE_RECORD"] ?? "a-cuda-4247339"
        guard record.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" }) else {
            throw Qwen4ModelFixture.Failure("MINIRUN_QWEN4_REFERENCE_RECORD '\(record)' is not a record's name")
        }
        return Configuration(prompt: prompt, record: record)
    }

    static var referenceDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("docs/experiments/data/2026-12-05-qwen4-first-real-weight-runs/reference")
    }

    struct ReferenceStep {
        let token: Int
        let top1: Int
        let top2: Int
        let top1LogProbability: Double
        let top2LogProbability: Double
        var margin: Double { top1LogProbability - top2LogProbability }
    }

    struct ReferenceTurn {
        let input: [Int]
        let generated: [Int]
        let steps: [ReferenceStep]
    }

    static func reference(_ configuration: Configuration) throws -> [ReferenceTurn] {
        let url = referenceDirectory.appendingPathComponent("\(configuration.record).json")
        guard let root = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
            let prompts = root["prompts"] as? [String: Any],
            let prompt = prompts[configuration.prompt] as? [String: Any],
            let plain = prompt["plain"] as? [String: Any],
            let turns = plain["turns"] as? [[String: Any]], !turns.isEmpty
        else {
            throw Qwen4ModelFixture.Failure(
                "\(url.lastPathComponent) has no plain turns for prompt \(configuration.prompt)")
        }
        return try turns.enumerated().map { index, turn in
            guard let input = turn["input_ids"] as? [Int], let generated = turn["generated_ids"] as? [Int],
                let steps = turn["steps"] as? [[String: Any]], steps.count == generated.count
            else {
                throw Qwen4ModelFixture.Failure("turn \(index) of \(configuration.prompt) is not the recorded shape")
            }
            let parsed = try steps.map { step -> ReferenceStep in
                guard let token = step["token"] as? Int, let top1 = step["top1"] as? Int,
                    let top2 = step["top2"] as? Int, let lp1 = step["top1_logprob"] as? Double,
                    let lp2 = step["top2_logprob"] as? Double
                else { throw Qwen4ModelFixture.Failure("a step of turn \(index) lacks its top two") }
                return ReferenceStep(
                    token: token, top1: top1, top2: top2, top1LogProbability: lp1, top2LogProbability: lp2)
            }
            return ReferenceTurn(input: input, generated: generated, steps: parsed)
        }
    }

    struct Side: Codable {
        let top1: Int
        let top2: Int
        let top1LogProbability: Double
        let top2LogProbability: Double
        /// Log probabilities, as this pass computes them, of the reference's
        /// top two.
        let referenceTop1LogProbability: Double
        let referenceTop2LogProbability: Double
        /// `lp[reference top1] - max over every other id`: positive when the
        /// pass agrees with the reference's top1.
        let referenceTokenMargin: Double
        let agrees: Bool
        /// This margin minus the reference's.
        let marginError: Double
        /// Each of the reference's top two: this log probability minus the
        /// reference's.
        let top1LogProbabilityError: Double
        let top2LogProbabilityError: Double
    }

    struct Step: Codable {
        let turn: Int
        let step: Int
        let position: Int
        let referenceTop1: Int
        let referenceTop2: Int
        let referenceMargin: Double
        let mlx: Side
        let native: Side
        /// Whether the native step was the native pass (false for a turn's
        /// first step, the prefill's).
        let nativeDecoded: Bool
    }

    struct Summary: Codable {
        let pass: String
        let steps: Int
        let agreements: Int
        let meanAbsoluteMarginError: Double
        let maxAbsoluteMarginError: Double
        let meanAbsoluteTop1LogProbabilityError: Double
        let meanAbsoluteTop2LogProbabilityError: Double
        let minimumReferenceTokenMargin: Double
    }

    struct Record: Codable {
        let codeRevision: String
        let machine: String
        let gpu: String
        let containerPath: String
        let rung: String
        let heldExpertsPerLayer: Int
        let referenceRecord: String
        let prompt: String
        let budgetBytes: UInt64
        let availableBytesBefore: UInt64
        let swapUsedBytesBefore: UInt64
        let swapUsedBytesAfter: UInt64
        let summaries: [Summary]
        /// Decode steps where the native pass's absolute margin error is
        /// larger than MLX's, and their count.
        let nativeFartherSteps: Int
        let decodeSteps: Int
        let steps: [Step]
        let peakFootprintBytes: UInt64?
    }

    static func side(_ logits: [Float], _ reference: ReferenceStep) -> Side {
        let wide = logits.map(Double.init)
        let top = wide.max() ?? 0
        let logSumExp = top + log(wide.reduce(0) { $0 + exp($1 - top) })
        var best = (index: 0, value: -Double.infinity)
        var second = (index: 0, value: -Double.infinity)
        var otherBest = -Double.infinity
        for (index, value) in wide.enumerated() {
            if value > best.value {
                second = best
                best = (index, value)
            } else if value > second.value {
                second = (index, value)
            }
            if index != reference.top1, value > otherBest { otherBest = value }
        }
        let lp1 = wide[reference.top1] - logSumExp
        let lp2 = wide[reference.top2] - logSumExp
        let margin = wide[reference.top1] - otherBest
        return Side(
            top1: best.index, top2: second.index, top1LogProbability: best.value - logSumExp,
            top2LogProbability: second.value - logSumExp, referenceTop1LogProbability: lp1,
            referenceTop2LogProbability: lp2, referenceTokenMargin: margin, agrees: best.index == reference.top1,
            marginError: margin - reference.margin, top1LogProbabilityError: lp1 - reference.top1LogProbability,
            top2LogProbabilityError: lp2 - reference.top2LogProbability)
    }

    /// Every turn teacher-forced through `model`, the decode steps with the
    /// native pass or MLX's: each step's logits and position.
    static func forced(
        _ turns: [ReferenceTurn], model: Qwen4Model, native: Bool, passTokens: Int?,
        guardMemory: (String) throws -> Void
    ) throws -> [(turn: Int, step: Int, position: Int, logits: [Float], decoded: Bool)] {
        var state = try model.makeState()
        var out = [(turn: Int, step: Int, position: Int, logits: [Float], decoded: Bool)]()
        let endOfTurn = 248046
        for (index, turn) in turns.enumerated() {
            var fed = turn.input
            if index > 0 {
                let previous = turns[index - 1].generated
                fed = [previous[previous.count - 1]] + (previous.last == endOfTurn ? [] : [endOfTurn]) + fed
            }
            model.setNativeDecode(false)
            let first = try model.prefill(fed, state: &state, passTokens: passTokens, lastTokenAlone: index > 0)
            out.append((index, 0, state.position - 1, first.logits, false))
            for k in 1..<turn.generated.count {
                model.setNativeDecode(native)
                if native {
                    guard try model.usesNativeDecode(state: state) else {
                        throw Qwen4ModelFixture.Failure("the native pass does not decode at \(state.position)")
                    }
                }
                let position = state.position
                let step = try model.decode(turn.generated[k - 1], state: &state)
                model.setNativeDecode(false)
                out.append((index, k, position, step.logits, native))
            }
            try guardMemory("after turn \(index + 1), \(native ? "native" : "MLX")")
        }
        return out
    }

    static func run(_ configuration: Configuration, stated: Qwen4StatedRun.Configuration) throws -> Record {
        let turns = try reference(configuration)
        guard turns[0].input == stated.promptTokenIDs else {
            throw Qwen4ModelFixture.Failure(
                "the reference's first turn feeds \(turns[0].input.count) ids that are not the stated prompt's")
        }
        let swapBefore = Qwen4NativeLayerBench.swapUsedBytes()
        let container = try Qwen4Container(directory: stated.containerDirectory)
        guard let residency = stated.rung.residency else {
            throw Qwen4ModelFixture.Failure("rung \(stated.rung.rawValue) is not one the runner takes")
        }
        var planned = stated
        planned.policy.nativeDecode = true
        let plan = try Qwen4StatedRun.plan(for: planned, container: container)
        let budget = plan.requiredBytes + extraBytes
        let available = Qwen4NativeLayerBench.availableMemoryBytesByTheWorkflow()
        let footprintStart = ProcessFootprint.current()?.footprintBytes ?? 0
        print(
            "Qwen4 reference check budget: \(budget) B at \(stated.rung.rawValue), held "
                + "\(plan.heldExpertsPerLayer); available \(available) B, swap used \(swapBefore) B")
        guard budget + headroom <= available else {
            throw Qwen4ModelFixture.Failure(
                "the reference check's budget \(budget) B plus \(headroom) B is more than the \(available) B available")
        }
        func guardMemory(_ phase: String) throws {
            let footprint = ProcessFootprint.current()?.footprintBytes ?? 0
            let swap = Qwen4NativeLayerBench.swapUsedBytes()
            guard footprint <= footprintStart + budget else {
                throw Qwen4ModelFixture.Failure(
                    "reference check stopped \(phase): the footprint \(footprint) B passed the budget \(budget) B")
            }
            guard swap <= swapBefore + (512 << 20) else {
                throw Qwen4ModelFixture.Failure(
                    "reference check stopped \(phase): swap in use grew from \(swapBefore) B to \(swap) B")
            }
        }

        var options = stated.options
        options.residency = residency
        options.heldExpertsPerLayer = plan.heldExpertsPerLayer
        options.streamSchedule = plan.streamSchedule
        options.profile = .off
        options.nativeDecode = false
        let model = try Qwen4Model(container: container, options: options)
        let mlx = try forced(
            turns, model: model, native: false, passTokens: plan.passTokens, guardMemory: guardMemory)
        let native = try forced(
            turns, model: model, native: true, passTokens: plan.passTokens, guardMemory: guardMemory)

        var steps = [Step]()
        for (m, n) in zip(mlx, native) {
            precondition(m.turn == n.turn && m.step == n.step && m.position == n.position)
            let reference = turns[m.turn].steps[m.step]
            let step = Step(
                turn: m.turn, step: m.step, position: m.position, referenceTop1: reference.top1,
                referenceTop2: reference.top2, referenceMargin: reference.margin, mlx: side(m.logits, reference),
                native: side(n.logits, reference), nativeDecoded: n.decoded)
            steps.append(step)
            print(
                "Qwen4 reference check turn \(step.turn + 1) step \(step.step) at \(step.position): reference "
                    + "\(reference.top1) over \(reference.top2) by \(reference.margin); MLX "
                    + "\(step.mlx.top1) margin \(step.mlx.referenceTokenMargin) (error \(step.mlx.marginError)); "
                    + "native \(step.native.top1) margin \(step.native.referenceTokenMargin) "
                    + "(error \(step.native.marginError))")
        }
        func summary(_ pass: String, _ pick: (Step) -> Side) -> Summary {
            let sides = steps.map(pick)
            let count = Double(sides.count)
            return Summary(
                pass: pass, steps: sides.count, agreements: sides.filter(\.agrees).count,
                meanAbsoluteMarginError: sides.reduce(0) { $0 + abs($1.marginError) } / count,
                maxAbsoluteMarginError: sides.map { abs($0.marginError) }.max() ?? 0,
                meanAbsoluteTop1LogProbabilityError: sides.reduce(0) { $0 + abs($1.top1LogProbabilityError) } / count,
                meanAbsoluteTop2LogProbabilityError: sides.reduce(0) { $0 + abs($1.top2LogProbabilityError) } / count,
                minimumReferenceTokenMargin: sides.map(\.referenceTokenMargin).min() ?? 0)
        }
        let decoded = steps.filter(\.nativeDecoded)
        let summaries = [summary("MLX", { $0.mlx }), summary("native", { $0.native })]
        for s in summaries {
            print(
                "Qwen4 reference check \(s.pass): \(s.agreements) of \(s.steps) steps agree; margin error mean "
                    + "\(s.meanAbsoluteMarginError) max \(s.maxAbsoluteMarginError); log probability error of "
                    + "the reference's top1 mean \(s.meanAbsoluteTop1LogProbabilityError), top2 "
                    + "\(s.meanAbsoluteTop2LogProbabilityError); smallest margin \(s.minimumReferenceTokenMargin)")
        }
        let farther = decoded.filter { abs($0.native.marginError) > abs($0.mlx.marginError) }.count
        print("Qwen4 reference check: the native margin error is larger than MLX's at \(farther) of \(decoded.count) decode steps")

        let record = Record(
            codeRevision: BuildInfo.gitRevision, machine: Qwen4NativeLayerBench.machine(),
            gpu: MTLCreateSystemDefaultDevice()?.name ?? "none",
            containerPath: stated.containerDirectory.lastPathComponent, rung: stated.rung.rawValue,
            heldExpertsPerLayer: plan.heldExpertsPerLayer, referenceRecord: configuration.record,
            prompt: configuration.prompt, budgetBytes: budget, availableBytesBefore: available,
            swapUsedBytesBefore: swapBefore, swapUsedBytesAfter: Qwen4NativeLayerBench.swapUsedBytes(),
            summaries: summaries, nativeFartherSteps: farther, decodeSteps: decoded.count, steps: steps,
            peakFootprintBytes: ProcessFootprint.current()?.peakFootprintBytes)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let json = try encoder.encode(record)
        if let directory = stated.outputDirectory?.appendingPathComponent("reference-check", isDirectory: true) {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try json.write(
                to: directory.appendingPathComponent("qwen4-reference-check-\(configuration.prompt).json"))
        }
        return record
    }
}

final class Qwen4ReferenceCheckArmTests: XCTestCase {
    /// The chat prompt's record reads as two turns whose ids continue as a
    /// conversation feeds them (83 positions before the second answer).
    func testTheReferenceReadsEveryTurn() throws {
        let turns = try Qwen4ReferenceCheckArm.reference(.init(prompt: "chat", record: "a-cuda-4247339"))
        XCTAssertEqual(turns.map(\.input.count), [30, 16])
        XCTAssertEqual(turns.map(\.generated.count), [37, 60])
        XCTAssertEqual(turns[0].generated.last, 248046)
        XCTAssertEqual(turns[0].input.count + turns[0].generated.count + turns[1].input.count, 83)
        XCTAssertEqual(turns[0].steps[16].margin, 0.625)
        XCTAssertEqual(turns[0].steps.map(\.top1), turns[0].generated)
    }

    /// A pass's side: the reference token's margin over every other id,
    /// agreement, and the log probabilities of the reference's top two.
    func testASideMeasuresTheReferenceTokenAgainstEveryOtherID() {
        let reference = Qwen4ReferenceCheckArm.ReferenceStep(
            token: 2, top1: 2, top2: 0, top1LogProbability: -0.5, top2LogProbability: -1.5)
        let agreeing = Qwen4ReferenceCheckArm.side([1, 0, 3, 2.5], reference)
        XCTAssertTrue(agreeing.agrees)
        XCTAssertEqual(agreeing.referenceTokenMargin, 0.5, accuracy: 1e-12)
        XCTAssertEqual(agreeing.marginError, 0.5 - 1, accuracy: 1e-12)
        XCTAssertEqual(agreeing.top2, 3)
        let logSumExp = log(exp(1.0) + exp(0.0) + exp(3.0) + exp(2.5))
        XCTAssertEqual(agreeing.referenceTop1LogProbability, 3 - logSumExp, accuracy: 1e-12)
        XCTAssertEqual(agreeing.referenceTop2LogProbability, 1 - logSumExp, accuracy: 1e-12)
        let flipped = Qwen4ReferenceCheckArm.side([1, 0, 2.5, 3], reference)
        XCTAssertFalse(flipped.agrees)
        XCTAssertEqual(flipped.referenceTokenMargin, -0.5, accuracy: 1e-12)
        XCTAssertEqual(flipped.top1, 3)
    }
}

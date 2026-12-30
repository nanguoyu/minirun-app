import Foundation
import Metal
import MLX
import MinirunKit
import StorageCore
import XCTest

@testable import MinirunRunners
@testable import ModelAdapters

/// Verifies lossless speculative rejection sampling for `temperature > 0` across
/// `HostTokenSampler`, `Qwen4MTPDecoding`, `Qwen4ChatSession`, `Qwen4GGMLSession`,
/// and `OpenAIRunnerCoordinator`.
final class SpeculativeRejectionSamplingTests: XCTestCase {
    private let stops = [1_023, 1_022]

    private static var scratch: URL?
    private static var qwenContainerURL: URL?

    override class func setUp() {
        super.setUp()
        do {
            let root = try Qwen4ModelFixture.makeScratch("spec-rej-sampling")
            scratch = root
            qwenContainerURL = try Qwen4ModelFixture.unpack("a", into: root)
        } catch {
            XCTFail("the fixture did not unpack: \(error)")
        }
    }

    override class func tearDown() {
        ActiveHeldModelStore.releaseAll()
        Qwen4GGMLHeldSessions.releaseAll()
        Qwen4ModelFixture.removeScratch(scratch)
        scratch = nil
        qwenContainerURL = nil
        super.tearDown()
    }

    private func makeQwen4Model(installMTP: Bool, verifyRows: Int = 6) throws -> Qwen4Model {
        var options = Qwen4ModelOptions()
        options.activationDType = .float32
        options.rowDequantization = .float32
        options.verifyRows = verifyRows
        options.expertPoolSlots = 3 * 2 * Swift.max(1, verifyRows)
        let model = try Qwen4Model(
            container: Qwen4Container(directory: try XCTUnwrap(Self.qwenContainerURL)),
            options: options)
        if installMTP {
            try Qwen4MTPFixture.install(on: model)
        }
        return model
    }

    /// Reference exact softmax + nucleus `top_p` probability vector in Double precision.
    private static func exactTargetDistribution(
        logits: [Float], temperature: Float, topP: Float
    ) -> [Double] {
        let maxLogit = Double(logits.max() ?? 0)
        let invTemp = 1.0 / Double(temperature)
        var weights = logits.enumerated().map { (idx, val) -> (Int, Double) in
            (idx, exp((Double(val) - maxLogit) * invTemp))
        }
        let total = weights.reduce(0.0) { $0 + $1.1 }
        if topP < 1.0 {
            weights.sort { lhs, rhs in
                if lhs.1 != rhs.1 { return lhs.1 > rhs.1 }
                return lhs.0 < rhs.0
            }
            var kept: [(Int, Double)] = []
            var cum = 0.0
            let threshold = Double(topP) * total
            for item in weights {
                kept.append(item)
                cum += item.1
                if cum >= threshold { break }
            }
            var probs = Array(repeating: 0.0, count: logits.count)
            for (idx, w) in kept { probs[idx] = w / cum }
            return probs
        }
        return weights.map { $0.1 / total }
    }

    // MARK: - 1. Statistical Distribution Fidelity & Lazy Row Evaluation

    /// Verifies across 24,000 seeds that deterministic-draft rejection sampling
    /// reproduces the exact target softmax + `top_p` distribution with zero bias
    /// regardless of which token is drafted (high-prob, low-prob, or outside nucleus).
    func testRejectionSamplingMatchesExactTargetDistributionStatistically() {
        let logits: [Float] = [1.4, 0.9, 0.3, -0.4, -1.2, -3.5]
        let cases: [(temperature: Float, topP: Float, draft: Int)] = [
            (1.0, 1.0, 0),  // draft = highest prob token
            (1.0, 1.0, 3),  // draft = lower prob token
            (0.7, 0.9, 1),  // draft inside nucleus
            (0.7, 0.9, 5),  // draft outside nucleus (0 acceptance, pure rejection draw)
        ]
        let trials = 24_000
        let tolerance = 0.015  // > 4.5 sigma at N=24,000 (max SE ~ 0.0032)

        for (temp, topP, draft) in cases {
            let expected = Self.exactTargetDistribution(
                logits: logits, temperature: temp, topP: topP)
            var counts = Array(repeating: 0, count: logits.count)
            var acceptCount = 0

            for s in 0..<trials {
                let sampler = HostTokenSampler(
                    parameters: SamplingParameters(
                        temperature: temp, topP: topP, seed: UInt64(s) &+ 0xA5A5_0001))
                let verification = sampler.verifyDrafts(
                    startPosition: 7,
                    drafts: [draft],
                    greedyTokenIDs: [0, 0],
                    rowLogits: { _ in logits })
                let emitted0 = verification.candidates[0]
                counts[emitted0] += 1
                if verification.accepted == 1 {
                    acceptCount += 1
                    XCTAssertEqual(emitted0, draft)
                    XCTAssertEqual(verification.candidates.count, 2)
                } else {
                    XCTAssertNotEqual(emitted0, draft)
                    XCTAssertEqual(verification.candidates.count, 1)
                }
            }

            let label = "T=\(temp) topP=\(topP) draft=\(draft)"
            for token in 0..<logits.count {
                let empirical = Double(counts[token]) / Double(trials)
                if expected[token] == 0 {
                    XCTAssertEqual(counts[token], 0, "\(label): token \(token) outside nucleus drawn")
                } else {
                    XCTAssertEqual(
                        empirical, expected[token], accuracy: tolerance,
                        "\(label): token \(token) empirical=\(empirical) expected=\(expected[token])")
                }
            }
            // Acceptance rate must equal exact target probability p_target(draft).
            let empiricalAccept = Double(acceptCount) / Double(trials)
            XCTAssertEqual(
                empiricalAccept, expected[draft], accuracy: tolerance,
                "\(label): acceptance rate \(empiricalAccept) != p_target(draft) \(expected[draft])")
        }
    }

    /// Verifies that `verifyDrafts` never evaluates host logits in greedy mode,
    /// stops lazily at the first rejected row when `temperature > 0`, and samples
    /// the bonus row when all drafts match.
    func testVerifyDraftsLazyRowEvaluationAndGreedyZeroCopy() {
        let greedySampler = HostTokenSampler(parameters: .greedy)
        var evaluatedRows: [Int] = []
        let greedyRes = greedySampler.verifyDrafts(
            startPosition: 3,
            drafts: [10, 20, 30],
            greedyTokenIDs: [10, 20, 99, 40],
            rowLogits: { row in
                evaluatedRows.append(row)
                return [0, 1, 2]
            })
        XCTAssertTrue(evaluatedRows.isEmpty, "Greedy verifyDrafts must never read host logits")
        XCTAssertEqual(greedyRes.accepted, 2)
        XCTAssertEqual(greedyRes.candidates, [10, 20, 99])
        XCTAssertNil(greedyRes.lastRowLogits)

        // Non-greedy early rejection at row 1 -> rows 2 and 3 must NOT be read.
        let row0: [Float] = [20.0, -20.0, -20.0]  // strongly token 0
        let row1: [Float] = [-20.0, 20.0, -20.0]  // strongly token 1
        let row2: [Float] = [-20.0, -20.0, 20.0]  // strongly token 2
        let row3: [Float] = [20.0, -20.0, -20.0]
        let rows = [row0, row1, row2, row3]

        let stochSampler = HostTokenSampler(
            parameters: SamplingParameters(temperature: 0.7, topP: 0.9, seed: 123))
        evaluatedRows.removeAll()
        let rejectRes = stochSampler.verifyDrafts(
            startPosition: 5,
            drafts: [0, 2, 2],  // row 0 matches 0, row 1 rejects (target is 1 != 2)
            greedyTokenIDs: [0, 1, 2, 0],
            rowLogits: { row in
                evaluatedRows.append(row)
                return rows[row]
            })
        XCTAssertEqual(evaluatedRows, [0, 1], "Rejected rows 2..3 must not be copied to host")
        XCTAssertEqual(rejectRes.accepted, 1)
        XCTAssertEqual(rejectRes.candidates, [0, 1])
        XCTAssertEqual(rejectRes.lastRowLogits, row1)

        // Non-greedy full acceptance -> reads all 4 rows and emits bonus token from row 3.
        evaluatedRows.removeAll()
        let fullRes = stochSampler.verifyDrafts(
            startPosition: 5,
            drafts: [0, 1, 2],
            greedyTokenIDs: [0, 1, 2, 0],
            rowLogits: { row in
                evaluatedRows.append(row)
                return rows[row]
            })
        XCTAssertEqual(evaluatedRows, [0, 1, 2, 3])
        XCTAssertEqual(fullRes.accepted, 3)
        XCTAssertEqual(fullRes.candidates, [0, 1, 2, 0])
        XCTAssertEqual(fullRes.lastRowLogits, row3)
    }

    // MARK: - 2. Qwen4 4-bit (Qwen4ChatSession) Token-for-Token Parity & Rollback

    /// On Qwen4 4-bit (`Qwen4ChatSession`), `temperature > 0` with `mtpDepth = 3/4`
    /// must actively run MTP/SAM cycles and match `mtpDepth = 0` token-for-token
    /// across temperatures (`0.2, 0.7, 1.0`), `top_p` (`0.9, 1.0`), multi-turn
    /// continuation, standalone SAM, and stop-token truncation.
    func testQwen4ChatSessionTempGt0SpeculativeParity() throws {
        let reference = try Qwen4ModelFixture.reference("a")
        let configs: [(Float, Float, UInt64, Int)] = [
            (0.2, 1.0, 101, 3),
            (0.7, 0.9, 202, 3),
            (1.0, 0.9, 303, 4),
            (1.0, 1.0, 404, 4),
        ]

        for (temp, topP, seed, depth) in configs {
            let sampling = SamplingParameters(temperature: temp, topP: topP, seed: seed)
            let label = "T=\(temp) topP=\(topP) seed=\(seed) depth=\(depth)"

            let baseModel = try makeQwen4Model(installMTP: false)
            let specModel = try makeQwen4Model(installMTP: true)

            let baseSession = try Qwen4ChatSession(model: baseModel, stopTokenIDs: stops)
            let specSession = try Qwen4ChatSession(model: specModel, stopTokenIDs: stops)

            let baseTurn1 = try baseSession.respond(
                model: baseModel, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                mtpDepth: 0, sampling: sampling)
            let specTurn1 = try specSession.respond(
                model: specModel, to: reference.prompt, maxNewTokens: 12, passTokens: 4,
                mtpDepth: depth, sampling: sampling)

            XCTAssertNotNil(specTurn1.mtp, "\(label): MTP must be active at temperature > 0")
            XCTAssertGreaterThan(
                specTurn1.mtp?.cycles.reduce(0) { $0 + $1.drafted } ?? 0, 0,
                "\(label): expected drafted tokens at temperature > 0")
            XCTAssertEqual(
                specTurn1.generatedTokenIDs, baseTurn1.generatedTokenIDs,
                "\(label): turn 1 token-for-token parity failed")
            XCTAssertEqual(specTurn1.endPosition, baseTurn1.endPosition, label)
            XCTAssertEqual(specTurn1.finishReason, baseTurn1.finishReason, label)
            XCTAssertEqual(specSession.consumedTokenIDs, baseSession.consumedTokenIDs, label)
            XCTAssertEqual(specSession.pendingTokenID, baseSession.pendingTokenID, label)

            // Turn 2 continuation with a second seed.
            let sampling2 = SamplingParameters(temperature: temp, topP: topP, seed: seed + 1000)
            let turn2Input = [17, 401, 9, 33, 250]
            let baseTurn2 = try baseSession.respond(
                model: baseModel, to: turn2Input, maxNewTokens: 8, passTokens: 4,
                mtpDepth: 0, sampling: sampling2)
            let specTurn2 = try specSession.respond(
                model: specModel, to: turn2Input, maxNewTokens: 8, passTokens: 4,
                mtpDepth: depth, sampling: sampling2)

            XCTAssertNotNil(specTurn2.mtp, "\(label): turn 2 MTP must be active at temperature > 0")
            XCTAssertEqual(
                specTurn2.generatedTokenIDs, baseTurn2.generatedTokenIDs,
                "\(label): turn 2 token-for-token parity failed")
            XCTAssertEqual(specTurn2.endPosition, baseTurn2.endPosition, label)
            XCTAssertEqual(specSession.consumedTokenIDs, baseSession.consumedTokenIDs, label)
        }
    }

    /// Forces exact target drafts via `Qwen4MTPDecoding.propose(override:)` at
    /// `temperature > 0` to verify partial acceptance + rollback, full acceptance
    /// + bonus token emission, and mid-cycle stop-token truncation on Qwen4 4-bit.
    func testQwen4MTPDecodingTempGt0AcceptanceBonusAndStopTruncation() throws {
        let reference = try Qwen4ModelFixture.reference("a")
        let sampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 8888)

        // Discover the exact depth=0 sequence first so we can inject matching and
        // mismatching drafts deterministically.
        let refModel = try makeQwen4Model(installMTP: false)
        let refSession = try Qwen4ChatSession(model: refModel, stopTokenIDs: stops)
        let refTurn = try refSession.respond(
            model: refModel, to: reference.prompt, maxNewTokens: 10, passTokens: 4,
            mtpDepth: 0, sampling: sampling)
        let expected = refTurn.generatedTokenIDs
        XCTAssertEqual(expected.count, 10)

        // 1. Direct `Qwen4MTPDecoding.propose` + `commitWithTiming`:
        //    Cycle 1: inject 2 matching drafts + 1 mismatch -> accepts 2, emits 3 (rolls back 1).
        //    Cycle 2: inject 3 matching drafts -> accepts 3, emits 4 (with bonus token!).
        let specModel = try makeQwen4Model(installMTP: true)
        var state = try specModel.makeState()
        var head: Qwen4MTPState? = try specModel.makeMTPState(depth: 3)
        let preStep = try specModel.prefill(
            reference.prompt, state: &state, passTokens: 4,
            preMixer: { streams, tokens in
                specModel.mtpRecord(&head!, streams: streams, consumed: tokens)
                try specModel.mtpCatchUp(&head!, seeding: false)
            })
        let sampler = HostTokenSampler(parameters: sampling)
        let tok0 = sampler.sample(
            atPosition: 0, logits: preStep.logitsProvider(), greedyTokenID: preStep.greedyTokenID)
        XCTAssertEqual(tok0, expected[0])
        specModel.mtpResolve(&head!, next: tok0)

        let badDraft = (expected[3] + 1) % specModel.config.vocabularySize
        let prop1 = try Qwen4MTPDecoding.propose(
            model: specModel, state: &state, head: &head, pending: tok0, depth: 3,
            sampler: sampler, generationPosition: 1,
            override: { _, _ in [expected[1], expected[2], badDraft] })
        XCTAssertEqual(prop1.accepted, 2, "Must accept first 2 matching drafts at T=0.7")
        XCTAssertEqual(prop1.candidates, [expected[1], expected[2], expected[3]])
        _ = try Qwen4MTPDecoding.commitWithTiming(
            model: specModel, state: &state, head: &head, proposal: prop1,
            keeping: prop1.candidates.count)
        XCTAssertEqual(state.position, reference.prompt.count + 3)

        let prop2 = try Qwen4MTPDecoding.propose(
            model: specModel, state: &state, head: &head, pending: expected[3], depth: 3,
            sampler: sampler, generationPosition: 4,
            override: { _, _ in [expected[4], expected[5], expected[6]] })
        XCTAssertEqual(prop2.accepted, 3, "Must accept all 3 matching drafts at T=0.7")
        XCTAssertEqual(prop2.candidates, [expected[4], expected[5], expected[6], expected[7]])
        _ = try Qwen4MTPDecoding.commitWithTiming(
            model: specModel, state: &state, head: &head, proposal: prop2,
            keeping: prop2.candidates.count)
        XCTAssertEqual(state.position, reference.prompt.count + 7)

        // 2. Stop-token truncation mid-turn on Qwen4ChatSession (choose expected[4] as stop token).
        let syntheticStop = expected[4]
        let stopList = [syntheticStop, stops[0]]
        let baseStopModel = try makeQwen4Model(installMTP: false)
        let specStopModel = try makeQwen4Model(installMTP: true)
        let baseStopSession = try Qwen4ChatSession(model: baseStopModel, stopTokenIDs: stopList)
        let specStopSession = try Qwen4ChatSession(model: specStopModel, stopTokenIDs: stopList)

        let baseStopTurn = try baseStopSession.respond(
            model: baseStopModel, to: reference.prompt, maxNewTokens: 10, passTokens: 4,
            mtpDepth: 0, sampling: sampling)
        let specStopTurn = try specStopSession.respond(
            model: specStopModel, to: reference.prompt, maxNewTokens: 10, passTokens: 4,
            mtpDepth: 3, sampling: sampling)

        XCTAssertEqual(baseStopTurn.finishReason, "eos")
        XCTAssertEqual(specStopTurn.finishReason, "eos")
        XCTAssertEqual(specStopTurn.generatedTokenIDs, baseStopTurn.generatedTokenIDs)
        XCTAssertEqual(specStopTurn.generatedTokenIDs.last, syntheticStop)
        XCTAssertEqual(specStopSession.consumedTokenIDs, baseStopSession.consumedTokenIDs)
        XCTAssertEqual(specStopSession.pendingTokenID, syntheticStop)

        // Turn 2 after stop-token truncation must also match token-for-token.
        let followSampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 9999)
        let baseFollow = try baseStopSession.respond(
            model: baseStopModel, to: [11, 22, 33], maxNewTokens: 6, passTokens: 4,
            mtpDepth: 0, sampling: followSampling)
        let specFollow = try specStopSession.respond(
            model: specStopModel, to: [11, 22, 33], maxNewTokens: 6, passTokens: 4,
            mtpDepth: 3, sampling: followSampling)
        XCTAssertEqual(specFollow.generatedTokenIDs, baseFollow.generatedTokenIDs)
        XCTAssertEqual(specStopSession.consumedTokenIDs, baseStopSession.consumedTokenIDs)
    }

    /// Standalone SAM (`mtpHead == nil`) at `temperature > 0` must also remain
    /// 100% token-for-token identical to `depth = 0`, and `temperature = 0` must
    /// keep 0 bit diffs against `Qwen4Conversation`.
    func testQwen4ChatSessionStandaloneSAMAndGreedyZeroBitDiff() throws {
        let reference = try Qwen4ModelFixture.reference("a")
        // Repeat a pattern in the prompt so SAM can match on a continuation.
        let repeatedPrompt = reference.prompt + reference.prompt
        let sampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 555)

        let m0 = try makeQwen4Model(installMTP: false)
        let m1 = try makeQwen4Model(installMTP: false)
        let s0 = try Qwen4ChatSession(model: m0, stopTokenIDs: stops)
        let s1 = try Qwen4ChatSession(model: m1, stopTokenIDs: stops)

        let t0 = try s0.respond(
            model: m0, to: repeatedPrompt, maxNewTokens: 10, passTokens: 4,
            mtpDepth: 0, sampling: sampling)
        let t1 = try s1.respond(
            model: m1, to: repeatedPrompt, maxNewTokens: 10, passTokens: 4,
            mtpDepth: 3, sampling: sampling)
        XCTAssertNotNil(t1.mtp)
        XCTAssertEqual(t1.generatedTokenIDs, t0.generatedTokenIDs)

        // Greedy (`temperature = 0`): 0 bit diffs vs Qwen4Conversation.
        let greedyModel = try makeQwen4Model(installMTP: true)
        let conv = try Qwen4Conversation(model: greedyModel, passTokens: 4, stopTokenIDs: stops)
        let refGreedy = try conv.respond(to: reference.prompt, maxNewTokens: 10)
        let chatGreedy = try Qwen4ChatSession(model: greedyModel, stopTokenIDs: stops).respond(
            model: greedyModel, to: reference.prompt, maxNewTokens: 10, passTokens: 4,
            mtpDepth: 3, sampling: .greedy)
        XCTAssertEqual(chatGreedy.generatedTokenIDs, refGreedy.generatedTokenIDs)
        XCTAssertEqual(chatGreedy.endPosition, refGreedy.endPosition)
    }

    // MARK: - 3. OpenAIRunnerCoordinator Zero mtpHead Reload Churn Across Mixed Temperatures

    /// Verifies that alternating `T = 0` and `T = 0.6` API turns keep `mtpHead`
    /// loaded with zero reload/unload churn, run active speculative cycles on
    /// `T > 0` turns, and match `mtpDepth = 0` token-for-token.
    func testOpenAIRunnerCoordinatorZeroMTPHeadReloadChurnAcrossMixedTemperatures() throws {
        let containerURL = try XCTUnwrap(Self.qwenContainerURL)
        let container = try Qwen4Container(directory: containerURL)
        let reference = try Qwen4ModelFixture.reference("a")

        XCTAssertFalse(
            container.mtpExpertUnits.isEmpty,
            "Fixture A container must carry mtpExpertUnits")
        XCTAssertTrue(
            OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: !container.mtpExpertUnits.isEmpty,
                sampling: .greedy))
        XCTAssertTrue(
            OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: !container.mtpExpertUnits.isEmpty,
                sampling: SamplingParameters(temperature: 0.6, topP: 0.9, seed: 42)))
        XCTAssertFalse(
            OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: false,
                sampling: SamplingParameters(temperature: 0.6, topP: 0.9, seed: 42)))

        // Real Qwen4-35B census ladder chooses identical non-zero MTP depth on alternating T=0 / T=0.6 turns.
        var macPolicy = Qwen4MemoryPolicy.forMac(memoryBytes: 32 << 30)
        macPolicy.nativeDecode = true
        let ladder = Qwen4DialLadder(
            census: Qwen4MemoryPlanTests.realCensus("a"),
            config: try Qwen4MemoryPlanTests.realConfig("a"),
            policy: macPolicy)
        let budget: UInt64 = 6_500_000_000
        let choiceGreedy = try XCTUnwrap(
            ladder.mtpChoice(
                budgetBytes: budget, positions: 2_048, blockTokens: 64, holdsExperts: true,
                enabled: OpenAIRunnerCoordinator.shouldDraftWithMTP(
                    hasMTPExpertUnits: !container.mtpExpertUnits.isEmpty, sampling: .greedy)))
        let choiceSampled = try XCTUnwrap(
            ladder.mtpChoice(
                budgetBytes: budget, positions: 2_048, blockTokens: 64, holdsExperts: true,
                enabled: OpenAIRunnerCoordinator.shouldDraftWithMTP(
                    hasMTPExpertUnits: !container.mtpExpertUnits.isEmpty,
                    sampling: SamplingParameters(temperature: 0.6, topP: 0.9, seed: 42))))
        XCTAssertGreaterThan(choiceGreedy.mtp.depth, 0)
        XCTAssertEqual(choiceSampled.mtp.depth, choiceGreedy.mtp.depth)
        XCTAssertEqual(choiceSampled.mtp.gate, choiceGreedy.mtp.gate)

        // Run alternating T=0 -> T=0.6 -> T=0 -> T=0.9 turns through `reconcileMTPHead`
        // and `Qwen4OpenAITurnExecutor.execute` on one warm model with MTP head installed.
        let warmModel = try makeQwen4Model(installMTP: true)
        XCTAssertNotNil(warmModel.mtpHead)
        var session: Qwen4ChatSession? = nil
        var checkpoint: Qwen4SystemCheckpoint? = nil

        let turnSamplings: [SamplingParameters] = [
            .greedy,
            SamplingParameters(temperature: 0.6, topP: 0.9, seed: 1234),
            .greedy,
            SamplingParameters(temperature: 0.9, topP: 0.95, seed: 5678),
        ]
        var reloads = 0
        for (turnIdx, sampling) in turnSamplings.enumerated() {
            let draftsWithMTP = OpenAIRunnerCoordinator.shouldDraftWithMTP(
                hasMTPExpertUnits: !container.mtpExpertUnits.isEmpty, sampling: sampling)
            let targetDepth = draftsWithMTP ? choiceSampled.mtp.depth : 0
            if try OpenAIRunnerCoordinator.reconcileMTPHead(on: warmModel, targetDepth: targetDepth) {
                reloads += 1
            }
            XCTAssertNotNil(warmModel.mtpHead, "mtpHead must stay resident on turn \(turnIdx)")

            var draftedInTurn = 0
            let prompt = reference.prompt + [turnIdx + 5]
            let outcome = try Qwen4OpenAITurnExecutor.execute(
                model: warmModel,
                artifactKey: "fixture-a",
                kvQuantMode: .bf16,
                promptIDs: prompt,
                plan: .fullPrefill(systemPrefixLength: nil),
                session: &session,
                systemCheckpoint: &checkpoint,
                maxSystemCheckpointBytes: nil,
                maxNewTokens: 8,
                passTokens: 4,
                stopTokenIDs: stops,
                mtpDepth: targetDepth,
                mtpGate: choiceSampled.mtp.gate,
                sampling: sampling,
                observer: Qwen4ChatSession.Observer(cycle: { drafted, _, _ in
                    draftedInTurn += drafted
                }))
            XCTAssertGreaterThan(
                draftedInTurn, 0, "Turn \(turnIdx) (T=\(sampling.temperature)) must draft with MTP")

            // Verify 100% parity against depth=0 for this turn.
            let refModel = try makeQwen4Model(installMTP: false)
            var refSession: Qwen4ChatSession? = nil
            var refCkpt: Qwen4SystemCheckpoint? = nil
            let refOutcome = try Qwen4OpenAITurnExecutor.execute(
                model: refModel,
                artifactKey: "fixture-a",
                kvQuantMode: .bf16,
                promptIDs: prompt,
                plan: .fullPrefill(systemPrefixLength: nil),
                session: &refSession,
                systemCheckpoint: &refCkpt,
                maxSystemCheckpointBytes: nil,
                maxNewTokens: 8,
                passTokens: 4,
                stopTokenIDs: stops,
                mtpDepth: 0,
                sampling: sampling)
            XCTAssertEqual(
                outcome.generatedTokenIDs, refOutcome.generatedTokenIDs,
                "Turn \(turnIdx) (T=\(sampling.temperature)) must match depth=0 token-for-token")
        }
        XCTAssertEqual(reloads, 0, "Alternating T=0 / T>0 API turns must incur zero mtpHead reloads")
    }

    // MARK: - 4. Qwen4 3-bit GGML (Qwen4GGMLSession) Token-for-Token Parity, Rollback & Stops

    #if os(macOS)
    /// On Qwen4 3-bit GGML (`Qwen4GGMLSession`), `temperature > 0` with `mtpDepth = 3/4`
    /// must actively run MTP/SAM cycles and match `mtpDepth = 0` token-for-token
    /// across `temperature = 0.2, 0.7, 1.0`, `top_p = 0.9, 1.0`, multi-turn,
    /// stop-token truncation, SLRU + streamed head, and greedy 0-bit-diff parity.
    func testQwen4GGMLSessionTempGt0SpeculativeParity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-spec-rej-ggml-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workDir) }

        let containerURL = try Qwen4GGMLRunnerTests.buildSyntheticV3Container(
            in: workDir, includeMTP: true)
        let container = try Qwen4GGMLContainer(directory: containerURL)
        let policy = Qwen4GGMLMemoryPolicy(
            name: "SpecRej",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            enableMTP: true)
        let plan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 128, policy: policy)

        let prompt = [65, 66, 67, 68, 69, 70]
        let configs: [(Float, Float, UInt64, Int)] = [
            (0.2, 1.0, 4201, 3),
            (0.7, 0.9, 4202, 3),
            (1.0, 0.9, 4203, 4),
            (1.0, 1.0, 4204, 4),
        ]

        let baseSession = try Qwen4GGMLSession(container: container, plan: plan, device: device)
        defer { baseSession.shutdown() }
        let specSession = try Qwen4GGMLSession(container: container, plan: plan, device: device)
        defer { specSession.shutdown() }

        for (temp, topP, seed, depth) in configs {
            baseSession.reset()
            specSession.reset()
            let sampling = SamplingParameters(temperature: temp, topP: topP, seed: seed)
            let label = "GGML T=\(temp) topP=\(topP) seed=\(seed) depth=\(depth)"

            let baseOut = try baseSession.generate(
                inputTokenIDs: prompt, maxNewTokens: 16, sampling: sampling,
                stopTokenIDs: [], mtpDepth: 0)
            let specOut = try specSession.generate(
                inputTokenIDs: prompt, maxNewTokens: 16, sampling: sampling,
                stopTokenIDs: [], mtpDepth: depth)

            XCTAssertNotNil(specOut.mtpStats, "\(label): GGML MTP must be active at T > 0")
            XCTAssertGreaterThan(
                specOut.mtpStats?.totalDrafted ?? 0, 0,
                "\(label): GGML MTP must draft tokens at T > 0")
            XCTAssertEqual(specOut.generatedTokenIDs, baseOut.generatedTokenIDs, label)
            XCTAssertEqual(specOut.endPosition, baseOut.endPosition, label)
            XCTAssertEqual(specOut.lastLogitsDigest, baseOut.lastLogitsDigest, label)

            // Turn 2 multi-turn continuation at temperature > 0.
            let sampling2 = SamplingParameters(temperature: temp, topP: topP, seed: seed + 500)
            let baseTurn2 = try baseSession.generate(
                inputTokenIDs: [71, 72, 73], maxNewTokens: 10, sampling: sampling2,
                stopTokenIDs: [], mtpDepth: 0)
            let specTurn2 = try specSession.generate(
                inputTokenIDs: [71, 72, 73], maxNewTokens: 10, sampling: sampling2,
                stopTokenIDs: [], mtpDepth: depth)
            XCTAssertNotNil(specTurn2.mtpStats, "\(label): turn 2 GGML MTP must be active")
            XCTAssertEqual(specTurn2.generatedTokenIDs, baseTurn2.generatedTokenIDs, "\(label) turn 2")
            XCTAssertEqual(specTurn2.endPosition, baseTurn2.endPosition, "\(label) turn 2")
            XCTAssertEqual(specTurn2.lastLogitsDigest, baseTurn2.lastLogitsDigest, "\(label) turn 2")
        }

        // Stop-token truncation mid-cycle on GGML (pick token index 5 of the sampled sequence as stop).
        baseSession.reset()
        specSession.reset()
        let stopSampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 7777)
        let probe = try baseSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 12, sampling: stopSampling,
            stopTokenIDs: [], mtpDepth: 0)
        let stopTok = probe.generatedTokenIDs[5]

        baseSession.reset()
        specSession.reset()
        let baseStop = try baseSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 12, sampling: stopSampling,
            stopTokenIDs: [stopTok], mtpDepth: 0)
        let specStop = try specSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 12, sampling: stopSampling,
            stopTokenIDs: [stopTok], mtpDepth: 3)
        XCTAssertEqual(baseStop.finishReason, "eos")
        XCTAssertEqual(specStop.finishReason, "eos")
        XCTAssertEqual(specStop.generatedTokenIDs, baseStop.generatedTokenIDs)
        XCTAssertEqual(specStop.generatedTokenIDs.last, stopTok)
        XCTAssertEqual(specStop.endPosition, baseStop.endPosition)
        XCTAssertEqual(specStop.lastLogitsDigest, baseStop.lastLogitsDigest)

        // Greedy (`temperature = 0`): 0 bit diffs between depth=3 and depth=0.
        baseSession.reset()
        specSession.reset()
        let greedyBase = try baseSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 16, sampling: .greedy,
            stopTokenIDs: [], mtpDepth: 0)
        let greedySpec = try specSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 16, sampling: .greedy,
            stopTokenIDs: [], mtpDepth: 3)
        XCTAssertEqual(greedySpec.generatedTokenIDs, greedyBase.generatedTokenIDs)
        XCTAssertEqual(greedySpec.lastLogitsDigest, greedyBase.lastLogitsDigest)

        // SLRU streaming + streamed head at temperature > 0 also matches depth=0 bit-for-bit.
        let slruPolicy = Qwen4GGMLMemoryPolicy(
            name: "SpecRejSLRU",
            residencyCeilingBytes: nil,
            maximumBufferBytes: UInt64(device.maxBufferLength),
            nonWeightGPUReserveBytes: 64 << 20,
            streamedHeadWindowRows: 64,
            statedExpertSlabWidth: 2,
            prefersStreamedHead: true,
            enableMTP: true,
            maxVerifyTokens: 5)
        let slruPlan = try Qwen4GGMLMemoryPlan.plan(
            container: container, budgetBytes: 1 << 30, plannedPositions: 128, policy: slruPolicy)
        XCTAssertEqual(slruPlan.expertSlabWidth, 2)
        XCTAssertFalse(slruPlan.isFullResidency)
        let slruSession = try Qwen4GGMLSession(container: container, plan: slruPlan, device: device)
        defer { slruSession.shutdown() }

        let slruSampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 4202)
        baseSession.reset()
        let fullRef = try baseSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 12, sampling: slruSampling,
            stopTokenIDs: [], mtpDepth: 0)
        let slruSpec = try slruSession.generate(
            inputTokenIDs: prompt, maxNewTokens: 12, sampling: slruSampling,
            stopTokenIDs: [], mtpDepth: 3)
        XCTAssertNotNil(slruSpec.mtpStats)
        XCTAssertGreaterThan(slruSpec.mtpStats?.totalDrafted ?? 0, 0)
        XCTAssertEqual(slruSpec.generatedTokenIDs, fullRef.generatedTokenIDs)
        XCTAssertEqual(slruSpec.lastLogitsDigest, fullRef.lastLogitsDigest)
    }
    #endif
}

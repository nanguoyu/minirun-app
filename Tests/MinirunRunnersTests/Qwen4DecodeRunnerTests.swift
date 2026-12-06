import Foundation
import MLX
import MinirunKit
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunRunners

/// The chat's Qwen4 runner over a verified fixture container: what it
/// refuses before a byte is read, the ids it streams, the conversation it
/// continues, the stop it honours and the budget it holds.
final class Qwen4DecodeRunnerTests: XCTestCase {
    private var location: URL!
    private var container: URL!
    private var source: Qwen4ContainerSource!
    private var authority: ArtifactRuntimeAuthority!

    private static let gib: UInt64 = 1 << 30
    /// A Mac's policy at a fixed size, so the plans do not depend on the host.
    private let policy = Qwen4MemoryPolicy.forMac(memoryBytes: 64 << 30)

    override func setUpWithError() throws {
        Qwen4HeldConversations.releaseAll()
        location = try Qwen4ModelFixture.makeScratch("decode-runner-\(UUID().uuidString.prefix(8))")
        container = try Qwen4ModelFixture.unpack("a", into: location)
        source = try Qwen4AuthorityFixture.source(of: container)
        let index = try Qwen4AuthorityFixture.identity(of: container, source: source)
        authority = try Qwen4AuthorityFixture.authority(
            for: container, beneath: location, index: index,
            sealed: try Qwen4AuthorityFixture.sealedDigests(of: container))
    }

    override func tearDownWithError() throws {
        Qwen4HeldConversations.releaseAll()
        authority = nil
        Qwen4ModelFixture.removeScratch(location)
    }

    /// The fixture's vocabulary is 1,024 ids: its own last two stand for
    /// `<|im_end|>` and `<|endoftext|>`.
    private let stops = [1_023, 1_022]

    /// A product runner takes only evidence verified against the pinned
    /// publication's tree: evidence naming anything else (the fixture's own
    /// table here, or a container's self-attested one) is refused before a
    /// byte is read, in every build configuration.
    func testAProductRunnerRefusesEvidenceThatIsNotThePinnedPublication() throws {
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.validateExecutionEvidence(authority, source: source))
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.openContainer(authority, source: source))
        XCTAssertThrowsError(try Qwen4ProductArtifact.loadTokenizer(authority))
        #if arch(arm64)
            XCTAssertThrowsError(
                try Qwen4DecodeRunner(
                    residencyCeilingBytes: nil, policy: policy, source: source,
                    stopTokenIDs: stops
                ).validate(request([1, 2, 3])))
        #endif
        XCTAssertNoThrow(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                authority, source: source,
                publication: Qwen4AuthorityFixture.publication(of: authority)))
        XCTAssertEqual(
            Qwen4ProductArtifact.pinnedPublication,
            HuggingFaceRepoRef(
                repoID: Qwen4Publication.repository, revision: Qwen4Publication.revision))
    }

    private func runner(
        _ chat: Qwen4ChatContext? = nil,
        holdsRoutedExperts: Bool = Qwen4ExpertPoolSetting.isEnabled()
    ) -> Qwen4DecodeRunner {
        Qwen4DecodeRunner(
            chat: chat, residencyCeilingBytes: nil, policy: policy, source: source,
            publication: Qwen4AuthorityFixture.publication(of: authority), stopTokenIDs: stops,
            holdsRoutedExperts: holdsRoutedExperts)
    }

    private func request(
        _ prompt: [Int], budget: UInt64 = 16 << 30, maxNewTokens: Int = 3
    ) -> RunRequest {
        RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: container, runtimeAuthority: authority),
            prompt: .tokenIDs(prompt), memoryBudgetBytes: budget,
            maximumNewTokens: maxNewTokens,
            workingDirectory: FileManager.default.temporaryDirectory)
    }

    private struct Outcome {
        var tokens = [Int]()
        var summary: RunSummary?
        var cancelled = false
        var error: Error?
        var phases = [String]()
        /// The details of the prefill phases, in order.
        var prefillDetails = [String]()
        /// The prompt passes the prefill phases publish, in order.
        var promptPasses = [RunPromptPassProgress?]()
        var telemetry = [RunTelemetry]()
        var accepted = [RunAcceptance]()
        /// Every phase, in order.
        var allPhases = [RunPhase]()
        var passSummaries = [RunPhaseSummary]()
        var streamReaderPasses = [RunStreamReaderPass?]()
    }

    private func collect(
        _ session: RunSession, cancelAfterTokens: Int? = nil
    ) async -> Outcome {
        var outcome = Outcome()
        do {
            for try await event in session.events {
                switch event {
                case .token(let token):
                    outcome.tokens.append(token.tokenID)
                    outcome.streamReaderPasses.append(token.streamReader)
                    if let cancelAfterTokens, outcome.tokens.count == cancelAfterTokens {
                        session.cancel()
                    }
                case .finished(let summary):
                    outcome.summary = summary
                case .cancelled(let summary):
                    outcome.summary = summary
                    outcome.cancelled = true
                case .phase(let phase):
                    outcome.phases.append(phase.name)
                    outcome.allPhases.append(phase)
                    // A pass's own phase; its layers' boundaries follow it.
                    if phase.generationStage == .prefill, !phase.detail.hasPrefix("block ") {
                        outcome.prefillDetails.append(phase.detail)
                        outcome.promptPasses.append(phase.promptPass)
                    }
                case .phaseSummary(let summary):
                    outcome.passSummaries.append(summary)
                case .telemetry(let telemetry):
                    outcome.telemetry.append(telemetry)
                case .accepted(let acceptance):
                    outcome.accepted.append(acceptance)
                default:
                    break
                }
            }
        } catch {
            outcome.error = error
        }
        return outcome
    }

    /// The ids the stated runs' entry gives for the same turns, on a model
    /// at the rung the runner chose (the product's BF16 activations).
    private func expected(
        rung: Qwen4Residency, turns: [(input: [Int], maxNewTokens: Int)], passTokens: Int?
    ) throws -> [[Int]] {
        var options = Qwen4ModelOptions()
        options.residency = rung
        let model = try Qwen4Model(container: Qwen4Container(directory: container), options: options)
        let conversation = try Qwen4Conversation(
            model: model, passTokens: passTokens, stopTokenIDs: stops)
        return try turns.map {
            try conversation.respond(to: $0.input, maxNewTokens: $0.maxNewTokens).generatedTokenIDs
        }
    }

    private func context(
        id: String = "chat-1", before: String, through: String, continuation: [Int]
    ) -> Qwen4ChatContext {
        Qwen4ChatContext(
            conversationID: id, historyKeyBeforeUser: before, historyKeyThroughUser: through,
            continuationTokenIDs: continuation,
            decodeAnswer: { $0.map(String.init).joined(separator: " ") })
    }

    // MARK: Refusals before a byte is read

    func testTheRunnerRefusesWithoutAuthorityAndForAnotherSource() throws {
        let unverified = RunRequest(
            model: .qwen4_35BA3B, artifact: ArtifactReference(root: container),
            prompt: .tokenIDs([1, 2]), memoryBudgetBytes: 16 << 30, maximumNewTokens: 2,
            workingDirectory: FileManager.default.temporaryDirectory)
        XCTAssertThrowsError(try runner().validate(unverified))
        // The product's source is artifact A; the fixture is not it.
        XCTAssertThrowsError(
            try Qwen4DecodeRunner(residencyCeilingBytes: nil, policy: policy)
                .validate(request([1, 2])))
        XCTAssertNoThrow(try runner().validate(request([1, 2])))
        // An authority held for one folder does not open another: the request
        // must name the root the verification pass covered.
        let elsewhere = RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(
                root: location.appendingPathComponent("another-copy", isDirectory: true),
                runtimeAuthority: authority),
            prompt: .tokenIDs([1, 2]), memoryBudgetBytes: 16 << 30, maximumNewTokens: 2,
            workingDirectory: FileManager.default.temporaryDirectory)
        XCTAssertThrowsError(try runner().validate(elsewhere))
        XCTAssertThrowsError(try runner().start(unverified))
        // No knob is offered, so none is honoured.
        var knobs = RunKnobs()
        knobs.expertPoolSlots = 9
        let knobbed = RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: container, runtimeAuthority: authority),
            prompt: .tokenIDs([1, 2]), memoryBudgetBytes: 16 << 30, maximumNewTokens: 2,
            knobs: knobs, workingDirectory: FileManager.default.temporaryDirectory)
        XCTAssertThrowsError(try runner().validate(knobbed))
    }

    func testTheCapabilitiesStateNoMTPAndThePlansReplyLimit() {
        let capabilities = runner().capabilities
        XCTAssertEqual(capabilities.model, .qwen4_35BA3B)
        XCTAssertEqual(capabilities.layout, .qwen4Container)
        XCTAssertTrue(capabilities.supportedKnobs.isEmpty)
        XCTAssertEqual(capabilities.maximumNewTokens, 1_048_575)
        XCTAssertEqual(capabilities.defaultNewTokens, 4_096)
        XCTAssertEqual(capabilities.tokenEventGranularity, .perToken)
        XCTAssertFalse(capabilities.supportsPinPlan)
    }

    // MARK: A turn

    func testARunStreamsTheIdsTheConversationEntryGives() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let outcome = await collect(try runner().start(request(prompt)))
        XCTAssertNil(outcome.error)
        let summary = try XCTUnwrap(outcome.summary)
        XCTAssertFalse(outcome.cancelled)
        XCTAssertEqual(summary.tokenIDs, outcome.tokens)
        XCTAssertEqual(outcome.tokens.count, 3)
        // A large budget holds every rung of the tiny fixture.
        XCTAssertTrue(summary.lines.contains { $0.hasPrefix("plan: everything") }, "\(summary.lines)")
        XCTAssertEqual(
            outcome.tokens,
            try expected(rung: .everything, turns: [(prompt, 3)], passTokens: nil)[0])
        XCTAssertTrue(outcome.phases.contains("prefill"))
        XCTAssertTrue(outcome.phases.contains("decode token 2"))
        XCTAssertTrue(summary.budgetRespected)
        let last = try XCTUnwrap(outcome.telemetry.last)
        XCTAssertNotNil(last.entryFootprintBytes)
        XCTAssertGreaterThan(last.instrumentation?.budgetSentry?.checks ?? 0, 0)
        // A run with no conversation holds nothing.
        XCTAssertNil(Qwen4HeldConversations.heldConversationID)
    }

    /// A budget below every rung's plan at the conversation's length is
    /// refused with the floor's requirement, and nothing is read.
    func testABudgetNoRungHoldsIsRefusedWithTheFloorsRequirement() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let minimum = runner().capabilities.minimumBudgetBytes
        let outcome = await collect(try runner().start(request(prompt, budget: minimum)))
        guard case .budgetBelowMinimum(let declared, let required, let model)? =
            outcome.error as? RunError
        else { return XCTFail("\(String(describing: outcome.error))") }
        XCTAssertEqual(declared, minimum)
        XCTAssertGreaterThan(required, minimum)
        XCTAssertEqual(model, .qwen4_35BA3B)
        XCTAssertTrue(outcome.tokens.isEmpty)
    }

    // MARK: A conversation

    /// The second turn continues the first turn's state, feeding only the
    /// continuation, and gives the conversation entry's second-turn ids.
    func testASecondTurnContinuesTheHeldState() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let first = await collect(
            try runner(context(before: start, through: throughFirst, continuation: []))
                .start(request(prompt)))
        XCTAssertNil(first.error)
        XCTAssertEqual(Qwen4HeldConversations.heldConversationID, "chat-1")

        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        // The request still carries a whole rendering; a continued turn does
        // not feed it.
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        let second = await collect(
            try runner(context(before: beforeSecond, through: throughSecond, continuation: continuation))
                .start(request(rendering)))
        XCTAssertNil(second.error)
        let summary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("continued from the held state") }, "\(summary.lines)")
        let expected = try expected(
            rung: .everything, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)
        XCTAssertEqual(first.tokens, expected[0])
        XCTAssertEqual(second.tokens, expected[1])
        // The first turn is one block; the second feeds its block and then its
        // last id alone, as `Qwen4Conversation` does, and names the pass in
        // flight each time.
        XCTAssertEqual(first.prefillDetails, ["pass 1 of 1"])
        XCTAssertEqual(second.prefillDetails, ["pass 1 of 2", "pass 2 of 2"])
        XCTAssertEqual(first.promptPasses, [RunPromptPassProgress(pass: 1, of: 1)])
        XCTAssertEqual(
            second.promptPasses,
            [RunPromptPassProgress(pass: 1, of: 2), RunPromptPassProgress(pass: 2, of: 2)])
        XCTAssertTrue(
            summary.lines.contains { $0.contains("passes [4, 1]") }, "\(summary.lines)")
    }

    /// The model reads by the plan's window and read-ahead, and a held model
    /// takes a new plan's: a first turn at a budget whose remainder holds a
    /// window and read-ahead at the floor, a second at the floor's shortest
    /// plan, which holds neither. Both turns give the conversation entry's
    /// ids, and the run log and the accepted knobs state each turn's schedule.
    func testAHeldModelTakesTheNewPlansSchedule() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let ladder = try Qwen4DialLadder(
            container: Qwen4Container(directory: container), policy: policy,
            residencyCeilingBytes: nil)
        let positions1 = prompt.count + 3 - 1
        let dense1 = ladder.plan(.layerDense, positions: positions1, blockTokens: prompt.count)
        let budget1 = dense1.requiredBytes - 1
        let plan1 = try XCTUnwrap(
            ladder.choice(budgetBytes: budget1, positions: positions1, blockTokens: prompt.count))
        XCTAssertEqual(plan1.rung, .floor)
        XCTAssertNotEqual(plan1.streamSchedule, .serial, "the fixture's remainder holds no streams")
        XCTAssertGreaterThan(plan1.readAheadBytes, 0)

        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let first = await collect(
            try runner(context(before: start, through: throughFirst, continuation: []))
                .start(request(prompt, budget: budget1)))
        XCTAssertNil(first.error)
        let firstSummary = try XCTUnwrap(first.summary)
        XCTAssertEqual(first.accepted.count, 1)
        XCTAssertEqual(first.accepted.first?.effectiveKnobs.readAheadReserveBytes, plan1.readAheadBytes)
        XCTAssertEqual(
            first.accepted.first?.effectiveKnobs.logitChunkRows, plan1.headWindowTiles * 512)
        XCTAssertNil(first.accepted.first?.effectiveKnobs.deterministicReadAheadLayers)
        XCTAssertTrue(
            firstSummary.lines.contains(
                "streams: head windows of \(plan1.headWindowTiles) tiles, read-ahead "
                    + "\(plan1.readAheadDepth) steps, \(plan1.readAheadBytes) B held"),
            "\(firstSummary.lines)")
        let firstReaders = first.streamReaderPasses.compactMap { $0 }
        XCTAssertEqual(firstReaders.count, first.tokens.count)
        XCTAssertTrue(firstReaders.allSatisfy { $0.readsInFlight == plan1.readsInFlight })
        XCTAssertGreaterThan(firstReaders.reduce(0) { $0 + $1.bytes }, 0)

        // The second turn: what the held state reaches, at the floor's
        // shortest plan there.
        let last = try XCTUnwrap(first.tokens.last)
        let fed = (last == stops[0] ? [last] : [last, stops[0]]) + continuation
        let positions2 = prompt.count + first.tokens.count - 1 + fed.count + 3 - 1
        let budget2 = ladder.plan(.floor, positions: positions2, blockTokens: fed.count).requiredBytes
        let plan2 = try XCTUnwrap(
            ladder.choice(budgetBytes: budget2, positions: positions2, blockTokens: fed.count))
        XCTAssertEqual(plan2.rung, .floor)
        XCTAssertEqual(plan2.streamSchedule, .serial)

        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        let second = await collect(
            try runner(context(before: beforeSecond, through: throughSecond, continuation: continuation))
                .start(request(rendering, budget: budget2)))
        XCTAssertNil(second.error)
        let summary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("plan: floor") && $0.contains("continued from the held state") },
            "\(summary.lines)")
        XCTAssertTrue(
            summary.lines.contains("streams: head windows of 1 tiles, read-ahead none"),
            "\(summary.lines)")
        XCTAssertEqual(second.accepted.first?.effectiveKnobs.readAheadReserveBytes, 0)
        XCTAssertEqual(second.accepted.first?.effectiveKnobs.logitChunkRows, 512)
        XCTAssertTrue(second.streamReaderPasses.allSatisfy { $0 == nil })

        let expected = try expected(
            rung: .floor, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)
        XCTAssertEqual(first.tokens, expected[0])
        XCTAssertEqual(second.tokens, expected[1])
    }

    /// A history the held state did not consume (an edited or another chat's)
    /// is prefilled again from the request's whole rendering.
    func testAnotherHistoryIsPrefilledAgain() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let start = Qwen4ChatHistory.start(template: "fixture")
        let through = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        _ = await collect(
            try runner(context(before: start, through: through, continuation: []))
                .start(request(prompt)))
        let edited = Qwen4ChatHistory.adding(role: "assistant", text: "not the answer", to: through)
        let outcome = await collect(
            try runner(
                context(
                    before: edited,
                    through: Qwen4ChatHistory.adding(role: "user", text: "next", to: edited),
                    continuation: [5])
            ).start(request(prompt + [5, 6])))
        XCTAssertNil(outcome.error)
        let summary = try XCTUnwrap(outcome.summary)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("prefilled from the conversation") }, "\(summary.lines)")
        XCTAssertEqual(
            outcome.tokens,
            try expected(rung: .everything, turns: [(prompt + [5, 6], 3)], passTokens: nil)[0])
        // Another conversation's turn releases what this one held.
        _ = await collect(
            try runner(context(id: "chat-2", before: start, through: through, continuation: []))
                .start(request(prompt)))
        XCTAssertEqual(Qwen4HeldConversations.heldConversationID, "chat-2")
    }

    /// Stopped after its second id, a turn ends as cancelled and holds a state
    /// the next turn continues, closing the stopped answer with `<|im_end|>`.
    func testAStoppedTurnIsHeldAndContinued() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let start = Qwen4ChatHistory.start(template: "fixture")
        let through = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        // The stop is asked for when the second id arrives; the run may have
        // generated more by the time it sees it, and stops at the next step.
        let stopped = await collect(
            try runner(context(before: start, through: through, continuation: []))
                .start(request(prompt, maxNewTokens: 64)),
            cancelAfterTokens: 2)
        XCTAssertTrue(stopped.cancelled)
        XCTAssertGreaterThanOrEqual(stopped.tokens.count, 2)
        XCTAssertLessThan(stopped.tokens.count, 64)
        XCTAssertEqual(Qwen4HeldConversations.heldConversationID, "chat-1")

        let before = Qwen4ChatHistory.adding(
            role: "assistant", text: stopped.tokens.map(String.init).joined(separator: " "),
            to: through)
        let next = await collect(
            try runner(
                context(
                    before: before,
                    through: Qwen4ChatHistory.adding(role: "user", text: "again", to: before),
                    continuation: [5, 6])
            ).start(request(prompt + [5, 6])))
        XCTAssertNil(next.error)
        XCTAssertTrue(try XCTUnwrap(next.summary).lines.contains { $0.contains("continued") })
        let expected = try expected(
            rung: .everything, turns: [(prompt, stopped.tokens.count), ([5, 6], 3)],
            passTokens: nil)
        XCTAssertEqual(stopped.tokens, expected[0])
        XCTAssertEqual(next.tokens, expected[1])
    }

    // MARK: What the Instruments panel is told

    /// Every pass publishes its layers to the layer grid in order: a phase at
    /// fraction zero, then `block k/L` at `k/L` after each layer's own
    /// evaluation, so a turn of `n` ids that reads its prompt in one pass
    /// tells the grid `L x n` boundaries. Each pass then publishes where its
    /// time went, from brackets that fit inside it; the acceptance states the
    /// rung and what it holds; the summary carries the last logits' digest and
    /// why the ids end; and the payload flow's windows add up to the run's
    /// bytes. The 0.7 (2026120507) phone run published none of the layer
    /// boundaries, so its finished panel read "layer 1 of 40, 0 done".
    func testTheInstrumentsAreToldEveryLayerEveryPassAndTheRunsSplit() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let layers = try Qwen4Container(directory: container).config.numberOfLayers
        try await assertInstruments(prompt: prompt, budget: 16 << 30, layers: layers, rung: "everything")

        // At the floor the experts stream, and the split names their copies
        // (and their waits, when a read was not done before it was needed).
        let ladder = try Qwen4DialLadder(
            container: Qwen4Container(directory: container), policy: policy,
            residencyCeilingBytes: nil)
        let positions = prompt.count + 4 - 1
        let floor = ladder.plan(.layerDense, positions: positions, blockTokens: prompt.count)
            .requiredBytes - 1
        Qwen4HeldConversations.releaseAll()
        let split = try await assertInstruments(
            prompt: prompt, budget: floor, layers: layers, rung: "floor")
        XCTAssertTrue(split.contains(RunPhaseTermName.expertStackCopy), "\(split)")
    }

    /// One turn of four ids at `budget`; returns the names of every term the
    /// passes published.
    @discardableResult
    private func assertInstruments(
        prompt: [Int], budget: UInt64, layers: Int, rung: String,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws -> Set<String> {
        let session = try runner().start(request(prompt, budget: budget, maxNewTokens: 4))
        let flow = try XCTUnwrap(session.payloadFlow, "a Qwen4 session publishes payload flow")
        let windows = Task { () -> (UInt64, UInt64, Int) in
            var dense: UInt64 = 0
            var experts: UInt64 = 0
            var count = 0
            for await sample in flow {
                dense += sample.deterministicBytes
                experts += sample.expertBytes
                count += 1
            }
            return (dense, experts, count)
        }
        let outcome = await collect(session)
        let (flowDense, flowExperts, _) = await windows.value
        XCTAssertNil(outcome.error, file: file, line: line)
        let summary = try XCTUnwrap(outcome.summary, file: file, line: line)
        let passes = summary.tokenIDs.count
        XCTAssertGreaterThan(passes, 1, file: file, line: line)

        var expected = [(String, RunGenerationStage, Double, String)]()
        expected.append(("prefill", .prefill, 0, "pass 1 of 1"))
        for pass in 0..<passes {
            let name = pass == 0 ? "prefill" : "decode token \(pass + 1)"
            let stage: RunGenerationStage = pass == 0 ? .prefill : .decode
            if pass > 0 { expected.append((name, stage, 0, "reading layers")) }
            for layer in 1...layers {
                expected.append((name, stage, Double(layer) / Double(layers), "block \(layer)/\(layers)"))
            }
        }
        let progress = outcome.allPhases.filter {
            $0.generationStage == .prefill || $0.generationStage == .decode
        }
        XCTAssertEqual(progress.map(\.name), expected.map(\.0), file: file, line: line)
        XCTAssertEqual(progress.map(\.generationStage), expected.map(\.1), file: file, line: line)
        XCTAssertEqual(progress.map(\.fraction), expected.map(\.2), file: file, line: line)
        XCTAssertEqual(progress.map(\.detail), expected.map(\.3), file: file, line: line)
        XCTAssertEqual(
            progress.filter { $0.detail.hasPrefix("block ") }.count, layers * passes,
            "layers x passes", file: file, line: line)
        // The prompt pass is named while the prompt is read, and only then.
        XCTAssertTrue(
            progress.filter { $0.generationStage == .prefill }
                .allSatisfy { $0.promptPass == RunPromptPassProgress(pass: 1, of: 1) },
            file: file, line: line)
        XCTAssertTrue(
            progress.filter { $0.generationStage == .decode }.allSatisfy { $0.promptPass == nil },
            file: file, line: line)

        // One split a pass, numbered as the tokens are, each inside its pass.
        XCTAssertEqual(
            outcome.passSummaries.map(\.passKind),
            [.prefill] + Array(repeating: .decode, count: passes - 1), file: file, line: line)
        XCTAssertEqual(
            outcome.passSummaries.map(\.passIndex), Array(0..<passes), file: file, line: line)
        var names = Set<String>()
        for split in outcome.passSummaries {
            XCTAssertTrue(split.isBalanced, "\(split)", file: file, line: line)
            XCTAssertGreaterThan(split.unattributedSeconds, 0, file: file, line: line)
            let terms = Dictionary(uniqueKeysWithValues: split.insideTerms.map { ($0.name, $0) })
            XCTAssertEqual(terms[RunPhaseTermName.gpuWait]?.count, layers, file: file, line: line)
            XCTAssertEqual(
                terms[RunPhaseTermName.routingWithScoreWait]?.count, layers, file: file, line: line)
            names.formUnion(terms.keys)
        }

        let residency = try XCTUnwrap(outcome.accepted.first?.residency, file: file, line: line)
        XCTAssertEqual(residency.plan, rung, file: file, line: line)
        if rung == "everything" {
            XCTAssertEqual(residency.streams, [], file: file, line: line)
            XCTAssertGreaterThan(residency.residentBytes["experts"] ?? 0, 0, file: file, line: line)
        } else {
            XCTAssertTrue(residency.streams.contains("experts"), file: file, line: line)
            XCTAssertNil(residency.residentBytes["experts"], file: file, line: line)
        }

        let digest = try XCTUnwrap(summary.logitsDigest, file: file, line: line)
        XCTAssertTrue(digest.isValid, file: file, line: line)
        XCTAssertEqual(digest.tokenIndex, passes - 1, file: file, line: line)
        XCTAssertEqual(
            summary.finishReason, stops.contains(summary.tokenIDs.last ?? -1) ? "eos" : "length",
            file: file, line: line)

        let bytes = summary.finalTelemetry.bytes
        XCTAssertEqual(flowDense, bytes.deterministicBytesRead, file: file, line: line)
        XCTAssertEqual(flowExperts, bytes.expertBytesRead, file: file, line: line)
        return names
    }

    /// The cost of telling the grid about a layer, as the run's thread pays
    /// it: one `.phase` event yielded into the run's stream. Printed for the
    /// record (`qwen4-layer-event-ns`); a decode step pays it once a layer.
    func testALayerBoundaryEventCostsMicroseconds() async {
        let (events, continuation) = AsyncThrowingStream<RunEvent, Error>.makeStream()
        let consumer = Task {
            var count = 0
            for try await _ in events { count += 1 }
            return count
        }
        let count = 40_000
        let started = MonotonicClock.now()
        for index in 0..<count {
            continuation.yield(
                .phase(
                    RunPhase(
                        name: "decode token 2", generationStage: .decode,
                        fraction: Double(index % 40 + 1) / 40, detail: "block \(index % 40 + 1)/40")))
        }
        let seconds = MonotonicClock.seconds(since: started)
        continuation.finish()
        let received = (try? await consumer.value) ?? 0
        XCTAssertEqual(received, count)
        let nanoseconds = seconds / Double(count) * 1e9
        print("qwen4-layer-event-ns \(Int(nanoseconds.rounded()))")
        // A decode step of 40 layers on the phone takes about 0.5 s; even a
        // hundred microseconds a layer would be under 1 % of it.
        XCTAssertLessThan(nanoseconds, 100_000)
    }

    // MARK: The sentry

    func testTheSentryRefusesARunThatAddedMoreThanItsBudget() {
        let sentry = Qwen4BudgetSentry(declaredBudgetBytes: 100, floorBytes: 1_000)
        XCTAssertEqual(sentry.observe(current: 1_050, lifetime: 0), 50)
        XCTAssertEqual(sentry.worstOvershoot, 0)
        XCTAssertEqual(sentry.observe(current: 1_150, lifetime: 0), 150)
        XCTAssertEqual(sentry.worstOvershoot, 50)
        // The current footprint falling does not lower the high-water mark.
        XCTAssertEqual(sentry.observe(current: 1_010, lifetime: 0), 150)
        XCTAssertEqual(sentry.samples, 3)
    }

    // MARK: Elastic held expert pool and A/B switch

    func testExpertPoolSettingDefaultsPerPlatformWhenUnsetAndHonorsExplicitOverrides() throws {
        let suite = "minirun-qwen4-ep-setting-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(
            Qwen4ExpertPoolSetting.defaultsKey,
            "minirun.development.holdQwen4Experts")
        #if os(macOS)
            XCTAssertFalse(Qwen4ExpertPoolSetting.defaultValue)
        #else
            XCTAssertTrue(Qwen4ExpertPoolSetting.defaultValue)
        #endif
        XCTAssertEqual(
            Qwen4ExpertPoolSetting.isEnabled(in: defaults),
            Qwen4ExpertPoolSetting.defaultValue)
        defaults.set(false, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        XCTAssertFalse(Qwen4ExpertPoolSetting.isEnabled(in: defaults))
        defaults.set(true, forKey: Qwen4ExpertPoolSetting.defaultsKey)
        XCTAssertTrue(Qwen4ExpertPoolSetting.isEnabled(in: defaults))
    }

    func testStatedRunParsesBudgetBytesAndPlansElastically() throws {
        var env = [
            "MINIRUN_QWEN4_ARTIFACT": container.path,
            "MINIRUN_QWEN4_PROMPT_IDS": "1,2,3",
            "MINIRUN_QWEN4_RUNG": "layer-dense-and-head",
            "MINIRUN_QWEN4_BUDGET_BYTES": "1000000000",
        ]
        let loaded = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: env))
        XCTAssertEqual(loaded.budgetBytes, 1_000_000_000)
        XCTAssertTrue(loaded.sizesHeldExpertsByBudget)

        // Explicit MINIRUN_QWEN4_HELD_EXPERTS=0 suppresses elastic sizing.
        env["MINIRUN_QWEN4_HELD_EXPERTS"] = "0"
        let explicitZero = try XCTUnwrap(try Qwen4StatedRun.Configuration.load(environment: env))
        XCTAssertFalse(explicitZero.sizesHeldExpertsByBudget)
        XCTAssertEqual(explicitZero.options.heldExpertsPerLayer, 0)
    }

    func testDecodeRunnerResizesHeldPoolBetweenTurnsAndRespectsABToggle() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let qwen4 = try Qwen4Container(directory: container)
        let config = qwen4.config
        let ladder = Qwen4DialLadder(
            census: try Qwen4ByteCensus(manifest: qwen4.manifest, config: config),
            config: config, policy: policy, residencyCeilingBytes: nil)
        let ceiling = ladder.plan(
            .everything, positions: prompt.count + 3 - 1, blockTokens: prompt.count
        ).requiredBytes - 1
        let expectedPlan1 = try XCTUnwrap(
            ladder.choice(
                budgetBytes: ceiling, positions: prompt.count + 3 - 1,
                blockTokens: prompt.count, holdsExperts: true))
        XCTAssertEqual(expectedPlan1.rung, .layerDenseAndHead)
        XCTAssertGreaterThan(expectedPlan1.heldExpertsPerLayer, 0)
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)

        // Turn 1 with pool ON: holds experts below everything rung and reports
        // per-layer width + RunExpertTelemetry.
        let first = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                holdsRoutedExperts: true
            ).start(request(prompt, budget: ceiling, maxNewTokens: 3)))
        XCTAssertNil(first.error)
        let firstAccepted = try XCTUnwrap(first.accepted.first)
        let firstResidency = try XCTUnwrap(firstAccepted.residency)
        XCTAssertEqual(firstResidency.plan, "layer-dense-and-head")
        XCTAssertEqual(firstResidency.heldExpertsPerLayer, expectedPlan1.heldExpertsPerLayer)
        XCTAssertEqual(firstResidency.heldExpertBytes, expectedPlan1.heldExpertBytes)
        XCTAssertNil(firstResidency.residentBytes["experts"])
        let firstSummary = try XCTUnwrap(first.summary)
        let firstExpert = try XCTUnwrap(firstSummary.finalTelemetry.instrumentation?.expert)
        XCTAssertEqual(firstExpert.cachePolicy, "per-layer-lru")
        XCTAssertEqual(
            firstExpert.pinnedExpertCount,
            expectedPlan1.heldExpertsPerLayer * config.numberOfLayers)

        // Turn 2 with a budget lowered to the zero-pool head rung: shrinks held
        // experts to 0 without rebuilding pinned dense/head weights, and continues
        // from the held conversation state.
        let answer1 = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer1, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let last1 = try XCTUnwrap(first.tokens.last)
        let fed2 = (last1 == stops[0] ? [last1] : [last1, stops[0]]) + continuation
        let pos2 = prompt.count + first.tokens.count - 1 + fed2.count + 3 - 1
        let zeroHeadBudget = ladder.plan(
            .layerDenseAndHead, positions: pos2, blockTokens: fed2.count).requiredBytes
        let rendering2 = prompt + first.tokens + [stops[0]] + continuation

        let second = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                holdsRoutedExperts: true
            ).start(request(rendering2, budget: zeroHeadBudget, maxNewTokens: 3)))
        XCTAssertNil(second.error)
        let secondResidency = try XCTUnwrap(second.accepted.first?.residency)
        XCTAssertEqual(secondResidency.plan, "layer-dense-and-head")
        XCTAssertEqual(secondResidency.heldExpertsPerLayer, 0)
        let secondSummary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            secondSummary.lines.contains { $0.contains("continued from the held state") },
            "\(secondSummary.lines)")
        XCTAssertTrue(
            secondSummary.lines.contains { $0.contains("dropped held pool") },
            "\(secondSummary.lines)")
        let secondExpert = try XCTUnwrap(secondSummary.finalTelemetry.instrumentation?.expert)
        XCTAssertEqual(secondExpert.cachePolicy, "no-cache")
        XCTAssertEqual(secondExpert.pinnedExpertCount, 0)

        // Same generous budget with A/B toggle OFF: runs layer-dense-and-head
        // with 0 held experts and exact same tokens as the reference.
        Qwen4HeldConversations.releaseAll()
        let off = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                holdsRoutedExperts: false
            ).start(request(prompt, budget: ceiling, maxNewTokens: 3)))
        XCTAssertNil(off.error)
        XCTAssertEqual(off.tokens, first.tokens)
        XCTAssertEqual(off.accepted.first?.residency?.heldExpertsPerLayer, 0)
        XCTAssertEqual(off.summary?.finalTelemetry.instrumentation?.expert?.cachePolicy, "no-cache")
    }
}

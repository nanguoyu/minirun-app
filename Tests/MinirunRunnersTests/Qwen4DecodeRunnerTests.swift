import Foundation
import MLX
import MinirunKit
import ModelAdapters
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

    private func runner(_ chat: Qwen4ChatContext? = nil) -> Qwen4DecodeRunner {
        Qwen4DecodeRunner(
            chat: chat, residencyCeilingBytes: nil, policy: policy, source: source,
            publication: Qwen4AuthorityFixture.publication(of: authority), stopTokenIDs: stops)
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
                    if phase.generationStage == .prefill {
                        outcome.prefillDetails.append(phase.detail)
                        outcome.promptPasses.append(phase.promptPass)
                    }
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
        XCTAssertTrue(outcome.phases.contains("decode"))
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
}

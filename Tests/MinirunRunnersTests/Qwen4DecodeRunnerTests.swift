import Foundation
import MLX
import MinirunKit
import MinirunServer
@testable import ModelAdapters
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

    /// 3-bit `oQ3e-mtp` and 4-bit `oQ4e-mtp` stay strictly isolated at the
    /// structural gate, execution evidence gate, runner capabilities, and
    /// OpenAI coordinator defaults: neither may accept the other's artifact.
    func testQwen4OQ3EProductArtifactAndRunnerIsolation() async throws {
        let oq4Index = try Qwen4AuthorityFixture.identity(of: container, source: .artifactA)
        let oq3Index = try Qwen4AuthorityFixture.identity(of: container, source: .artifactOQ3E)

        XCTAssertTrue(Qwen4ProductArtifact.acceptsProductCopy(oq4Index, for: .qwen4_35BA3B))
        XCTAssertFalse(Qwen4ProductArtifact.acceptsProductCopy(oq4Index, for: .qwen4_35BA3B_oQ3e))
        XCTAssertTrue(Qwen4ProductArtifact.acceptsProductCopy(oq3Index, for: .qwen4_35BA3B_oQ3e))
        XCTAssertFalse(Qwen4ProductArtifact.acceptsProductCopy(oq3Index, for: .qwen4_35BA3B))
        XCTAssertFalse(Qwen4ProductArtifact.acceptsProductCopy(oq3Index))

        let sealed = try Qwen4AuthorityFixture.sealedDigests(of: container)
        let oq4Authority = try Qwen4AuthorityFixture.authority(
            for: container, beneath: location, index: oq4Index, sealed: sealed,
            repository: Qwen4ProductArtifact.pinnedPublication, model: .qwen4_35BA3B)
        let oq3Authority = try Qwen4AuthorityFixture.authority(
            for: container, beneath: location, index: oq3Index, sealed: sealed,
            repository: Qwen4ProductArtifact.pinnedOQ3EPublication, model: .qwen4_35BA3B_oQ3e)

        XCTAssertNoThrow(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                oq4Authority, source: .artifactA, publication: Qwen4ProductArtifact.pinnedPublication,
                model: .qwen4_35BA3B))
        XCTAssertNoThrow(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                oq3Authority, source: .artifactOQ3E,
                publication: Qwen4ProductArtifact.pinnedOQ3EPublication,
                model: .qwen4_35BA3B_oQ3e))

        // Cross-model evidence must fail closed in both directions.
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                oq3Authority, source: .artifactA, publication: Qwen4ProductArtifact.pinnedPublication,
                model: .qwen4_35BA3B))
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                oq4Authority, source: .artifactOQ3E,
                publication: Qwen4ProductArtifact.pinnedOQ3EPublication,
                model: .qwen4_35BA3B_oQ3e))

        let oq3Runner = Qwen4DecodeRunner(
            model: .qwen4_35BA3B_oQ3e, residencyCeilingBytes: nil, policy: policy)
        XCTAssertEqual(oq3Runner.model, .qwen4_35BA3B_oQ3e)
        XCTAssertEqual(oq3Runner.source, .artifactOQ3E)
        XCTAssertEqual(oq3Runner.publication, Qwen4ProductArtifact.pinnedOQ3EPublication)
        XCTAssertEqual(oq3Runner.capabilities.model, .qwen4_35BA3B_oQ3e)
        XCTAssertEqual(oq3Runner.capabilities.layout, .qwen4Container)
        XCTAssertTrue(oq3Runner.capabilities.hasDraftHead)
        XCTAssertTrue(oq3Runner.capabilities.supportsKVQuantization)
        XCTAssertEqual(
            oq3Runner.capabilities.thinkingLevels, ["off", "low", "high", "xhigh"])

        #if arch(arm64)
            let oq3Req = RunRequest(
                model: .qwen4_35BA3B_oQ3e,
                artifact: ArtifactReference(root: container, runtimeAuthority: oq3Authority),
                prompt: .tokenIDs([1, 2, 3]),
                memoryBudgetBytes: 4 * Self.gib,
                maximumNewTokens: 4,
                workingDirectory: FileManager.default.temporaryDirectory)
            XCTAssertNoThrow(try oq3Runner.validate(oq3Req))

            let crossReq = RunRequest(
                model: .qwen4_35BA3B_oQ3e,
                artifact: ArtifactReference(root: container, runtimeAuthority: oq4Authority),
                prompt: .tokenIDs([1, 2, 3]),
                memoryBudgetBytes: 4 * Self.gib,
                maximumNewTokens: 4,
                workingDirectory: FileManager.default.temporaryDirectory)
            XCTAssertThrowsError(try oq3Runner.validate(crossReq))
        #endif

        // OpenAIRegisteredModel and OpenAIRunnerCoordinator wire oQ3e defaults cleanly.
        let registered = OpenAIRegisteredModel(
            id: ModelID.qwen4_35BA3B_oQ3e.rawValue,
            modelID: .qwen4_35BA3B_oQ3e,
            artifact: ArtifactReference(root: container, runtimeAuthority: oq3Authority),
            memoryBudgetBytes: 4 * Self.gib,
            qwen4DefaultReasoningEffort: .high)
        XCTAssertEqual(registered.qwen4Source, .artifactOQ3E)
        XCTAssertEqual(registered.qwen4Publication, Qwen4ProductArtifact.pinnedOQ3EPublication)
        let coordinator = OpenAIRunnerCoordinator(models: [registered])
        let validated = ValidatedChatCompletionRequest(
            model: ModelID.qwen4_35BA3B_oQ3e.rawValue,
            messages: [.init(role: .user, content: "hi")])
        let startsThinking = await coordinator.startsInsideThinking(for: validated)
        let toolFormat = await coordinator.toolCallFormat(for: validated)
        XCTAssertTrue(startsThinking)
        XCTAssertEqual(toolFormat, .qwenXML)
    }

    /// The suite's runner. Its resident weights are read, not mapped, unless
    /// a test asks: the budgets below are priced from the manifest alone.
    private func runner(
        _ chat: Qwen4ChatContext? = nil,
        residencyCeilingBytes: UInt64? = nil,
        policy overridePolicy: Qwen4MemoryPolicy? = nil,
        holdsRoutedExperts: Bool = false,
        locksResidentWeights: Bool = false,
        locksHeldExperts: Bool = false,
        heldExpertsByHand: Int? = nil,
        heldExpertDevice: Qwen4HeldExpertRule.Device? = nil,
        memoryLockCalls: Qwen4MemoryLockCalls = .system,
        draftsWithMTP: Bool = false,
        mapsCleanResidentWeights: Bool = false,
        nativeDecode: Bool = false,
        nativeHitWhileMiss: Bool = false,
        nativePrefetch: Bool = false,
        kvQuantMode: Qwen4KVQuantMode? = nil,
        forceNativeFallbackForTesting: Bool = false,
        mtpEvidence: @escaping @Sendable (String, Bool) -> Qwen4MTPEvidence = {
            Qwen4MTPEvidence.forHead(sourceRevision: $0, thinking: $1)
        }
    ) -> Qwen4DecodeRunner {
        var r = Qwen4DecodeRunner(
            chat: chat, residencyCeilingBytes: residencyCeilingBytes,
            policy: overridePolicy ?? policy, source: source,
            publication: Qwen4AuthorityFixture.publication(of: authority), stopTokenIDs: stops,
            holdsRoutedExperts: holdsRoutedExperts, draftsWithMTP: draftsWithMTP,
            locksResidentWeights: locksResidentWeights, locksHeldExperts: locksHeldExperts,
            heldExpertsByHand: heldExpertsByHand, nativeDecode: nativeDecode,
            nativeHitWhileMiss: nativeHitWhileMiss, nativePrefetch: nativePrefetch,
            mapsCleanResidentWeights: mapsCleanResidentWeights, kvQuantMode: kvQuantMode,
            heldExpertDevice: heldExpertDevice,
            memoryLockCalls: memoryLockCalls, mtpEvidence: mtpEvidence)
        r.forceNativeFallbackForTesting = forceNativeFallbackForTesting
        return r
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
        /// Each token's seconds since the one before, as the runner states them.
        var tokenSeconds = [Double]()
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
                    outcome.tokenSeconds.append(token.secondsSincePreviousToken)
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
        XCTAssertTrue(capabilities.supportsKVQuantization)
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

    /// The runner asks for the MTP evidence of the container's head and of
    /// whether the turn thinks, which the chat's reasoning effort says
    /// (``Qwen4MTPPlanTests/testTheDepthFollowsTheHeadAndTheThinking`` holds
    /// the depth each answer gives). The fixture carries no head the plan
    /// drafts with, so the ids are drafting off's either way.
    func testTheRunnerAsksForTheEvidenceOfTheChatsThinking() async throws {
        final class Asked: @unchecked Sendable {
            private let lock = NSLock()
            private var values = [(String, Bool)]()
            func note(_ value: (String, Bool)) { lock.withLock { values.append(value) } }
            var all: [(String, Bool)] { lock.withLock { values } }
        }
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let expected = try expected(rung: .everything, turns: [(prompt, 6)], passTokens: nil)[0]
        let start = Qwen4ChatHistory.start(template: "fixture")
        let revision = try Qwen4Container(directory: container).manifest.sourceRevision
        for effort in [Qwen4ReasoningEffort.off, .low, .high, .xhigh] {
            Qwen4HeldConversations.releaseAll()
            let asked = Asked()
            let chat = Qwen4ChatContext(
                conversationID: "chat-\(effort.rawValue)", historyKeyBeforeUser: start,
                historyKeyThroughUser: Qwen4ChatHistory.adding(role: "user", text: "q", to: start),
                continuationTokenIDs: [], decodeAnswer: { $0.map(String.init).joined(separator: " ") },
                reasoningEffort: effort)
            XCTAssertEqual(chat.thinks, effort != .off)
            let outcome = await collect(
                try runner(
                    chat, draftsWithMTP: true,
                    mtpEvidence: { revision, thinking in
                        asked.note((revision, thinking))
                        return .forHead(sourceRevision: revision, thinking: thinking)
                    }
                ).start(request(prompt, maxNewTokens: 6)))
            XCTAssertNil(outcome.error)
            XCTAssertEqual(asked.all.map(\.0), [revision])
            XCTAssertEqual(asked.all.map(\.1), [effort != .off], effort.rawValue)
            XCTAssertEqual(outcome.tokens, expected, "reasoning effort \(effort.rawValue)")
        }
        // A runner told nothing of the chat plans a turn that does not think.
        XCTAssertFalse(
            Qwen4ChatContext(
                conversationID: "c", historyKeyBeforeUser: start, historyKeyThroughUser: start,
                continuationTokenIDs: [], decodeAnswer: { _ in "" }
            ).thinks)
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
            residencyCeilingBytes: nil, mapsCleanFiles: false)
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

    // MARK: The native decode pass

    /// With the native switch on, a turn's one-token steps ask for the native
    /// pass and its plan prices it; the summary counts this turn's steps, not
    /// the held model's over its life. The fixture's decode positions are
    /// past its first selecting one (11), which the native pass does not
    /// cover, so every step is left to MLX's, the summary names MLX's pass as
    /// the one that ran, and the ids are the conversation entry's. A held
    /// model takes each turn's switch.
    func testTheNativeSwitchSendsTheTurnsStepsThroughTheNativePass() async throws {
        let off = runner()
        XCTAssertFalse(off.nativeDecode)
        XCTAssertNotEqual(off.policy.nativeDecode, true)
        let on = runner(nativeDecode: true)
        XCTAssertTrue(on.nativeDecode)
        XCTAssertEqual(on.policy.nativeDecode, true)

        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuations = [[17, 401, 9], [23, 5, 77]]
        let start = Qwen4ChatHistory.start(template: "fixture")
        var through = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let first = await collect(
            try runner(
                context(before: start, through: through, continuation: []), nativeDecode: true,
                forceNativeFallbackForTesting: true
            ).start(request(prompt)))
        XCTAssertNil(first.error)
        let firstSummary = try XCTUnwrap(first.summary)
        let native = try XCTUnwrap(firstSummary.decodePass)
        XCTAssertEqual(native.pass, .mlx, "no step took the native pass")
        XCTAssertEqual(native.nativeSteps, 0)
        XCTAssertEqual(native.fallbackSteps, first.tokens.count - 1, "\(firstSummary.lines)")
        XCTAssertEqual(native.verifyPasses, 0)
        XCTAssertGreaterThan(native.plannedNativeBytes, 0)
        XCTAssertEqual(native.nativeBytes, 0)
        XCTAssertTrue(
            firstSummary.lines.contains {
                $0.hasPrefix("native: 0 decode steps, \(native.fallbackSteps) through MLX")
            }, "\(firstSummary.lines)")
        XCTAssertEqual(
            first.tokens, try expected(rung: .everything, turns: [(prompt, 3)], passTokens: nil)[0])

        // Two more turns on the held model: off, then on again.
        var rendering = prompt
        var previous = first
        var summaries = [RunSummary]()
        var turns = [(input: prompt, maxNewTokens: 3)]
        for (index, continuation) in continuations.enumerated() {
            let answer = previous.tokens.map(String.init).joined(separator: " ")
            let before = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: through)
            through = Qwen4ChatHistory.adding(role: "user", text: "turn \(index + 2)", to: before)
            rendering += previous.tokens + [stops[0]] + continuation
            let outcome = await collect(
                try runner(
                    context(before: before, through: through, continuation: continuation),
                    nativeDecode: index == 1,
                    forceNativeFallbackForTesting: index == 1
                ).start(request(rendering)))
            XCTAssertNil(outcome.error)
            let summary = try XCTUnwrap(outcome.summary)
            XCTAssertTrue(
                summary.lines.contains { $0.contains("continued from the held state") },
                "\(summary.lines)")
            summaries.append(summary)
            turns.append((input: continuation, maxNewTokens: 3))
            previous = outcome
            XCTAssertEqual(
                outcome.tokens, try expected(rung: .everything, turns: turns, passTokens: nil).last)
        }
        XCTAssertEqual(
            summaries[0].decodePass,
            RunDecodePass(
                pass: .mlx, nativeSteps: 0, fallbackSteps: 0, verifyPasses: 0, nativeBytes: 0,
                plannedNativeBytes: 0))
        XCTAssertFalse(summaries[0].lines.contains { $0.hasPrefix("native:") })
        let again = try XCTUnwrap(summaries[1].decodePass)
        XCTAssertEqual(again.pass, .mlx)
        XCTAssertEqual(again.nativeSteps, 0)
        XCTAssertEqual(again.fallbackSteps, previous.tokens.count - 1)
        XCTAssertEqual(again.plannedNativeBytes, native.plannedNativeBytes)
    }

    /// The overlap switch reaches the turn's model, a held model takes each
    /// turn's, and the record counts the layers that overlapped only on a
    /// native turn that asked for it. The fixture's steps sit at selecting
    /// positions, which MLX's pass takes, so none overlapped.
    func testTheOverlapSwitchReachesEachTurnsModelAndItsRecord() async throws {
        XCTAssertFalse(runner().nativeHitWhileMiss)
        XCTAssertTrue(runner(nativeHitWhileMiss: true).nativeHitWhileMiss)

        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let start = Qwen4ChatHistory.start(template: "fixture")
        var through = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let first = await collect(
            try runner(
                context(before: start, through: through, continuation: []), nativeDecode: true,
                nativeHitWhileMiss: true, forceNativeFallbackForTesting: true
            ).start(request(prompt)))
        XCTAssertNil(first.error)
        let firstSummary = try XCTUnwrap(first.summary)
        XCTAssertEqual(firstSummary.decodePass?.overlappedLayers, 0)
        XCTAssertTrue(
            firstSummary.lines.contains {
                $0.hasPrefix("native: ") && $0.hasSuffix("; held experts ran during reads at 0 layers")
            }, "\(firstSummary.lines)")
        let held = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertTrue(held.model.options.nativeHitWhileMiss)

        // Native with the overlap off, then the overlap on without native.
        var rendering = prompt
        var previous = first
        for (index, continuation) in [[17, 401, 9], [23, 5, 77]].enumerated() {
            let answer = previous.tokens.map(String.init).joined(separator: " ")
            let before = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: through)
            through = Qwen4ChatHistory.adding(role: "user", text: "turn \(index + 2)", to: before)
            rendering += previous.tokens + [stops[0]] + continuation
            let overlaps = index == 1
            let outcome = await collect(
                try runner(
                    context(before: before, through: through, continuation: continuation),
                    nativeDecode: !overlaps, nativeHitWhileMiss: overlaps,
                    forceNativeFallbackForTesting: !overlaps
                ).start(request(rendering)))
            XCTAssertNil(outcome.error)
            let summary = try XCTUnwrap(outcome.summary)
            XCTAssertTrue(
                summary.lines.contains { $0.contains("continued from the held state") },
                "\(summary.lines)")
            XCTAssertNil(try XCTUnwrap(summary.decodePass).overlappedLayers, "turn \(index + 2)")
            XCTAssertFalse(
                summary.lines.contains { $0.contains("held experts ran during reads") }, "\(summary.lines)")
            let model = try XCTUnwrap(Qwen4HeldConversations.heldForInspection).model
            XCTAssertTrue(model === held.model)
            XCTAssertEqual(model.options.nativeHitWhileMiss, overlaps, "turn \(index + 2)")
            previous = outcome
        }
    }

    /// The prefetch switch asks the plan for the held pool's staging slots
    /// only beside the native pass, and a turn reads guesses ahead only
    /// where its plan prices them: with every expert resident there is no
    /// held pool, so the turn's model does not, and its record says nothing
    /// of guesses.
    func testThePrefetchSwitchIsPricedBesideTheNativePassAndTakenWhereThePlanPricesIt() async throws {
        XCTAssertFalse(runner().nativePrefetch)
        XCTAssertNil(runner().policy.nativePrefetch)
        XCTAssertTrue(runner(nativePrefetch: true).nativePrefetch)
        XCTAssertNil(runner(nativePrefetch: true).policy.nativePrefetch)
        XCTAssertEqual(runner(nativeDecode: true, nativePrefetch: true).policy.nativePrefetch, true)

        Qwen4HeldConversations.releaseAll()
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let start = Qwen4ChatHistory.start(template: "fixture")
        let through = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let outcome = await collect(
            try runner(
                context(before: start, through: through, continuation: []), nativeDecode: true,
                nativePrefetch: true, forceNativeFallbackForTesting: true
            ).start(request(prompt)))
        XCTAssertNil(outcome.error)
        let summary = try XCTUnwrap(outcome.summary)
        XCTAssertNil(try XCTUnwrap(summary.decodePass).prefetch)
        XCTAssertFalse(summary.lines.contains { $0.contains("guesses read ahead") }, "\(summary.lines)")
        let model = try XCTUnwrap(Qwen4HeldConversations.heldForInspection).model
        XCTAssertEqual(model.experts.held?.width ?? 0, 0)
        XCTAssertFalse(model.options.nativePrefetch)
        XCTAssertEqual(model.experts.stagingBytes, 0)
    }

    /// A turn whose first decode position is below `firstSelectingPosition`
    /// prepares the native pass during `preparing` (before prefill), in a chat
    /// that drafts ahead too: the fixture's model, four experts a layer, is
    /// refused by the native layers by name before prefill runs, whereas a
    /// single-token (`maxNewTokens == 1`) turn or a turn with the switch off
    /// skips native preparation and completes cleanly.
    func testAStepTheNativePassCoversIsTakenByIt() async throws {
        // Decode positions below the fixture's first selecting one.
        let prompt = Array(try Qwen4ModelFixture.reference("a").prompt.prefix(4))
        for drafts in [false, true] {
            Qwen4HeldConversations.releaseAll()
            var native = runner(draftsWithMTP: drafts, nativeDecode: true)
            native.mtpHeadForTesting =
                drafts ? Qwen4MTPHeadForTesting(depth: 2) { try Qwen4MTPFixture.install(on: $0) } : nil
            let outcome = await collect(try native.start(request(prompt)))
            let error = try XCTUnwrap(outcome.error, "drafts \(drafts)")
            XCTAssertTrue(String(describing: error).contains("native layer"), "\(error)")
            XCTAssertEqual(outcome.tokens.count, 0, "prepared and refused during preparing before prefill")
        }
        // A 1-token turn has no decode step, so native preparation is skipped.
        Qwen4HeldConversations.releaseAll()
        let oneToken = await collect(
            try runner(nativeDecode: true).start(request(prompt, maxNewTokens: 1)))
        XCTAssertNil(oneToken.error)
        XCTAssertEqual(oneToken.tokens.count, 1)

        Qwen4HeldConversations.releaseAll()
        let mlx = await collect(try runner().start(request(prompt)))
        XCTAssertNil(mlx.error)
        XCTAssertEqual(mlx.tokens.count, 3)
    }

    /// While the switch is on, a chat that drafts ahead drafts: its plan
    /// prices the native pass, and its verify passes go through the native
    /// pass where it covers their rows and through MLX's where the decode
    /// steps would. The fixture's prompt reaches its first selecting
    /// position, so every verify pass here is MLX's, and the ids are the
    /// decode loop's.
    func testWhileTheSwitchIsOnAChatThatDraftsVerifiesAsItsStepsWould() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let off = await collect(try runner().start(request(prompt, maxNewTokens: 8)))
        XCTAssertNil(off.error)
        Qwen4HeldConversations.releaseAll()

        var drafting = runner(
            draftsWithMTP: true, nativeDecode: true, forceNativeFallbackForTesting: true)
        drafting.mtpHeadForTesting = Qwen4MTPHeadForTesting(depth: 2) {
            try Qwen4MTPFixture.install(on: $0)
        }
        let on = await collect(try drafting.start(request(prompt, maxNewTokens: 8)))
        XCTAssertNil(on.error)
        XCTAssertEqual(on.tokens, off.tokens)
        let summary = try XCTUnwrap(on.summary)
        XCTAssertTrue(
            on.passSummaries.contains { $0.draftedTokens != nil }, "the turn ran MTP cycles")
        let pass = try XCTUnwrap(summary.decodePass)
        XCTAssertGreaterThan(pass.verifyPasses, 0)
        XCTAssertEqual(pass.nativeSteps, 0)
        XCTAssertGreaterThan(pass.plannedNativeBytes, 0)
        XCTAssertFalse(
            summary.lines.contains { $0.contains("off while the native decode pass is on") }, "\(summary.lines)")
        XCTAssertTrue(
            summary.lines.contains {
                $0.contains("\(pass.verifyPasses) verify passes, 0 native and \(pass.verifyPasses) through MLX")
            }, "\(summary.lines)")
    }

    /// A turn with the switch off lets go of the native pass the held model
    /// made on an earlier turn before its plan is priced: the plan prices no
    /// native bytes and the model holds no pass afterwards. The fixture's
    /// model cannot make a pass, so the test stands one in.
    func testTurningTheSwitchOffLetsGoOfTheHeldModelsPass() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let first = await collect(
            try runner(context(before: start, through: throughFirst, continuation: []))
                .start(request(prompt)))
        XCTAssertNil(first.error)
        let held = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        held.model.nativeDecodeBytesForTesting = 70_000_000
        XCTAssertEqual(held.model.nativeDecodeBytes, 70_000_000)

        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        let second = await collect(
            try runner(context(before: beforeSecond, through: throughSecond, continuation: continuation))
                .start(request(rendering)))
        XCTAssertNil(second.error)
        let summary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("continued from the held state") },
            "\(summary.lines)")
        XCTAssertTrue(
            summary.lines.contains("native: the held model's pass let go; this turn decodes through MLX"),
            "\(summary.lines)")
        XCTAssertEqual(
            summary.decodePass,
            RunDecodePass(
                pass: .mlx, nativeSteps: 0, fallbackSteps: 0, verifyPasses: 0, nativeBytes: 0,
                plannedNativeBytes: 0))
        let after = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertTrue(after.model === held.model)
        XCTAssertEqual(after.model.nativeDecodeBytes, 0)
        XCTAssertFalse(after.model.options.nativeDecode)
    }

    /// A turn with the switch on and Draft ahead off lets go of the rows
    /// buffers a native verify pass of the held model made on an earlier
    /// turn that drafted, since its plan prices none. The native pass stays.
    /// The fixture's model cannot make a pass, so the test stands the rows in.
    func testATurnWithDraftAheadOffLetsGoOfTheHeldModelsVerifyRows() async throws {
        try await assertLetsGoOfVerifyRows(draftsWithMTP: false)
    }

    /// The same with Draft ahead on where the plan drafts at depth 0, as
    /// when the drafting terms no longer fit (the fixture's container has no
    /// head).
    func testATurnWhosePlanDraftsNothingLetsGoOfTheHeldModelsVerifyRows() async throws {
        try await assertLetsGoOfVerifyRows(draftsWithMTP: true)
    }

    /// A held conversation's second turn, with the switch on, after the
    /// first left the model holding rows buffers: the turn lets them go,
    /// says so, and keeps the model and its native pass.
    private func assertLetsGoOfVerifyRows(
        draftsWithMTP drafts: Bool, file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        Qwen4HeldConversations.releaseAll()
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let first = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []), draftsWithMTP: drafts,
                nativeDecode: true, forceNativeFallbackForTesting: true
            ).start(request(prompt)))
        XCTAssertNil(first.error, file: file, line: line)
        let held = try XCTUnwrap(Qwen4HeldConversations.heldForInspection, file: file, line: line)
        held.model.nativeVerifyBytesForTesting = 9_688_144
        XCTAssertEqual(held.model.nativeVerifyBytes, 9_688_144, file: file, line: line)

        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        let second = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                draftsWithMTP: drafts, nativeDecode: true, forceNativeFallbackForTesting: true
            ).start(request(rendering)))
        XCTAssertNil(second.error, file: file, line: line)
        let summary = try XCTUnwrap(second.summary, file: file, line: line)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("continued from the held state") }, "\(summary.lines)",
            file: file, line: line)
        XCTAssertTrue(
            summary.lines.contains("native: the held model's verify rows let go; this turn drafts nothing"),
            "\(summary.lines)", file: file, line: line)
        XCTAssertGreaterThan(
            try XCTUnwrap(summary.decodePass, file: file, line: line).plannedNativeBytes, 0, file: file, line: line)
        let after = try XCTUnwrap(Qwen4HeldConversations.heldForInspection, file: file, line: line)
        XCTAssertTrue(after.model === held.model, file: file, line: line)
        XCTAssertEqual(after.model.nativeVerifyBytes, 0, file: file, line: line)
        XCTAssertTrue(after.model.options.nativeDecode, file: file, line: line)
    }

    /// A turn with the switch off, on a model of its own, prices no native
    /// pass and names MLX's.
    func testWithTheSwitchOffTheSummaryNamesMLXsPass() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let outcome = await collect(try runner().start(request(prompt)))
        XCTAssertNil(outcome.error)
        XCTAssertEqual(
            outcome.summary?.decodePass,
            RunDecodePass(
                pass: .mlx, nativeSteps: 0, fallbackSteps: 0, verifyPasses: 0, nativeBytes: 0,
                plannedNativeBytes: 0))
        let expected = try expected(rung: .everything, turns: [(prompt, 3)], passTokens: nil)
        XCTAssertEqual(outcome.tokens, expected[0])
    }

    /// A turn with the switch on at a budget its rung's plan fills, the
    /// rung's smallest, leaves no room for the native pass: it runs at the
    /// rung a switch-off turn takes there, decodes through MLX, prices no
    /// pass, says by how many bytes the pass did not fit, and lets go of a
    /// pass the held model made. At a budget the pass's bytes above, the
    /// same rung prices it.
    func testANativeTurnWhosePlanCannotHoldThePassDecodesThroughMLX() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        // A policy already at the native cache/unattributed ceilings has no
        // over-reservation to reclaim, so the every-expert rung's smallest
        // budget leaves no room for the native pass.
        var tightPolicy = policy
        tightPolicy.transientExecutionBytes = Qwen4MemoryPolicy.nativeDecodeUnattributedBytes
        tightPolicy.mlxCacheBytes = Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes
        var nativePolicy = tightPolicy
        nativePolicy.nativeDecode = true
        let ladder = try Qwen4DialLadder(
            container: Qwen4Container(directory: container), policy: nativePolicy,
            residencyCeilingBytes: nil, mapsCleanFiles: false)
        let pass = UInt64(Qwen4NativeDecodeMemory.bytes(config: ladder.config))
        XCTAssertGreaterThan(pass, 0)

        // The first turn through MLX; the held model stands in a pass.
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let first = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                policy: tightPolicy
            ).start(request(prompt)))
        XCTAssertNil(first.error)
        let held = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        held.model.nativeDecodeBytesForTesting = 70_000_000

        // The second turn's budget: the every-expert rung's smallest.
        let positions = held.session.positions(afterTurnOf: continuation, maxNewTokens: 3)
        let block = held.session.fedTokenIDs(for: continuation).count
        let budget = ladder.withoutNativePass.plan(
            .everything, positions: positions, blockTokens: block
        ).requiredBytes
        let without = try XCTUnwrap(
            ladder.withoutNativePass.choice(
                budgetBytes: budget, positions: positions, blockTokens: block))
        let fallback = try XCTUnwrap(
            ladder.choice(budgetBytes: budget, positions: positions, blockTokens: block))
        XCTAssertEqual(without.rung, .everything)
        XCTAssertEqual(fallback, without)
        XCTAssertEqual(
            ladder.nativePassRefusal(budgetBytes: budget, positions: positions, blockTokens: block),
            "the plan at everything leaves \(pass) B too few for the pass")
        let roomy = try XCTUnwrap(
            ladder.choice(budgetBytes: budget + pass, positions: positions, blockTokens: block))
        XCTAssertEqual(roomy.rung, .everything)
        XCTAssertEqual(roomy.nativeDecodeBytes, pass)

        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let second = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                policy: tightPolicy, nativeDecode: true
            ).start(request(prompt + first.tokens + [stops[0]] + continuation, budget: budget)))
        XCTAssertNil(second.error)
        let summary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            summary.lines.contains {
                $0.hasPrefix("plan: everything, ") && $0.contains("continued from the held state")
            }, "\(summary.lines)")
        XCTAssertTrue(
            summary.lines.contains(
                "native: the plan at everything leaves \(pass) B too few for the pass; "
                    + "this turn decodes through MLX"),
            "\(summary.lines)")
        XCTAssertEqual(
            summary.decodePass,
            RunDecodePass(
                pass: .mlx, nativeSteps: 0, fallbackSteps: 0, verifyPasses: 0, nativeBytes: 0,
                plannedNativeBytes: 0))
        let after = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertTrue(after.model === held.model)
        XCTAssertEqual(after.model.nativeDecodeBytes, 0)
        XCTAssertFalse(after.model.options.nativeDecode)
        XCTAssertEqual(
            second.tokens,
            try expected(
                rung: .everything, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)[1])
    }

    /// A native decode turn tightens `MLX.Memory.cacheLimit` to the plan's
    /// native ceiling (`Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes`), and a
    /// subsequent non-native turn restores `policy.mlxCacheBytes`, with exact
    /// token parity across both turns.
    func testNativeTurnTightensMLXCacheLimitAndRestoresOnMLXTurn() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)

        let nativeTurn = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                nativeDecode: true, forceNativeFallbackForTesting: true
            ).start(request(prompt)))
        XCTAssertNil(nativeTurn.error)
        XCTAssertEqual(
            MLX.Memory.cacheLimit, Int(Qwen4MemoryPolicy.nativeDecodeMLXCacheBytes))

        let answer = nativeTurn.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let mlxTurn = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                nativeDecode: false
            ).start(request(prompt + nativeTurn.tokens + [stops[0]] + continuation)))
        XCTAssertNil(mlxTurn.error)
        XCTAssertEqual(MLX.Memory.cacheLimit, Int(policy.mlxCacheBytes))
        XCTAssertEqual(
            mlxTurn.tokens,
            try expected(
                rung: .everything, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)[1])
    }

    /// With the switch on, a budget below the floor is refused with the
    /// minimum the dial refuses below (its first rung's smallest budget,
    /// `Qwen4DialProfile.floorBytes`): the floor's plan without the pass,
    /// which is what admission takes.
    func testWithTheSwitchOnABudgetBelowTheFloorNamesTheDialsMinimum() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let positions = prompt.count + 3 - 1
        var nativePolicy = policy
        nativePolicy.nativeDecode = true
        let ladder = try Qwen4DialLadder(
            container: Qwen4Container(directory: container), policy: nativePolicy,
            residencyCeilingBytes: nil, mapsCleanFiles: false)
        let line = try XCTUnwrap(ladder.snapPoints(positions: positions).first?.bytes)
        // A byte below the floor this turn's block takes, which admission
        // prices; above the runner's own least budget.
        let budget =
            ladder.withoutNativePass.plan(.floor, positions: positions, blockTokens: prompt.count)
            .requiredBytes - 1
        XCTAssertGreaterThanOrEqual(budget, runner().capabilities.minimumBudgetBytes)
        let outcome = await collect(
            try runner(nativeDecode: true).start(request(prompt, budget: budget)))
        let error = try XCTUnwrap(outcome.error)
        guard case RunError.budgetBelowMinimum(let declared, let minimum, _) = error else {
            return XCTFail("\(error)")
        }
        XCTAssertEqual(declared, budget)
        XCTAssertEqual(minimum, line)
    }

    /// With the switch on, a turn at a rung the pass cannot run on, the
    /// floor, which streams the layers' dense weights, prices no pass and
    /// decodes through MLX, the reason named, with the ids the switch-off
    /// turn gives; its first native step is not refused. The decode
    /// positions are below the fixture's first selecting one, where the
    /// pass would be taken.
    func testANativeTurnAtARungThePassCannotRunOnDecodesThroughMLX() async throws {
        let prompt = Array(try Qwen4ModelFixture.reference("a").prompt.prefix(4))
        let positions = prompt.count + 3 - 1
        var nativePolicy = policy
        nativePolicy.nativeDecode = true
        let ladder = try Qwen4DialLadder(
            container: Qwen4Container(directory: container), policy: nativePolicy,
            residencyCeilingBytes: nil, mapsCleanFiles: false)
        let budget =
            ladder.withoutNativePass.plan(.layerDense, positions: positions, blockTokens: prompt.count)
            .requiredBytes - 1
        let floor = try XCTUnwrap(
            ladder.choice(budgetBytes: budget, positions: positions, blockTokens: prompt.count))
        XCTAssertEqual(floor.rung, .floor)
        XCTAssertNil(floor.nativeDecodeBytes)

        let off = await collect(try runner().start(request(prompt, budget: budget)))
        XCTAssertNil(off.error)
        Qwen4HeldConversations.releaseAll()
        let on = await collect(try runner(nativeDecode: true).start(request(prompt, budget: budget)))
        XCTAssertNil(on.error)
        XCTAssertEqual(on.tokens.count, 3)
        XCTAssertEqual(on.tokens, off.tokens)
        XCTAssertEqual(
            on.tokens, try expected(rung: .floor, turns: [(prompt, 3)], passTokens: nil)[0])
        let summary = try XCTUnwrap(on.summary)
        XCTAssertTrue(
            summary.lines.contains(
                "native: the plan at floor cannot take the pass: native decode needs the layers' "
                    + "dense weights resident (rung floor streams them); this turn decodes through MLX"),
            "\(summary.lines)")
        XCTAssertEqual(
            summary.decodePass,
            RunDecodePass(
                pass: .mlx, nativeSteps: 0, fallbackSteps: 0, verifyPasses: 0, nativeBytes: 0,
                plannedNativeBytes: 0))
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
            residencyCeilingBytes: nil, mapsCleanFiles: false)
        let positions = prompt.count + 4 - 1
        let floor = ladder.plan(.layerDense, positions: positions, blockTokens: prompt.count)
            .requiredBytes - 1
        Qwen4HeldConversations.releaseAll()
        let split = try await assertInstruments(
            prompt: prompt, budget: floor, layers: layers, rung: "floor")
        XCTAssertTrue(split.contains(RunPhaseTermName.expertStackCopy), "\(split)")
    }

    /// With MTP drafting, a cycle's one main pass is its verify pass over the
    /// pending id and the drafts: the grid is told that pass's layers as the
    /// decode loop tells a step's, so every cycle reaches `block L/L` under
    /// the name of the first id it emits. The draft head's one layer is not a
    /// pass of the model's layers and tells the grid nothing. Before this a
    /// cycle published only its "reading layers", so with MTP on the grid lit
    /// its first cell and no more. Each cycle's line carries the FMA sample
    /// run after its verify pass, as a decode step's does.
    func testWithMTPEveryCyclesVerifyPassTellsTheGridEveryLayer() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let layers = try Qwen4Container(directory: container).config.numberOfLayers
        let off = await collect(try runner().start(request(prompt, maxNewTokens: 8)))
        XCTAssertNil(off.error)
        Qwen4HeldConversations.releaseAll()

        var drafting = runner(draftsWithMTP: true)
        drafting.mtpHeadForTesting = Qwen4MTPHeadForTesting(depth: 2) {
            try Qwen4MTPFixture.install(on: $0)
        }
        let on = await collect(try drafting.start(request(prompt, maxNewTokens: 8)))
        XCTAssertNil(on.error)
        XCTAssertEqual(on.tokens, off.tokens, "MTP emits the decode loop's ids")
        let cycles = on.passSummaries.filter { $0.draftedTokens != nil }
        XCTAssertGreaterThan(cycles.count, 0, "the turn ran MTP cycles")
        XCTAssertGreaterThan(
            cycles.compactMap(\.draftedTokens).reduce(0, +), 0, "the cycles drafted")
        // Each cycle's line carries the FMA sample run after its verify pass.
        XCTAssertTrue(cycles.allSatisfy { ($0.fmaSample?.gpuSeconds ?? 0) > 0 }, "\(cycles.map(\.fmaSample))")

        // The decode phases, one group a cycle, each opened by its "reading layers".
        var passes = [[RunPhase]]()
        for phase in on.allPhases where phase.generationStage == .decode {
            if phase.detail == "reading layers" || passes.isEmpty {
                passes.append([phase])
            } else {
                passes[passes.count - 1].append(phase)
            }
        }
        XCTAssertEqual(passes.count, cycles.count, "one main pass a cycle")
        let blocks = (1...layers).map { "block \($0)/\(layers)" }
        let fractions = (1...layers).map { Double($0) / Double(layers) }
        for pass in passes {
            let name = pass[0].name
            XCTAssertEqual(pass[0].detail, "reading layers", name)
            XCTAssertEqual(pass.dropFirst().map(\.detail), blocks, name)
            XCTAssertEqual(pass.dropFirst().map(\.fraction), fractions, name)
            XCTAssertEqual(Set(pass.map(\.name)), [name], name)
        }
    }

    /// A reply's token seconds, and the decode seconds its rate is taken
    /// from, leave out the FMA sample after each decode step and each
    /// drafting cycle's verify pass: with each sample's host wait stretched
    /// to 1 s, every pass line's sample states at least that, and no decode
    /// token's seconds come near it.
    func testTheTokenSecondsLeaveOutTheFMASample() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let wait = 1.0
        for drafts in [false, true] {
            Qwen4HeldConversations.releaseAll()
            var stretched = runner(draftsWithMTP: drafts)
            stretched.mtpHeadForTesting = Qwen4MTPHeadForTesting(depth: drafts ? 2 : 0) { model in
                if drafts { try Qwen4MTPFixture.install(on: model) }
                model.fmaSampleTrace = { _ in Thread.sleep(forTimeInterval: wait) }
            }
            let outcome = await collect(try stretched.start(request(prompt, maxNewTokens: 4)))
            XCTAssertNil(outcome.error, "drafts \(drafts)")
            let samples = outcome.passSummaries.compactMap(\.fmaSample)
            XCTAssertEqual(samples.count, outcome.passSummaries.count - 1, "drafts \(drafts)")
            XCTAssertTrue(samples.allSatisfy { ($0.hostSeconds ?? 0) >= wait }, "\(samples)")
            XCTAssertEqual(outcome.tokenSeconds.count, 4, "drafts \(drafts)")
            XCTAssertTrue(
                outcome.tokenSeconds.dropFirst().allSatisfy { $0 < wait / 2 },
                "drafts \(drafts): \(outcome.tokenSeconds)")
            let telemetry = try XCTUnwrap(outcome.summary?.finalTelemetry, "drafts \(drafts)")
            let decode = try XCTUnwrap(telemetry.decodeSeconds, "drafts \(drafts)")
            XCTAssertEqual(decode, outcome.tokenSeconds.dropFirst().reduce(0, +), accuracy: 1e-9)
            XCTAssertLessThan(decode, wait / 2 * 3, "drafts \(drafts)")
            XCTAssertGreaterThan(try XCTUnwrap(telemetry.tokensPerSecond), 3 / (wait / 2 * 3))
        }
    }

    /// The runner hands the turn its gate: one no margin passes stops every
    /// chain at its first draft, where the same depth without it drafts
    /// further, and the ids are the decode loop's either way.
    func testTheRunnerDraftsWithItsGate() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let off = await collect(try runner().start(request(prompt, maxNewTokens: 8)))
        XCTAssertNil(off.error)
        var drafted = [[Int]]()
        for gate in [nil, Qwen4MTPGate(thresholds: [.infinity, .infinity])] {
            Qwen4HeldConversations.releaseAll()
            var drafting = runner(draftsWithMTP: true)
            drafting.mtpHeadForTesting = Qwen4MTPHeadForTesting(depth: 3, gate: gate) {
                try Qwen4MTPFixture.install(on: $0)
            }
            let on = await collect(try drafting.start(request(prompt, maxNewTokens: 8)))
            XCTAssertNil(on.error)
            XCTAssertEqual(on.tokens, off.tokens, "gate \(String(describing: gate))")
            drafted.append(on.passSummaries.compactMap(\.draftedTokens))
        }
        XCTAssertGreaterThan(drafted[0].max() ?? 0, 1, "without the gate: \(drafted[0])")
        // At most one draft a cycle; the last cycle drafts none when the
        // turn's limit leaves it one id.
        XCTAssertEqual(drafted[1].max(), 1, "with the gate: \(drafted[1])")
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
        // Each decode pass, and not the prefill, carries the FMA sample run
        // after it.
        XCTAssertEqual(
            outcome.passSummaries.map { ($0.fmaSample?.gpuSeconds ?? 0) > 0 },
            [false] + Array(repeating: true, count: passes - 1), file: file, line: line)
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

    /// The pool, the lock of the resident weights and the pool's own lock are
    /// on by default on an iPhone and an iPad and off on a Mac; the held
    /// width is the rule's everywhere; a set value is what they read.
    func testTheDevelopmentSettingsStandAtThePlatformsDefaultUntilSet() throws {
        let suite = "minirun-qwen4-ep-setting-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(
            Qwen4ExpertPoolSetting.defaultsKey,
            "minirun.development.holdQwen4Experts")
        XCTAssertEqual(
            Qwen4WeightLockSetting.defaultsKey,
            "minirun.development.lockQwen4Weights")
        XCTAssertEqual(
            Qwen4HeldExpertLockSetting.defaultsKey,
            "minirun.development.lockQwen4HeldExperts")
        XCTAssertEqual(
            Qwen4HeldWidthSetting.defaultsKey,
            "minirun.development.qwen4HeldExpertsPerLayer")
        let expectedPoolDefault = Qwen4ExpertPoolSetting.defaultValue(
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes,
            residencyCeilingBytes: Qwen4MemoryPolicy.runningResidencyCeilingBytes)
        let expectedLockDefault = StatedDeviceCeiling.runningProcessLimitBytes != nil
        XCTAssertEqual(Qwen4ExpertPoolSetting.defaultValue, expectedPoolDefault)
        XCTAssertEqual(Qwen4WeightLockSetting.defaultValue, expectedLockDefault)
        XCTAssertEqual(Qwen4HeldExpertLockSetting.defaultValue, expectedLockDefault)
        XCTAssertEqual(Qwen4ExpertPoolSetting.isEnabled(in: defaults), expectedPoolDefault)
        XCTAssertEqual(Qwen4WeightLockSetting.isEnabled(in: defaults), expectedLockDefault)
        XCTAssertEqual(Qwen4HeldExpertLockSetting.isEnabled(in: defaults), expectedLockDefault)
        XCTAssertNil(Qwen4HeldWidthSetting.width(in: defaults))
        for value in [true, false] {
            defaults.set(value, forKey: Qwen4ExpertPoolSetting.defaultsKey)
            defaults.set(value, forKey: Qwen4WeightLockSetting.defaultsKey)
            defaults.set(value, forKey: Qwen4HeldExpertLockSetting.defaultsKey)
            XCTAssertEqual(Qwen4ExpertPoolSetting.isEnabled(in: defaults), value)
            XCTAssertEqual(Qwen4WeightLockSetting.isEnabled(in: defaults), value)
            XCTAssertEqual(Qwen4HeldExpertLockSetting.isEnabled(in: defaults), value)
        }
        Qwen4HeldWidthSetting.set(33, in: defaults)
        XCTAssertEqual(Qwen4HeldWidthSetting.width(in: defaults), 33)
        Qwen4HeldWidthSetting.set(0, in: defaults)
        XCTAssertNil(Qwen4HeldWidthSetting.width(in: defaults))
        XCTAssertNil(defaults.object(forKey: Qwen4HeldWidthSetting.defaultsKey))
    }

    // MARK: Keeping the resident weights in memory

    /// Counts the lock calls and answers them as `answer` says: the system's
    /// own call, or a refusal.
    private final class LockCalls: @unchecked Sendable {
        let lockedBytes = ManagedAtomicCount()
        let lockCount = ManagedAtomicCount()
        let unlockCount = ManagedAtomicCount()

        func calls(refusing code: Int32? = nil, from call: Int = 1) -> Qwen4MemoryLockCalls {
            Qwen4MemoryLockCalls(
                lock: { [self] address, count in
                    lockCount.add(1)
                    if let code, lockCount.value >= call { return code }
                    let result = Qwen4MemoryLockCalls.system.lock(address, count)
                    if result == 0 { lockedBytes.add(count) }
                    return result
                },
                unlock: { [self] address, count in
                    unlockCount.add(1)
                    return Qwen4MemoryLockCalls.system.unlock(address, count)
                },
                memlockLimit: Qwen4MemoryLockCalls.system.memlockLimit,
                raiseMemlockLimit: Qwen4MemoryLockCalls.system.raiseMemlockLimit)
        }
    }

    private final class ManagedAtomicCount: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func add(_ value: Int) { lock.withLock { count += value } }
        var value: Int { lock.withLock { count } }
    }

    /// The budget that buys `layer-dense-and-head` and nothing above it for a
    /// three-token turn of `prompt`.
    private func denseAndHeadBudget(_ prompt: [Int]) throws -> UInt64 {
        let qwen4 = try Qwen4Container(directory: container)
        let ladder = Qwen4DialLadder(
            census: try Qwen4ByteCensus(manifest: qwen4.manifest, config: qwen4.config),
            config: qwen4.config, policy: policy, residencyCeilingBytes: nil)
        return ladder.plan(
            .everything, positions: prompt.count + 3 - 1, blockTokens: prompt.count
        ).requiredBytes - 1
    }

    /// With the resident weights mapped clean, the plan leaves the mapped
    /// bytes out of the budget: a budget that every rung exceeds when each
    /// pinned byte is priced (the fixture's floor needs more than its
    /// mapped head rung) buys `layer-dense-and-head`, the model maps exactly
    /// what the plan left out, and the ids are the reference's.
    func testMappedWeightsAreLeftOutOfTheBudgetAndChangeNoValue() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let qwen4 = try Qwen4Container(directory: container)
        XCTAssertTrue(qwen4.isOnInternalNonRemovableStorage)
        let positions = prompt.count + 3 - 1
        let mapped = try Qwen4DialLadder(
            container: qwen4, policy: policy, residencyCeilingBytes: nil)
        let priced = try Qwen4DialLadder(
            container: qwen4, policy: policy, residencyCeilingBytes: nil, mapsCleanFiles: false)
        let plan = mapped.plan(.layerDenseAndHead, positions: positions, blockTokens: prompt.count)
        let census = mapped.census.cleanMapping
        XCTAssertEqual(
            plan.mappedResidentBytes,
            census.layerDenseBytes + census.finalMixerBytes + census.headBytes)
        XCTAssertGreaterThan(plan.mappedResidentBytes, 0)
        let budget = plan.requiredBytes
        XCTAssertGreaterThan(
            priced.plan(.layerDenseAndHead, positions: positions, blockTokens: prompt.count)
                .requiredBytes, budget)

        let off = await collect(try runner().start(request(prompt, budget: budget)))
        XCTAssertNotNil(off.error, "every pinned byte priced, the budget buys no rung")
        let on = await collect(
            try runner(mapsCleanResidentWeights: true).start(request(prompt, budget: budget)))
        XCTAssertNil(on.error)
        XCTAssertEqual(
            on.tokens,
            try expected(rung: .layerDenseAndHead, turns: [(prompt, 3)], passTokens: nil)[0])
        let residency = try XCTUnwrap(on.accepted.first?.residency)
        XCTAssertEqual(residency.plan, "layer-dense-and-head")
        XCTAssertLessThanOrEqual(try XCTUnwrap(residency.requiredBytes), budget)
        let lines = try XCTUnwrap(on.summary).lines
        XCTAssertTrue(
            lines.contains {
                $0.contains(
                    "clean mmap \(plan.mappedResidentBytes) B (planned \(plan.mappedResidentBytes) B)")
            }, "\(lines)")
    }

    /// With the mapping on, a second turn continues the held model, whose
    /// weights stay mapped, and gives the conversation's second-turn ids. A
    /// model that maps less than its plan left out of the budget (here: none
    /// of it, as when the system refuses every mapping) pays the rest out of
    /// the held pool before the first pass, and runs at the narrower width
    /// with the same ids; without a pool to pay from, the turn is refused.
    func testMappedWeightsContinueATurnAndAShortMappingIsPaidFromThePool() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let qwen4 = try Qwen4Container(directory: container)
        let ladder = try Qwen4DialLadder(
            container: qwen4, policy: policy, residencyCeilingBytes: nil)
        let positions = prompt.count + 3 - 1
        // One byte short of every expert, the mapped weights left out: the
        // dense weights and head with the widest pool.
        let budget =
            ladder.plan(.everything, positions: positions, blockTokens: prompt.count).requiredBytes - 1
        let expected = try expected(
            rung: .layerDenseAndHead, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)

        // A continued turn on the mapped model.
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let first = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                holdsRoutedExperts: true, mapsCleanResidentWeights: true
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(first.error)
        let firstPlan = try XCTUnwrap(
            ladder.choice(
                budgetBytes: budget, positions: positions, blockTokens: prompt.count,
                holdsExperts: true))
        XCTAssertEqual(firstPlan.rung, .layerDenseAndHead)
        XCTAssertGreaterThan(firstPlan.heldExpertsPerLayer, ladder.census.expertsPerToken)
        XCTAssertEqual(first.accepted.first?.residency?.heldExpertsPerLayer, firstPlan.heldExpertsPerLayer)
        let mapped = firstPlan.mappedResidentBytes
        XCTAssertGreaterThan(mapped, 0)
        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        let second = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                holdsRoutedExperts: true, mapsCleanResidentWeights: true
            ).start(request(rendering, budget: budget)))
        XCTAssertNil(second.error)
        XCTAssertEqual(first.tokens, expected[0])
        XCTAssertEqual(second.tokens, expected[1])
        for (name, outcome) in [("first", first), ("second", second)] {
            let lines = try XCTUnwrap(outcome.summary, name).lines
            XCTAssertTrue(
                lines.contains { $0.contains("clean mmap \(mapped) B (planned \(mapped) B)") },
                "\(name): \(lines)")
            XCTAssertFalse(lines.contains { $0.hasPrefix("storage: clean mmap") }, "\(name)")
        }
        XCTAssertTrue(
            try XCTUnwrap(second.summary).lines.contains { $0.contains("continued from the held state") })
        Qwen4HeldConversations.releaseAll()

        // A model that maps one byte more short than the budget holds beside
        // its plan: the pool pays, one width narrower, with the same ids.
        let short = budget - firstPlan.requiredBytes + 1
        let width = try XCTUnwrap(
            Qwen4RunEngine.heldWidthCoveringMappingShortfall(
                plan: firstPlan, mtpBytes: 0, census: ladder.census, budgetBytes: budget,
                shortfallBytes: short))
        XCTAssertEqual(width, firstPlan.heldExpertsPerLayer - 1, "the pool narrows to pay")
        var partly = runner(holdsRoutedExperts: true, mapsCleanResidentWeights: true)
        partly.mappingShortfallForTesting = short
        let paid = await collect(try partly.start(request(prompt, budget: budget)))
        XCTAssertNil(paid.error)
        XCTAssertEqual(paid.tokens, expected[0])
        let lines = try XCTUnwrap(paid.summary).lines
        XCTAssertTrue(
            lines.contains {
                $0.contains(
                    "storage: clean mmap \(mapped - short) B of the \(mapped) B planned; \(short) B read "
                        + "into memory, held experts \(firstPlan.heldExpertsPerLayer) -> \(width) a layer")
            }, "\(lines)")
        XCTAssertEqual(paid.accepted.first?.residency?.heldExpertsPerLayer, width)
        Qwen4HeldConversations.releaseAll()

        // A model that maps nothing, here more than the fixture's pool can
        // give: refused, its weights read.
        XCTAssertNil(
            Qwen4RunEngine.heldWidthCoveringMappingShortfall(
                plan: firstPlan, mtpBytes: 0, census: ladder.census, budgetBytes: budget,
                shortfallBytes: mapped))
        var unmapped = runner(holdsRoutedExperts: true, mapsCleanResidentWeights: true)
        unmapped.refusesCleanMappingForTesting = true
        let pooled = await collect(try unmapped.start(request(prompt, budget: budget)))
        guard case RunError.budgetBelowMinimum(_, let pooledMinimum, _)? = pooled.error as? RunError
        else {
            return XCTFail("expected a refusal, got \(String(describing: pooled.error))")
        }
        XCTAssertEqual(pooledMinimum, firstPlan.requiredBytes + mapped)
        XCTAssertTrue(pooled.tokens.isEmpty)
        Qwen4HeldConversations.releaseAll()

        // Without a pool, nothing pays: the turn is refused, not run over its
        // budget.
        let bare = ladder.plan(.layerDenseAndHead, positions: positions, blockTokens: prompt.count)
        var refused = runner(mapsCleanResidentWeights: true)
        refused.refusesCleanMappingForTesting = true
        let outcome = await collect(try refused.start(request(prompt, budget: bare.requiredBytes)))
        guard case RunError.budgetBelowMinimum(_, let minimum, _)? = outcome.error as? RunError else {
            return XCTFail("expected a refusal, got \(String(describing: outcome.error))")
        }
        XCTAssertEqual(minimum, bare.requiredBytes + bare.mappedResidentBytes)
        XCTAssertTrue(outcome.tokens.isEmpty)
    }

    /// With the switch on, the run asks the system to keep its resident
    /// dense weights, final mixer and head in memory, and the record's
    /// `accepted` line states what it asked and what was granted; the ids
    /// and the logits digest are the unlocked run's.
    func testLockingTheResidentWeightsIsRecordedAndChangesNoValue() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try denseAndHeadBudget(prompt)
        let off = await collect(try runner().start(request(prompt, budget: budget)))
        XCTAssertNil(off.error)
        let offResidency = try XCTUnwrap(off.accepted.first?.residency)
        XCTAssertEqual(offResidency.plan, "layer-dense-and-head")
        XCTAssertNil(offResidency.weightLock)
        XCTAssertFalse(try XCTUnwrap(off.summary).lines.contains { $0.hasPrefix("lock:") })

        let recorder = LockCalls()
        let on = await collect(
            try runner(locksResidentWeights: true, memoryLockCalls: recorder.calls())
                .start(request(prompt, budget: budget)))
        XCTAssertNil(on.error)
        XCTAssertEqual(on.tokens, off.tokens)
        let onSummary = try XCTUnwrap(on.summary)
        XCTAssertEqual(onSummary.logitsDigest, try XCTUnwrap(off.summary).logitsDigest)
        let residency = try XCTUnwrap(on.accepted.first?.residency)
        XCTAssertEqual(residency.plan, "layer-dense-and-head")
        XCTAssertEqual(residency.residentBytes, offResidency.residentBytes)
        let lock = try XCTUnwrap(residency.weightLock)
        XCTAssertEqual(lock.call, "mlock")
        XCTAssertEqual(lock.result, "locked")
        XCTAssertNil(lock.error)
        XCTAssertEqual(lock.kinds, ["layerDense", "finalMixer", "head"])
        XCTAssertEqual(lock.lockedBytes, lock.requestedBytes)
        XCTAssertEqual(lock.lockedRegions, lock.requestedRegions)
        XCTAssertEqual(recorder.lockCount.value, lock.requestedRegions)
        XCTAssertEqual(UInt64(recorder.lockedBytes.value), lock.lockedBytes)
        // The allocations' whole 16 KiB regions: never less than what the
        // arrays hold, and nothing above the plan.
        XCTAssertGreaterThanOrEqual(lock.requestedBytes, residency.totalResidentBytes)
        XCTAssertEqual(residency.requiredBytes, offResidency.requiredBytes)
        XCTAssertTrue(
            onSummary.lines.contains { $0.hasPrefix("lock: mlock kept \(lock.lockedBytes) B") },
            "\(onSummary.lines)")
    }

    /// A refused lock does not stop the run: it goes on unlocked, gives the
    /// same ids, and its record and log say what was refused.
    func testARefusedLockLeavesTheRunGoingAndSaysSo() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try denseAndHeadBudget(prompt)
        let off = await collect(try runner().start(request(prompt, budget: budget)))
        let refusing = LockCalls()
        let refused = await collect(
            try runner(locksResidentWeights: true, memoryLockCalls: refusing.calls(refusing: ENOMEM))
                .start(request(prompt, budget: budget)))
        XCTAssertNil(refused.error)
        XCTAssertFalse(refused.cancelled)
        XCTAssertEqual(refused.tokens, off.tokens)
        let lock = try XCTUnwrap(refused.accepted.first?.residency?.weightLock)
        XCTAssertEqual(lock.result, "refused")
        XCTAssertEqual(lock.lockedBytes, 0)
        XCTAssertEqual(lock.lockedRegions, 0)
        XCTAssertGreaterThan(lock.requestedBytes, 0)
        XCTAssertTrue(lock.error?.hasPrefix("ENOMEM (\(ENOMEM))") == true, "\(String(describing: lock.error))")
        XCTAssertEqual(refusing.unlockCount.value, 0)
        let lines = try XCTUnwrap(refused.summary).lines
        XCTAssertTrue(
            lines.contains { $0.hasPrefix("lock: mlock kept 0 of") && $0.hasSuffix("the run goes on without it") },
            "\(lines)")
    }

    /// The switch is read each turn: a held model loaded unlocked is locked
    /// for the next turn without being read again, and let go again after.
    func testAHeldModelTakesTheLockSwitchOfTheNextTurn() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try denseAndHeadBudget(prompt)
        let continuation = [17, 401, 9]
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let recorder = LockCalls()
        let first = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                memoryLockCalls: recorder.calls()
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(first.error)
        XCTAssertNil(first.accepted.first?.residency?.weightLock)

        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        // The second turn's own dense-and-head plan, so it stays at the held
        // model's rung.
        let qwen4 = try Qwen4Container(directory: container)
        let ladder = Qwen4DialLadder(
            census: try Qwen4ByteCensus(manifest: qwen4.manifest, config: qwen4.config),
            config: qwen4.config, policy: policy, residencyCeilingBytes: nil)
        let last = try XCTUnwrap(first.tokens.last)
        let fed = (last == stops[0] ? [last] : [last, stops[0]]) + continuation
        let positions = prompt.count + first.tokens.count - 1 + fed.count + 3 - 1
        let secondBudget = ladder.plan(
            .layerDenseAndHead, positions: positions, blockTokens: fed.count).requiredBytes
        let second = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                locksResidentWeights: true, memoryLockCalls: recorder.calls()
            ).start(request(rendering, budget: secondBudget)))
        XCTAssertNil(second.error)
        let summary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("continued from the held state") },
            "\(summary.lines)")
        let lock = try XCTUnwrap(second.accepted.first?.residency?.weightLock)
        XCTAssertEqual(lock.result, "locked")
        XCTAssertEqual(recorder.lockCount.value, lock.requestedRegions)
        let expected = try expected(
            rung: .layerDenseAndHead, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)
        XCTAssertEqual(second.tokens, expected[1])
    }

    // MARK: Keeping the held pool in memory, and the rule's record

    /// The budget that buys `layer-dense-and-head` with the widest pool the
    /// budget funds for a three-token turn of `prompt`.
    private func pooledBudget(_ prompt: [Int]) throws -> UInt64 {
        try denseAndHeadBudget(prompt)
    }

    /// With the pool locked too, the run keeps its resident weights and every
    /// layer's slab in memory, the record's `accepted` line names both kinds
    /// with their bytes, and the ids and the logits digest are the unlocked
    /// pooled run's and the streaming run's.
    func testLockingTheHeldPoolIsRecordedAndChangesNoValue() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try pooledBudget(prompt)
        let streaming = await collect(try runner().start(request(prompt, budget: budget)))
        XCTAssertNil(streaming.error)
        let unlocked = await collect(
            try runner(holdsRoutedExperts: true).start(request(prompt, budget: budget)))
        XCTAssertNil(unlocked.error)
        let width = try XCTUnwrap(unlocked.accepted.first?.residency?.heldExpertsPerLayer)
        XCTAssertGreaterThan(width, 0)
        XCTAssertNil(unlocked.accepted.first?.residency?.weightLock)

        let recorder = LockCalls()
        let locked = await collect(
            try runner(
                holdsRoutedExperts: true, locksResidentWeights: true, locksHeldExperts: true,
                memoryLockCalls: recorder.calls()
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(locked.error)
        XCTAssertEqual(locked.tokens, unlocked.tokens)
        XCTAssertEqual(locked.tokens, streaming.tokens)
        let summary = try XCTUnwrap(locked.summary)
        XCTAssertEqual(summary.logitsDigest, try XCTUnwrap(unlocked.summary).logitsDigest)
        XCTAssertEqual(summary.logitsDigest, try XCTUnwrap(streaming.summary).logitsDigest)
        let residency = try XCTUnwrap(locked.accepted.first?.residency)
        XCTAssertEqual(residency.heldExpertsPerLayer, width)
        let lock = try XCTUnwrap(residency.weightLock)
        XCTAssertEqual(lock.result, "locked")
        XCTAssertEqual(lock.kinds, ["layerDense", "finalMixer", "head", "heldExperts"])
        let byKind = try XCTUnwrap(lock.lockedBytesByKind)
        XCTAssertGreaterThanOrEqual(byKind["heldExperts"] ?? 0, residency.heldExpertBytes ?? 0)
        XCTAssertEqual(byKind.values.reduce(0, +), lock.lockedBytes)
        XCTAssertEqual(recorder.lockCount.value, lock.requestedRegions)
        XCTAssertEqual(UInt64(recorder.lockedBytes.value), lock.lockedBytes)
        XCTAssertTrue(
            summary.lines.contains { $0.hasPrefix("lock: mlock kept \(byKind["heldExperts"]!) B of held experts") },
            "\(summary.lines)")
    }

    /// Every pass line of a held run says how its experts were read, and the
    /// passes add up to the run's own counts of tiles missed and expert
    /// bytes read. A run whose experts stream through V4.1's tile pool (the
    /// v1 fixture at held 0) does not count them, and its pass lines say
    /// nothing rather than zero.
    func testEveryPassOfAHeldRunSaysHowItsExpertsWereRead() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try pooledBudget(prompt)
        let held = await collect(
            try runner(holdsRoutedExperts: true).start(request(prompt, budget: budget, maxNewTokens: 4)))
        XCTAssertNil(held.error)
        XCTAssertGreaterThan(
            try XCTUnwrap(held.accepted.first?.residency?.heldExpertsPerLayer), 0)
        let reads = held.passSummaries.map(\.expertReads)
        XCTAssertEqual(reads.count, held.tokens.count, "one pass line a token")
        let counted = reads.compactMap { $0 }
        XCTAssertEqual(counted.count, reads.count, "every pass counted its reads")
        XCTAssertTrue(counted.allSatisfy { $0.bundleReads == 0 }, "the fixture is v1")
        XCTAssertTrue(counted.allSatisfy { $0.tileReads == 3 * $0.missedExperts })
        XCTAssertGreaterThan(
            try XCTUnwrap(counted.first).missedExperts, 0, "the prefill missed experts")
        for pass in counted where pass.reads > 0 {
            XCTAssertGreaterThan(pass.readSeconds, 0)
            XCTAssertGreaterThanOrEqual(pass.queueSeconds, 0)
            XCTAssertGreaterThanOrEqual(try XCTUnwrap(pass.maxInFlight), 1)
        }
        let telemetry = try XCTUnwrap(held.summary?.finalTelemetry)
        let expert = try XCTUnwrap(telemetry.instrumentation?.expert)
        XCTAssertEqual(counted.reduce(0) { $0 + $1.tileReads }, expert.cacheMisses)
        XCTAssertEqual(
            counted.reduce(UInt64(0)) { $0 + $1.bytes }, telemetry.bytes.expertBytesRead)

        Qwen4HeldConversations.releaseAll()
        let streaming = await collect(try runner().start(request(prompt, budget: budget)))
        XCTAssertNil(streaming.error)
        XCTAssertFalse(streaming.passSummaries.isEmpty)
        XCTAssertTrue(streaming.passSummaries.allSatisfy { $0.expertReads == nil })
    }

    /// A refusal part-way through the pool's slabs does not stop the run: the
    /// resident weights are kept, the pool partly, the record says `partial`
    /// with the first error, and the ids are the unlocked run's.
    func testARefusalPartWayThroughThePoolLeavesTheRunGoing() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try pooledBudget(prompt)
        let whole = LockCalls()
        let first = await collect(
            try runner(
                holdsRoutedExperts: true, locksResidentWeights: true, locksHeldExperts: true,
                memoryLockCalls: whole.calls()
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(first.error)
        let all = try XCTUnwrap(first.accepted.first?.residency?.weightLock)
        let config = try Qwen4Container(directory: container).config
        let poolRegions = 9 * config.numberOfLayers
        let denseRegions = all.requestedRegions - poolRegions
        XCTAssertGreaterThan(denseRegions, 0)

        Qwen4HeldConversations.releaseAll()
        let refusing = LockCalls()
        let refused = await collect(
            try runner(
                holdsRoutedExperts: true, locksResidentWeights: true, locksHeldExperts: true,
                memoryLockCalls: refusing.calls(refusing: ENOMEM, from: denseRegions + 6)
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(refused.error)
        XCTAssertFalse(refused.cancelled)
        XCTAssertEqual(refused.tokens, first.tokens)
        XCTAssertEqual(refused.summary?.logitsDigest, first.summary?.logitsDigest)
        let lock = try XCTUnwrap(refused.accepted.first?.residency?.weightLock)
        XCTAssertEqual(lock.result, "partial")
        XCTAssertEqual(lock.lockedRegions, denseRegions + 5)
        XCTAssertEqual(lock.requestedRegions, all.requestedRegions)
        XCTAssertTrue(lock.error?.hasPrefix("ENOMEM") == true, "\(String(describing: lock.error))")
        let lines = try XCTUnwrap(refused.summary).lines
        XCTAssertTrue(
            lines.contains { $0.hasSuffix("the pool goes on without it") }, "\(lines)")
    }

    /// A conversation whose pool is locked and resized between turns keeps
    /// only the new slabs locked, continues from its state, and gives the
    /// unpooled conversation's ids.
    func testALockedPoolResizedBetweenTurnsStaysWholeAndChangesNoValue() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let continuation = [17, 401, 9]
        let qwen4 = try Qwen4Container(directory: container)
        let config = qwen4.config
        let ladder = Qwen4DialLadder(
            census: try Qwen4ByteCensus(manifest: qwen4.manifest, config: config),
            config: config, policy: policy, residencyCeilingBytes: nil)
        let budget = try pooledBudget(prompt)
        let start = Qwen4ChatHistory.start(template: "fixture")
        let throughFirst = Qwen4ChatHistory.adding(role: "user", text: "first", to: start)
        let recorder = LockCalls()
        let first = await collect(
            try runner(
                context(before: start, through: throughFirst, continuation: []),
                holdsRoutedExperts: true, locksHeldExperts: true, memoryLockCalls: recorder.calls()
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(first.error)
        let firstWidth = try XCTUnwrap(first.accepted.first?.residency?.heldExpertsPerLayer)
        XCTAssertGreaterThan(firstWidth, config.expertsPerToken)
        XCTAssertEqual(first.accepted.first?.residency?.weightLock?.kinds, ["heldExperts"])

        // The second turn's budget holds one token's experts a layer.
        let answer = first.tokens.map(String.init).joined(separator: " ")
        let beforeSecond = Qwen4ChatHistory.adding(role: "assistant", text: answer, to: throughFirst)
        let throughSecond = Qwen4ChatHistory.adding(role: "user", text: "second", to: beforeSecond)
        let last = try XCTUnwrap(first.tokens.last)
        let fed = (last == stops[0] ? [last] : [last, stops[0]]) + continuation
        let positions = prompt.count + first.tokens.count - 1 + fed.count + 3 - 1
        let narrow = ladder.plan(
            .layerDenseAndHead, positions: positions, budgetBytes: 0, blockTokens: fed.count,
            sizesHeldExpertsByBudget: false)
        let narrowBudget = Qwen4MemoryPlan.plan(
            rung: .layerDenseAndHead, census: ladder.census, config: config,
            policy: policy.withContext(positions), budgetBytes: 0, blockTokens: fed.count,
            heldExpertsPerLayer: config.expertsPerToken,
            previousHeldExpertsPerLayer: firstWidth
        ).requiredBytes
        XCTAssertGreaterThan(narrowBudget, narrow.requiredBytes)
        let rendering = prompt + first.tokens + [stops[0]] + continuation
        let second = await collect(
            try runner(
                context(before: beforeSecond, through: throughSecond, continuation: continuation),
                holdsRoutedExperts: true, locksHeldExperts: true, memoryLockCalls: recorder.calls()
            ).start(request(rendering, budget: narrowBudget)))
        XCTAssertNil(second.error)
        let summary = try XCTUnwrap(second.summary)
        XCTAssertTrue(
            summary.lines.contains { $0.contains("continued from the held state") }, "\(summary.lines)")
        XCTAssertTrue(summary.lines.contains { $0.contains("resized held pool") }, "\(summary.lines)")
        let residency = try XCTUnwrap(second.accepted.first?.residency)
        XCTAssertEqual(residency.heldExpertsPerLayer, config.expertsPerToken)
        let lock = try XCTUnwrap(residency.weightLock)
        XCTAssertEqual(lock.result, "locked")
        XCTAssertEqual(lock.requestedRegions, 9 * config.numberOfLayers, "only the new slabs")
        // Every slab the first turn locked was let go when it was replaced.
        XCTAssertEqual(
            recorder.unlockCount.value, 9 * config.numberOfLayers,
            "the resized pool's old slabs were unwired once each")
        let expected = try expected(
            rung: .layerDenseAndHead, turns: [(prompt, 3), (continuation, 3)], passTokens: nil)
        XCTAssertEqual(first.tokens, expected[0])
        XCTAssertEqual(second.tokens, expected[1])
    }

    /// The `accepted` line says how the held width was chosen: the rule's
    /// terms from the device and the turn, the width each bound allowed and
    /// the bound that set it; a device with no room left holds none, by the
    /// margin; a width set by hand is taken, within the budget.
    func testTheRecordSaysHowTheHeldWidthWasChosen() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let budget = try pooledBudget(prompt)
        let config = try Qwen4Container(directory: container).config
        let roomy = Qwen4HeldExpertRule.Device(
            physicalMemoryBytes: 64 * Self.gib, processLimitBytes: nil)
        let free = await collect(
            try runner(holdsRoutedExperts: true, heldExpertDevice: roomy)
                .start(request(prompt, budget: budget)))
        XCTAssertNil(free.error)
        let freeResidency = try XCTUnwrap(free.accepted.first?.residency)
        let freeRule = try XCTUnwrap(freeResidency.heldExpertRule)
        XCTAssertEqual(freeRule.physicalMemoryBytes, 64 * Self.gib)
        XCTAssertNil(freeRule.processLimitBytes)
        XCTAssertEqual(freeRule.marginBytes, 16 * Self.gib)
        // How the margin was made: a quarter of the device's memory, here
        // physical memory, since a Mac enforces no limit.
        XCTAssertEqual(freeRule.deviceMemoryBytes, 64 * Self.gib)
        XCTAssertEqual(freeRule.marginDivisor, 4)
        XCTAssertGreaterThan(freeRule.entryFootprintBytes, 0)
        XCTAssertEqual(freeRule.ceilingBytes, 48 * Self.gib - freeRule.entryFootprintBytes)
        XCTAssertEqual(freeRule.width, freeResidency.heldExpertsPerLayer)
        XCTAssertEqual(freeRule.width, freeRule.budgetWidth)
        XCTAssertTrue(["budget", "device", "everyExpert"].contains(freeRule.bound), freeRule.bound)
        XCTAssertTrue(
            try XCTUnwrap(free.summary).lines.contains {
                $0.hasPrefix("experts: \(freeRule.width)/\(config.routedExpertCount) a layer, set by")
            })

        // A device the process already fills: the margin allows none.
        let full = Qwen4HeldExpertRule.Device(physicalMemoryBytes: 1 << 20, processLimitBytes: nil)
        let crowded = await collect(
            try runner(holdsRoutedExperts: true, heldExpertDevice: full)
                .start(request(prompt, budget: budget)))
        XCTAssertNil(crowded.error)
        XCTAssertEqual(crowded.tokens, free.tokens)
        let crowdedResidency = try XCTUnwrap(crowded.accepted.first?.residency)
        XCTAssertEqual(crowdedResidency.heldExpertsPerLayer, 0)
        let crowdedRule = try XCTUnwrap(crowdedResidency.heldExpertRule)
        XCTAssertEqual(crowdedRule.bound, "margin")
        XCTAssertEqual(crowdedRule.marginWidth, 0)
        XCTAssertEqual(crowdedRule.ceilingBytes, 0)
        XCTAssertEqual(crowdedRule.budgetWidth, freeRule.budgetWidth)
        XCTAssertEqual(crowded.summary?.logitsDigest, free.summary?.logitsDigest)

        // By hand: one token's experts, within the budget.
        let byHand = await collect(
            try runner(
                holdsRoutedExperts: true, heldExpertsByHand: config.expertsPerToken,
                heldExpertDevice: full
            ).start(request(prompt, budget: budget)))
        XCTAssertNil(byHand.error)
        XCTAssertEqual(byHand.tokens, free.tokens)
        let handRule = try XCTUnwrap(byHand.accepted.first?.residency?.heldExpertRule)
        XCTAssertEqual(handRule.bound, "stated")
        XCTAssertEqual(handRule.statedWidth, config.expertsPerToken)
        XCTAssertEqual(handRule.width, config.expertsPerToken)
        XCTAssertEqual(byHand.accepted.first?.residency?.heldExpertsPerLayer, config.expertsPerToken)
        XCTAssertEqual(handRule.marginDivisor, 4)

        // A phone-shaped device, its limit under its memory: the margin is a
        // quarter of the limit, and the record names both.
        let phone = Qwen4HeldExpertRule.Device(
            physicalMemoryBytes: 64 * Self.gib, processLimitBytes: 48 * Self.gib)
        let limited = await collect(
            try runner(holdsRoutedExperts: true, heldExpertDevice: phone)
                .start(request(prompt, budget: budget)))
        XCTAssertNil(limited.error)
        let limitedRule = try XCTUnwrap(limited.accepted.first?.residency?.heldExpertRule)
        XCTAssertEqual(limitedRule.processLimitBytes, 48 * Self.gib)
        XCTAssertEqual(limitedRule.deviceMemoryBytes, 48 * Self.gib)
        XCTAssertEqual(limitedRule.marginBytes, 12 * Self.gib)
        XCTAssertEqual(limitedRule.ceilingBytes, 36 * Self.gib - limitedRule.entryFootprintBytes)
        XCTAssertEqual(limitedRule.width, limited.accepted.first?.residency?.heldExpertsPerLayer)

        // With the pool off nothing is sized, and the record has no rule.
        let off = await collect(
            try runner(holdsRoutedExperts: false, heldExpertDevice: roomy)
                .start(request(prompt, budget: budget)))
        XCTAssertNil(off.accepted.first?.residency?.heldExpertRule)
        XCTAssertEqual(off.tokens, free.tokens)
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
        XCTAssertEqual(firstExpert.cachePolicy, "per-layer-slru")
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

    /// Reproduces iPad run `14072736` (`6.96 GB` budget, `mapped = 2.35 GB`,
    /// `held 78 -> 75`): clean-mapped resident weights stay outside
    /// `phys_footprint` and must not be counted in the resize ceiling, while
    /// native decode/verify buffers must be included.
    func testMultiTurnHeldResizeAccountsForCleanMappedAndNativeBytes() {
        let budget: UInt64 = 6_960_000_000
        let pinnedBytes: UInt64 = 3_150_000_000
        let mappedResidentBytes: UInt64 = 2_350_000_000
        let sessionStateBytes: UInt64 = 260_000_000
        let currentHeldBytes: UInt64 = 4_950_000_000
        let heldExpertResizeBytes: UInt64 = 120_000_000
        let nativeBytes: UInt64 = 96_000_000

        let live = Qwen4RunEngine.liveBytesDuringHeldResize(
            pinnedBytes: pinnedBytes,
            mappedResidentBytes: mappedResidentBytes,
            sessionStateBytes: sessionStateBytes,
            currentHeldBytes: currentHeldBytes,
            heldExpertResizeBytes: heldExpertResizeBytes,
            nativeBytes: nativeBytes)
        // Expected: (3.15 - 2.35) + 0.26 + 4.95 + 0.12 + 0.096 = 6.226 GB <= 6.96 GB
        // (warm SLRU slab pool is preserved instead of dropped to 0).
        XCTAssertEqual(live, 6_226_000_000)
        XCTAssertLessThanOrEqual(live, budget)

        // When old slabs + one resized layer + native bytes genuinely exceed a
        // tighter budget, the check still exceeds budget so the runner drops to 0.
        let tightBudget: UInt64 = 6_200_000_000
        XCTAssertGreaterThan(live, tightBudget)

        // Saturates cleanly at 0 if mappedResidentBytes exceeds pinnedBytes.
        let saturated = Qwen4RunEngine.liveBytesDuringHeldResize(
            pinnedBytes: 100,
            mappedResidentBytes: 250,
            sessionStateBytes: 50,
            currentHeldBytes: 200,
            heldExpertResizeBytes: 30,
            nativeBytes: 20)
        XCTAssertEqual(saturated, 300)
    }

    func testDecodeRunnerDeductsEntryFootprintFromResidencyCeiling() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let opened = try Qwen4Container(directory: container)
        let rawLadder = try Qwen4DialLadder(
            container: opened, policy: policy, residencyCeilingBytes: nil, mapsCleanFiles: false)
        let everythingPinned = rawLadder.plan(.everything, positions: 1).pinnedBytes
        XCTAssertGreaterThan(everythingPinned, 0)

        // Setting residencyCeilingBytes to exactly `everythingPinned` fits
        // `.everything` only if the live process's `entryFootprintBytes` is
        // ignored. Once deducted, `.everything` no longer fits and the runner
        // drops cleanly to `.layerDenseAndHead` with identical tokens.
        let tight = await collect(
            try runner(residencyCeilingBytes: everythingPinned, holdsRoutedExperts: true)
                .start(request(prompt, budget: 16 * Self.gib)))
        XCTAssertNil(tight.error)
        let tightResidency = try XCTUnwrap(tight.accepted.first?.residency)
        XCTAssertEqual(tightResidency.plan, Qwen4MemoryRung.layerDenseAndHead.rawValue)

        let entry = try XCTUnwrap(tight.summary?.finalTelemetry.entryFootprintBytes)
        XCTAssertGreaterThan(entry, 0)
        let roomy = await collect(
            try runner(
                residencyCeilingBytes: everythingPinned + entry + Self.gib,
                holdsRoutedExperts: true
            ).start(request(prompt, budget: 16 * Self.gib)))
        XCTAssertNil(roomy.error)
        XCTAssertEqual(
            roomy.accepted.first?.residency?.plan, Qwen4MemoryRung.everything.rawValue)
        XCTAssertEqual(tight.tokens, roomy.tokens)

        // When residencyCeilingBytes <= entryFootprintBytes, effective ceiling
        // clamps cleanly to 0 (no held experts, no trap) with identical tokens.
        let clamped = await collect(
            try runner(residencyCeilingBytes: 1, holdsRoutedExperts: true)
                .start(request(prompt, budget: 16 * Self.gib)))
        XCTAssertNil(clamped.error)
        let clampedResidency = try XCTUnwrap(clamped.accepted.first?.residency)
        XCTAssertEqual(clampedResidency.plan, Qwen4MemoryRung.layerDenseAndHead.rawValue)
        XCTAssertEqual(clampedResidency.heldExpertsPerLayer, 0)
        XCTAssertEqual(clamped.tokens, roomy.tokens)
    }

    // MARK: Disk session persistence (.qwen4session) and opt-in thinking switch

    /// Cold-restoring `.qwen4session` after `Qwen4HeldConversations.releaseAll()`
    /// and after switching to another chat produces bit-identical token IDs and
    /// logits SHA-256 vs in-memory continuation, feeding only continuation tokens.
    func testDiskSessionPersistenceRestoresAcrossColdRestartAndChatSwitch() async throws {
        let sessionDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-runner-session-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sessionDir) }

        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let secondInput = [17, 401, 9, 33]
        let decode: @Sendable ([Int]) -> String = { $0.map(String.init).joined(separator: " ") }
        let start = Qwen4ChatHistory.start(template: "off")
        let through1 = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let txStart = Qwen4ChatHistory.transcriptStart()
        let txThrough1 = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: txStart)

        // 1. In-memory baseline: Turn 1 -> Turn 2 with no release between them.
        Qwen4HeldConversations.releaseAll()
        let fileA = sessionDir.appendingPathComponent("chat-a.qwen4session")
        let ctxA1 = Qwen4ChatContext(
            conversationID: "chat-a", historyKeyBeforeUser: start, historyKeyThroughUser: through1,
            continuationTokenIDs: [], decodeAnswer: decode, reasoningEffort: .off,
            sessionFile: fileA, transcriptHistoryKeyBeforeUser: txStart,
            transcriptHistoryKeyThroughUser: txThrough1)
        let mem1 = await collect(try runner(ctxA1).start(request(prompt, maxNewTokens: 3)))
        XCTAssertNil(mem1.error)
        XCTAssertTrue(FileManager.default.fileExists(atPath: fileA.path))

        let ans1 = decode(mem1.tokens)
        let before2 = Qwen4ChatHistory.adding(role: "assistant", text: ans1, to: through1)
        let through2 = Qwen4ChatHistory.adding(role: "user", text: "turn 2", to: before2)
        let txBefore2 = Qwen4ChatHistory.adding(role: "assistant", text: ans1, to: txThrough1)
        let txThrough2 = Qwen4ChatHistory.adding(role: "user", text: "turn 2", to: txBefore2)
        let fullPrompt2 = prompt + mem1.tokens + [stops[0]] + secondInput

        let ctxA2Mem = Qwen4ChatContext(
            conversationID: "chat-a", historyKeyBeforeUser: before2,
            historyKeyThroughUser: through2, continuationTokenIDs: secondInput,
            decodeAnswer: decode, reasoningEffort: .off, sessionFile: nil,
            transcriptHistoryKeyBeforeUser: txBefore2, transcriptHistoryKeyThroughUser: txThrough2)
        let mem2 = await collect(try runner(ctxA2Mem).start(request(fullPrompt2, maxNewTokens: 3)))
        XCTAssertNil(mem2.error)
        let mem2Digest = try XCTUnwrap(mem2.summary?.logitsDigest?.hex)

        // 2. Cold restart: release all held RAM state, restore Chat A from disk.
        Qwen4HeldConversations.releaseAll()
        XCTAssertNil(Qwen4HeldConversations.heldConversationID)
        let ctxA2Cold = Qwen4ChatContext(
            conversationID: "chat-a", historyKeyBeforeUser: before2,
            historyKeyThroughUser: through2, continuationTokenIDs: secondInput,
            decodeAnswer: decode, reasoningEffort: .off, sessionFile: fileA,
            transcriptHistoryKeyBeforeUser: txBefore2, transcriptHistoryKeyThroughUser: txThrough2)
        let cold2 = await collect(try runner(ctxA2Cold).start(request(fullPrompt2, maxNewTokens: 3)))
        XCTAssertNil(cold2.error)
        XCTAssertEqual(cold2.tokens, mem2.tokens, "cold restore must produce identical token IDs")
        XCTAssertEqual(
            cold2.summary?.logitsDigest?.hex, mem2Digest,
            "cold restore must produce identical logits SHA-256")
        XCTAssertTrue(
            cold2.summary?.lines.contains(where: { $0.contains("continued from the saved session") })
                == true,
            "expected saved-session continuation line: \(cold2.summary?.lines ?? [])")

        // 3. Chat switch: run Chat B (evicting Chat A from RAM), then continue Chat A turn 3 from disk.
        let fileB = sessionDir.appendingPathComponent("chat-b.qwen4session")
        let ctxB1 = Qwen4ChatContext(
            conversationID: "chat-b", historyKeyBeforeUser: start, historyKeyThroughUser: through1,
            continuationTokenIDs: [], decodeAnswer: decode, reasoningEffort: .off,
            sessionFile: fileB)
        let turnB = await collect(try runner(ctxB1).start(request(prompt, maxNewTokens: 2)))
        XCTAssertNil(turnB.error)
        XCTAssertEqual(Qwen4HeldConversations.heldConversationID, "chat-b")
        XCTAssertTrue(FileManager.default.fileExists(atPath: fileB.path))

        let ans2 = decode(cold2.tokens)
        let before3 = Qwen4ChatHistory.adding(role: "assistant", text: ans2, to: through2)
        let through3 = Qwen4ChatHistory.adding(role: "user", text: "turn 3", to: before3)
        let thirdInput = [5, 11, 29]
        let ctxA3 = Qwen4ChatContext(
            conversationID: "chat-a", historyKeyBeforeUser: before3,
            historyKeyThroughUser: through3, continuationTokenIDs: thirdInput,
            decodeAnswer: decode, reasoningEffort: .off, sessionFile: fileA)
        let switchedBack = await collect(
            try runner(ctxA3).start(
                request(fullPrompt2 + cold2.tokens + [stops[0]] + thirdInput, maxNewTokens: 2)))
        XCTAssertNil(switchedBack.error)
        XCTAssertTrue(
            switchedBack.summary?.lines.contains(where: {
                $0.contains("continued from the saved session")
            }) == true)
    }

    /// A corrupted `.qwen4session` on disk is refused cleanly and falls back to
    /// full prefill without failing the turn.
    func testCorruptedSessionFileFallsBackCleanlyToFullPrefill() async throws {
        let sessionDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-runner-corrupt-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sessionDir) }

        let file = sessionDir.appendingPathComponent("corrupt.qwen4session")
        try Data("not-a-valid-session".utf8).write(to: file)
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let start = Qwen4ChatHistory.start(template: "off")
        let through1 = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let ctx = Qwen4ChatContext(
            conversationID: "corrupt-chat", historyKeyBeforeUser: start,
            historyKeyThroughUser: through1, continuationTokenIDs: [1, 2],
            decodeAnswer: { $0.map(String.init).joined(separator: " ") },
            reasoningEffort: .off, sessionFile: file)
        let outcome = await collect(try runner(ctx).start(request(prompt, maxNewTokens: 2)))
        XCTAssertNil(outcome.error)
        XCTAssertEqual(outcome.tokens.count, 2)
        XCTAssertTrue(
            outcome.summary?.lines.contains(where: { $0.contains("session: refused") }) == true)
        XCTAssertTrue(
            outcome.summary?.lines.contains(where: { $0.contains("prefilled from the conversation") })
                == true)
    }

    /// Cancelling between decode tokens writes a valid `.qwen4session` that a
    /// cold restart restores cleanly.
    func testCancelledTurnCheckpointsSessionToDisk() async throws {
        let sessionDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-runner-cancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sessionDir) }

        let file = sessionDir.appendingPathComponent("cancelled.qwen4session")
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let decode: @Sendable ([Int]) -> String = { $0.map(String.init).joined(separator: " ") }
        let start = Qwen4ChatHistory.start(template: "off")
        let through1 = Qwen4ChatHistory.adding(role: "user", text: "turn 1", to: start)
        let ctx1 = Qwen4ChatContext(
            conversationID: "cancel-chat", historyKeyBeforeUser: start,
            historyKeyThroughUser: through1, continuationTokenIDs: [],
            decodeAnswer: decode, reasoningEffort: .off, sessionFile: file)
        // The stop is asked for when the second id arrives; the worker thread
        // may have generated more by the time it sees it, and stops at the next step.
        let cancelled = await collect(
            try runner(ctx1).start(request(prompt, maxNewTokens: 64)), cancelAfterTokens: 2)
        XCTAssertTrue(cancelled.cancelled)
        XCTAssertGreaterThanOrEqual(cancelled.tokens.count, 2)
        XCTAssertLessThan(cancelled.tokens.count, 64)
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))

        // Cold restore of the cancelled turn's state.
        Qwen4HeldConversations.releaseAll()
        let before2 = Qwen4ChatHistory.adding(
            role: "assistant", text: decode(cancelled.tokens), to: through1)
        let through2 = Qwen4ChatHistory.adding(role: "user", text: "turn 2", to: before2)
        let secondInput = [9, 12, 15]
        let ctx2 = Qwen4ChatContext(
            conversationID: "cancel-chat", historyKeyBeforeUser: before2,
            historyKeyThroughUser: through2, continuationTokenIDs: secondInput,
            decodeAnswer: decode, reasoningEffort: .off, sessionFile: file)
        let resumed = await collect(
            try runner(ctx2).start(
                request(prompt + cancelled.tokens + [stops[0]] + secondInput, maxNewTokens: 2)))
        XCTAssertNil(resumed.error)
        XCTAssertTrue(
            resumed.summary?.lines.contains(where: { $0.contains("continued from the saved session") })
                == true)
    }

    /// Opt-in mid-chat thinking-level continuation is OFF by default (preserving
    /// exact position-0 re-prefill), continues across effort changes when opted
    /// in (injecting switch tokens only when effort changes), and never leaks a
    /// switched state back into default-off mode.
    func testThinkingSwitchContinuationDefaultOffAndOptIn() async throws {
        // Setting defaults to false and respects env & UserDefaults overrides.
        let suite = "qwen4-thinking-switch-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertFalse(Qwen4ThinkingSwitchSetting.defaultValue)
        XCTAssertFalse(Qwen4ThinkingSwitchSetting.isEnabled(in: defaults, environment: [:]))
        XCTAssertTrue(
            Qwen4ThinkingSwitchSetting.isEnabled(
                in: defaults,
                environment: [Qwen4ThinkingSwitchSetting.environmentKey: "1"]))
        defaults.set(true, forKey: Qwen4ThinkingSwitchSetting.defaultsKey)
        XCTAssertTrue(Qwen4ThinkingSwitchSetting.isEnabled(in: defaults, environment: [:]))
        XCTAssertFalse(
            Qwen4ThinkingSwitchSetting.isEnabled(
                in: defaults,
                environment: [Qwen4ThinkingSwitchSetting.environmentKey: "0"]))

        let sessionDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-runner-think-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sessionDir) }

        let file = sessionDir.appendingPathComponent("think.qwen4session")
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let decode: @Sendable ([Int]) -> String = { $0.map(String.init).joined(separator: " ") }
        let startOff = Qwen4ChatHistory.start(template: "off")
        let through1Off = Qwen4ChatHistory.adding(role: "user", text: "q1", to: startOff)
        let txStart = Qwen4ChatHistory.transcriptStart()
        let txThrough1 = Qwen4ChatHistory.adding(role: "user", text: "q1", to: txStart)

        // Turn 1 at `off`.
        let turn1 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "think-chat", historyKeyBeforeUser: startOff,
                    historyKeyThroughUser: through1Off, continuationTokenIDs: [],
                    decodeAnswer: decode, reasoningEffort: .off, sessionFile: file,
                    continuesAcrossThinkingSwitch: false,
                    transcriptHistoryKeyBeforeUser: txStart,
                    transcriptHistoryKeyThroughUser: txThrough1)
            ).start(request(prompt, maxNewTokens: 2)))
        XCTAssertNil(turn1.error)

        let ans1 = decode(turn1.tokens)
        let startHigh = Qwen4ChatHistory.start(template: "high")
        let through1High = Qwen4ChatHistory.adding(role: "user", text: "q1", to: startHigh)
        let before2High = Qwen4ChatHistory.adding(role: "assistant", text: ans1, to: through1High)
        let through2High = Qwen4ChatHistory.adding(role: "user", text: "q2", to: before2High)
        let txBefore2 = Qwen4ChatHistory.adding(role: "assistant", text: ans1, to: txThrough1)
        let txThrough2 = Qwen4ChatHistory.adding(role: "user", text: "q2", to: txBefore2)
        let plainCont = [10, 11]
        let switchCont = [20, 21, 22, 10, 11]
        let fullPrompt2 = prompt + turn1.tokens + [stops[0]] + plainCont

        // Default-off: switching off -> high MUST re-prefill from scratch.
        let defaultOffTurn2 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "think-chat", historyKeyBeforeUser: before2High,
                    historyKeyThroughUser: through2High, continuationTokenIDs: plainCont,
                    decodeAnswer: decode, reasoningEffort: .high, sessionFile: nil,
                    continuesAcrossThinkingSwitch: false,
                    transcriptHistoryKeyBeforeUser: txBefore2,
                    transcriptHistoryKeyThroughUser: txThrough2,
                    thinkingSwitchContinuationTokenIDs: switchCont)
            ).start(request(fullPrompt2, maxNewTokens: 2)))
        XCTAssertNil(defaultOffTurn2.error)
        XCTAssertTrue(
            defaultOffTurn2.summary?.lines.contains(where: {
                $0.contains("prefilled from the conversation")
            }) == true)

        // Opt-in ON (cold-restoring the `off` session from disk!): switching off -> high
        // continues the saved state and feeds `switchCont`.
        Qwen4HeldConversations.releaseAll()
        let optInTurn2 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "think-chat", historyKeyBeforeUser: before2High,
                    historyKeyThroughUser: through2High, continuationTokenIDs: plainCont,
                    decodeAnswer: decode, reasoningEffort: .high, sessionFile: file,
                    continuesAcrossThinkingSwitch: true,
                    transcriptHistoryKeyBeforeUser: txBefore2,
                    transcriptHistoryKeyThroughUser: txThrough2,
                    thinkingSwitchContinuationTokenIDs: switchCont)
            ).start(request(fullPrompt2, maxNewTokens: 2)))
        XCTAssertNil(optInTurn2.error)
        XCTAssertTrue(
            optInTurn2.summary?.lines.contains(where: {
                $0.contains("continued from the saved session")
            }) == true)
        XCTAssertTrue(
            optInTurn2.summary?.lines.contains(where: {
                $0.contains("thinking-switch: continued across off -> high")
            }) == true)

        // Turn 3 staying at `high` with opt-in ON continues WITHOUT re-injecting a switch turn.
        let ans2 = decode(optInTurn2.tokens)
        let before3High = Qwen4ChatHistory.adding(role: "assistant", text: ans2, to: through2High)
        let through3High = Qwen4ChatHistory.adding(role: "user", text: "q3", to: before3High)
        let txBefore3 = Qwen4ChatHistory.adding(role: "assistant", text: ans2, to: txThrough2)
        let txThrough3 = Qwen4ChatHistory.adding(role: "user", text: "q3", to: txBefore3)
        let optInTurn3 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "think-chat", historyKeyBeforeUser: before3High,
                    historyKeyThroughUser: through3High, continuationTokenIDs: plainCont,
                    decodeAnswer: decode, reasoningEffort: .high, sessionFile: file,
                    continuesAcrossThinkingSwitch: true,
                    transcriptHistoryKeyBeforeUser: txBefore3,
                    transcriptHistoryKeyThroughUser: txThrough3,
                    thinkingSwitchContinuationTokenIDs: switchCont)
            ).start(request(fullPrompt2 + optInTurn2.tokens + [stops[0]] + plainCont, maxNewTokens: 2)))
        XCTAssertNil(optInTurn3.error)
        XCTAssertTrue(
            optInTurn3.summary?.lines.contains(where: {
                $0.contains("continued from the held state")
            }) == true)
        XCTAssertFalse(
            optInTurn3.summary?.lines.contains(where: { $0.contains("thinking-switch:") }) == true,
            "same effort must not re-inject a system turn")

        // Turning opt-in OFF on Turn 4 must NOT reuse a switched-lineage state.
        let ans3 = decode(optInTurn3.tokens)
        let before4High = Qwen4ChatHistory.adding(role: "assistant", text: ans3, to: through3High)
        let through4High = Qwen4ChatHistory.adding(role: "user", text: "q4", to: before4High)
        let optOutTurn4 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "think-chat", historyKeyBeforeUser: before4High,
                    historyKeyThroughUser: through4High, continuationTokenIDs: plainCont,
                    decodeAnswer: decode, reasoningEffort: .high, sessionFile: file,
                    continuesAcrossThinkingSwitch: false)
            ).start(request(fullPrompt2, maxNewTokens: 2)))
        XCTAssertNil(optOutTurn4.error)
        XCTAssertTrue(
            optOutTurn4.summary?.lines.contains(where: {
                $0.contains("prefilled from the conversation")
            }) == true)
    }

    // MARK: Runtime KV cache quantization

    func testKVQuantModeDefaultAndExplicitWiring() {
        let defaultRunner = runner()
        XCTAssertEqual(defaultRunner.kvQuantMode, .bf16)
        XCTAssertNil(defaultRunner.policy.kvQuantMode)
        XCTAssertEqual(defaultRunner.policy.resolvedKVQuantMode, .bf16)

        let explicitBF16 = runner(kvQuantMode: .bf16)
        XCTAssertEqual(explicitBF16.kvQuantMode, .bf16)
        XCTAssertNil(explicitBF16.policy.kvQuantMode)

        let q8Runner = runner(kvQuantMode: .q8)
        XCTAssertEqual(q8Runner.kvQuantMode, .q8)
        XCTAssertEqual(q8Runner.policy.kvQuantMode, .q8)
        XCTAssertEqual(q8Runner.policy.resolvedKVQuantMode, .q8)

        let q4Runner = runner(kvQuantMode: .q4)
        XCTAssertEqual(q4Runner.kvQuantMode, .q4)
        XCTAssertEqual(q4Runner.policy.kvQuantMode, .q4)
        XCTAssertEqual(q4Runner.policy.resolvedKVQuantMode, .q4)

        let fromPolicy = runner(policy: policy.withKVQuantMode(.q8))
        XCTAssertEqual(fromPolicy.kvQuantMode, .q8)
        XCTAssertEqual(fromPolicy.policy.resolvedKVQuantMode, .q8)
    }

    /// Switching KV cache precision mid-chat cleanly drops an incompatible
    /// in-memory held `Qwen4ChatSession` (and refuses an incompatible disk
    /// `.qwen4session`), prefills cleanly in the new mode, and holds the new
    /// mode's session for subsequent turns.
    func testMidChatKVQuantModeSwitchDropsIncompatibleHeldSessionAndPrefillsCleanly() async throws {
        let prompt = try Qwen4ModelFixture.reference("a").prompt
        let decode: @Sendable ([Int]) -> String = { $0.map(String.init).joined(separator: " ") }
        let file = location.appendingPathComponent("kv-switch-chat.qwen4session")
        let start = Qwen4ChatHistory.start(template: "fixture")

        func freshExpected(promptIDs: [Int], maxNewTokens: Int, mode: Qwen4KVQuantMode) throws -> [Int] {
            var options = Qwen4ModelOptions()
            options.residency = .everything
            options.kvQuantMode = mode
            let model = try Qwen4Model(container: Qwen4Container(directory: container), options: options)
            let conversation = try Qwen4Conversation(
                model: model, passTokens: nil, stopTokenIDs: stops)
            return try conversation.respond(to: promptIDs, maxNewTokens: maxNewTokens).generatedTokenIDs
        }

        // Turn 1: default .bf16 holds session in RAM and saves .bf16 session file.
        let through1 = Qwen4ChatHistory.adding(role: "user", text: "q1", to: start)
        let turn1 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "kv-chat", historyKeyBeforeUser: start,
                    historyKeyThroughUser: through1, continuationTokenIDs: [],
                    decodeAnswer: decode, sessionFile: file)
            ).start(request(prompt, maxNewTokens: 2)))
        XCTAssertNil(turn1.error)
        let held1 = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertEqual(held1.model.options.kvQuantMode, .bf16)
        XCTAssertTrue(held1.session.matchesKVQuantMode(.bf16))
        XCTAssertFalse(held1.session.matchesKVQuantMode(.q8))

        // Turn 2: switch to .q8 mid-chat with matching history key and same session file.
        // Must drop the incompatible .bf16 held session, refuse the .bf16 disk session,
        // and prefill cleanly from scratch in .q8.
        let before2 = Qwen4ChatHistory.adding(role: "assistant", text: decode(turn1.tokens), to: through1)
        let through2 = Qwen4ChatHistory.adding(role: "user", text: "q2", to: before2)
        let prompt2 = prompt + turn1.tokens + [17, 401, 9]
        let turn2 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "kv-chat", historyKeyBeforeUser: before2,
                    historyKeyThroughUser: through2, continuationTokenIDs: [17, 401, 9],
                    decodeAnswer: decode, sessionFile: file),
                kvQuantMode: .q8
            ).start(request(prompt2, maxNewTokens: 2)))
        XCTAssertNil(turn2.error)
        let lines2 = try XCTUnwrap(turn2.summary?.lines)
        XCTAssertTrue(
            lines2.contains { $0.contains("kv cache mode (bf16) differs from q8") }, "\(lines2)")
        XCTAssertTrue(
            lines2.contains { $0.contains("prefilled from the conversation") && $0.contains("kv q8") },
            "\(lines2)")
        XCTAssertEqual(
            turn2.tokens, try freshExpected(promptIDs: prompt2, maxNewTokens: 2, mode: .q8))
        let held2 = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertEqual(held2.model.options.kvQuantMode, .q8)
        XCTAssertTrue(held2.session.matchesKVQuantMode(.q8))

        // Turn 3: stay in .q8 -> continues the held .q8 session.
        let before3 = Qwen4ChatHistory.adding(role: "assistant", text: decode(turn2.tokens), to: through2)
        let through3 = Qwen4ChatHistory.adding(role: "user", text: "q3", to: before3)
        let prompt3 = prompt2 + turn2.tokens + [23, 55]
        let turn3 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "kv-chat", historyKeyBeforeUser: before3,
                    historyKeyThroughUser: through3, continuationTokenIDs: [23, 55],
                    decodeAnswer: decode, sessionFile: file),
                kvQuantMode: .q8
            ).start(request(prompt3, maxNewTokens: 2)))
        XCTAssertNil(turn3.error)
        let lines3 = try XCTUnwrap(turn3.summary?.lines)
        XCTAssertTrue(
            lines3.contains { $0.contains("continued from the held state") && $0.contains("kv q8") },
            "\(lines3)")

        // Turn 4: switch .q8 -> .q4 -> drops held .q8 session and prefills cleanly in .q4.
        let before4 = Qwen4ChatHistory.adding(role: "assistant", text: decode(turn3.tokens), to: through3)
        let through4 = Qwen4ChatHistory.adding(role: "user", text: "q4", to: before4)
        let prompt4 = prompt3 + turn3.tokens + [31, 77]
        let turn4 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "kv-chat", historyKeyBeforeUser: before4,
                    historyKeyThroughUser: through4, continuationTokenIDs: [31, 77],
                    decodeAnswer: decode, sessionFile: file),
                kvQuantMode: .q4
            ).start(request(prompt4, maxNewTokens: 2)))
        XCTAssertNil(turn4.error)
        let lines4 = try XCTUnwrap(turn4.summary?.lines)
        XCTAssertTrue(
            lines4.contains { $0.contains("kv cache mode (q8) differs from q4") }, "\(lines4)")
        XCTAssertTrue(
            lines4.contains { $0.contains("prefilled from the conversation") && $0.contains("kv q4") },
            "\(lines4)")
        XCTAssertEqual(
            turn4.tokens, try freshExpected(promptIDs: prompt4, maxNewTokens: 2, mode: .q4))
        let held4 = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertEqual(held4.model.options.kvQuantMode, .q4)
        XCTAssertTrue(held4.session.matchesKVQuantMode(.q4))

        // Turn 5: switch .q4 -> .bf16 -> drops held .q4 session and prefills cleanly in .bf16.
        let before5 = Qwen4ChatHistory.adding(role: "assistant", text: decode(turn4.tokens), to: through4)
        let through5 = Qwen4ChatHistory.adding(role: "user", text: "q5", to: before5)
        let prompt5 = prompt4 + turn4.tokens + [41, 88]
        let turn5 = await collect(
            try runner(
                Qwen4ChatContext(
                    conversationID: "kv-chat", historyKeyBeforeUser: before5,
                    historyKeyThroughUser: through5, continuationTokenIDs: [41, 88],
                    decodeAnswer: decode, sessionFile: file),
                kvQuantMode: .bf16
            ).start(request(prompt5, maxNewTokens: 2)))
        XCTAssertNil(turn5.error)
        let lines5 = try XCTUnwrap(turn5.summary?.lines)
        XCTAssertTrue(
            lines5.contains { $0.contains("kv cache mode (q4) differs from bf16") }, "\(lines5)")
        XCTAssertTrue(
            lines5.contains { $0.contains("prefilled from the conversation") && !$0.contains("kv ") },
            "\(lines5)")
        XCTAssertEqual(
            turn5.tokens, try freshExpected(promptIDs: prompt5, maxNewTokens: 2, mode: .bf16))
        let held5 = try XCTUnwrap(Qwen4HeldConversations.heldForInspection)
        XCTAssertEqual(held5.model.options.kvQuantMode, .bf16)
        XCTAssertTrue(held5.session.matchesKVQuantMode(.bf16))
    }
}

/// A new chat's entry is taken once the footprint has stopped falling:
/// right after a release it still counts GPU memory that leaves within a
/// tenth of a second.
final class Qwen4EntryFootprintTests: XCTestCase {
    /// `values` sampled one a step of a clock that `sleep` moves.
    private func settle(_ values: [UInt64]) -> (bytes: UInt64, seconds: Double)? {
        var clock = 0.0
        var index = 0
        let result = Qwen4EntryFootprint.settled(
            sample: {
                let value = values[min(index, values.count - 1)]
                index += 1
                return ProcessFootprint(
                    footprintBytes: value, peakFootprintBytes: value, availableBytes: nil)
            },
            now: { clock }, sleep: { clock += $0 })
        return result.map { ($0.footprint.footprintBytes, $0.seconds) }
    }

    func testAFallAfterAPauseIsWaitedFor() throws {
        // 553 MB for 60 ms, then 159 MB: the M1 Max's release, read at once.
        let values = [UInt64](repeating: 553 << 20, count: 6) + [159 << 20]
        let settled = try XCTUnwrap(settle(values))
        XCTAssertEqual(settled.bytes, 159 << 20)
        XCTAssertEqual(settled.seconds, 0.06 + Qwen4EntryFootprint.quietSeconds, accuracy: 0.011)
    }

    func testAQuietProcessWaitsOnlyTheQuietTime() throws {
        let settled = try XCTUnwrap(settle([60 << 20]))
        XCTAssertEqual(settled.bytes, 60 << 20)
        XCTAssertEqual(settled.seconds, Qwen4EntryFootprint.quietSeconds, accuracy: 0.011)
    }

    func testAFootprintThatKeepsFallingIsTakenAtTheLimit() throws {
        let values = (0..<1000).map { UInt64(2000 - $0) << 20 }
        let settled = try XCTUnwrap(settle(values))
        XCTAssertEqual(settled.seconds, Qwen4EntryFootprint.limitSeconds, accuracy: 0.011)
        XCTAssertLessThan(settled.bytes, 2000 << 20)
    }

    func testARiseIsNotTakenAndNoiseIsNotAFall() throws {
        // A sample that rises is not the entry; one 0.5 MB lower is noise.
        let values: [UInt64] = [100 << 20, 120 << 20, (100 << 20) - (1 << 19)]
        let settled = try XCTUnwrap(settle(values))
        XCTAssertEqual(settled.bytes, (100 << 20) - (1 << 19))
        XCTAssertEqual(settled.seconds, Qwen4EntryFootprint.quietSeconds, accuracy: 0.011)
    }
}

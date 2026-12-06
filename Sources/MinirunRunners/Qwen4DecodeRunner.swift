import Foundation
import MLX
import MinirunKit
import ModelAdapters
import StorageCore

/// What a chat tells a Qwen4 run about the conversation it answers, beside
/// the request's prompt ids.
///
/// The request carries the whole conversation rendered from scratch, which is
/// what a run with no state feeds. A run that finds this conversation's state
/// held from its previous turn feeds only ``continuationTokenIDs`` (the
/// newline after `<|im_end|>`, the new user turn and the generation prompt,
/// `Qwen4ChatEncoding.continuation`), after the previous answer's last id and,
/// when that answer did not close itself, `<|im_end|>`: ADR 0023's continued
/// form, which never re-encodes an answer and is the canonical one. It may do
/// so only when the history the state consumed is the history this turn
/// continues, which the two keys state (``Qwen4ChatHistory``).
public struct Qwen4ChatContext: Sendable {
    /// The conversation's own identity; a held state is never offered to
    /// another conversation.
    public let conversationID: String
    /// ``Qwen4ChatHistory`` over every message before the new user message.
    public let historyKeyBeforeUser: String
    /// The same, with the new user message.
    public let historyKeyThroughUser: String
    /// The ids a continued turn feeds after the closing of the previous answer.
    public let continuationTokenIDs: [Int]
    /// The text the chat will record for an answer of these ids: what the
    /// held state's history key is computed over.
    public let decodeAnswer: @Sendable ([Int]) -> String

    public init(
        conversationID: String, historyKeyBeforeUser: String, historyKeyThroughUser: String,
        continuationTokenIDs: [Int], decodeAnswer: @escaping @Sendable ([Int]) -> String
    ) {
        self.conversationID = conversationID
        self.historyKeyBeforeUser = historyKeyBeforeUser
        self.historyKeyThroughUser = historyKeyThroughUser
        self.continuationTokenIDs = continuationTokenIDs
        self.decodeAnswer = decodeAnswer
    }
}

/// A chain digest over a conversation's messages: what a held state stands
/// for, compared by value and never interpreted.
public enum Qwen4ChatHistory {
    /// The empty conversation under one chat template setting.
    public static func start(template: String) -> String {
        FileDigestComputer.sha256(of: Data("minirun-qwen4-chat-v1\u{0}\(template)".utf8))
    }

    /// `key` followed by one message.
    public static func adding(role: String, text: String, to key: String) -> String {
        var data = Data(key.utf8)
        data.append(0)
        data.append(Data(role.utf8))
        data.append(0)
        data.append(Data(text.utf8))
        return FileDigestComputer.sha256(of: data)
    }
}

/// The one Qwen4 conversation whose model and state this process keeps
/// between turns.
///
/// A conversation's state is what lets a turn continue rather than prefill
/// the whole transcript again (ADR 0023), and the model at its rung is what a
/// turn would otherwise read again from storage before its first token. Both
/// are held for the most recent conversation only, and only while nothing
/// else needs the memory they hold: a turn of another conversation or another
/// model releases them (``releaseAll()``, ``release(except:)``), as does the
/// conversation's deletion. A process that ends loses them; the next turn
/// then prefills the whole conversation, in its plan's passes, from its text.
public enum Qwen4HeldConversations {
    final class Held {
        let conversationID: String
        let artifactKey: String
        let container: Qwen4Container
        var model: Qwen4Model
        var rung: Qwen4MemoryRung
        let session: Qwen4ChatSession
        var historyKey: String
        /// The process footprint before the model was opened: the floor
        /// every turn's budget is measured from.
        let entryFootprintBytes: UInt64

        init(
            conversationID: String, artifactKey: String, container: Qwen4Container,
            model: Qwen4Model, rung: Qwen4MemoryRung, session: Qwen4ChatSession,
            historyKey: String, entryFootprintBytes: UInt64
        ) {
            self.conversationID = conversationID
            self.artifactKey = artifactKey
            self.container = container
            self.model = model
            self.rung = rung
            self.session = session
            self.historyKey = historyKey
            self.entryFootprintBytes = entryFootprintBytes
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var held: Held?

    /// Take the held conversation for a run, if it is this conversation's over
    /// this artifact; anything else held is released.
    static func take(conversationID: String, artifactKey: String) -> Held? {
        lock.lock()
        let current = held
        held = nil
        lock.unlock()
        guard let current else { return nil }
        guard current.conversationID == conversationID, current.artifactKey == artifactKey else {
            // Released before this run measures the floor it starts from.
            _ = consume current
            MLX.Memory.clearCache()
            return nil
        }
        return current
    }

    static func hold(_ conversation: Held) {
        lock.lock()
        held = conversation
        lock.unlock()
    }

    /// The conversation held now, if any.
    public static var heldConversationID: String? {
        lock.withLock { held?.conversationID }
    }

    /// Release whatever is held.
    public static func releaseAll() {
        release(except: nil)
    }

    /// Release what is held unless it is `conversationID`'s.
    public static func release(except conversationID: String?) {
        lock.lock()
        let dropped: Bool
        if let current = held, current.conversationID != conversationID {
            held = nil
            dropped = true
        } else {
            dropped = false
        }
        lock.unlock()
        if dropped { MLX.Memory.clearCache() }
    }
}

/// What protects a Qwen4 run's budget while it runs.
///
/// The plan is checked before anything is opened: the rung is the highest
/// whose plan at the whole conversation fits the budget, and nothing runs
/// when none does. While it runs, this samples the process footprint at every
/// seam the runner controls, before each prefill pass and each decode step,
/// and stops the run when what it has added above its floor (the footprint
/// before the conversation's model was opened) stands above the budget. The
/// sample also folds in the kernel's lifetime peak when that rose during the
/// run, so a peak inside a pass is seen at the next seam. Inside one pass
/// nothing checks: a pass may cross the budget by whatever it allocates
/// beyond its priced transient before the next seam sees it.
final class Qwen4BudgetSentry: @unchecked Sendable {
    private let lock = NSLock()
    private let lifetimeBaseline: UInt64?
    let floorBytes: UInt64
    let declaredBudgetBytes: UInt64
    private var absoluteBytes: UInt64 = 0
    private var sampleCount: UInt64 = 0
    private var worstOvershootBytes: UInt64 = 0

    init(declaredBudgetBytes: UInt64, floorBytes: UInt64) {
        self.declaredBudgetBytes = declaredBudgetBytes
        self.floorBytes = floorBytes
        self.lifetimeBaseline = ProcessFootprint.current()?.peakFootprintBytes
    }

    var samples: UInt64 { lock.withLock { sampleCount } }
    var worstOvershoot: UInt64 { lock.withLock { worstOvershootBytes } }
    var addedBytes: UInt64 {
        lock.withLock { absoluteBytes > floorBytes ? absoluteBytes - floorBytes : 0 }
    }

    @discardableResult
    func observe(current: UInt64, lifetime: UInt64) -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        sampleCount &+= 1
        absoluteBytes = max(absoluteBytes, current)
        if let lifetimeBaseline, lifetime > lifetimeBaseline {
            absoluteBytes = max(absoluteBytes, lifetime)
        }
        let added = absoluteBytes > floorBytes ? absoluteBytes - floorBytes : 0
        if added > declaredBudgetBytes {
            worstOvershootBytes = max(worstOvershootBytes, added - declaredBudgetBytes)
        }
        return added
    }

    /// Sample, and refuse a run that has added more than its budget.
    func check() throws {
        guard let footprint = ProcessFootprint.current() else { return }
        let added = observe(
            current: footprint.footprintBytes, lifetime: footprint.peakFootprintBytes)
        if added > declaredBudgetBytes {
            throw RunError.budgetExceeded(peakBytes: added, declaredBytes: declaredBudgetBytes)
        }
    }
}

/// Qwen4-35B-A3B (artifact A) decoded from one completely verified Minirun
/// container, for a chat.
///
/// The shape is ``DeepSeekV41DecodeRunner``'s: capabilities, a refusal before
/// a byte is read, the rooted authority on every open, a run on its own thread
/// that streams each id as it is generated and stops between two steps when
/// asked. What is Qwen4's:
///
/// - **The budget picks the rung.** ``Qwen4DialLadder/choice(budgetBytes:positions:)``
///   at the whole conversation the turn reaches; the dial draws the same
///   answer. No pin plan travels in the request.
/// - **The plan is the limit.** The plan prices the context and the prefill
///   pass at that rung; a conversation no rung holds is refused with the
///   budget that would hold it. The reply limit comes from the same plan
///   (``Qwen4DialLadder/replyCeiling(budgetBytes:promptTokens:)``).
/// - **A conversation continues.** With a ``Qwen4ChatContext`` a turn
///   continues the state its conversation's previous turn left, when that is
///   held (``Qwen4HeldConversations``); otherwise it prefills the whole
///   conversation from the request's ids and holds the state it leaves.
/// - **No MTP.** There is no drafter; the runner states no control for one.
public struct Qwen4DecodeRunner: RunnerFacade {
    /// The model's own position limit (`max_position_embeddings`), checked
    /// against the opened configuration.
    public static let modelPositionLimit = 1_048_576
    /// What a new chat asks for until the operator changes it. Not a limit:
    /// the field offers what the chat's budget holds.
    public static let defaultNewTokens = 4_096

    public let chat: Qwen4ChatContext?
    /// The most of a plan's pinned weights this device's GPU keeps resident;
    /// nil when it states none.
    public let residencyCeilingBytes: UInt64?
    let policy: Qwen4MemoryPolicy
    /// The source a container must repack: artifact A in the product.
    let source: Qwen4ContainerSource
    /// The publication a run's verification evidence must name: the pinned
    /// one in the product; a runner suite's fixture states its own.
    let publication: HuggingFaceRepoRef
    /// The ids a turn ends at, `<|im_end|>` first: the tokenizer's in the
    /// product; a fixture of a smaller vocabulary states its own.
    let stopTokenIDs: [Int]

    public init(
        chat: Qwen4ChatContext? = nil,
        residencyCeilingBytes: UInt64? = GPUResidencyLimits.current().residencyCeilingBytes,
        policy: Qwen4MemoryPolicy = .current, source: Qwen4ContainerSource = .artifactA,
        publication: HuggingFaceRepoRef = Qwen4ProductArtifact.pinnedPublication,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs
    ) {
        self.chat = chat
        self.residencyCeilingBytes = residencyCeilingBytes
        self.policy = policy
        self.source = source
        self.publication = publication
        self.stopTokenIDs = stopTokenIDs
    }

    public var capabilities: RunnerCapabilities {
        RunnerCapabilities(
            model: .qwen4_35BA3B,
            layout: .qwen4Container,
            supportedKnobs: [],
            // The stated terms no plan goes below; the plan of the run's own
            // conversation refuses the rest by name, with its shortfall.
            minimumBudgetBytes: policy.transientExecutionBytes + policy.mlxCacheBytes,
            maximumNewTokens: Self.modelPositionLimit - 1,
            defaultNewTokens: Self.defaultNewTokens,
            acceptsTextPrompts: false,
            requiresMLX: true,
            tokenEventGranularity: .perToken)
    }

    public func validate(_ request: RunRequest) throws {
        #if !arch(arm64)
            throw RunError.runnerUnavailable(
                .qwen4_35BA3B, reason: "the MLX Qwen4 runtime requires Apple silicon")
        #else
            try validateCommon(request)
            if request.artifact.scope?.isReleased == true {
                throw RunError.scopeRefused(path: request.artifact.root.path)
            }
            guard let authority = request.artifact.runtimeAuthority else {
                throw RunError.artifactNotReady(
                    "Qwen4 requires complete verification and a rooted runtime authority")
            }
            guard authority.rootURL.standardizedFileURL.path
                == request.artifact.root.standardizedFileURL.path
            else {
                throw RunError.artifactNotReady(
                    "the rooted runtime authority does not name the requested Qwen4 artifact")
            }
            try Qwen4ProductArtifact.validateExecutionEvidence(
                authority, source: source, publication: publication)
            try authority.validateCurrentBinding()
        #endif
    }

    public func start(_ request: RunRequest) throws -> RunSession {
        try validate(request)
        let handle = RunHandleID()
        let latch = RunCancellationLatch()
        let (events, continuation) = AsyncThrowingStream<RunEvent, Error>.makeStream()
        let engine = Qwen4RunEngine(
            request: request, handle: handle, chat: chat, policy: policy, source: source,
            publication: publication, stopTokenIDs: stopTokenIDs, residencyCeilingBytes: residencyCeilingBytes, latch: latch,
            continuation: continuation)
        continuation.onTermination = { _ in latch.cancel() }
        let thread = Thread { engine.run() }
        thread.name = "minirun.qwen4-decode"
        thread.qualityOfService = .userInitiated
        thread.stackSize = 8 << 20
        thread.start()
        return RunSession(handle: handle, events: events, cancel: { latch.cancel() })
    }
}

/// One Qwen4 run on its own thread.
final class Qwen4RunEngine: @unchecked Sendable {
    let request: RunRequest
    let handle: RunHandleID
    let chat: Qwen4ChatContext?
    let policy: Qwen4MemoryPolicy
    let source: Qwen4ContainerSource
    let publication: HuggingFaceRepoRef
    let stopTokenIDs: [Int]
    let residencyCeilingBytes: UInt64?
    let latch: RunCancellationLatch
    let continuation: AsyncThrowingStream<RunEvent, Error>.Continuation

    private let started = MonotonicClock.now()
    private let startedAt = Date()
    private var generated = [Int]()
    private var prefillSeconds: Double?
    private var decodeSeconds = 0.0
    private var sentry: Qwen4BudgetSentry?
    private var reads: (() -> ByteAccounting)?
    private var prefillBytes: ByteAccounting?
    private var thermalTrail = [ThermalTransition]()
    private var lines = [String]()

    init(
        request: RunRequest, handle: RunHandleID, chat: Qwen4ChatContext?,
        policy: Qwen4MemoryPolicy, source: Qwen4ContainerSource,
        publication: HuggingFaceRepoRef, stopTokenIDs: [Int],
        residencyCeilingBytes: UInt64?, latch: RunCancellationLatch,
        continuation: AsyncThrowingStream<RunEvent, Error>.Continuation
    ) {
        self.request = request
        self.handle = handle
        self.chat = chat
        self.policy = policy
        self.source = source
        self.publication = publication
        self.stopTokenIDs = stopTokenIDs
        self.residencyCeilingBytes = residencyCeilingBytes
        self.latch = latch
        self.continuation = continuation
    }

    struct Cancelled: Error {}

    private var elapsed: Double { MonotonicClock.seconds(since: started) }

    func run() {
        var held: Qwen4HeldConversations.Held?
        do {
            held = try runTurn()
            if let held { Qwen4HeldConversations.hold(held) }
            continuation.yield(.finished(summary(cancelled: false)))
            continuation.finish()
        } catch let stopped as Qwen4ChatSession.Stopped where stopped.underlying is Cancelled {
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch is Cancelled {
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch let stopped as Qwen4ChatSession.Stopped {
            continuation.finish(throwing: Self.runError(stopped.underlying))
        } catch {
            continuation.finish(throwing: Self.runError(error))
        }
        request.artifact.scope?.release()
    }

    /// The knobs the run took, with what the model streams by (`schedule`,
    /// the model's own) stated in RunKnobs' own fields, so the App's run
    /// record says how the run read: the bytes the read-ahead may hold
    /// (`readAheadReserveBytes`, 0 for none) and the head rows evaluated
    /// together (`logitChunkRows`: the window's tiles times a tile's 512
    /// rows; absent when the head is pinned). `deterministicReadAheadLayers`
    /// stays the request's: the App reads it as K3's and V4.1's depth in
    /// layers, which this read-ahead is not.
    static func effectiveKnobs(
        _ requested: RunKnobs, plan: Qwen4MemoryPlan, schedule: Qwen4StreamSchedule,
        headTileRows: Int
    ) -> RunKnobs {
        var knobs = requested
        knobs.readAheadReserveBytes = schedule.readAheadBytes
        knobs.logitChunkRows =
            plan.headWindowTiles > 0 ? schedule.headWindowTiles * headTileRows : nil
        return knobs
    }

    /// The run log's line for the streamed weights: the model's schedule,
    /// with the plan's depth in steps.
    static func streamLine(_ plan: Qwen4MemoryPlan, schedule: Qwen4StreamSchedule) -> String {
        guard plan.streamCycleBytes > 0 else {
            return "streams: no dense weights and no head tiles; both are resident"
        }
        return "streams: head windows of \(schedule.headWindowTiles) tiles, read-ahead "
            + (schedule.readAheadBytes == 0
                ? "none"
                : "\(plan.readAheadDepth) steps, \(schedule.readAheadBytes) B held")
    }

    static func runError(_ error: Error) -> Error {
        if error is RunError { return error }
        return RunError.underlying(String(describing: error))
    }

    private func checkCancelled() throws {
        if latch.isCancelled { throw Cancelled() }
    }

    private func phase(
        _ name: String, stage: RunGenerationStage, fraction: Double? = nil, detail: String = "",
        promptPass: RunPromptPassProgress? = nil
    ) {
        continuation.yield(
            .phase(
                RunPhase(
                    name: name, generationStage: stage, fraction: fraction, detail: detail,
                    promptPass: promptPass)))
    }

    /// The turn. Returns what to hold for the conversation's next turn.
    private func runTurn() throws -> Qwen4HeldConversations.Held? {
        guard case .tokenIDs(let promptIDs) = request.prompt, !promptIDs.isEmpty else {
            throw RunError.promptNotSupported(reason: "Qwen4 takes token ids")
        }
        guard let authority = request.artifact.runtimeAuthority else {
            throw RunError.artifactNotReady("Qwen4 requires a rooted runtime authority")
        }
        let artifactKey = Qwen4ProductArtifact.artifactKey(authority)
        phase("preparing", stage: .preparing, detail: "opening the container")
        try checkCancelled()

        // What this conversation left, if it is held: its state continues
        // when its history is the history this turn follows.
        var held = chat.flatMap {
            Qwen4HeldConversations.take(conversationID: $0.conversationID, artifactKey: artifactKey)
        }
        if let current = held, let chat,
            !(current.historyKey == chat.historyKeyBeforeUser && current.session.isUsable
                && !chat.continuationTokenIDs.isEmpty)
        {
            lines.append("the held state does not continue this history; it is prefilled again")
            held = nil
            MLX.Memory.clearCache()
        }
        let entryFootprint = held?.entryFootprintBytes
            ?? ProcessFootprint.current()?.footprintBytes ?? 0
        let container = try held?.container
            ?? Qwen4ProductArtifact.openContainer(
                authority, source: source, publication: publication)
        let ladder = try Qwen4DialLadder(
            container: container, policy: policy, residencyCeilingBytes: residencyCeilingBytes)

        // The turn's input and the positions the conversation reaches.
        let continued = held != nil
        let input = continued ? (chat?.continuationTokenIDs ?? []) : promptIDs
        let positions: Int
        let block: Int
        if let held {
            positions = held.session.positions(
                afterTurnOf: input, maxNewTokens: request.maximumNewTokens)
            block = held.session.fedTokenIDs(for: input).count
        } else {
            positions = promptIDs.count + request.maximumNewTokens - 1
            block = promptIDs.count
        }
        let budget = request.memoryBudgetBytes
        guard
            let plan = ladder.choice(
                budgetBytes: budget, positions: positions, blockTokens: block)
        else {
            // Refused before anything changed: the held state stays for a
            // budget that holds this turn.
            if let held { Qwen4HeldConversations.hold(held) }
            let floor = ladder.plan(.floor, positions: positions)
            if positions > container.config.maximumPositionCount {
                throw RunError.promptNotSupported(
                    reason: "this conversation would reach \(positions) positions; Qwen4 holds "
                        + "\(container.config.maximumPositionCount)")
            }
            throw RunError.budgetBelowMinimum(
                declared: budget, minimum: floor.requiredBytes, model: .qwen4_35BA3B)
        }
        lines.append(
            "plan: \(plan.rung.rawValue), \(plan.contextPositions) positions, passes of "
                + "\(plan.passTokens), requires \(plan.requiredBytes) B of \(budget) B; "
                + (continued ? "continued from the held state" : "prefilled from the conversation"))
        continuation.yield(.log(lines.last!))
        try checkCancelled()

        // The model at the plan's rung: the held one when it is at that rung.
        MLX.Memory.cacheLimit = Int(clamping: plan.mlxCacheBytes)
        let model: Qwen4Model
        let heldSession = held?.session
        if let current = held, current.rung == plan.rung {
            model = current.model
            // The same rung at a new context can leave the plan another
            // remainder, so another window and read-ahead: the held model
            // takes this turn's, without reading its pinned weights again.
            if model.streamSchedule != plan.streamSchedule {
                try model.setStreamSchedule(plan.streamSchedule)
            }
        } else {
            // Another rung: the held weights go before the new ones are read,
            // so the two are never resident together.
            if held != nil {
                held = nil
                MLX.Memory.clearCache()
            }
            phase("preparing", stage: .preparing, detail: "loading \(plan.rung.rawValue)")
            guard let residency = plan.rung.residency else {
                throw RunError.pinPlanUnitUnsupported(plan.rung.rawValue)
            }
            var options = Qwen4ModelOptions()
            options.residency = residency
            options.expertPoolSlots = plan.expertPoolSlots > 0 ? plan.expertPoolSlots : nil
            // ADR 0013: complete verification hashed every one of these bytes
            // and the rooted authority rechecks each file's identity on open,
            // so a tile is not hashed again on every read.
            options.verifiesTileDigests = false
            // The plan prices the head window and the read-ahead it states;
            // the model reads by them (design section 18).
            options.streamSchedule = plan.streamSchedule
            model = try Qwen4Model(container: container, options: options)
        }
        lines.append(Self.streamLine(plan, schedule: model.streamSchedule))
        continuation.yield(.log(lines.last!))
        continuation.yield(
            .accepted(
                RunAcceptance(
                    handle: handle, model: .qwen4_35BA3B,
                    declaredBudgetBytes: request.memoryBudgetBytes,
                    effectiveKnobs: Self.effectiveKnobs(
                        request.knobs, plan: plan, schedule: model.streamSchedule,
                        headTileRows: container.headLayout.geometry.rows),
                    artifactRoot: request.artifact.root.path, startedAt: startedAt)))
        let session = try heldSession
            ?? Qwen4ChatSession(model: model, stopTokenIDs: stopTokenIDs)
        let sentry = Qwen4BudgetSentry(declaredBudgetBytes: budget, floorBytes: entryFootprint)
        self.sentry = sentry
        let counters = container.reads
        let experts = model.experts.readAccounting
        let readsAtStart = counters.snapshot
        let expertsAtStart = experts.snapshot.expertBytesRead
        reads = {
            let dense = counters.snapshot.since(readsAtStart).totalBytes
            let routed = experts.snapshot.expertBytesRead - expertsAtStart
            return ByteAccounting(
                totalBytesRead: dense + routed, deterministicBytesRead: dense,
                expertBytesRead: routed)
        }
        try sentry.check()

        // The turn. Each prompt pass is published as `RunPhase.promptPass`,
        // which the App reads as its one sentence for a message being read in
        // ("Reading your message, part 1 of 2" for a later turn's block and
        // its last id).
        let passCount = Qwen4ChatSession.passes(
            of: session.fedTokenIDs(for: input).count, passTokens: plan.passTokens,
            lastTokenAlone: session.turnCount > 0
        ).count
        phase(
            "prefill", stage: .prefill, fraction: 0, detail: "pass 1 of \(passCount)",
            promptPass: RunPromptPassProgress(pass: 1, of: passCount))
        let decode = chat?.decodeAnswer
        var turnStarted = MonotonicClock.now()
        let observer = Qwen4ChatSession.Observer(
            checkpoint: { [self] in
                try checkCancelled()
                try sentry.check()
            },
            prefillPass: { [self] done, total in
                guard done < total else { return }
                phase(
                    "prefill", stage: .prefill, fraction: Double(done) / Double(max(1, total)),
                    detail: "pass \(done + 1) of \(total)",
                    promptPass: RunPromptPassProgress(pass: done + 1, of: total))
            },
            token: { [self] index, tokenID, _ in
                let now = MonotonicClock.now()
                let seconds = MonotonicClock.seconds(since: turnStarted)
                turnStarted = now
                generated.append(tokenID)
                if index == 0 {
                    prefillSeconds = seconds
                    prefillBytes = reads?()
                } else {
                    decodeSeconds += seconds
                }
                continuation.yield(
                    .token(
                        TokenEvent(
                            index: index, tokenID: tokenID, text: nil,
                            secondsSincePreviousToken: seconds, isPrefillToken: index == 0)))
                continuation.yield(.telemetry(telemetry(phase: index == 0 ? "prefill" : "decode")))
                if index == 0 {
                    phase("decode", stage: .decode, detail: "token 1")
                }
            })
        let turn: Qwen4ChatSession.Turn
        do {
            turn = try session.respond(
                model: model, to: input, maxNewTokens: request.maximumNewTokens,
                passTokens: plan.passTokens, observer: observer)
        } catch let stopped as Qwen4ChatSession.Stopped {
            // Stopped between two steps the state is whole, and the chat will
            // record what was generated; keep it for the next turn.
            if stopped.underlying is Cancelled, session.isUsable, let chat, let decode {
                Qwen4HeldConversations.hold(
                    Qwen4HeldConversations.Held(
                        conversationID: chat.conversationID, artifactKey: artifactKey,
                        container: container, model: model, rung: plan.rung, session: session,
                        historyKey: Qwen4ChatHistory.adding(
                            role: "assistant", text: decode(stopped.generatedTokenIDs),
                            to: chat.historyKeyThroughUser),
                        entryFootprintBytes: entryFootprint))
            }
            throw stopped
        }
        lines.append(
            "turn \(turn.index + 1): fed \(turn.fedTokenIDs.count) ids in passes \(turn.passes), "
                + "generated \(turn.generatedTokenIDs.count) (\(turn.finishReason)), positions "
                + "\(turn.startPosition) to \(turn.endPosition)")
        guard let chat, let decode else { return nil }
        return Qwen4HeldConversations.Held(
            conversationID: chat.conversationID, artifactKey: artifactKey, container: container,
            model: model, rung: plan.rung, session: session,
            historyKey: Qwen4ChatHistory.adding(
                role: "assistant", text: decode(turn.generatedTokenIDs),
                to: chat.historyKeyThroughUser),
            entryFootprintBytes: entryFootprint)
    }

    private func telemetry(phase: String) -> RunTelemetry {
        let footprint = ProcessFootprint.current()
        let usage = MemoryUsage.current()
        let accounting =
            reads?() ?? ByteAccounting(
                totalBytesRead: 0, deterministicBytesRead: 0, expertBytesRead: 0)
        let decodeTokens = max(0, generated.count - 1)
        let decodeAccounting = prefillBytes.flatMap { accounting.subtracting($0) }
        let elapsed = self.elapsed
        if let sentry, let footprint {
            sentry.observe(
                current: footprint.footprintBytes, lifetime: footprint.peakFootprintBytes)
        }
        let thermal = ThermalStateName(name: ThermalState.currentName)
        if thermalTrail.last?.state != thermal {
            thermalTrail.append(ThermalTransition(state: thermal, atSeconds: elapsed, phase: phase))
        }
        return RunTelemetry(
            at: Date(), elapsed: elapsed, phase: phase,
            tokensPerSecond: decodeTokens > 0 && decodeSeconds > 0
                ? Double(decodeTokens) / decodeSeconds : nil,
            generationStage: phase == "prefill" ? .prefill : phase == "decode" ? .decode : .terminal,
            bytes: accounting,
            bytesPerSecond: elapsed > 0 ? Double(accounting.totalBytesRead) / elapsed : nil,
            completedTokenBytes: accounting,
            prefillBytes: prefillBytes,
            bytesPerToken: decodeTokens > 0
                ? decodeAccounting.map { $0.totalBytesRead / UInt64(decodeTokens) } : nil,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            decodeTokensCompleted: decodeTokens,
            byteAccountingReported: reads != nil,
            declaredBudgetBytes: request.memoryBudgetBytes,
            footprintBytes: footprint?.footprintBytes ?? 0,
            peakFootprintBytes: sentry?.addedBytes ?? footprint?.peakFootprintBytes ?? 0,
            entryFootprintBytes: sentry?.floorBytes,
            residentBytes: usage?.residentBytes ?? 0,
            availableBytes: footprint?.availableBytes,
            mlxActiveBytes: UInt64(max(0, MLX.Memory.activeMemory)),
            mlxCacheBytes: UInt64(max(0, MLX.Memory.cacheMemory)),
            mlxPeakBytes: UInt64(max(0, MLX.Memory.peakMemory)),
            thermalState: thermal,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled,
            batteryLevel: nil,
            instrumentation: sentry.map {
                RunInstrumentationTelemetry(
                    budgetSentry: RunBudgetSentryTelemetry(
                        checks: $0.samples, worstOvershootBytes: $0.worstOvershoot,
                        allowanceBytes: 0))
            })
    }

    private func summary(cancelled: Bool) -> RunSummary {
        let final = telemetry(phase: cancelled ? "cancelled" : "finished")
        let wall = elapsed
        let decodeTokens = max(0, generated.count - 1)
        var lines = self.lines
        if let sentry {
            lines.append(
                "budget: added \(sentry.addedBytes) B above \(sentry.floorBytes) B, "
                    + "\(sentry.samples) checks")
        }
        return RunSummary(
            handle: handle, model: .qwen4_35BA3B, tokenIDs: generated, text: nil,
            wallSeconds: wall,
            tokensPerSecond: decodeTokens > 0 && decodeSeconds > 0
                ? Double(decodeTokens) / decodeSeconds : nil,
            finalTelemetry: final,
            peakFootprintBytes: final.peakFootprintBytes,
            budgetRespected: final.budgetRespected,
            thermalTrail: thermalTrail,
            resultJSON: nil, resultJSONFilename: nil,
            headline: cancelled
                ? "Qwen4 stopped after \(generated.count) token(s)"
                : "Qwen4 generated \(generated.count) token(s)",
            lines: lines,
            gitRevision: BuildInfo.gitRevision)
    }
}

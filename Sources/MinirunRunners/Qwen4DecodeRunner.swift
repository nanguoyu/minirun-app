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
    /// The chat's reasoning effort: whether the turn thinks, which decides
    /// the MTP evidence its depth is chosen from (``Qwen4MTPEvidence``).
    /// Nil when the caller does not say; the turn is then planned as one
    /// that does not think.
    public let reasoningEffort: Qwen4ReasoningEffort?

    public init(
        conversationID: String, historyKeyBeforeUser: String, historyKeyThroughUser: String,
        continuationTokenIDs: [Int], decodeAnswer: @escaping @Sendable ([Int]) -> String,
        reasoningEffort: Qwen4ReasoningEffort? = nil
    ) {
        self.conversationID = conversationID
        self.historyKeyBeforeUser = historyKeyBeforeUser
        self.historyKeyThroughUser = historyKeyThroughUser
        self.continuationTokenIDs = continuationTokenIDs
        self.decodeAnswer = decodeAnswer
        self.reasoningEffort = reasoningEffort
    }

    /// Whether the turn thinks: any effort but `off`.
    public var thinks: Bool { reasoningEffort.map { $0 != .off } ?? false }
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

    /// The held conversation itself, for a suite that follows what a release
    /// lets go; nil when nothing is held.
    static var heldForInspection: Held? {
        lock.withLock { held }
    }

    /// The footprint the held conversation's turns are measured from; nil
    /// when nothing is held.
    public static var heldEntryFootprintBytes: UInt64? {
        lock.withLock { held?.entryFootprintBytes }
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

/// The footprint a turn that opens its model starts from, once what a
/// release just let go has left the process.
///
/// Right after a conversation is released (``Qwen4HeldConversations``), the
/// footprint still counts the GPU memory MLX gave back: on the M1 Max 0.40 GB
/// of the graphics ledger with MLX holding nothing, gone 0.1 s later
/// (`docs/experiments/2026-12-08-qwen4-new-chat-residue/`). A new chat's
/// entry read at once stood that much above the first chat's, and the held
/// expert rule's margin took it for the floor. This samples until the
/// footprint has not fallen for ``quietSeconds``, at most ``limitSeconds``.
enum Qwen4EntryFootprint {
    /// How long the footprint must not fall before it is taken.
    static let quietSeconds = 0.15
    /// The longest a turn waits.
    static let limitSeconds = 2.0
    /// Between two samples.
    static let stepSeconds = 0.01
    /// A fall smaller than this is noise, not memory leaving.
    static let fallBytes: UInt64 = 1 << 20

    /// The settled sample and the seconds it took; nil when the platform
    /// gives no footprint.
    static func settled(
        sample: () -> ProcessFootprint? = { ProcessFootprint.current() },
        now: () -> Double = { MonotonicClock.seconds(since: Self.origin) },
        sleep: (Double) -> Void = { Thread.sleep(forTimeInterval: $0) }
    ) -> (footprint: ProcessFootprint, seconds: Double)? {
        let start = now()
        guard var lowest = sample() else { return nil }
        var lastFall = start
        while true {
            let elapsed = now()
            if elapsed - lastFall >= quietSeconds || elapsed - start >= limitSeconds {
                return (lowest, elapsed - start)
            }
            sleep(stepSeconds)
            guard let next = sample() else { return (lowest, now() - start) }
            if next.footprintBytes + fallBytes <= lowest.footprintBytes {
                lastFall = now()
            }
            if next.footprintBytes <= lowest.footprintBytes { lowest = next }
        }
    }

    private static let origin = MonotonicClock.now()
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

/// Whether Qwen4 holds routed experts in its per-layer pool with the budget
/// left at ``Qwen4MemoryRung/layerDenseAndHead``, as wide as the budget and
/// the device's rule allow (``Qwen4HeldExpertRule``); **Hold routed experts
/// (Qwen4)** on the App's Development page overrides it. On by default on an
/// iPhone and an iPad, where the 8 GB iPhone 16 Pro ran fastest with a pool
/// once its dense weights were locked and the rule keeps the margin it ran
/// with (`docs/experiments/2026-12-07-qwen4-iphone-lock-and-pool/`); off on a
/// Mac, where the M1 Max was slower with a pool at every width and the plan
/// has no term for a drive's read rate to say so by rule.
public enum Qwen4ExpertPoolSetting {
    public static let defaultsKey = "minirun.development.holdQwen4Experts"
    #if os(iOS)
        public static let defaultValue = true
    #else
        public static let defaultValue = false
    #endif

    public static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

/// Whether Qwen4 keeps its resident dense weights and head in physical memory
/// (`mlock`), so the system does not compress them
/// (``Qwen4ModelOptions/locksResidentWeights``); **Keep Qwen4 weights from
/// being compressed** on the Development page overrides it. On by default on
/// an iPhone and an iPad: on the 8 GB iPhone 16 Pro every allocation was
/// granted and the token at the same setting went from 3.28 s to 0.46 s.
/// Off on a Mac, as before.
public enum Qwen4WeightLockSetting {
    public static let defaultsKey = "minirun.development.lockQwen4Weights"
    #if os(iOS)
        public static let defaultValue = true
    #else
        public static let defaultValue = false
    #endif

    public static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

/// Whether Qwen4 keeps the held pool's slabs in physical memory too
/// (``Qwen4ModelOptions/locksHeldExperts``; **Keep held experts uncompressed
/// (Qwen4)** on the Development page overrides it). On by default on an
/// iPhone and an iPad: the 8 GB iPhone 16 Pro ran its widths of 20, 24 and
/// 33 a layer with the pool locked, 20 the fastest
/// (`docs/experiments/2026-12-08-iphone-held-width-and-mtp.md`, section 3),
/// and the iPad mini ran its 74 a layer with it locked
/// (`docs/experiments/2026-12-09-qwen4-ipad-run.md`, `heldExperts` among the
/// locked kinds). Off on a Mac, as before.
public enum Qwen4HeldExpertLockSetting {
    public static let defaultsKey = "minirun.development.lockQwen4HeldExperts"
    #if os(iOS)
        public static let defaultValue = true
    #else
        public static let defaultValue = false
    #endif

    public static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

/// Qwen4's held width set by hand, for an experiment (**Experts held per
/// layer** on the Development page): nil, the default, is the rule's width
/// (``Qwen4HeldExpertRule``); a number replaces the rule, still no wider than
/// the budget and the device allow.
public enum Qwen4HeldWidthSetting {
    public static let defaultsKey = "minirun.development.qwen4HeldExpertsPerLayer"
    /// The widths the page offers: the owner's sweep and the doublings.
    public static let choices = [8, 12, 16, 20, 24, 28, 33, 48, 64, 96, 128]

    /// The width set, or nil for the rule's.
    public static func width(in defaults: UserDefaults = .standard) -> Int? {
        let value = defaults.integer(forKey: defaultsKey)
        return value > 0 ? value : nil
    }

    /// Sets the width, or the rule's with nil.
    public static func set(_ width: Int?, in defaults: UserDefaults = .standard) {
        if let width, width > 0 {
            defaults.set(width, forKey: defaultsKey)
        } else {
            defaults.removeObject(forKey: defaultsKey)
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
/// - **MTP where it gains.** With ``draftsWithMTP`` the plan prices
///   drafting with the model's MTP head in what the turn's plan leaves of the
///   budget (``Qwen4MTPPlan``), at the depth the measurements give for the
///   rung, and the turn runs MTP cycles in place of decode steps: the same
///   ids, streamed as each cycle's verify pass confirms them.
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
    /// Whether spare budget at ``Qwen4MemoryRung/layerDenseAndHead`` buys an
    /// elastic held-expert pool across tokens.
    public let holdsRoutedExperts: Bool
    /// Whether a turn drafts with the MTP head where its plan holds it: the
    /// chat's own in the App, ``Qwen4MTPSetting`` by default.
    public let draftsWithMTP: Bool
    /// Whether the run asks the system to keep its resident dense weights
    /// and head in memory (``Qwen4ModelOptions/locksResidentWeights``).
    public let locksResidentWeights: Bool
    /// Whether it asks the same for the held pool's slabs
    /// (``Qwen4ModelOptions/locksHeldExperts``).
    public let locksHeldExperts: Bool
    /// A held width set by hand in place of the rule's; nil for the rule's.
    public let heldExpertsByHand: Int?
    /// The device terms of the held-expert rule (``Qwen4HeldExpertRule``),
    /// the running device's in the product; nil sizes the pool by the budget
    /// and the GPU's ceilings alone.
    public let heldExpertDevice: Qwen4HeldExpertRule.Device?
    /// The calls that lock: the system's in the product.
    let memoryLockCalls: Qwen4MemoryLockCalls
    /// The MTP evidence for a container's head and a turn that thinks or
    /// not (``Qwen4MTPEvidence/forHead(sourceRevision:thinking:)`` in the
    /// product; a fixture's suite states its own).
    let mtpEvidence: @Sendable (String, Bool) -> Qwen4MTPEvidence
    /// Tests only: a head installed on the turn's model and the depth its
    /// turn drafts at, for a container that carries no head the plan prices
    /// (the fixture's). Nil in the product.
    var mtpHeadForTesting: Qwen4MTPHeadForTesting? = nil

    public init(
        chat: Qwen4ChatContext? = nil,
        residencyCeilingBytes: UInt64? = GPUResidencyLimits.current().residencyCeilingBytes,
        policy: Qwen4MemoryPolicy = .current, source: Qwen4ContainerSource = .artifactA,
        publication: HuggingFaceRepoRef = Qwen4ProductArtifact.pinnedPublication,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs,
        holdsRoutedExperts: Bool = Qwen4ExpertPoolSetting.isEnabled(),
        draftsWithMTP: Bool = Qwen4MTPSetting.isEnabled(),
        locksResidentWeights: Bool = Qwen4WeightLockSetting.isEnabled(),
        locksHeldExperts: Bool = Qwen4HeldExpertLockSetting.isEnabled(),
        heldExpertsByHand: Int? = Qwen4HeldWidthSetting.width(),
        heldExpertDevice: Qwen4HeldExpertRule.Device? = .running,
        memoryLockCalls: Qwen4MemoryLockCalls = .system,
        mtpEvidence: @escaping @Sendable (String, Bool) -> Qwen4MTPEvidence = {
            Qwen4MTPEvidence.forHead(sourceRevision: $0, thinking: $1)
        }
    ) {
        self.locksHeldExperts = locksHeldExperts
        self.heldExpertsByHand = heldExpertsByHand
        self.heldExpertDevice = heldExpertDevice
        self.mtpEvidence = mtpEvidence
        self.draftsWithMTP = draftsWithMTP
        self.locksResidentWeights = locksResidentWeights
        self.memoryLockCalls = memoryLockCalls
        self.chat = chat
        self.residencyCeilingBytes = residencyCeilingBytes
        self.policy = policy
        self.source = source
        self.publication = publication
        self.stopTokenIDs = stopTokenIDs
        self.holdsRoutedExperts = holdsRoutedExperts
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
            tokenEventGranularity: .perToken,
            thinkingLevels: Self.thinkingLevels.map(\.rawValue),
            thinkingMarkers: Self.thinkingMarkers,
            // The MTP head: the published container carries it, and the
            // plan drafts with it only where it holds (``Qwen4MTPPlan``).
            hasDraftHead: true)
    }

    /// The reasoning efforts a chat may choose, the one that answers at once
    /// first. Each renders as the publisher's encoder renders it:
    /// `Qwen4TokenizerTests.testChatEncodingsMatchThePublisher` pins one
    /// conversation at every level, and `testContinuedChatsExtendThePreviousTurn`
    /// the turns after the first at `off` and at the default, `high`; a turn
    /// after the first differs between the thinking levels in nothing but the
    /// system line the history starts with.
    public static let thinkingLevels: [Qwen4ReasoningEffort] = [.off, .low, .high, .xhigh]

    /// What the chat template puts around an assistant turn's reasoning
    /// (`Qwen4ChatEncoding`): the generation prompt ends in the opening tag,
    /// so a reply that thinks writes its reasoning, then the closing tag,
    /// then its answer.
    public static let thinkingMarkers = ThinkingMarkers(open: "<think>", close: "</think>")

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
        let reads = Qwen4RunReads()
        // Model data flow in fixed half-second windows, from the counters
        // the readers keep anyway: the meter reads them on its own queue.
        let payloadFlow = RunPayloadFlowMeter(cumulative: { reads.cumulative })
        let engine = Qwen4RunEngine(
            request: request, handle: handle, chat: chat, policy: policy, source: source,
            publication: publication, stopTokenIDs: stopTokenIDs,
            residencyCeilingBytes: residencyCeilingBytes,
            holdsRoutedExperts: holdsRoutedExperts, draftsWithMTP: draftsWithMTP,
            locksResidentWeights: locksResidentWeights, locksHeldExperts: locksHeldExperts,
            heldExpertsByHand: heldExpertsByHand, heldExpertDevice: heldExpertDevice,
            memoryLockCalls: memoryLockCalls, mtpEvidence: mtpEvidence, latch: latch,
            reads: reads, payloadFlow: payloadFlow, continuation: continuation)
        engine.mtpHeadForTesting = mtpHeadForTesting
        continuation.onTermination = { _ in latch.cancel() }
        let thread = Thread { engine.run() }
        thread.name = "minirun.qwen4-decode"
        thread.qualityOfService = .userInitiated
        thread.stackSize = 8 << 20
        thread.start()
        return RunSession(
            handle: handle, events: events, payloadFlow: payloadFlow.stream,
            cancel: { latch.cancel() })
    }
}

/// The run's byte counters, readable from the payload-flow meter's queue
/// while the run's thread sets them up.
final class Qwen4RunReads: @unchecked Sendable {
    private let lock = NSLock()
    private var source: (() -> ByteAccounting)?

    func set(_ source: @escaping () -> ByteAccounting) {
        lock.withLock { self.source = source }
    }

    var accounting: ByteAccounting? {
        lock.withLock { source }?()
    }

    /// Model-layer and expert bytes read so far; zero before the weights open.
    var cumulative: (deterministic: UInt64, expert: UInt64) {
        guard let accounting else { return (0, 0) }
        return (accounting.deterministicBytesRead ?? 0, accounting.expertBytesRead ?? 0)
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
    let holdsRoutedExperts: Bool
    let draftsWithMTP: Bool
    let locksResidentWeights: Bool
    let locksHeldExperts: Bool
    let heldExpertsByHand: Int?
    let heldExpertDevice: Qwen4HeldExpertRule.Device?
    let memoryLockCalls: Qwen4MemoryLockCalls
    let mtpEvidence: @Sendable (String, Bool) -> Qwen4MTPEvidence
    var mtpHeadForTesting: Qwen4MTPHeadForTesting?
    let latch: RunCancellationLatch
    let continuation: AsyncThrowingStream<RunEvent, Error>.Continuation
    let runReads: Qwen4RunReads
    let payloadFlow: RunPayloadFlowMeter?

    private let started = MonotonicClock.now()
    private let startedAt = Date()
    private var generated = [Int]()
    private var prefillSeconds: Double?
    private var decodeSeconds = 0.0
    private var sentry: Qwen4BudgetSentry?
    private var reads: (() -> ByteAccounting)?
    private var prefillBytes: ByteAccounting?
    private var expertStore: Qwen4ExpertStore?
    private var routedLayerCount = 0
    private var prefillTileStart = DeepSeekV41ExpertTileCounts()
    private var decodeTileStart = DeepSeekV41ExpertTileCounts()
    private var evictionsStart = 0
    private var thermalTrail = [ThermalTransition]()
    private var lines = [String]()
    /// The pass in flight, as its layer boundaries name it: the phase's name
    /// and stage, and which prompt pass it is while the prompt is read in.
    private var passName = "prefill"
    private var passStage = RunGenerationStage.prefill
    private var passPrompt: RunPromptPassProgress?
    /// The last step's logits, for the run's digest; the step's own array.
    private var lastLogitsProvider: (() -> [Float])?
    private var finishReason: String?
    /// The MTP cycle whose verify pass is reported next: drafts, accepted.
    private var pendingCycle: (drafted: Int, accepted: Int)?
    /// The turn's MTP cycles and the ids they emitted.
    private var mtpCycles = 0
    private var mtpEmitted = 0
    private var mtpDrafted = 0
    private var mtpAccepted = 0

    init(
        request: RunRequest, handle: RunHandleID, chat: Qwen4ChatContext?,
        policy: Qwen4MemoryPolicy, source: Qwen4ContainerSource,
        publication: HuggingFaceRepoRef, stopTokenIDs: [Int],
        residencyCeilingBytes: UInt64?, holdsRoutedExperts: Bool, draftsWithMTP: Bool = false,
        locksResidentWeights: Bool = false, locksHeldExperts: Bool = false,
        heldExpertsByHand: Int? = nil, heldExpertDevice: Qwen4HeldExpertRule.Device? = nil,
        memoryLockCalls: Qwen4MemoryLockCalls = .system,
        mtpEvidence: @escaping @Sendable (String, Bool) -> Qwen4MTPEvidence = {
            Qwen4MTPEvidence.forHead(sourceRevision: $0, thinking: $1)
        },
        latch: RunCancellationLatch,
        reads: Qwen4RunReads = Qwen4RunReads(), payloadFlow: RunPayloadFlowMeter? = nil,
        continuation: AsyncThrowingStream<RunEvent, Error>.Continuation
    ) {
        self.runReads = reads
        self.payloadFlow = payloadFlow
        self.request = request
        self.handle = handle
        self.chat = chat
        self.policy = policy
        self.source = source
        self.publication = publication
        self.stopTokenIDs = stopTokenIDs
        self.residencyCeilingBytes = residencyCeilingBytes
        self.holdsRoutedExperts = holdsRoutedExperts
        self.draftsWithMTP = draftsWithMTP
        self.locksResidentWeights = locksResidentWeights
        self.locksHeldExperts = locksHeldExperts
        self.heldExpertsByHand = heldExpertsByHand
        self.heldExpertDevice = heldExpertDevice
        self.memoryLockCalls = memoryLockCalls
        self.mtpEvidence = mtpEvidence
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
            // The last window closes before the terminal event, as the
            // other runners close theirs.
            payloadFlow?.finish()
            continuation.yield(.finished(summary(cancelled: false)))
            continuation.finish()
        } catch let stopped as Qwen4ChatSession.Stopped where stopped.underlying is Cancelled {
            payloadFlow?.finish()
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch is Cancelled {
            payloadFlow?.finish()
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch let stopped as Qwen4ChatSession.Stopped {
            payloadFlow?.finish()
            continuation.finish(throwing: Self.runError(stopped.underlying))
        } catch {
            payloadFlow?.finish()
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

    static func heldPoolLine(previous: Int, next: Int, total: Int) -> String {
        if next == 0 {
            return "experts: dropped held pool (\(previous)/\(total) a layer) to stream"
        }
        if previous == 0 {
            return "experts: holding \(next)/\(total) a layer"
        }
        return "experts: resized held pool \(previous) -> \(next)/\(total) a layer"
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
        // A turn that opens its model is measured once what a release let go
        // has left (``Qwen4EntryFootprint``); a held one keeps its entry.
        let atStart: ProcessFootprint?
        if held == nil, let settled = Qwen4EntryFootprint.settled() {
            atStart = settled.footprint
            lines.append(
                "entry: \(settled.footprint.footprintBytes) B after "
                    + String(format: "%.2f", settled.seconds) + " s settling")
        } else {
            atStart = ProcessFootprint.current()
        }
        let entryFootprint = held?.entryFootprintBytes ?? atStart?.footprintBytes ?? 0
        let container = try held?.container
            ?? Qwen4ProductArtifact.openContainer(
                authority, source: source, publication: publication)
        // How much the device may hold: its terms and this turn's floor.
        let heldRule = heldExpertDevice.map {
            Qwen4HeldExpertRule(
                device: $0, entryFootprintBytes: entryFootprint,
                availableAtStartBytes: atStart?.availableBytes)
        }
        let ladder = try Qwen4DialLadder(
            container: container, policy: policy, residencyCeilingBytes: residencyCeilingBytes,
            heldExpertRule: heldRule, heldExpertsByHand: heldExpertsByHand)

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
        let previousHeld =
            held?.rung == .layerDenseAndHead ? (held?.model.experts.held?.width ?? 0) : 0
        guard
            let chosen = ladder.mtpChoice(
                budgetBytes: budget, positions: positions, blockTokens: block,
                holdsExperts: holdsRoutedExperts, previousHeldExpertsPerLayer: previousHeld,
                enabled: draftsWithMTP,
                evidence: mtpEvidence(
                    container.manifest.sourceRevision, chat?.thinks ?? false))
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
        let plan = chosen.plan
        let mtp = chosen.mtp
        let heldNote =
            plan.heldExpertsPerLayer > 0
            ? ", holds \(plan.heldExpertsPerLayer)/\(container.config.routedExpertCount) experts/layer"
            : ""
        lines.append(
            "plan: \(plan.rung.rawValue), \(plan.contextPositions) positions, passes of "
                + "\(plan.passTokens)\(heldNote), requires \(plan.requiredBytes) B of \(budget) B; "
                + (continued ? "continued from the held state" : "prefilled from the conversation"))
        continuation.yield(.log(lines.last!))
        if holdsRoutedExperts, let choice = plan.heldWidthChoice {
            lines.append(Self.heldWidthLine(choice, total: container.config.routedExpertCount))
            continuation.yield(.log(lines.last!))
        }
        lines.append(Self.mtpLine(mtp))
        continuation.yield(.log(lines.last!))
        // The pool a streaming turn takes: room for a verify pass's union.
        let streamingSlots =
            mtp.expertPoolSlots > 0
            ? mtp.expertPoolSlots : (plan.expertPoolSlots > 0 ? plan.expertPoolSlots : nil)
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
            if (model.mtpHead != nil) != (mtp.depth > 0) {
                try model.setLoadsMTPHead(mtp.depth > 0)
            }
            let currentHeld = model.experts.held?.width ?? 0
            let currentSlots = model.experts.streamingPoolSlots
            if currentHeld != plan.heldExpertsPerLayer
                || (plan.heldExpertsPerLayer == 0 && streamingSlots != nil
                    && currentSlots != streamingSlots)
            {
                MLX.Memory.clearCache()
                if currentHeld > 0, plan.heldExpertsPerLayer > 0 {
                    let liveWithOldAndNewLayer =
                        plan.pinnedBytes + UInt64(current.session.state.residentBytes)
                        + ladder.census.heldExpertBytes(width: currentHeld)
                        + plan.heldExpertResizeBytes
                    if liveWithOldAndNewLayer > budget {
                        // Budget dropped below what old+one-new-layer hold: free the
                        // old slabs first without dropping pinned dense+head weights.
                        try model.setHeldExpertsPerLayer(0)
                    }
                }
                try model.setHeldExpertsPerLayer(
                    plan.heldExpertsPerLayer, streamingSlots: streamingSlots)
                lines.append(
                    Self.heldPoolLine(
                        previous: currentHeld, next: model.experts.held?.width ?? 0,
                        total: container.config.routedExpertCount))
                continuation.yield(.log(lines.last!))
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
            options.expertPoolSlots = streamingSlots
            options.heldExpertsPerLayer = plan.heldExpertsPerLayer
            // MTP: the head when the plan drafts, and room in every state for
            // a verify pass's rollback whenever the container has a head, so
            // a later turn of the conversation may draft.
            options.loadsMTPHead = mtp.depth > 0
            options.verifyRows = container.mtpExpertUnits.isEmpty ? 0 : Qwen4MTPPlan.verifyRows
            // ADR 0013: complete verification hashed every one of these bytes
            // and the rooted authority rechecks each file's identity on open,
            // so a tile is not hashed again on every read.
            options.verifiesTileDigests = false
            // The plan prices the head window and the read-ahead it states;
            // the model reads by them (design section 18).
            options.streamSchedule = plan.streamSchedule
            options.locksResidentWeights = locksResidentWeights
            options.locksHeldExperts = locksHeldExperts
            options.memoryLockCalls = memoryLockCalls
            options.expertsBypassFileCache = policy.resolvedExpertsBypassFileCache
            options.mapsCleanResidentTensors = container.isOnInternalNonRemovableStorage
            model = try Qwen4Model(container: container, options: options)
        }
        // A held model takes this turn's switches: its resident weights and
        // its pool are locked or let go without being read again.
        if model.options.locksResidentWeights != locksResidentWeights {
            model.setLocksResidentWeights(locksResidentWeights)
        }
        if model.options.locksHeldExperts != locksHeldExperts {
            try model.setLocksHeldExperts(locksHeldExperts)
        }
        let wiredLimitTarget = Qwen4WiredMemory.recommendedLimitBytes(
            pinnedBytes: plan.pinnedBytes + (mtp.depth > 0 ? mtp.headDenseBytes : 0),
            heldExpertBytes: plan.heldExpertBytes,
            mlxCacheBytes: plan.mlxCacheBytes,
            holdsRoutedExperts: plan.heldExpertsPerLayer > 0,
            residencyCeilingBytes: residencyCeilingBytes
                ?? GPUResidencyLimits.current().residencyCeilingBytes,
            budgetBytes: budget,
            isGPU: Device.defaultDevice().deviceType == .gpu)
        let wiredLease = Qwen4WiredMemoryLease.acquire(bytes: wiredLimitTarget)
        defer { wiredLease?.release() }
        if locksResidentWeights {
            lines.append(Self.weightLockLine(model.weightLock))
            continuation.yield(.log(lines.last!))
        }
        if locksHeldExperts, model.experts.held != nil {
            lines.append(Self.heldExpertLockLine(model.experts.heldExpertLock))
            continuation.yield(.log(lines.last!))
        }
        lines.append(
            "storage: expert F_NOCACHE \(model.experts.expertsBypassFileCache ? "on" : "off"), "
                + "clean mmap \(model.mappedResidentBytes) B, "
                + "wired limit \(wiredLease?.appliedBytes ?? 0) B")
        continuation.yield(.log(lines.last!))
        if let head = mtpHeadForTesting, model.mtpHead == nil {
            try head.install(model)
        }
        expertStore = model.experts
        routedLayerCount = container.config.numberOfLayers
        prefillTileStart = model.experts.tileCounts(.prefill) ?? DeepSeekV41ExpertTileCounts()
        decodeTileStart = model.experts.tileCounts(.decode) ?? DeepSeekV41ExpertTileCounts()
        evictionsStart = model.experts.tileEvictions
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
                    artifactRoot: request.artifact.root.path, startedAt: startedAt,
                    residency: Self.residency(plan: plan, model: model, mtp: mtp))))
        let session = try heldSession
            ?? Qwen4ChatSession(model: model, stopTokenIDs: stopTokenIDs)
        let sentry = Qwen4BudgetSentry(declaredBudgetBytes: budget, floorBytes: entryFootprint)
        self.sentry = sentry
        let counters = container.reads
        let experts = model.experts.readAccounting
        let readsAtStart = counters.snapshot
        let expertsAtStart = experts.snapshot.expertBytesRead
        let accounting: () -> ByteAccounting = {
            let dense = counters.snapshot.since(readsAtStart).totalBytes
            let routed = experts.snapshot.expertBytesRead - expertsAtStart
            return ByteAccounting(
                totalBytesRead: dense + routed, deterministicBytesRead: dense,
                expertBytesRead: routed)
        }
        reads = accounting
        runReads.set(accounting)
        try sentry.check()

        // The turn. Each prompt pass is published as `RunPhase.promptPass`,
        // which the App reads as its one sentence for a message being read in
        // ("Reading your message, part 1 of 2" for a later turn's block and
        // its last id).
        let passCount = Qwen4ChatSession.passes(
            of: session.fedTokenIDs(for: input).count, passTokens: plan.passTokens,
            lastTokenAlone: session.turnCount > 0
        ).count
        // The layer grid's progress is the fraction of this pass's layers
        // done, published at each layer's boundary (``layerCompleted``); a
        // pass starts at zero, its first layer in flight.
        passName = "prefill"
        passStage = .prefill
        passPrompt = RunPromptPassProgress(pass: 1, of: passCount)
        phase(
            "prefill", stage: .prefill, fraction: 0, detail: "pass 1 of \(passCount)",
            promptPass: passPrompt)
        let decode = chat?.decodeAnswer
        var turnStarted = MonotonicClock.now()
        // The stream reader's counters at the turn's start: each token states
        // what the reader did since the one before.
        var readerAtPreviousToken = model.streamReadAhead
        let observer = Qwen4ChatSession.Observer(
            checkpoint: { [self] in
                try checkCancelled()
                try sentry.check()
            },
            prefillPass: { [self] done, total in
                guard done < total else { return }
                passPrompt = RunPromptPassProgress(pass: done + 1, of: total)
                phase(
                    "prefill", stage: .prefill, fraction: 0,
                    detail: "pass \(done + 1) of \(total)", promptPass: passPrompt)
            },
            token: { [self] index, tokenID, _ in
                let reader = model.streamReadAhead
                let pass = reader.map { now in
                    let before = readerAtPreviousToken
                    return RunStreamReaderPass(
                        busySeconds: now.busySeconds - (before?.busySeconds ?? 0),
                        bytes: now.bytesRead - (before?.bytesRead ?? 0),
                        waitSeconds: now.waitSeconds - (before?.waitSeconds ?? 0),
                        reads: now.itemsRead - (before?.itemsRead ?? 0),
                        readsInFlight: now.readsInFlight)
                }
                readerAtPreviousToken = reader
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
                            secondsSincePreviousToken: seconds, isPrefillToken: index == 0,
                            streamReader: pass)))
                continuation.yield(.telemetry(telemetry(phase: index == 0 ? "prefill" : "decode")))
            },
            layer: { [self] completed, total in
                layerCompleted(completed, of: total)
            },
            decodeStep: { [self] index in
                // V4.1's names: the token this pass generates, counting the
                // one prefill sampled as the first.
                passName = "decode token \(index + 1)"
                passStage = .decode
                passPrompt = nil
                phase(passName, stage: .decode, fraction: 0, detail: "reading layers")
            },
            passCompletedLazy: { [self] prefill, passes, seconds, timings, logitsProvider in
                lastLogitsProvider = logitsProvider
                let cycle = prefill ? nil : pendingCycle
                pendingCycle = nil
                if let summary = Self.phaseSummary(
                    prefill: prefill, passIndex: prefill ? 0 : generated.count, passes: passes,
                    seconds: seconds, timings: timings, drafted: cycle?.drafted,
                    accepted: cycle?.accepted)
                {
                    continuation.yield(.phaseSummary(summary))
                }
            },
            cycle: { [self] drafted, accepted, emitted in
                pendingCycle = (drafted, accepted)
                mtpCycles += 1
                mtpEmitted += emitted
                mtpDrafted += drafted
                mtpAccepted += accepted
            })
        let turn: Qwen4ChatSession.Turn
        do {
            turn = try session.respond(
                model: model, to: input, maxNewTokens: request.maximumNewTokens,
                passTokens: plan.passTokens, mtpDepth: mtpHeadForTesting?.depth ?? mtp.depth,
                observer: observer)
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
        finishReason = turn.finishReason
        lines.append(
            "turn \(turn.index + 1): fed \(turn.fedTokenIDs.count) ids in passes \(turn.passes), "
                + "generated \(turn.generatedTokenIDs.count) (\(turn.finishReason)), positions "
                + "\(turn.startPosition) to \(turn.endPosition)")
        if mtpCycles > 0 {
            lines.append(
                "mtp: \(mtpCycles) main passes emitted \(mtpEmitted) ids, "
                    + String(format: "%.2f", Double(mtpEmitted) / Double(mtpCycles))
                    + " a pass; accepted \(mtpAccepted) of \(mtpDrafted) drafts")
        }
        guard let chat, let decode else { return nil }
        return Qwen4HeldConversations.Held(
            conversationID: chat.conversationID, artifactKey: artifactKey, container: container,
            model: model, rung: plan.rung, session: session,
            historyKey: Qwen4ChatHistory.adding(
                role: "assistant", text: decode(turn.generatedTokenIDs),
                to: chat.historyKeyThroughUser),
            entryFootprintBytes: entryFootprint)
    }

    /// One layer of the pass in flight is done: the grid's fraction for it.
    /// Called on the run's thread after the layer's own `eval`; it yields
    /// one event and samples nothing, so it adds no forcing point and no
    /// system call to the pass.
    private func layerCompleted(_ completed: Int, of total: Int) {
        continuation.yield(
            .phase(
                RunPhase(
                    name: passName, generationStage: passStage,
                    fraction: Double(completed) / Double(max(1, total)),
                    detail: "block \(completed)/\(total)", promptPass: passPrompt)))
    }

    /// What the budget bought: the rung, the bytes each resident kind
    /// holds, and what streams.
    static func residency(
        plan: Qwen4MemoryPlan, model: Qwen4Model, mtp: Qwen4MTPPlan = .off("")
    ) -> RunResidency {
        let resident = model.residentBytes
        var bytes = [String: UInt64]()
        if resident.layerDense > 0 { bytes["layerDense"] = UInt64(resident.layerDense) }
        if resident.finalMixer > 0 { bytes["finalMixer"] = UInt64(resident.finalMixer) }
        if resident.head > 0 { bytes["head"] = UInt64(resident.head) }
        if resident.experts > 0 { bytes["experts"] = UInt64(resident.experts) }
        if model.mtpHeadBytes > 0 { bytes["mtpHead"] = UInt64(model.mtpHeadBytes) }
        let residency = plan.rung.residency
        var streams = [String]()
        if residency?.pinsLayerDense != true { streams += ["layerDense", "finalMixer"] }
        if residency?.pinsHead != true { streams.append("head") }
        if residency?.pinsExperts != true { streams.append("experts") }
        return RunResidency(
            plan: plan.rung.rawValue, residentBytes: bytes, streams: streams,
            requiredBytes: plan.requiredBytes,
            heldExpertsPerLayer: residency?.pinsExperts == true
                ? nil : model.experts.heldExpertsPerLayer,
            heldExpertBytes: residency?.pinsExperts == true ? nil : plan.heldExpertBytes,
            mtpDepth: mtp.depth, mtpBytes: mtp.depth > 0 ? mtp.bytes : nil,
            weightLock: model.memoryLock.map(Self.runWeightLock),
            heldExpertRule: plan.heldWidthChoice?.record)
    }

    /// The run log's line for the held width: what it is, the bound that set
    /// it, and what each bound allowed.
    static func heldWidthLine(_ choice: Qwen4HeldWidthChoice, total: Int) -> String {
        var line = "experts: \(choice.width)/\(total) a layer, set by \(choice.bound.rawValue); "
            + "budget allows \(choice.budgetWidth), device \(choice.deviceWidth)"
        if let margin = choice.marginWidth, let rule = choice.rule {
            line += ", margin \(margin) (\(rule.marginBytes) B kept of \(rule.deviceBytes) B "
                + "above an entry of \(rule.entryFootprintBytes) B)"
        }
        if let stated = choice.statedWidth { line += ", by hand \(stated)" }
        return line
    }

    /// The run log's line for drafting.
    static func mtpLine(_ mtp: Qwen4MTPPlan) -> String {
        mtp.depth > 0
            ? "mtp: depth \(mtp.depth), \(mtp.bytes) B priced (head \(mtp.headDenseBytes) B); "
                + mtp.reason
            : "mtp: off; " + mtp.reason
    }

    /// The record's form of a lock's outcome.
    static func runWeightLock(_ outcome: Qwen4WeightLockOutcome) -> RunWeightLock {
        RunWeightLock(
            kinds: outcome.kinds, requestedBytes: UInt64(outcome.requestedBytes),
            requestedRegions: outcome.requestedRegions, lockedBytes: UInt64(outcome.lockedBytes),
            lockedRegions: outcome.lockedRegions, error: outcome.error,
            memlockLimitBytes: outcome.memlockLimitBytes,
            lockedBytesByKind: outcome.lockedBytesByKind.mapValues { UInt64($0) })
    }

    /// The run log's line for the held pool's lock.
    static func heldExpertLockLine(_ outcome: Qwen4WeightLockOutcome?) -> String {
        guard let outcome, outcome.requestedRegions > 0 else {
            return "lock: no held expert slab to keep in memory"
        }
        if outcome.isComplete {
            return "lock: mlock kept \(outcome.lockedBytes) B of held experts "
                + "(\(outcome.lockedRegions) allocations)"
        }
        return "lock: mlock kept \(outcome.lockedBytes) of \(outcome.requestedBytes) B of held "
            + "experts; \(outcome.error ?? "refused"); the pool goes on without it"
    }

    /// The run log's line for a lock asked for: what the system kept, or that
    /// the run goes on without it.
    static func weightLockLine(_ outcome: Qwen4WeightLockOutcome?) -> String {
        guard let outcome else {
            return "lock: nothing resident to keep in memory at this rung"
        }
        if outcome.isComplete {
            return "lock: mlock kept \(outcome.lockedBytes) B of resident weights "
                + "(\(outcome.lockedRegions) allocations)"
        }
        return "lock: mlock kept \(outcome.lockedBytes) of \(outcome.requestedBytes) B; "
            + "\(outcome.error ?? "refused"); the run goes on without it"
    }

    /// Where a pass's time went, from ``Qwen4PassTimings``: the brackets the
    /// pass has without profiling, each its own term, and the rest left as
    /// the residual. Nil when no bracket measured anything.
    static func phaseSummary(
        prefill: Bool, passIndex: Int, passes: Int, seconds: Double, timings: Qwen4PassTimings,
        drafted: Int? = nil, accepted: Int? = nil
    ) -> RunPhaseSummary? {
        guard seconds.isFinite, seconds > 0 else { return nil }
        let layers = timings.layers > 0 ? timings.layers : nil
        let candidates: [(String, Double, Int?)] = [
            (RunPhaseTermName.deterministicRead, timings.denseReadSeconds, nil),
            (RunPhaseTermName.outputHeadRead, timings.headReadSeconds, nil),
            (RunPhaseTermName.stagerWait, timings.readAheadWaitSeconds, nil),
            (RunPhaseTermName.ngramRowRead, timings.ngramSeconds, nil),
            (RunPhaseTermName.routingWithScoreWait, timings.routerSeconds, layers),
            (RunPhaseTermName.expertIOWait, timings.expertWaitSeconds, nil),
            (RunPhaseTermName.expertStackCopy, timings.expertCopySeconds, nil),
            (RunPhaseTermName.gpuWait, timings.layerEvalSeconds, layers),
            (RunPhaseTermName.outputHeadCompute, timings.headComputeSeconds, nil),
            (RunPhaseTermName.mtpDraft, timings.mtpDraftSeconds, nil),
            (RunPhaseTermName.mtpRollback, timings.mtpRollbackSeconds, nil),
        ]
        let terms = candidates.filter { $0.1.isFinite && $0.1 > 0 }.map {
            RunPhaseTerm(name: $0.0, seconds: $0.1, count: $0.2)
        }
        guard !terms.isEmpty else { return nil }
        return RunPhaseSummary(
            passKind: prefill ? .prefill : .decode, passIndex: passIndex,
            passCount: max(1, passes), passSeconds: seconds, terms: terms,
            draftedTokens: drafted, acceptedDrafts: accepted)
    }

    /// SHA-256 over the float32 logits, little-endian, in vocabulary order:
    /// V4.1's digest, so the two are the same kind of string.
    static func logitsDigest(_ logits: [Float]) -> String {
        SHA256.hexString(SHA256.hash(DeepSeekV4LogitsDump.rawBytes(logits)))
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
        let expertTelemetry: RunExpertTelemetry?
        if let store = expertStore, !store.isResident {
            let prefillCounts = store.tileCounts(.prefill) ?? DeepSeekV41ExpertTileCounts()
            let decodeCounts = store.tileCounts(.decode) ?? DeepSeekV41ExpertTileCounts()
            let prefillHits = max(0, prefillCounts.hits - prefillTileStart.hits)
            let prefillMisses = max(0, prefillCounts.reads - prefillTileStart.reads)
            let decodeHits = max(0, decodeCounts.hits - decodeTileStart.hits)
            let decodeMisses = max(0, decodeCounts.reads - decodeTileStart.reads)
            let evictions = max(0, store.tileEvictions - evictionsStart)
            let heldWidth = store.heldExpertsPerLayer
            expertTelemetry = RunExpertTelemetry(
                phaseSeconds: 0,
                ioWaitSeconds: 0,
                bytesRead: accounting.expertBytesRead ?? 0,
                cachePolicy: store.heldCachePolicy?.rawValue
                    ?? (heldWidth > 0 ? Qwen4ExpertCachePolicy.slru.rawValue : "no-cache"),
                cacheHits: prefillHits + decodeHits,
                cacheMisses: prefillMisses + decodeMisses,
                cacheEvictions: evictions,
                cacheRejectedAdmissions: 0,
                pinnedExpertCount: heldWidth * routedLayerCount,
                decodeCacheHits: decodeHits,
                decodeCacheMisses: decodeMisses)
        } else {
            expertTelemetry = nil
        }
        let instrumentation: RunInstrumentationTelemetry?
        if expertTelemetry != nil || sentry != nil {
            instrumentation = RunInstrumentationTelemetry(
                expert: expertTelemetry,
                budgetSentry: sentry.map {
                    RunBudgetSentryTelemetry(
                        checks: $0.samples, worstOvershootBytes: $0.worstOvershoot,
                        allowanceBytes: 0)
                })
        } else {
            instrumentation = nil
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
            compressedBytes: footprint?.compressedBytes,
            availableBytes: footprint?.availableBytes,
            mlxActiveBytes: UInt64(max(0, MLX.Memory.activeMemory)),
            mlxCacheBytes: UInt64(max(0, MLX.Memory.cacheMemory)),
            mlxPeakBytes: UInt64(max(0, MLX.Memory.peakMemory)),
            thermalState: thermal,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled,
            batteryLevel: nil,
            instrumentation: instrumentation)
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
        // The digest of the logits the last id was chosen from, computed once
        // here from the array the pass already read back.
        let finalLogits = cancelled ? [] : (lastLogitsProvider?() ?? [])
        lastLogitsProvider = nil
        let digest = !cancelled && !finalLogits.isEmpty && !generated.isEmpty
            ? RunLogitsDigest(tokenIndex: generated.count - 1, hex: Self.logitsDigest(finalLogits))
            : nil
        return RunSummary(
            handle: handle, model: .qwen4_35BA3B, tokenIDs: generated, text: nil,
            wallSeconds: wall,
            tokensPerSecond: decodeTokens > 0 && decodeSeconds > 0
                ? Double(decodeTokens) / decodeSeconds : nil,
            finalTelemetry: final,
            peakFootprintBytes: final.peakFootprintBytes,
            budgetRespected: final.budgetRespected,
            thermalTrail: thermalTrail,
            logitsDigest: digest,
            resultJSON: nil, resultJSONFilename: nil,
            headline: cancelled
                ? "Qwen4 stopped after \(generated.count) token(s)"
                : "Qwen4 generated \(generated.count) token(s)",
            lines: lines,
            gitRevision: BuildInfo.gitRevision,
            finishReason: cancelled ? nil : finishReason)
    }
}

/// A test's MTP head for a container without one the plan prices: installed
/// on the turn's model, and the depth the turn drafts at.
struct Qwen4MTPHeadForTesting: Sendable {
    var depth: Int
    var install: @Sendable (Qwen4Model) throws -> Void
}

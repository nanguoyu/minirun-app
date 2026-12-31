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
    /// Where this conversation's serialized generation state lives on disk
    /// (`.qwen4session`). Nil when the caller does not persist session state.
    public let sessionFile: URL?
    /// Opt-in mid-chat thinking-level continuation (default `false`): when
    /// `true`, changing ``reasoningEffort`` between turns keeps the existing
    /// state and injects a system reasoning-effort turn before the new user
    /// message instead of re-prefilling from position 0.
    public let continuesAcrossThinkingSwitch: Bool
    /// Template-independent transcript history key before the new user message,
    /// populated when ``continuesAcrossThinkingSwitch`` is `true` (or to record
    /// transcript lineage on saved sessions).
    public let transcriptHistoryKeyBeforeUser: String?
    /// Template-independent transcript history key through the new user message.
    public let transcriptHistoryKeyThroughUser: String?
    /// Continuation token IDs to feed when ``continuesAcrossThinkingSwitch``
    /// is `true` and ``reasoningEffort`` changed from the previous turn
    /// (injects the new reasoning-effort system turn before the user message).
    public let thinkingSwitchContinuationTokenIDs: [Int]?

    public init(
        conversationID: String, historyKeyBeforeUser: String, historyKeyThroughUser: String,
        continuationTokenIDs: [Int], decodeAnswer: @escaping @Sendable ([Int]) -> String,
        reasoningEffort: Qwen4ReasoningEffort? = nil,
        sessionFile: URL? = nil,
        continuesAcrossThinkingSwitch: Bool = false,
        transcriptHistoryKeyBeforeUser: String? = nil,
        transcriptHistoryKeyThroughUser: String? = nil,
        thinkingSwitchContinuationTokenIDs: [Int]? = nil
    ) {
        self.conversationID = conversationID
        self.historyKeyBeforeUser = historyKeyBeforeUser
        self.historyKeyThroughUser = historyKeyThroughUser
        self.continuationTokenIDs = continuationTokenIDs
        self.decodeAnswer = decodeAnswer
        self.reasoningEffort = reasoningEffort
        self.sessionFile = sessionFile
        self.continuesAcrossThinkingSwitch = continuesAcrossThinkingSwitch
        self.transcriptHistoryKeyBeforeUser = transcriptHistoryKeyBeforeUser
        self.transcriptHistoryKeyThroughUser = transcriptHistoryKeyThroughUser
        self.thinkingSwitchContinuationTokenIDs = thinkingSwitchContinuationTokenIDs
    }

    /// Whether the turn thinks: any effort but `off`.
    public var thinks: Bool { reasoningEffort.map { $0 != .off } ?? false }
}

/// Opt-in switch for mid-chat thinking-level continuation. Default `false` so
/// changing thinking level keeps exact position-0 encoding unless explicitly
/// opted in via environment or `UserDefaults`.
public enum Qwen4ThinkingSwitchSetting {
    public static let defaultsKey = "minirun.development.qwen4ThinkingSwitchContinuation"
    public static let environmentKey = "MINIRUN_QWEN4_THINKING_SWITCH_CONTINUATION"
    public static let defaultValue = false

    public static func isEnabled(
        in defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if let raw = environment[environmentKey], !raw.isEmpty {
            return raw == "1" || raw.lowercased() == "true"
        }
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

/// A chain digest over a conversation's messages: what a held state stands
/// for, compared by value and never interpreted.
public enum Qwen4ChatHistory {
    /// The empty conversation under one chat template setting.
    public static func start(template: String) -> String {
        FileDigestComputer.sha256(of: Data("minirun-qwen4-chat-v1\u{0}\(template)".utf8))
    }

    /// The empty conversation keyed only by message transcript (independent of
    /// `reasoningEffort`), used by opt-in mid-chat thinking-level continuation.
    public static func transcriptStart() -> String {
        FileDigestComputer.sha256(of: Data("minirun-qwen4-transcript-v1".utf8))
    }

    /// Distinct history key for a state that continued across a mid-chat
    /// thinking-level switch, so it never masquerades as a position-0 encoding
    /// when opt-in continuation is disabled.
    public static func switchedKey(transcriptKey: String) -> String {
        FileDigestComputer.sha256(
            of: Data("minirun-qwen4-switched-v1\u{0}\(transcriptKey)".utf8))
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
        var transcriptHistoryKey: String?
        var reasoningEffort: String?
        /// The process footprint before the model was opened: the floor
        /// every turn's budget is measured from.
        let entryFootprintBytes: UInt64
        /// Live `MTLDevice.currentAllocatedSize` measured before the model was
        /// opened, preserved across held turns so the model's own weights are
        /// never double-counted in GPU working-set accounting.
        let entryGPUAllocatedBytes: UInt64

        init(
            conversationID: String, artifactKey: String, container: Qwen4Container,
            model: Qwen4Model, rung: Qwen4MemoryRung, session: Qwen4ChatSession,
            historyKey: String, transcriptHistoryKey: String? = nil,
            reasoningEffort: String? = nil, entryFootprintBytes: UInt64,
            entryGPUAllocatedBytes: UInt64 = 0
        ) {
            self.conversationID = conversationID
            self.artifactKey = artifactKey
            self.container = container
            self.model = model
            self.rung = rung
            self.session = session
            self.historyKey = historyKey
            self.transcriptHistoryKey = transcriptHistoryKey
            self.reasoningEffort = reasoningEffort
            self.entryFootprintBytes = entryFootprintBytes
            self.entryGPUAllocatedBytes = entryGPUAllocatedBytes
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var held: Held?

    /// Take the held conversation for a run, if it is this conversation's over
    /// this artifact; anything else held is released.
    static func take(conversationID: String, artifactKey: String) -> Held? {
        ActiveHeldModelStore.releaseOpenAIHeldModels()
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
        ActiveHeldModelStore.releaseOpenAIHeldModels()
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

    /// Release whatever is held across both App and OpenAI API surfaces.
    public static func releaseAll() {
        release(except: nil)
    }

    /// Release only the App's held Qwen4 conversation (non-recursive counterpart
    /// called by ``ActiveHeldModelStore``).
    static func releaseAppOnly() {
        lock.lock()
        let dropped = held != nil
        held = nil
        lock.unlock()
        if dropped { MLX.Memory.clearCache() }
    }

    /// Release what is held unless it is `conversationID`'s, and drop any held
    /// OpenAI API model so App and API models never coexist.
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
        ActiveHeldModelStore.releaseOpenAIHeldModels()
    }

    /// Clears MLX's idle buffer cache directly; invoked alongside
    /// ``releaseAll()`` under memory pressure when no run is active.
    public static func clearAcceleratorCache() {
        MLX.Memory.clearCache()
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
/// (Qwen4)** on the App's Development page overrides it.
///
/// Capability-driven default (`DECISIONS.md` entry 3): enabled whenever the OS
/// enforces a per-process memory limit OR `.everything` residency does not fit
/// within the device's balanced memory budget (60 % of physical RAM) or GPU
/// residency ceiling. That activates the held pool on bounded devices (8-12 GB
/// phones/tablets) and on 16-32 GB Macs where Qwen4's ~21.5 GB `.everything`
/// rung does not fit, while leaving 64 GB+ Macs with warm `.everything` / UBC.
public enum Qwen4ExpertPoolSetting {
    public static let defaultsKey = "minirun.development.holdQwen4Experts"

    /// Reference routed-expert footprint of Qwen4-35B-A3B (artifact A,
    /// ~18.12 GB) used when resolving policy defaults before a container is
    /// opened.
    public static let defaultRoutedExpertBytes: UInt64 = 18_119_393_280

    /// Reference non-expert resident footprint of Qwen4-35B-A3B (artifact A:
    /// dense layers + final mixer + output head + MTP dense, ~2.41 GB) used
    /// alongside ``defaultRoutedExpertBytes`` when resolving `F_NOCACHE` /
    /// overlap defaults before a container is opened.
    public static let defaultNonExpertModelBytes: UInt64 = 2_408_868_736

    /// Reference `.everything` budget threshold of Qwen4-35B-A3B (~21.5 GB:
    /// ~20.47 GB pinned dense + head + routed experts plus state and cache)
    /// used when resolving the default held-pool policy before a container
    /// census is opened.
    public static let defaultEverythingThresholdBytes: UInt64 = 21_500_000_000

    /// Capability-driven default: enabled whenever `processLimitBytes` is
    /// enforced OR `everythingRequiredBytes` exceeds either the balanced memory
    /// budget (60 % of `physicalMemoryBytes`) or `residencyCeilingBytes`.
    public static func defaultValue(
        physicalMemoryBytes: UInt64,
        processLimitBytes: UInt64?,
        residencyCeilingBytes: UInt64? = nil,
        everythingRequiredBytes: UInt64 = defaultEverythingThresholdBytes
    ) -> Bool {
        if processLimitBytes != nil { return true }
        let balancedBudgetBytes = physicalMemoryBytes / 5 * 3
        if everythingRequiredBytes > balancedBudgetBytes { return true }
        if let residency = residencyCeilingBytes, residency > 0,
            everythingRequiredBytes > residency
        {
            return true
        }
        return false
    }

    public static var defaultValue: Bool {
        defaultValue(
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes,
            residencyCeilingBytes: Qwen4MemoryPolicy.runningResidencyCeilingBytes)
    }

    public static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

/// Whether Qwen4 keeps its resident dense weights and head in physical memory
/// (`mlock`), so the system does not compress them
/// (``Qwen4ModelOptions/locksResidentWeights``); **Keep Qwen4 weights from
/// being compressed** on the Development page overrides it.
///
/// Capability-driven default (`DECISIONS.md` entry 3): enabled when the OS
/// enforces a per-process memory limit (`processLimitBytes != nil`) or when
/// memory pressure is elevated, off otherwise.
public enum Qwen4WeightLockSetting {
    public static let defaultsKey = "minirun.development.lockQwen4Weights"

    public static func defaultValue(
        processLimitBytes: UInt64? = StatedDeviceCeiling.runningProcessLimitBytes,
        underMemoryPressure: Bool = false
    ) -> Bool {
        processLimitBytes != nil || underMemoryPressure
    }

    public static var defaultValue: Bool {
        defaultValue(processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes)
    }

    public static func isEnabled(in defaults: UserDefaults = .standard) -> Bool {
        guard defaults.object(forKey: defaultsKey) != nil else { return defaultValue }
        return defaults.bool(forKey: defaultsKey)
    }
}

/// Whether Qwen4 keeps the held pool's slabs in physical memory too
/// (``Qwen4ModelOptions/locksHeldExperts``; **Keep held experts uncompressed
/// (Qwen4)** on the Development page overrides it).
///
/// Capability-driven default (`DECISIONS.md` entry 3): enabled when the OS
/// enforces a per-process memory limit (`processLimitBytes != nil`) or when
/// memory pressure is elevated, off otherwise.
public enum Qwen4HeldExpertLockSetting {
    public static let defaultsKey = "minirun.development.lockQwen4HeldExperts"

    public static func defaultValue(
        processLimitBytes: UInt64? = StatedDeviceCeiling.runningProcessLimitBytes,
        underMemoryPressure: Bool = false
    ) -> Bool {
        processLimitBytes != nil || underMemoryPressure
    }

    public static var defaultValue: Bool {
        defaultValue(processLimitBytes: StatedDeviceCeiling.runningProcessLimitBytes)
    }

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

    /// What a GPU's residency ceiling leaves for a turn's plan after deducting
    /// first-principles physical-item non-weight GPU consumers:
    ///
    /// - `max(entryFootprintBytes, entryGPUAllocatedBytes)`: live process
    ///   baseline and pre-existing `MTLDevice.currentAllocatedSize` before the
    ///   model opens (UI, CoreAnimation surfaces, runtime allocations).
    /// - `nonWeightGPUWorkingSetReserveBytes` (`Qwen4GPUResidencyAccounting`):
    ///   bounded physical reserve for compiled Metal pipelines, concurrent
    ///   command queues (`Kernels`, MLX, `PassSample`), and interactive
    ///   compositor surfaces — never a flat percentage of
    ///   `recommendedMaxWorkingSetSize` and never a device-model constant
    ///   (`DECISIONS.md` entry 3).
    ///
    /// Saturates at `0` and preserves `nil` as `nil` when the device states no
    /// residency limit.
    public static func effectiveResidencyCeilingBytes(
        _ residencyCeilingBytes: UInt64?,
        entryFootprintBytes: UInt64,
        entryGPUAllocatedBytes: UInt64 = 0,
        nonWeightGPUWorkingSetReserveBytes: UInt64 = Qwen4GPUResidencyAccounting.nonWeightWorkingSetReserveBytes
    ) -> UInt64? {
        Qwen4GPUResidencyAccounting.effectiveResidencyCeilingBytes(
            residencyCeilingBytes,
            entryFootprintBytes: entryFootprintBytes,
            entryGPUAllocatedBytes: entryGPUAllocatedBytes,
            nonWeightReserveBytes: nonWeightGPUWorkingSetReserveBytes)
    }

    public let model: ModelID
    public let chat: Qwen4ChatContext?
    /// The most of a plan's pinned weights this device's GPU keeps resident;
    /// nil when it states none.
    public let residencyCeilingBytes: UInt64?
    /// The device's memory policy, pricing the native decode pass when
    /// ``nativeDecode`` asks for it.
    public let policy: Qwen4MemoryPolicy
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
    /// Whether a turn's decode steps and, when it drafts, its verify passes
    /// go through the native pass (``Qwen4ModelOptions/nativeDecode``),
    /// priced in its plan (``Qwen4MemoryPolicy/nativeDecode``) and, for the
    /// verify passes' rows, in its MTP terms (``Qwen4MTPPlan/verifyTransientBytes``):
    /// a turn with it off lets go of a pass the held model made. A turn whose
    /// plan the pass cannot run on (the layers' dense weights streamed, or
    /// the routed experts streamed with no held pool) or that leaves too
    /// little for it (``Qwen4DialLadder/choice(budgetBytes:positions:blockTokens:holdsExperts:previousHeldExpertsPerLayer:)``)
    /// decodes through MLX's pass, at the rung the budget buys without it,
    /// and its summary says why. The Development page's switch in the App,
    /// off by default.
    public let nativeDecode: Bool
    /// Whether a native turn's steps run a layer's held experts while its
    /// missed ones are read (``Qwen4ModelOptions/nativeHitWhileMiss``); a
    /// held model takes each turn's. Means nothing while ``nativeDecode`` is
    /// off. The Development page's switch in the App, off by default.
    public let nativeHitWhileMiss: Bool
    /// Whether a native turn's steps read each layer's guessed experts while
    /// the layer's attention half runs (``Qwen4ModelOptions/nativePrefetch``),
    /// the held pool's staging slots priced in the plan
    /// (``Qwen4MemoryPlan/nativeExpertStagingBytes``); a held model takes
    /// each turn's. Means nothing while ``nativeDecode`` is off. The
    /// Development page's switch in the App, off by default.
    public let nativePrefetch: Bool
    /// Whether the resident weights are mapped clean from a container on
    /// internal non-removable storage and priced outside the footprint
    /// (``Qwen4ModelOptions/mapsCleanResidentTensors``,
    /// ``Qwen4ByteCensus/cleanMapping``); on in the product.
    public let mapsCleanResidentWeights: Bool
    /// Runtime quantization mode for Qwen4 Sparse Attention K and V cache
    /// blocks (`.bf16` default, `.q8`, `.q4`).
    public let kvQuantMode: Qwen4KVQuantMode
    /// The device terms of the held-expert rule (``Qwen4HeldExpertRule``),
    /// the running device's in the product; nil sizes the pool by the budget
    /// and the GPU's ceilings alone.
    public let heldExpertDevice: Qwen4HeldExpertRule.Device?
    /// Optional device-measured cost profile for adaptive held width sizing
    /// (``Qwen4HeldCostProfile``); nil falls back to pure memory-margin sizing.
    public let heldExpertCostProfile: Qwen4HeldCostProfile?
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
    /// Tests only: the turn's model reads every resident weight the plan
    /// counts as mapped clean, as when the system refuses the mappings, so
    /// the turn takes the shortfall path. False in the product.
    var refusesCleanMappingForTesting = false
    /// Tests only: bytes the turn counts its model as having mapped fewer
    /// than it did, as when the system refuses some of the mappings. 0 in
    /// the product.
    var mappingShortfallForTesting: UInt64 = 0
    /// Tests only: when `true`, sets `model.forceNativeFallbackForTesting`
    /// so runner suites over the 4-expert fixture can exercise native-switch
    /// lifecycle and MLX fallback reporting. False in the product.
    var forceNativeFallbackForTesting = false

    public init(
        model: ModelID = .qwen4_35BA3B,
        chat: Qwen4ChatContext? = nil,
        residencyCeilingBytes: UInt64? = GPUResidencyLimits.current().residencyCeilingBytes,
        policy: Qwen4MemoryPolicy = .current, source: Qwen4ContainerSource? = nil,
        publication: HuggingFaceRepoRef? = nil,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs,
        holdsRoutedExperts: Bool = Qwen4ExpertPoolSetting.isEnabled(),
        draftsWithMTP: Bool = Qwen4MTPSetting.isEnabled(),
        locksResidentWeights: Bool = Qwen4WeightLockSetting.isEnabled(),
        locksHeldExperts: Bool = Qwen4HeldExpertLockSetting.isEnabled(),
        heldExpertsByHand: Int? = Qwen4HeldWidthSetting.width(),
        nativeDecode: Bool = false,
        nativeHitWhileMiss: Bool = false,
        nativePrefetch: Bool = false,
        mapsCleanResidentWeights: Bool = true,
        kvQuantMode: Qwen4KVQuantMode? = nil,
        heldExpertDevice: Qwen4HeldExpertRule.Device? = .running,
        heldExpertCostProfile: Qwen4HeldCostProfile? = nil,
        memoryLockCalls: Qwen4MemoryLockCalls = .system,
        mtpEvidence: @escaping @Sendable (String, Bool) -> Qwen4MTPEvidence = {
            Qwen4MTPEvidence.forHead(sourceRevision: $0, thinking: $1)
        }
    ) {
        self.model = model
        self.nativeDecode = nativeDecode
        self.nativeHitWhileMiss = nativeHitWhileMiss
        self.nativePrefetch = nativePrefetch
        self.locksHeldExperts = locksHeldExperts
        self.heldExpertsByHand = heldExpertsByHand
        self.mapsCleanResidentWeights = mapsCleanResidentWeights
        self.heldExpertDevice = heldExpertDevice
        self.heldExpertCostProfile = heldExpertCostProfile
        self.mtpEvidence = mtpEvidence
        self.draftsWithMTP = draftsWithMTP
        self.locksResidentWeights = locksResidentWeights
        self.memoryLockCalls = memoryLockCalls
        self.chat = chat
        self.residencyCeilingBytes = residencyCeilingBytes
        var policy = kvQuantMode.map { policy.withKVQuantMode($0) } ?? policy
        if nativeDecode { policy.nativeDecode = true }
        if nativeDecode && nativePrefetch { policy.nativePrefetch = true }
        self.policy = policy
        self.kvQuantMode = policy.resolvedKVQuantMode
        self.source = source ?? Qwen4ProductArtifact.defaultSource(for: model)
        self.publication = publication ?? Qwen4ProductArtifact.defaultPublication(for: model)
        self.stopTokenIDs = stopTokenIDs
        self.holdsRoutedExperts = holdsRoutedExperts
    }

    public var capabilities: RunnerCapabilities {
        RunnerCapabilities(
            model: model,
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
            hasDraftHead: true,
            supportsKVQuantization: true)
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
                model, reason: "the MLX Qwen4 runtime requires Apple silicon")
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
                authority, source: source, publication: publication, model: model)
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
            modelID: model, request: request, handle: handle, chat: chat, policy: policy,
            source: source, publication: publication, stopTokenIDs: stopTokenIDs,
            residencyCeilingBytes: residencyCeilingBytes,
            holdsRoutedExperts: holdsRoutedExperts, draftsWithMTP: draftsWithMTP,
            locksResidentWeights: locksResidentWeights, locksHeldExperts: locksHeldExperts,
            heldExpertsByHand: heldExpertsByHand, nativeDecode: nativeDecode,
            nativeHitWhileMiss: nativeHitWhileMiss, nativePrefetch: nativePrefetch,
            mapsCleanResidentWeights: mapsCleanResidentWeights, heldExpertDevice: heldExpertDevice,
            heldExpertCostProfile: heldExpertCostProfile,
            memoryLockCalls: memoryLockCalls, mtpEvidence: mtpEvidence, latch: latch,
            reads: reads, payloadFlow: payloadFlow, continuation: continuation)
        engine.mtpHeadForTesting = mtpHeadForTesting
        engine.refusesCleanMappingForTesting = refusesCleanMappingForTesting
        engine.mappingShortfallForTesting = mappingShortfallForTesting
        engine.forceNativeFallbackForTesting = forceNativeFallbackForTesting
        continuation.onTermination = { _ in latch.cancel() }
        let thread = Thread {
            autoreleasepool {
                engine.run()
            }
        }
        thread.name = "minirun.qwen4-decode"
        thread.qualityOfService = .userInteractive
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
    let modelID: ModelID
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
    let nativeDecode: Bool
    let nativeHitWhileMiss: Bool
    let nativePrefetch: Bool
    let mapsCleanResidentWeights: Bool
    let heldExpertDevice: Qwen4HeldExpertRule.Device?
    let heldExpertCostProfile: Qwen4HeldCostProfile?
    let memoryLockCalls: Qwen4MemoryLockCalls
    let mtpEvidence: @Sendable (String, Bool) -> Qwen4MTPEvidence
    var mtpHeadForTesting: Qwen4MTPHeadForTesting?
    var refusesCleanMappingForTesting = false
    var mappingShortfallForTesting: UInt64 = 0
    var forceNativeFallbackForTesting = false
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
    private var ubcVictimCacheStart: Qwen4UBCVictimCacheStats?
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
    /// Which pass the turn's decode steps took, once the turn has run.
    private var decodePass: RunDecodePass?
    /// The read probe the turn made after its last decode step, when one of
    /// its steps took the native pass (``RunDecodePass/readProbe``).
    private var readProbe: RunReadProbe?
    /// Aggregate native held-walk command-buffer gaps summed over passes that
    /// measured them during this turn.
    private var aggregateWalkGaps: RunWalkGaps?

    init(
        modelID: ModelID = .qwen4_35BA3B,
        request: RunRequest, handle: RunHandleID, chat: Qwen4ChatContext?,
        policy: Qwen4MemoryPolicy, source: Qwen4ContainerSource,
        publication: HuggingFaceRepoRef, stopTokenIDs: [Int],
        residencyCeilingBytes: UInt64?, holdsRoutedExperts: Bool, draftsWithMTP: Bool = false,
        locksResidentWeights: Bool = false, locksHeldExperts: Bool = false,
        heldExpertsByHand: Int? = nil, nativeDecode: Bool = false, nativeHitWhileMiss: Bool = false,
        nativePrefetch: Bool = false, mapsCleanResidentWeights: Bool = true,
        heldExpertDevice: Qwen4HeldExpertRule.Device? = nil,
        heldExpertCostProfile: Qwen4HeldCostProfile? = nil,
        memoryLockCalls: Qwen4MemoryLockCalls = .system,
        mtpEvidence: @escaping @Sendable (String, Bool) -> Qwen4MTPEvidence = {
            Qwen4MTPEvidence.forHead(sourceRevision: $0, thinking: $1)
        },
        latch: RunCancellationLatch,
        reads: Qwen4RunReads = Qwen4RunReads(), payloadFlow: RunPayloadFlowMeter? = nil,
        continuation: AsyncThrowingStream<RunEvent, Error>.Continuation
    ) {
        self.modelID = modelID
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
        self.nativeDecode = nativeDecode
        self.nativeHitWhileMiss = nativeHitWhileMiss
        self.nativePrefetch = nativePrefetch
        self.mapsCleanResidentWeights = mapsCleanResidentWeights
        self.heldExpertDevice = heldExpertDevice
        self.heldExpertCostProfile = heldExpertCostProfile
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

    /// Bytes that stay live in `phys_footprint` during a held-pool resize:
    /// pinned weights excluding clean file-backed mmap pages, plus the held
    /// session state, old slabs, one resized layer's overlap, and native
    /// decode/verify buffers.
    static func liveBytesDuringHeldResize(
        pinnedBytes: UInt64,
        mappedResidentBytes: UInt64,
        sessionStateBytes: UInt64,
        currentHeldBytes: UInt64,
        heldExpertResizeBytes: UInt64,
        nativeBytes: UInt64
    ) -> UInt64 {
        let residentPinnedBytes =
            pinnedBytes > mappedResidentBytes ? pinnedBytes - mappedResidentBytes : 0
        return residentPinnedBytes + sessionStateBytes + currentHeldBytes
            + heldExpertResizeBytes + nativeBytes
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

    private enum ContinuationMatch {
        case exact(input: [Int], switchedLineage: Bool)
        case thinkingSwitch(input: [Int], previousEffort: String?, currentEffort: String?)

        var input: [Int] {
            switch self {
            case .exact(let input, _), .thinkingSwitch(let input, _, _): return input
            }
        }

        var isSwitchedLineage: Bool {
            switch self {
            case .exact(_, let switched): return switched
            case .thinkingSwitch: return true
            }
        }
    }

    private static func matchContinuation(
        historyKey: String?,
        transcriptHistoryKey: String?,
        reasoningEffort: String?,
        isUsable: Bool,
        chat: Qwen4ChatContext
    ) -> ContinuationMatch? {
        guard isUsable else { return nil }
        if historyKey == chat.historyKeyBeforeUser, !chat.continuationTokenIDs.isEmpty {
            return .exact(input: chat.continuationTokenIDs, switchedLineage: false)
        }
        guard chat.continuesAcrossThinkingSwitch,
            let expectedTranscript = chat.transcriptHistoryKeyBeforeUser,
            transcriptHistoryKey == expectedTranscript
        else { return nil }
        let currentEffort = chat.reasoningEffort?.rawValue
        if reasoningEffort == currentEffort {
            guard !chat.continuationTokenIDs.isEmpty else { return nil }
            return .exact(input: chat.continuationTokenIDs, switchedLineage: true)
        }
        guard let switchTokens = chat.thinkingSwitchContinuationTokenIDs, !switchTokens.isEmpty
        else { return nil }
        return .thinkingSwitch(
            input: switchTokens, previousEffort: reasoningEffort, currentEffort: currentEffort)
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
        _ = ProcessFileLimit.raiseIfNeeded()
        phase("preparing", stage: .preparing, detail: "opening the container")
        try checkCancelled()

        // What this conversation left, if it is held: its state continues
        // when its KV cache precision and history match this turn.
        // Even a chatless Qwen4 run must drop any held OpenAI API model first.
        if chat == nil {
            ActiveHeldModelStore.releaseOpenAIHeldModels()
        }
        var held = chat.flatMap {
            Qwen4HeldConversations.take(conversationID: $0.conversationID, artifactKey: artifactKey)
        }
        var continuationMatch: ContinuationMatch?
        var droppedHeld = false
        if let current = held, let chat {
            let expectedKVMode = policy.resolvedKVQuantMode
            if current.model.options.kvQuantMode != expectedKVMode
                || !current.session.matchesKVQuantMode(expectedKVMode)
            {
                lines.append(
                    "the held state's kv cache mode (\(current.model.options.kvQuantMode.rawValue)) "
                        + "differs from \(expectedKVMode.rawValue); it is prefilled again")
                held = nil
                droppedHeld = true
            } else if let match = Self.matchContinuation(
                historyKey: current.historyKey,
                transcriptHistoryKey: current.transcriptHistoryKey,
                reasoningEffort: current.reasoningEffort,
                isUsable: current.session.isUsable,
                chat: chat)
            {
                continuationMatch = match
            } else {
                lines.append("the held state does not continue this history; it is prefilled again")
                held = nil
                droppedHeld = true
            }
        }
        if droppedHeld {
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
        let entryGPUAllocated =
            held?.entryGPUAllocatedBytes ?? Qwen4GPUResidencyAccounting.currentGPUAllocatedBytes()
        let container = try held?.container
            ?? Qwen4ProductArtifact.openContainer(
                authority, source: source, publication: publication, model: modelID)
        let sessionBinding = Qwen4SessionBinding(
            sourceRepository: container.manifest.sourceRepository,
            sourceRevision: container.manifest.sourceRevision,
            publicationRevision: authority.evidence.repository.revision,
            treeIdentity: authority.evidence.treeIdentity)
        var restoredSession: Qwen4ChatSession?
        if held == nil, let chat, let sessionFile = chat.sessionFile,
            FileManager.default.fileExists(atPath: sessionFile.path)
        {
            let restoreStarted = MonotonicClock.now()
            let attentionWindow = Swift.max(
                0, (container.mtpExpertUnits.isEmpty ? 0 : Qwen4MTPPlan.verifyRows) - 1)
            do {
                let restored = try Qwen4SessionState.restore(
                    from: sessionFile,
                    container: container,
                    binding: sessionBinding,
                    activationDType: .bfloat16,
                    rowDequantization: .scaleDType,
                    rollbackWindow: 0,
                    attentionRollbackWindow: attentionWindow,
                    kvQuantMode: policy.resolvedKVQuantMode)
                if let match = Self.matchContinuation(
                    historyKey: restored.historyKey,
                    transcriptHistoryKey: restored.transcriptHistoryKey,
                    reasoningEffort: restored.reasoningEffort,
                    isUsable: true,
                    chat: chat)
                {
                    restoredSession = try Qwen4ChatSession(
                        restored: restored, stopTokenIDs: stopTokenIDs)
                    continuationMatch = match
                    let restoreSeconds = MonotonicClock.seconds(since: restoreStarted)
                    lines.append(
                        "session: restored \(restored.state.position) positions from "
                            + "\(sessionFile.lastPathComponent) in "
                            + String(format: "%.2f", restoreSeconds) + " s")
                    continuation.yield(.log(lines.last!))
                } else {
                    lines.append(
                        "session: \(sessionFile.lastPathComponent) does not continue this history; "
                            + "it is prefilled again")
                    continuation.yield(.log(lines.last!))
                    MLX.Memory.clearCache()
                }
            } catch {
                lines.append(
                    "session: refused \(sessionFile.lastPathComponent) (\(error)); "
                        + "it is prefilled again")
                continuation.yield(.log(lines.last!))
                MLX.Memory.clearCache()
            }
        }
        if case .thinkingSwitch(let switchInput, let previousEffort, let currentEffort) =
            continuationMatch
        {
            lines.append(
                "thinking-switch: continued across \(previousEffort ?? "unknown") -> "
                    + "\(currentEffort ?? "unknown") (\(switchInput.count) continuation ids "
                    + "instead of \(promptIDs.count))")
            continuation.yield(.log(lines.last!))
        }
        // How much the device may hold: its terms and this turn's floor. The
        // weights it maps clean stay in physical memory when it locks them;
        // this runner sets no wired limit that would wire them (its
        // `recommendedLimitBytes` below is not opted in).
        let heldRule = heldExpertDevice.map {
            Qwen4HeldExpertRule(
                device: $0, entryFootprintBytes: entryFootprint,
                availableAtStartBytes: atStart?.availableBytes,
                mappedBytesStayResident: locksResidentWeights,
                costProfile: heldExpertCostProfile)
        }
        // A turn that does not take the native pass lets go of the one the
        // held model made on an earlier turn before its plan is priced, so
        // the plan, the dial and the reply limit all price by the switch.
        if !nativeDecode, let model = held?.model, model.nativeDecodeBytes > 0 {
            model.releaseNativeDecode()
            lines.append("native: the held model's pass let go; this turn decodes through MLX")
        }
        // So do the staging slots of a turn that read guesses ahead.
        if !(nativeDecode && nativePrefetch), let model = held?.model, model.options.nativePrefetch {
            try model.setNativePrefetch(false)
        }
        let effectiveResidencyCeiling = Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
            residencyCeilingBytes,
            entryFootprintBytes: entryFootprint,
            entryGPUAllocatedBytes: entryGPUAllocated)
        if let rawCeiling = residencyCeilingBytes, let effective = effectiveResidencyCeiling {
            lines.append(
                "residency: \(effective) B of \(rawCeiling) B "
                    + "(entry \(entryFootprint) B, gpu \(entryGPUAllocated) B, "
                    + "reserve \(Qwen4GPUResidencyAccounting.nonWeightWorkingSetReserveBytes) B)")
        }
        let ladder = try Qwen4DialLadder(
            container: container, policy: policy,
            residencyCeilingBytes: effectiveResidencyCeiling,
            heldExpertRule: heldRule, heldExpertsByHand: heldExpertsByHand,
            mapsCleanFiles: mapsCleanResidentWeights)

        // The turn's input and the positions the conversation reaches.
        let activeSession = held?.session ?? restoredSession
        let continued = activeSession != nil
        let input = continuationMatch?.input ?? promptIDs
        let positions: Int
        let block: Int
        if let activeSession {
            positions = activeSession.positions(
                afterTurnOf: input, maxNewTokens: request.maximumNewTokens)
            block = activeSession.fedTokenIDs(for: input).count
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
            // The minimum the dial refuses below: the floor without the
            // native pass, which admission takes.
            let floor = ladder.withoutNativePass.plan(.floor, positions: positions)
            if positions > container.config.maximumPositionCount {
                throw RunError.promptNotSupported(
                    reason: "this conversation would reach \(positions) positions; Qwen4 holds "
                        + "\(container.config.maximumPositionCount)")
            }
            throw RunError.budgetBelowMinimum(
                declared: budget, minimum: floor.requiredBytes, model: modelID)
        }
        let plan = chosen.plan
        // The pass where the plan holds it; where it does not, this turn
        // decodes through MLX at the same rung, and a pass the held model
        // made is let go, since the plan does not price it.
        let turnIsNative = nativeDecode && plan.nativeDecodeBytes != nil
        // Guesses are read ahead only where the plan prices their slots.
        let turnPrefetches = turnIsNative && nativePrefetch && plan.nativeExpertStagingBytes != nil
        if nativeDecode, !turnIsNative {
            let why =
                ladder.nativePassRefusal(
                    budgetBytes: budget, positions: positions, blockTokens: block,
                    holdsExperts: holdsRoutedExperts, previousHeldExpertsPerLayer: previousHeld)
                ?? "the plan at \(plan.rung.rawValue) prices no pass"
            if let model = held?.model, model.nativeDecodeBytes > 0 { model.releaseNativeDecode() }
            lines.append("native: \(why); this turn decodes through MLX")
            continuation.yield(.log(lines.last!))
        }
        let mtp = chosen.mtp
        // A turn that drafts nothing prices no rows buffers for a native
        // verify pass (`Qwen4MTPPlan.terms`), so those the held model made
        // on a turn that drafted go: Draft ahead turned off, or the terms no
        // longer fit.
        if mtp.depth == 0, let model = held?.model, model.nativeVerifyBytes > 0 {
            model.releaseNativeVerifyRows()
            lines.append("native: the held model's verify rows let go; this turn drafts nothing")
            continuation.yield(.log(lines.last!))
        }
        let heldNote =
            plan.heldExpertsPerLayer > 0
            ? ", holds \(plan.heldExpertsPerLayer)/\(container.config.routedExpertCount) experts/layer"
            : ""
        let continuationLabel =
            held != nil
            ? "continued from the held state"
            : restoredSession != nil
                ? "continued from the saved session"
                : "prefilled from the conversation"
        let kvNote =
            policy.resolvedKVQuantMode == .bf16 ? "" : ", kv \(policy.resolvedKVQuantMode.rawValue)"
        lines.append(
            "plan: \(plan.rung.rawValue), \(plan.contextPositions) positions, passes of "
                + "\(plan.passTokens)\(heldNote)\(kvNote), requires \(plan.requiredBytes) B of \(budget) B; "
                + continuationLabel)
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
        if turnIsNative { MLX.Memory.clearCache() }
        let model: Qwen4Model
        let preservedSession = activeSession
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
                    let liveWithOldAndNewLayer = Self.liveBytesDuringHeldResize(
                        pinnedBytes: plan.pinnedBytes,
                        mappedResidentBytes: plan.mappedResidentBytes,
                        sessionStateBytes: UInt64(current.session.state.residentBytes),
                        currentHeldBytes: ladder.census.heldExpertBytes(width: currentHeld),
                        heldExpertResizeBytes: plan.heldExpertResizeBytes,
                        nativeBytes: UInt64(model.nativeDecodeBytes + model.nativeVerifyBytes))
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
            options.kvQuantMode = policy.resolvedKVQuantMode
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
            options.expertsBypassFileCache = policy.resolvedExpertsBypassFileCache(
                routedExpertBytes: ladder.census.routedExpertBytes,
                nonExpertModelBytes: ladder.census.nonExpertModelBytes,
                isResident: residency.pinsExperts)
            options.expertsUseUBCVictimCache = policy.resolvedExpertsUseUBCVictimCache(
                routedExpertBytes: ladder.census.routedExpertBytes,
                nonExpertModelBytes: ladder.census.nonExpertModelBytes,
                isResident: residency.pinsExperts)
            options.mapsCleanResidentTensors =
                mapsCleanResidentWeights && container.isOnInternalNonRemovableStorage
                && !refusesCleanMappingForTesting
            options.nativeDecode = turnIsNative
            options.nativeHitWhileMiss = nativeHitWhileMiss
            options.nativePrefetch = turnPrefetches
            options.residencyReservedHeadroomBytes =
                Qwen4GPUResidencyAccounting.totalReservedHeadroomBytes(
                    entryFootprintBytes: entryFootprint,
                    entryGPUAllocatedBytes: entryGPUAllocated)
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
        if model.options.nativeDecode != turnIsNative {
            model.setNativeDecode(turnIsNative)
        }
        if model.options.nativeHitWhileMiss != nativeHitWhileMiss {
            model.setNativeHitWhileMiss(nativeHitWhileMiss)
        }
        if model.options.nativePrefetch != turnPrefetches {
            try model.setNativePrefetch(turnPrefetches)
        }
        // The model counts its native and fallback steps, and the layers that
        // overlapped or guessed, over its life; the record states this turn's.
        let nativeStepsAtStart = model.nativeDecodeSteps
        let fallbackStepsAtStart = model.nativeDecodeFallbackSteps
        let overlappedAtStart = model.nativeOverlappedLayers
        let prefetchAtStart = Self.expertPrefetch(model)
        let nativeVerifiesAtStart = model.nativeVerifyPasses
        let fallbackVerifiesAtStart = model.nativeVerifyFallbackPasses
        defer {
            let nativeVerifies = model.nativeVerifyPasses - nativeVerifiesAtStart
            var pass = RunDecodePass(
                // The pass that ran: native once a step or a verify took it.
                pass: model.nativeDecodeSteps > nativeStepsAtStart || nativeVerifies > 0 ? .native : .mlx,
                nativeSteps: model.nativeDecodeSteps - nativeStepsAtStart,
                fallbackSteps: model.nativeDecodeFallbackSteps - fallbackStepsAtStart,
                verifyPasses: mtpCycles, nativeBytes: UInt64(model.nativeDecodeBytes),
                plannedNativeBytes: plan.nativeDecodeBytes ?? 0,
                overlappedLayers: nativeDecode && nativeHitWhileMiss
                    ? model.nativeOverlappedLayers - overlappedAtStart : nil)
            pass.readProbe = readProbe
            if turnPrefetches {
                pass.prefetch = Self.expertPrefetch(model).subtracting(prefetchAtStart)
            }
            decodePass = pass
            if nativeDecode {
                lines.append(
                    "native: \(pass.nativeSteps) decode steps, \(pass.fallbackSteps) through MLX, "
                        + "\(pass.verifyPasses) verify passes, \(nativeVerifies) native and "
                        + "\(model.nativeVerifyFallbackPasses - fallbackVerifiesAtStart) through MLX; "
                        + "\(pass.nativeBytes) B held (planned \(pass.plannedNativeBytes) B), rows "
                        + "\(model.nativeVerifyBytes) B"
                        + (pass.overlappedLayers.map { "; held experts ran during reads at \($0) layers" } ?? "")
                        + (pass.prefetch.map {
                            "; guesses read ahead at \($0.guessedLayers) layers (\($0.ledLayers) before "
                                + "the layer's front finished), \($0.guessReads) experts read, "
                                + "\($0.covered) of \($0.misses) misses covered, \($0.skipped) skipped"
                        } ?? ""))
            }
        }
        // The plan left out of the budget what the census says the model maps
        // clean. Whatever was read into memory instead (a mapping the system
        // refused, a pointer MLX would not wrap) is paid for out of the held
        // pool before the first pass fills it, or the turn is refused.
        let plannedMapped =
            plan.mappedResidentBytes + (mtp.depth > 0 ? ladder.census.cleanMapping.mtpDenseBytes : 0)
        let modelMapped = UInt64(model.mappedResidentBytes)
        let mapped = modelMapped > mappingShortfallForTesting ? modelMapped - mappingShortfallForTesting : 0
        if mapped < plannedMapped {
            let shortfall = plannedMapped - mapped
            guard
                let width = Self.heldWidthCoveringMappingShortfall(
                    plan: plan, mtpBytes: mtp.bytes, census: ladder.census, budgetBytes: budget,
                    shortfallBytes: shortfall)
            else {
                throw RunError.budgetBelowMinimum(
                    declared: budget, minimum: plan.requiredBytes + mtp.bytes + shortfall,
                    model: modelID)
            }
            if width != plan.heldExpertsPerLayer {
                MLX.Memory.clearCache()
                try model.setHeldExpertsPerLayer(width, streamingSlots: streamingSlots)
            }
            lines.append(
                "storage: clean mmap \(mapped) B of the \(plannedMapped) B planned; "
                    + "\(shortfall) B read into memory, held experts \(plan.heldExpertsPerLayer) -> "
                    + "\(width) a layer")
            continuation.yield(.log(lines.last!))
        }
        let wiredResidencyCeiling =
            effectiveResidencyCeiling
            ?? Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                GPUResidencyLimits.current().residencyCeilingBytes,
                entryFootprintBytes: entryFootprint,
                entryGPUAllocatedBytes: entryGPUAllocated)
        let wiredLimitTarget = Qwen4WiredMemory.recommendedLimitBytes(
            pinnedBytes: plan.pinnedBytes + (mtp.depth > 0 ? ladder.census.mtpDenseBytes : 0),
            heldExpertBytes: plan.heldExpertBytes,
            mlxCacheBytes: plan.mlxCacheBytes,
            holdsRoutedExperts: plan.heldExpertsPerLayer > 0,
            residencyCeilingBytes: wiredResidencyCeiling,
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
        let ubcEnabled = model.experts.ubcVictimCacheStats?.enabled == true
        lines.append(
            "storage: expert F_NOCACHE \(model.experts.expertsBypassFileCache ? "on" : "off"), "
                + "UBC victim cache \(ubcEnabled ? "on" : "off"), "
                + "clean mmap \(model.mappedResidentBytes) B (planned \(plannedMapped) B), "
                + "wired limit \(wiredLease?.appliedBytes ?? 0) B")
        continuation.yield(.log(lines.last!))
        if let head = mtpHeadForTesting, model.mtpHead == nil {
            try head.install(model)
        }
        model.forceNativeFallbackForTesting = forceNativeFallbackForTesting
        // Build the native decode pass, fused head, and (when drafting) multi-row
        // verify + native MTP pipelines during `preparing` so p[0]/p[1] incur no
        // cold Metal compilation stall.
        let effectiveMTPDepth = mtpHeadForTesting?.depth ?? mtp.depth
        let firstDecodePosition =
            (preservedSession?.state.position ?? 0)
            + (preservedSession?.fedTokenIDs(for: input).count ?? input.count)
        if turnIsNative, request.maximumNewTokens > 1 {
            try model.prepareNativeDecode(
                withMTP: effectiveMTPDepth > 0, startPosition: firstDecodePosition)
        }
        expertStore = model.experts
        // The first pass line counts the reads from here on, not an earlier
        // turn's.
        _ = model.experts.takeExpertReadWindow()
        routedLayerCount = container.config.numberOfLayers
        prefillTileStart = model.experts.tileCounts(.prefill) ?? DeepSeekV41ExpertTileCounts()
        decodeTileStart = model.experts.tileCounts(.decode) ?? DeepSeekV41ExpertTileCounts()
        evictionsStart = model.experts.tileEvictions
        ubcVictimCacheStart = model.experts.ubcVictimCacheStats
        lines.append(Self.streamLine(plan, schedule: model.streamSchedule))
        continuation.yield(.log(lines.last!))
        continuation.yield(
            .accepted(
                RunAcceptance(
                    handle: handle, model: modelID,
                    declaredBudgetBytes: request.memoryBudgetBytes,
                    effectiveKnobs: Self.effectiveKnobs(
                        request.knobs, plan: plan, schedule: model.streamSchedule,
                        headTileRows: container.headLayout.geometry.rows),
                    artifactRoot: request.artifact.root.path, startedAt: startedAt,
                    residency: Self.residency(plan: plan, model: model, mtp: mtp))))
        let session = try preservedSession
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
        // Before the turn's clock starts: the short FMA chain each decode
        // pass runs after its seconds, for the pass lines. A device it does
        // not compile on is named, and the reply goes on without it.
        do {
            try model.preparePassFMASample()
        } catch {
            lines.append("FMA sample: \(error)")
            continuation.yield(.log(lines.last!))
        }
        var turnStarted = MonotonicClock.now()
        // The FMA samples' host seconds so far: each token's seconds leave
        // out those taken since the token before.
        var sampledAtPreviousToken = model.fmaSampleHostSeconds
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
                let sampled = model.fmaSampleHostSeconds
                let seconds = max(
                    0, MonotonicClock.seconds(since: turnStarted) - (sampled - sampledAtPreviousToken))
                sampledAtPreviousToken = sampled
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
                if let walk = Self.runWalkGaps(timings.walk) {
                    aggregateWalkGaps = aggregateWalkGaps.map { $0.adding(walk) } ?? walk
                }
                let reads = expertStore?.takeExpertReadWindow().map(Self.runExpertReads)
                if let summary = Self.phaseSummary(
                    prefill: prefill, passIndex: prefill ? 0 : generated.count, passes: passes,
                    seconds: seconds, timings: timings, drafted: cycle?.drafted,
                    accepted: cycle?.accepted, expertReads: reads)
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
        let turnSwitchedLineage = continuationMatch?.isSwitchedLineage ?? false

        func persistAndMakeHeld(
            chat: Qwen4ChatContext, answerText: String
        ) -> Qwen4HeldConversations.Held {
            let nextTranscriptKey = chat.transcriptHistoryKeyThroughUser.map {
                Qwen4ChatHistory.adding(role: "assistant", text: answerText, to: $0)
            }
            let nextHistoryKey: String
            if turnSwitchedLineage, let nextTranscriptKey {
                nextHistoryKey = Qwen4ChatHistory.switchedKey(transcriptKey: nextTranscriptKey)
            } else {
                nextHistoryKey = Qwen4ChatHistory.adding(
                    role: "assistant", text: answerText, to: chat.historyKeyThroughUser)
            }
            let effortName = chat.reasoningEffort?.rawValue
            if let sessionFile = chat.sessionFile, session.isUsable, session.state.position > 0 {
                let saveStarted = MonotonicClock.now()
                do {
                    let saved = try Qwen4SessionState.snapshot(
                        state: session.state,
                        consumedTokenIDs: session.consumedTokenIDs,
                        pendingTokenID: session.pendingTokenID,
                        turnCount: session.turnCount,
                        historyKey: nextHistoryKey,
                        transcriptHistoryKey: nextTranscriptKey,
                        reasoningEffort: effortName,
                        model: model,
                        binding: sessionBinding,
                        to: sessionFile)
                    let saveSeconds = MonotonicClock.seconds(since: saveStarted)
                    lines.append(
                        "session: saved \(saved.positions) positions (\(saved.fileBytes) B) to "
                            + "\(sessionFile.lastPathComponent) in "
                            + String(format: "%.2f", saveSeconds) + " s")
                    continuation.yield(.log(lines.last!))
                } catch {
                    lines.append("session: snapshot refused (\(error))")
                    continuation.yield(.log(lines.last!))
                }
            }
            return Qwen4HeldConversations.Held(
                conversationID: chat.conversationID, artifactKey: artifactKey,
                container: container, model: model, rung: plan.rung, session: session,
                historyKey: nextHistoryKey, transcriptHistoryKey: nextTranscriptKey,
                reasoningEffort: effortName, entryFootprintBytes: entryFootprint,
                entryGPUAllocatedBytes: entryGPUAllocated)
        }

        let turn: Qwen4ChatSession.Turn
        do {
            turn = try session.respond(
                model: model, to: input, maxNewTokens: request.maximumNewTokens,
                passTokens: plan.passTokens,
                mtpDepth: mtpHeadForTesting?.depth ?? mtp.depth,
                mtpGate: mtpHeadForTesting.map(\.gate) ?? mtp.gate, observer: observer)
        } catch let stopped as Qwen4ChatSession.Stopped {
            // Stopped between two decode steps (prefill completed) the state is
            // whole, and the chat will record what was generated; keep it in RAM
            // and on disk for the next turn. A stop before prefill ran did not
            // consume this turn, so leave any prior state untouched.
            if stopped.underlying is Cancelled, stopped.prefillCompleted, session.isUsable,
                let chat, let decode
            {
                Qwen4HeldConversations.hold(
                    persistAndMakeHeld(chat: chat, answerText: decode(stopped.generatedTokenIDs)))
            }
            throw stopped
        }
        finishReason = turn.finishReason
        // Once the reply's last decode step is done and its last id
        // reported: a plain read of what the native pass reads and the FMA
        // probes, for the record's end line. A failed probe is named and
        // leaves the reply.
        do {
            readProbe = try Self.replyReadProbe(model: model, nativeStepsAtStart: nativeStepsAtStart)
        } catch {
            lines.append("read probe: \(error)")
            continuation.yield(.log(lines.last!))
        }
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
        return persistAndMakeHeld(chat: chat, answerText: decode(turn.generatedTokenIDs))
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

    /// The held width a turn takes when its model mapped `shortfallBytes`
    /// fewer clean than its plan left out of the budget: the plan's own when
    /// the budget holds the shortfall beside the plan and `mtpBytes`;
    /// otherwise the widest narrower pool whose saving covers the excess,
    /// down to one token's experts; nil when none does (no pool, or not
    /// enough of one).
    static func heldWidthCoveringMappingShortfall(
        plan: Qwen4MemoryPlan, mtpBytes: UInt64, census: Qwen4ByteCensus, budgetBytes: UInt64,
        shortfallBytes: UInt64
    ) -> Int? {
        let need = plan.requiredBytes + mtpBytes + shortfallBytes
        guard need > budgetBytes else { return plan.heldExpertsPerLayer }
        let excess = need - budgetBytes
        let width = plan.heldExpertsPerLayer
        guard width > census.expertsPerToken else { return nil }
        let held = census.heldExpertBytes(width: width)
        for narrower in stride(from: width - 1, through: census.expertsPerToken, by: -1)
        where held - census.heldExpertBytes(width: narrower) >= excess {
            return narrower
        }
        return nil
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
        if let adaptive = choice.adaptiveWidth { line += ", adaptive \(adaptive)" }
        if let stated = choice.statedWidth { line += ", by hand \(stated)" }
        return line
    }

    /// The run log's line for drafting.
    static func mtpLine(_ mtp: Qwen4MTPPlan) -> String {
        mtp.depth > 0
            ? "mtp: depth \(mtp.depth)" + (mtp.gate.map { ", gate \($0)" } ?? "")
                + ", \(mtp.bytes) B priced (head \(mtp.headDenseBytes) B); " + mtp.reason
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

    /// The read probe a reply makes once its last decode step is done, when
    /// one of its steps took the native pass (``Qwen4Model/probeNativeRead()``);
    /// nil when none did.
    static func replyReadProbe(model: Qwen4Model, nativeStepsAtStart: Int) throws -> RunReadProbe? {
        model.nativeDecodeSteps > nativeStepsAtStart ? try model.probeNativeRead() : nil
    }

    /// What `model`'s native steps read ahead of their layers' routing over
    /// its life (``Qwen4ModelOptions/nativePrefetch``): its layer counts and
    /// its held pool's staging counts.
    static func expertPrefetch(_ model: Qwen4Model) -> RunExpertPrefetch {
        let staged = model.experts.stagingCounts ?? Qwen4ExpertSlabPool.StagingCounts()
        return RunExpertPrefetch(
            guessedLayers: model.nativeGuessedLayers, ledLayers: model.nativeLedLayers,
            guessReads: staged.reads, skipped: staged.skipped, failed: staged.failed,
            misses: staged.misses, covered: staged.covered)
    }

    /// The pass line's form of a pool's read window.
    static func runExpertReads(_ window: Qwen4ExpertReadWindow) -> RunExpertReads {
        RunExpertReads(
            tileReads: window.tileReads, bundleReads: window.bundleReads,
            missedExperts: window.missedExperts, bytes: window.bytes,
            readSeconds: window.readSeconds, queueSeconds: window.queueSeconds,
            maxInFlight: window.maxInFlight)
    }

    /// Converts a pass's ``Qwen4WalkGaps`` into ``RunWalkGaps``, or `nil` when
    /// no native held walk ran during the pass.
    static func runWalkGaps(_ walk: Qwen4WalkGaps) -> RunWalkGaps? {
        guard walk.buffers > 0 || walk.gaps > 0 || walk.waits > 0 || walk.aheadBuffers > 0 else {
            return nil
        }
        return RunWalkGaps(
            buffers: walk.buffers,
            gaps: walk.gaps,
            gpuIdleSeconds: walk.gpuIdleSeconds,
            waits: walk.waits,
            wakeSeconds: walk.wakeSeconds,
            settleSeconds: walk.settleSeconds,
            routingSeconds: walk.routingSeconds,
            prefetchSeconds: walk.prefetchSeconds,
            operandSeconds: walk.operandSeconds,
            bindSeconds: walk.bindSeconds,
            hitsSeconds: walk.hitsSeconds,
            pleSeconds: walk.pleSeconds,
            encodeSeconds: walk.encodeSeconds,
            commitSeconds: walk.commitSeconds,
            aheadBuffers: walk.aheadBuffers,
            aheadSeconds: walk.aheadSeconds,
            launchSeconds: walk.launchSeconds)
    }

    /// Converts a turn's ``Qwen4UBCVictimCacheStats`` delta into
    /// ``RunUBCVictimCacheStats``.
    static func runUBCVictimCacheStats(
        _ stats: Qwen4UBCVictimCacheStats, cachedFileOpens: Int
    ) -> RunUBCVictimCacheStats {
        RunUBCVictimCacheStats(
            enabled: stats.enabled,
            ghostHits: stats.ghostHits,
            cachedReads: stats.cachedReads,
            nocacheReads: stats.nocacheReads,
            breakerTrips: stats.breakerTrips,
            circuitBreakerActive: stats.circuitBreakerActive,
            cachedFileOpens: cachedFileOpens,
            peakCompressedBytes: stats.peakCompressedBytes)
    }

    /// Where a pass's time went, from ``Qwen4PassTimings``: the brackets the
    /// pass has without profiling, each its own term, and the rest left as
    /// the residual, with how its experts were read where the pool counted
    /// it, and beside the pass, for the native pass, the GPU's seconds
    /// executing its layers and its host waits
    /// (``RunPhaseTermName/nativeLayerGPU``), and the layers it timed
    /// dispatch by dispatch (``RunPhaseSummary/dispatchProfiles``). Nil when
    /// no bracket measured anything.
    static func phaseSummary(
        prefill: Bool, passIndex: Int, passes: Int, seconds: Double, timings: Qwen4PassTimings,
        drafted: Int? = nil, accepted: Int? = nil, expertReads: RunExpertReads? = nil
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
            (
                RunPhaseTermName.gpuWait, timings.layerEvalSeconds,
                timings.layerWaits > 0 ? timings.layerWaits : layers
            ),
            (RunPhaseTermName.outputHeadCompute, timings.headComputeSeconds, nil),
            (RunPhaseTermName.mtpDraft, timings.mtpDraftSeconds, nil),
            (RunPhaseTermName.mtpRollback, timings.mtpRollbackSeconds, nil),
        ]
        var terms = candidates.filter { $0.1.isFinite && $0.1 > 0 }.map {
            RunPhaseTerm(name: $0.0, seconds: $0.1, count: $0.2)
        }
        guard !terms.isEmpty else { return nil }
        // The native pass's own GPU seconds and the command buffers the host
        // waited for, beside the pass: they overlap the brackets above.
        // Absent on MLX's pass, which measures neither.
        if timings.layerGPUSeconds.isFinite, timings.layerGPUSeconds > 0 || timings.layerWaits > 0 {
            terms.append(
                RunPhaseTerm(
                    name: RunPhaseTermName.nativeLayerGPU, seconds: timings.layerGPUSeconds,
                    count: timings.layerWaits, isInsidePass: false))
        }
        // A reply's first native decode pass: one layer of each kind,
        // dispatch by dispatch.
        let profiles = timings.nativeDispatchProfiles.map { profile in
            RunDispatchProfile(
                layer: profile.layer, kind: profile.kind,
                dispatches: zip(profile.names, zip(profile.gpuSeconds, profile.readBytes)).map {
                    RunDispatchProfile.Dispatch(name: $0.0, gpuSeconds: $0.1.0, readBytes: $0.1.1)
                })
        }
        return RunPhaseSummary(
            passKind: prefill ? .prefill : .decode, passIndex: passIndex,
            passCount: max(1, passes), passSeconds: seconds, terms: terms,
            draftedTokens: drafted, acceptedDrafts: accepted, expertReads: expertReads,
            dispatchProfiles: profiles.isEmpty ? nil : profiles, fmaSample: timings.fmaSample,
            walkGaps: Self.runWalkGaps(timings.walk))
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
        var ubcVictimCache: RunUBCVictimCacheStats?
        if let ubcRaw = expertStore?.ubcVictimCacheStats, ubcRaw.enabled {
            let ubc = ubcVictimCacheStart.map { ubcRaw.subtracting($0) } ?? ubcRaw
            ubcVictimCache = Self.runUBCVictimCacheStats(ubc, cachedFileOpens: ubcRaw.cachedFileOpens)
            let pct = String(format: "%.1f%%", ubc.ghostHitRate * 100)
            lines.append(
                "ubc-victim: ghost hits \(ubc.ghostHits)/\(ubc.totalReads) (\(pct)), "
                    + "cached \(ubc.cachedReads), nocache \(ubc.nocacheReads), "
                    + "cached FDs \(ubcRaw.cachedFileOpens), breaker trips \(ubc.breakerTrips)"
                    + (ubc.circuitBreakerActive ? " (active)" : ""))
        }
        // The digest of the logits the last id was chosen from, computed once
        // here from the array the pass already read back.
        let finalLogits = cancelled ? [] : (lastLogitsProvider?() ?? [])
        lastLogitsProvider = nil
        let digest = !cancelled && !finalLogits.isEmpty && !generated.isEmpty
            ? RunLogitsDigest(tokenIndex: generated.count - 1, hex: Self.logitsDigest(finalLogits))
            : nil
        var summary = RunSummary(
            handle: handle, model: modelID, tokenIDs: generated, text: nil,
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
        summary.decodePass = decodePass
        summary.ubcVictimCache = ubcVictimCache
        summary.walkGaps = aggregateWalkGaps
        summary.gpuCapabilities = MetalCapabilities.current()
        return summary
    }
}

/// A test's MTP head for a container without one the plan prices: installed
/// on the turn's model, and the depth the turn drafts at.
struct Qwen4MTPHeadForTesting: Sendable {
    var depth: Int
    /// The margin gate the turn's chains stop by; nil drafts to the depth.
    var gate: Qwen4MTPGate? = nil
    var install: @Sendable (Qwen4Model) throws -> Void
}

import Foundation
import MinirunKit

/// A conversation, and everything that decides how its turns run.
///
/// The settings live **here** rather than in the app's global settings on
/// purpose: a budget, a model and a token ceiling are statements about a run,
/// and a run belongs to a conversation. Global settings may only supply the
/// values a *new* conversation starts from — they are copied at creation and
/// never consulted again, so changing a default cannot retroactively change what
/// an existing chat was run under. That is the same invariant the memory dial
/// enforces inside one run (§5.3, "stated at start"), one level up.
struct Conversation: Codable, Equatable, Sendable, Identifiable {

    let id: UUID
    /// Derived from the first user message unless the operator renamed it.
    var title: String
    /// True once a human has typed a title; derivation stops touching it.
    var titleIsCustom: Bool
    let createdAt: Date
    var updatedAt: Date
    var settings: ConversationSettings
    var messages: [Message]

    init(
        id: UUID = UUID(), title: String = Conversation.untitled, titleIsCustom: Bool = false,
        createdAt: Date = Date(), updatedAt: Date = Date(),
        settings: ConversationSettings, messages: [Message] = []
    ) {
        self.id = id
        self.title = title
        self.titleIsCustom = titleIsCustom
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.settings = settings
        self.messages = messages
    }

    static let untitled = "New Chat"

    /// Whether `title` is the one a chat has before its first message, in this
    /// version's spelling or the earlier "New chat" that saved chats still carry.
    static func isUntitled(_ title: String) -> Bool {
        title == untitled || title == "New chat"
    }

    // MARK: Title

    /// The title a conversation takes from its first user message.
    ///
    /// One line, collapsed whitespace, cut at a word boundary. A cut is marked
    /// with an ellipsis so a truncated title never reads as the whole sentence
    /// somebody typed.
    static func derivedTitle(from text: String, limit: Int = 42) -> String {
        let collapsed = text
            .split(whereSeparator: { $0.isWhitespace || $0.isNewline })
            .joined(separator: " ")
        guard !collapsed.isEmpty else { return untitled }
        guard collapsed.count > limit else { return collapsed }
        let clipped = String(collapsed.prefix(limit))
        // Cut at the last space when there is one to cut at; CJK text has none,
        // and clipping mid-run is correct there.
        if let space = clipped.lastIndex(of: " "), clipped.distance(
            from: clipped.startIndex, to: space) > limit / 2
        {
            return String(clipped[clipped.startIndex..<space]) + "…"
        }
        return clipped + "…"
    }

    /// Called after a user message is appended. Does nothing once a human has
    /// named the conversation.
    mutating func deriveTitleIfNeeded() {
        guard !titleIsCustom else { return }
        guard let first = messages.first(where: { $0.role == .user }) else { return }
        title = Conversation.derivedTitle(from: first.text)
    }

    mutating func rename(to newTitle: String) {
        let trimmed = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        title = trimmed
        titleIsCustom = true
        updatedAt = Date()
    }

    // MARK: Turns

    mutating func append(_ message: Message) {
        messages.append(message)
        if message.role == .user { deriveTitleIfNeeded() }
        updatedAt = message.createdAt
    }

    /// The last assistant turn, dropped so it can be run again. Returns the user
    /// message the regenerated turn answers.
    mutating func removeLastAssistantTurn() -> Message? {
        if let index = messages.lastIndex(where: { $0.role == .assistant }) {
            messages.remove(at: index)
        }
        updatedAt = Date()
        return messages.last(where: { $0.role == .user })
    }

    var lastUserMessage: Message? { messages.last(where: { $0.role == .user }) }

    var isEmpty: Bool { messages.isEmpty }

    /// True when the last thing in the transcript is a user message with no
    /// answer — which is what a stopped or failed turn leaves behind.
    var awaitsAnswer: Bool { messages.last?.role == .user }

    /// Closes a turn that was durable before the process disappeared, but
    /// never received a durable terminal assistant message.
    ///
    /// Product code persists the user message only after run preparation has
    /// succeeded and immediately before starting the runner. A user message at
    /// the end of a document on the next launch therefore means one observable
    /// thing: the previous process did not persist a terminal result. It does
    /// not prove why. Record exactly that, make the turn retryable, and never
    /// manufacture output or telemetry.
    @discardableResult
    mutating func recordInterruptedReplyIfNeeded(at date: Date) -> Bool {
        guard awaitsAnswer else { return false }
        append(
            Message(
                role: .assistant,
                text: "",
                createdAt: date,
                namedError:
                    "interrupted: the previous app session ended before this reply "
                    + "reached a terminal result",
                failure: .interrupted))
        return true
    }
}

// MARK: - Messages

struct Message: Codable, Equatable, Sendable, Identifiable {

    enum Role: String, Codable, Sendable { case user, assistant }

    let id: UUID
    let role: Role
    var text: String
    let createdAt: Date
    /// Assistant turns only: the compact record of what the run cost.
    var telemetry: MessageTelemetry?
    /// Assistant turns only: the named error, verbatim, when the turn did not
    /// complete. A turn that failed is kept in the transcript rather than
    /// deleted — the run is not discarded, and neither is its record.
    var namedError: String?
    /// Product-safe recovery semantics captured from the structured terminal
    /// error while it still exists. The raw error remains available for exact
    /// diagnosis, but a future launch never has to parse prose to decide which
    /// action is safe.
    var failure: MessageFailure?
    /// The drive that disconnected under this reply, when that is why it
    /// failed. Kept so the reply's notice can name it after a relaunch.
    var failureDrive: String?
    /// The token ids the runner actually produced, kept because this build has
    /// no vocabulary and the ids are the honest output.
    var tokenIDs: [Int]
    /// Assistant turns only: true when the reply was written at a level that
    /// thinks, so a reply that never closed its reasoning reads as reasoning.
    /// Nil for a reply that did not think, and for every reply stored before
    /// replies recorded it.
    var thought: Bool?

    init(
        id: UUID = UUID(), role: Role, text: String, createdAt: Date = Date(),
        telemetry: MessageTelemetry? = nil, namedError: String? = nil,
        failure: MessageFailure? = nil, failureDrive: String? = nil, tokenIDs: [Int] = [],
        thought: Bool? = nil
    ) {
        self.id = id
        self.role = role
        self.text = text
        self.createdAt = createdAt
        self.telemetry = telemetry
        self.namedError = namedError
        self.failure = failure
        self.failureDrive = failureDrive
        self.tokenIDs = tokenIDs
        self.thought = thought
    }

    /// The notice under this reply, or nil when it finished as it should.
    ///
    /// `modelName` is the model that wrote it, `device` this device's word
    /// ("iPhone", "iPad", "Mac"). The recorded error is the detail behind Copy
    /// Details. A chat saved before failures were recorded by kind is read
    /// from its error text, the only place that kind survives.
    func notice(modelName: String, device: String) -> UserNotice? {
        guard role == .assistant else { return nil }
        if let failure {
            return failure.notice(
                modelName: modelName, device: device, drive: failureDrive,
                telemetry: telemetry
            ).with(details: namedError)
        }
        if let namedError {
            let lowercased = namedError.lowercased()
            if lowercased.contains("layer census") {
                return UserNotice(
                    "\(modelName)'s files have changed.", action: .checkFiles,
                    details: namedError)
            }
            if lowercased.contains("cancelled") || lowercased.contains("stopped") {
                return MessageFailure.stopped.notice(
                    modelName: modelName, device: device, drive: nil, telemetry: nil
                ).with(details: namedError)
            }
            return UserNotice(
                "The reply couldn't be completed.", kind: .failure, action: .tryAgain,
                details: namedError)
        }
        if let telemetry, !telemetry.budgetRespected {
            return MessageFailure.overLimitNotice(telemetry)
        }
        return nil
    }
}

/// What a failed assistant turn lets a person do next.
///
/// This is deliberately smaller than `RunError`: it is persisted product
/// state, not a second error hierarchy. Each case names only an action that is
/// safe after that class of terminal event. In particular, a short read cannot
/// become a resumable run and a stopped turn cannot become an integrity alarm.
enum MessageFailure: String, Codable, Equatable, Sendable {
    case stopped
    case interrupted
    case retryAfterStorageReturns
    case verifyModelFiles
    case reviewModel
    case adjustChatSettings
    case informational
    case unknown

    /// The notice text without a model or drive name, for a place that has
    /// neither. ``notice(modelName:device:drive:telemetry:)`` is the full form.
    var summary: String {
        switch self {
        case .stopped:
            return "Stopped"
        case .interrupted:
            return "This reply was interrupted."
        case .retryAfterStorageReturns:
            return "The drive was disconnected. Reconnect it and try again."
        case .verifyModelFiles:
            return "The model's files are damaged or incomplete."
        case .reviewModel, .informational:
            return "The reply couldn't be completed."
        case .adjustChatSettings:
            return "The reply couldn't start with these settings."
        case .unknown:
            return "Minirun couldn't read the model."
        }
    }

    /// The notice under a reply that ended this way.
    ///
    /// `informational` covers a reply that went over its memory limit and one
    /// the device's heat ended; the reply's own telemetry says which.
    func notice(
        modelName: String, device: String, drive: String?, telemetry: MessageTelemetry?
    ) -> UserNotice {
        switch self {
        case .stopped:
            return UserNotice("Stopped", kind: .plain)
        case .interrupted:
            return UserNotice("This reply was interrupted.", action: .tryAgain)
        case .retryAfterStorageReturns:
            let name = drive ?? "The drive"
            return UserNotice(
                "\(name) was disconnected. Reconnect it and try again.", action: .tryAgain)
        case .verifyModelFiles:
            return UserNotice(
                "\(modelName)'s files are damaged or incomplete.", kind: .failure,
                action: .checkFiles)
        case .reviewModel:
            return UserNotice(
                "The reply couldn't be completed.", kind: .failure, action: .tryAgain)
        case .adjustChatSettings:
            return UserNotice(
                "The reply couldn't start with these settings.", action: .chatSettings)
        case .informational:
            if let telemetry, !telemetry.budgetRespected {
                return Self.overLimitNotice(telemetry)
            }
            if let state = telemetry?.thermalState,
                state == ThermalStateName.serious.rawValue
                    || state == ThermalStateName.critical.rawValue
            {
                return UserNotice(
                    "This \(device) got too hot. Let it cool, then try again.",
                    action: .tryAgain)
            }
            return UserNotice(
                "The reply couldn't be completed.", kind: .failure, action: .tryAgain)
        case .unknown:
            return UserNotice(
                "Minirun couldn't read the model.", kind: .failure, action: .tryAgain)
        }
    }

    /// A reply kept after it went over its memory limit.
    static func overLimitNotice(_ telemetry: MessageTelemetry) -> UserNotice {
        let over =
            telemetry.peakFootprintBytes > telemetry.declaredBudgetBytes
            ? telemetry.peakFootprintBytes - telemetry.declaredBudgetBytes : 0
        return UserNotice(
            "This reply used \(MRFormat.size(over)) more memory than its limit.",
            action: .showInInstruments)
    }

    var allowsRetry: Bool {
        switch self {
        case .interrupted, .retryAfterStorageReturns: return true
        case .stopped, .verifyModelFiles, .reviewModel, .adjustChatSettings,
            .informational, .unknown:
            return false
        }
    }
}

/// What an assistant turn cost, in the four numbers this product argues with.
///
/// Deliberately small: the full telemetry belongs to the run and is gone when
/// the run is, but a conversation that cannot say what a turn cost would be a
/// chat app with an oscilloscope bolted on.
struct MessageTelemetry: Codable, Equatable, Sendable {
    /// The runtime that produced this turn. Optional so conversations written
    /// before model identity was persisted remain readable; new turns always
    /// record it and therefore survive a later model switch without being
    /// misattributed.
    var model: ModelID? = nil
    var wallSeconds: Double
    var tokensPerSecond: Double?
    var bytesPerToken: UInt64?
    var peakFootprintBytes: UInt64
    var declaredBudgetBytes: UInt64
    var budgetRespected: Bool
    var logitsDigest: String?
    var thermalState: String?
    /// Where every pass of this turn spent its wall time, prefill first.
    ///
    /// Optional because conversations written before the engines published a
    /// decomposition have none, and because a runner that cannot attribute a
    /// pass publishes nothing rather than zeros. A 64-token turn is 65 entries
    /// of ~15 terms — a few tens of kilobytes, which is what a turn's
    /// attribution is worth against having to rerun the phone to get it back.
    var phases: [RunPhaseSummary]? = nil
    /// The prompt-ingestion pass, lifted out of ``phases`` because it is the
    /// longest single pass of a turn and is never decode throughput.
    var prefillPhase: RunPhaseSummary? = nil
    /// Every decode pass of this turn summed into one. Kept beside the array
    /// rather than derived at read time so a record answers "where did a decode
    /// token go" without a reader re-deriving an aggregate a later version
    /// might derive differently.
    var decodePhaseAggregate: RunPhaseSummary? = nil

    /// A finished run's bytes per decode token: the runner's decode tokens
    /// when it counts them, else every generated id but the prefill's.
    static func decodeBytesPerToken(
        _ telemetry: RunTelemetry, generatedTokens: Int
    ) -> UInt64? {
        telemetry.decodeBytesPerToken(
            decodeTokens: telemetry.decodeTokensCompleted ?? max(0, generatedTokens - 1))
    }
}

// MARK: - Per-conversation settings

/// Everything that affects how this conversation's turns run.
///
/// If a control changes what a run does, it belongs in this struct. The rule has
/// one consequence worth stating: nothing here may be read from a global store
/// at run time. `NewChatDefaults` seeds it once, at creation.
struct ConversationSettings: Codable, Equatable, Sendable {

    /// Which model answers. Changing it mid-conversation is allowed and is
    /// recorded per turn by the telemetry each message carries.
    var model: ModelID
    /// The stated budget for this conversation's runs. Never clamped.
    var memoryBudgetBytes: UInt64
    /// Tokens one turn may produce, clamped by the runner's own ceiling at
    /// validation time — refused by name, not truncated.
    var maximumNewTokens: Int
    /// The prefetch knobs, all optional: nil means "the runner's default",
    /// which is a different statement from a number the operator chose.
    var deterministicReadAheadLayers: Int?
    var expertReadAhead: Int?
    var expertPoolSlots: Int?
    var telemetryDensity: TelemetryDensity
    /// The chat template's reasoning effort for a model whose template has
    /// one (Qwen4's `reasoning_effort`), by its raw value. Nil is the model's
    /// default (``Qwen4ThinkingDefault``).
    var reasoningEffort: String?
    /// Whether a model with a draft head drafts tokens ahead and checks them
    /// in one pass (Qwen4's MTP head; Draft ahead in Chat Settings). Set when
    /// the chat is made (``DraftAheadDefault``). Nil only in a chat stored
    /// before the chat kept it, which the Development page's switch decided
    /// then; the load carries that switch's value into the chat
    /// (``AppModel/migrateDraftAhead(_:legacySwitch:)``).
    var draftsAhead: Bool?
    /// Runtime KV cache precision for a model whose runtime supports KV cache
    /// quantization (Qwen4's `Qwen4KVQuantMode`), stored by raw value (`"q8"`,
    /// `"q4"`). Nil is full precision (`.bf16`), the default for every new and
    /// existing chat.
    var kvQuantMode: String?

    init(
        model: ModelID, memoryBudgetBytes: UInt64, maximumNewTokens: Int = 1,
        deterministicReadAheadLayers: Int? = nil, expertReadAhead: Int? = nil,
        expertPoolSlots: Int? = nil, telemetryDensity: TelemetryDensity = .strip
    ) {
        self.model = model
        self.memoryBudgetBytes = memoryBudgetBytes
        self.maximumNewTokens = maximumNewTokens
        self.deterministicReadAheadLayers = deterministicReadAheadLayers
        self.expertReadAhead = expertReadAhead
        self.expertPoolSlots = expertPoolSlots
        self.telemetryDensity = telemetryDensity
    }

    /// The knobs, as the runner's own type. Only the ones that were set appear,
    /// so a runner that cannot honour one refuses it BY NAME rather than never
    /// hearing about it.
    var knobs: RunKnobs {
        var knobs = RunKnobs()
        knobs.deterministicReadAheadLayers = deterministicReadAheadLayers
        knobs.expertReadAhead = expertReadAhead
        knobs.expertPoolSlots = expertPoolSlots
        return knobs
    }

    /// Whether this chat's turns draft ahead: its own choice, or for a chat
    /// stored before it kept one, the Development switch it ran under
    /// (`legacySwitch`, ``Qwen4MTPSetting``).
    func resolvedDraftsAhead(legacySwitch: Bool) -> Bool { draftsAhead ?? legacySwitch }

    /// Whether the run will prefetch. An unset knob prefetches — that is the
    /// runner's default since spec v0.6.19 — so this is not `?? 0`.
    var readAheadIsOn: Bool {
        let setting = ReadAheadSetting(deterministicReadAheadLayers)
        return setting.isProductSupported && setting.effectiveDepth == 1
    }
}

/// Whether Instruments opens by itself when a reply of the chat has finished
/// or was stopped (`InstrumentsAutoOpen`).
///
/// The raw values remain stable for conversations written by older versions,
/// in which `cockpit` opened it when a reply started (decision D8).
enum TelemetryDensity: String, Codable, Sendable, CaseIterable, Identifiable {
    /// Instruments opens only when the person opens it.
    case strip
    /// Instruments opens by itself when a reply ends.
    case cockpit

    var id: String { rawValue }

    /// The one toggle in General: on is `cockpit`.
    static let toggleTitle = "Show Instruments when a reply finishes"
}

/// When Instruments opens with no tap, for the chat on screen: the one rule
/// the Mac, the iPad and the iPhone share. The chat's view supplies what it
/// sees (`Context`) and does what this answers.
enum InstrumentsAutoOpen {
    /// How a reply ended.
    enum Ending: Equatable, Sendable {
        case finished
        /// Stopped after the model accepted it.
        case stopped
        /// Stopped while it was being prepared, before the model accepted
        /// it: there is no reply to show.
        case stoppedBeforeStart
        /// Refused or halted. The notice under the reply says what happened.
        case failed

        init(_ state: RunSnapshot.State, wasAccepted: Bool) {
            switch state {
            case .finished: self = .finished
            case .cancelled: self = wasAccepted ? .stopped : .stoppedBeforeStart
            case .halted, .refused, .idle, .validating, .running: self = .failed
            }
        }
    }

    enum Moment: Equatable, Sendable {
        case replyStarted
        case replyEnded(Ending)
    }

    /// Where Instruments appears in this window: beside the chat (the Mac's
    /// inspector, a wide iPad's), or as a sheet over it (an iPhone, a narrow
    /// iPad).
    enum Presentation: Equatable, Sendable {
        case beside
        case sheet
    }

    struct Context: Equatable, Sendable {
        /// The chat's setting (`TelemetryDensity.cockpit`).
        var isOn: Bool
        var presentation: Presentation
        /// Instruments was on screen at some moment of this reply: open when
        /// it started, or opened while it was written.
        var wasShownDuringReply = false
        /// The keyboard is up in the composer, or another sheet or alert is
        /// over the chat.
        var isBusy = false
    }

    /// Whether Instruments opens by itself at `moment` (owner, 2026-12-10,
    /// replacing decision D8): when a reply has finished or was stopped,
    /// beside the chat or as a sheet, and never when one starts.
    ///
    /// - A reply that failed keeps the transcript in view: its notice says
    ///   what happened and offers the fix, and a sheet over it would hide
    ///   both. A Stop before the model began leaves nothing to show.
    /// - If Instruments was on screen during the reply, the person has seen
    ///   it, and opened or closed it as they wanted; the end leaves it so.
    /// - A sheet does not take the keyboard from someone typing, or come up
    ///   over another sheet or an alert.
    static func opens(at moment: Moment, in context: Context) -> Bool {
        guard context.isOn, case .replyEnded(let ending) = moment else { return false }
        guard ending == .finished || ending == .stopped else { return false }
        guard !context.wasShownDuringReply else { return false }
        return context.presentation == .beside || !context.isBusy
    }
}

// MARK: - Defaults for new conversations

/// Whether a new chat drafts ahead with its model's draft head: on, on every
/// device (owner, 2026-12-10, `DECISIONS.md`). It is what the Development
/// switch gave before the chat kept its own. On the 8 GB iPhone 16 Pro a
/// reply took as long with it as without
/// (`docs/experiments/2026-12-08-iphone-held-width-and-mtp.md`, section 2).
enum DraftAheadDefault {
    static func isOn(on device: MinirunDeviceClass) -> Bool { true }
}

/// The only run-shaped values global settings is allowed to hold, and they are
/// held as *defaults*: copied onto a conversation when it is created and never
/// read again. Changing one changes the next chat, not this one.
struct NewChatDefaults: Codable, Equatable, Sendable {
    /// 4 retires the first-launch seed for models whose new-chat default is a
    /// position on a ladder rather than a fixed floor. The seeded number is
    /// dropped so it can be re-derived; anything else stays.
    ///
    /// 5 moves a stored DeepSeek V4.1 default that is exactly the *other*
    /// platform's floor onto this platform's — the rule K3 has had since its
    /// iPhone tier existed. Without it an iPhone that had launched before the
    /// iOS V4.1 policy shipped kept seeding every new chat with the Mac's
    /// 3.4 GB, which is the budget Jetsam killed the app at.
    ///
    /// 6 moves a stored DeepSeek V4.1 default that is exactly the former Mac
    /// floor, 3.4 GB, onto this platform's floor: the Mac's became 3.41 GB on
    /// 2026-12-04 and refuses 3.4 GB.
    ///
    /// 7, on an iPhone or iPad, drops a stored default for a streamed model
    /// that is exactly its seeded floor, so the default is derived again from
    /// the device's own ceiling (Balanced where it reaches a pinning rung).
    static let currentBudgetSchemaVersion = 7
    /// 1 turned Show Instruments on everywhere; 2 turned it off on an iPhone
    /// (decision D8); 3 turns it on on an iPhone once, with the chats stored
    /// there, when it opens after a reply (owner, 2026-12-10).
    /// `AppModel.instrumentDensity(stored:storedSchema:on:)` says what each
    /// step does.
    static let currentInstrumentPanelSchemaVersion = 3

    var model: ModelID
    /// Per model, because the floor of one model is a refusal for another.
    var budgetBytes: [String: UInt64]
    /// The thinking level last chosen in a chat of each model, by model id,
    /// as the model's encoder names it. A new chat of that model starts there;
    /// a model with no entry starts at the level that answers at once.
    /// Missing in defaults written before the composer's control.
    var thinkingLevels: [String: String]?
    var telemetryDensity: TelemetryDensity
    var deterministicReadAheadLayers: Int?
    /// Missing in defaults written before product chat accounted for the K3
    /// rolling state retained by the second token pass.
    var budgetSchemaVersion: Int?
    /// Missing while the product default was manual. Versioning this separately
    /// lets one launch adopt automatic live instruments without rewriting an
    /// operator choice made after that migration.
    var instrumentPanelSchemaVersion: Int?

    init(
        model: ModelID = .kimiK3, budgetBytes: [String: UInt64] = [:],
        telemetryDensity: TelemetryDensity = .cockpit,
        deterministicReadAheadLayers: Int? = nil,
        budgetSchemaVersion: Int? = Self.currentBudgetSchemaVersion,
        instrumentPanelSchemaVersion: Int? = Self.currentInstrumentPanelSchemaVersion
    ) {
        self.model = model
        self.budgetBytes = budgetBytes
        self.telemetryDensity = telemetryDensity
        self.deterministicReadAheadLayers = deterministicReadAheadLayers
        self.budgetSchemaVersion = budgetSchemaVersion
        self.instrumentPanelSchemaVersion = instrumentPanelSchemaVersion
    }

    func budget(for id: ModelID) -> UInt64? { budgetBytes[id.rawValue] }

    mutating func setBudget(_ bytes: UInt64, for id: ModelID) {
        budgetBytes[id.rawValue] = bytes
    }

    /// Forget a stored budget so the app derives one again. Used only by the
    /// schema migration that retired an automatic seed; an operator's own value
    /// is never removed.
    mutating func clearBudget(for id: ModelID) {
        budgetBytes.removeValue(forKey: id.rawValue)
    }

    /// The settings a new conversation starts life with. This is the whole of
    /// the inheritance: after this call the conversation owns its values.
    /// `draftsAhead` is this device's default (``DraftAheadDefault``).
    func settings(
        for id: ModelID, fallbackBudget: UInt64, maximumNewTokens: Int, draftsAhead: Bool
    ) -> ConversationSettings {
        var settings = ConversationSettings(
            model: id,
            memoryBudgetBytes: budget(for: id) ?? fallbackBudget,
            maximumNewTokens: maximumNewTokens,
            deterministicReadAheadLayers: deterministicReadAheadLayers,
            telemetryDensity: telemetryDensity)
        settings.reasoningEffort = thinkingLevels?[id.rawValue]
        settings.draftsAhead = draftsAhead
        return settings
    }
}

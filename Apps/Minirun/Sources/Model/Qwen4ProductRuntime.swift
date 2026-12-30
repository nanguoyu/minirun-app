import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters

/// The reasoning effort of a Qwen4 conversation that never chose one: the
/// chat template's `reasoning_effort`, per conversation, chosen in the
/// composer (`ComposerThinkingControl`).
///
/// The publisher's default is `high`, which thinks; the gates run `off`, which
/// answers at once. It is the first of ``Qwen4DecodeRunner/thinkingLevels``,
/// the level the control shows for a chat with none stored.
enum Qwen4ThinkingDefault {
    static let reasoningEffort: Qwen4ReasoningEffort = .off
}

extension ConversationSettings {
    /// This conversation's Qwen4 reasoning effort: the one it stated, or
    /// ``Qwen4ThinkingDefault/reasoningEffort``.
    var qwen4ReasoningEffort: Qwen4ReasoningEffort {
        reasoningEffort.flatMap(Qwen4ReasoningEffort.init(rawValue:))
            ?? Qwen4ThinkingDefault.reasoningEffort
    }

    /// This conversation's Qwen4 KV cache precision: the one it stated, or
    /// `.bf16` (the default for every new and existing chat).
    var qwen4KVQuantMode: Qwen4KVQuantMode {
        kvQuantMode.flatMap(Qwen4KVQuantMode.init(rawValue:)) ?? .bf16
    }
}

/// The Qwen4 tokenizer loaded from the same fully verified container the
/// runner reads, with one conversation's chat template setting.
final class Qwen4ProductTokenizer: VerifiedPromptTokenizing, @unchecked Sendable {
    let verifiedIdentity: VerifiedTokenizerIdentity
    let provenance: String
    let appliesChatTemplate = true
    let reasoningEffort: Qwen4ReasoningEffort

    private let tokenizer: Qwen4Tokenizer

    init(
        artifact: ArtifactReference,
        reasoningEffort: Qwen4ReasoningEffort,
        model: ModelID = .qwen4_35BA3B
    ) throws {
        guard let authority = artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "Qwen4 tokenizer loading requires complete rooted verification authority")
        }
        let tokenizer = try Self.tokenizer(beneath: authority, model: model)
        let evidence = authority.evidence
        guard let identity = evidence.index.tokenizer else {
            throw RunError.artifactNotReady("the container states no Qwen4 tokenizer")
        }
        self.tokenizer = tokenizer
        self.reasoningEffort = reasoningEffort
        self.verifiedIdentity = VerifiedTokenizerIdentity(
            model: evidence.model,
            artifactRepository: evidence.repository.repoID,
            artifactRevision: evidence.repository.revision,
            sourceRepository: identity.sourceRepo,
            sourceRevision: identity.sourceRevision,
            sha256: identity.sha256)
        self.provenance =
            "Qwen4 chat, reasoning effort \(reasoningEffort.rawValue), artifact "
            + "\(evidence.repository.repoID)@\(evidence.repository.revision.prefix(12)), "
            + "tokenizer \(identity.sourceRepo)@\(identity.sourceRevision.prefix(12)), SHA-256 "
            + "\(identity.sha256.prefix(12))…"
    }

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cached: (key: String, tokenizer: Qwen4Tokenizer)?

    /// The verified tokenizer of this exact tree, parsed once: every
    /// preparation of a turn asks for it, and the model plus tree it was read
    /// from are part of the key.
    private static func tokenizer(
        beneath authority: ArtifactRuntimeAuthority, model: ModelID
    ) throws -> Qwen4Tokenizer {
        let source = Qwen4ProductArtifact.defaultSource(for: model)
        let publication = Qwen4ProductArtifact.defaultPublication(for: model)
        try Qwen4ProductArtifact.validateExecutionEvidence(
            authority, source: source, publication: publication, model: model)
        let key = "\(model.rawValue)\u{0}\(Qwen4ProductArtifact.artifactKey(authority))"
        if let hit = cacheLock.withLock({ cached?.key == key ? cached?.tokenizer : nil }) {
            try authority.validateCurrentBinding()
            return hit
        }
        let tokenizer = try Qwen4ProductArtifact.loadTokenizer(
            authority, source: source, publication: publication, model: model)
        cacheLock.withLock { cached = (key, tokenizer) }
        return tokenizer
    }

    /// An assistant reply as the chat records it: the answer, preceded by its
    /// reasoning and `</think>` when the model thought before answering.
    static func message(for turn: PromptTurn) -> Qwen4ChatMessage {
        switch turn.role {
        case .user:
            return .user(turn.text)
        case .assistant:
            let marker = Qwen4DecodeRunner.thinkingMarkers.close
            if let range = turn.text.range(of: marker) {
                return .assistant(
                    String(turn.text[range.upperBound...]),
                    reasoning: String(turn.text[..<range.lowerBound]))
            }
            return .assistant(turn.text)
        }
    }

    func encode(turns: [PromptTurn]) throws -> [Int] {
        try Qwen4ChatEncoding(
            messages: turns.map(Self.message(for:)), reasoningEffort: reasoningEffort
        ).encode(using: tokenizer)
    }

    /// The ids a continued turn feeds after the previous answer's closing:
    /// the newline, `text` as the user turn and the generation prompt.
    func continuation(user text: String, injectEffortSystemTurn: Bool = false) throws -> [Int] {
        try Qwen4ChatEncoding.continuation(
            user: text, reasoningEffort: reasoningEffort,
            injectEffortSystemTurn: injectEffortSystemTurn, using: tokenizer)
    }

    /// The reply's text, up to the end of the turn. A reply that thought
    /// keeps `</think>` between its reasoning and its answer, so the next
    /// turn renders both where the template puts them.
    func decode(tokenIDs: [Int]) -> String {
        tokenizer.decode(
            Array(tokenIDs.prefix { !Qwen4Tokenizer.stopTokenIDs.contains($0) }))
    }
}

extension Qwen4DecodeRunner: ProductRunnerFacade {}

enum Qwen4ProductRuntimeProvider {
    static let registration = makeRegistration(for: .qwen4_35BA3B)
    static let oq3eRegistration = makeRegistration(for: .qwen4_35BA3B_oQ3e)

    private static func makeRegistration(for model: ModelID) -> ProductModelRuntimeProvider {
        let source = Qwen4ProductArtifact.defaultSource(for: model)
        let publication = Qwen4ProductArtifact.defaultPublication(for: model)
        return ProductModelRuntimeProvider(model: model) {
            ModelRuntime.verified(
                capabilities: Qwen4DecodeRunner(model: model).capabilities,
                acceptsArtifact: { Qwen4ProductArtifact.acceptsProductCopy($0, for: model) },
                inspectArtifact: { artifact in
                    guard let authority = artifact.runtimeAuthority else {
                        throw RunError.artifactNotReady(
                            "Qwen4 requires complete verification and a rooted runtime authority")
                    }
                    let container = try Qwen4ProductArtifact.openContainer(
                        authority, source: source, publication: publication, model: model)
                    let ladder = try Qwen4DialLadder(
                        container: container, residencyCeilingBytes: AppModel.residencyCeilingBytes)
                    return PreparedArtifactRuntimeInspection(
                        census: nil,
                        qwen4Ladder: ladder,
                        progressLayerCount: container.config.numberOfLayers,
                        // The model's own positions; how much of it a
                        // conversation reaches is what its plan admits at its
                        // budget, and the runner refuses past that with the
                        // budget that would hold it.
                        promptTokenCeiling: container.config.maximumPositionCount - 1,
                        // The reply the conversation's budget holds after its
                        // prompt, from the same ladder the run admits against;
                        // the native pass moves no conversation length.
                        responseTokenCeiling: { budget, promptTokens in
                            ladder.replyCeiling(budgetBytes: budget, promptTokens: promptTokens)
                        })
                },
                makeConversationTokenizer: { artifact, conversation in
                    try Qwen4ProductTokenizer(
                        artifact: artifact,
                        reasoningEffort: conversation.settings.qwen4ReasoningEffort,
                        model: model)
                },
                makeConversationRunner: { conversation, context in
                    runner(
                        for: conversation,
                        model: model,
                        chat: try chatContext(
                            for: conversation, tokenizer: context.tokenizer,
                            sessionFile: context.sessionFile))
                })
        }
    }

    /// The runner of one turn of `conversation`: the chat's own Draft ahead,
    /// Qwen4's memory settings as they stand now (``Qwen4MemorySettings``:
    /// the Development page's on a Mac, the defaults on an iPhone and an
    /// iPad), and the native decode pass where the Development page's switch
    /// asks for it, on every platform (``Qwen4NativeDecodeSetting``), with
    /// its overlap of expert reads where that page's switch asks for it
    /// (``Qwen4NativeHitWhileMissSetting``). Native expert prefetch is always
    /// off in the App.
    @MainActor
    static func runner(
        for conversation: Conversation, model: ModelID? = nil, chat: Qwen4ChatContext?,
        defaults: UserDefaults = .standard
    ) -> Qwen4DecodeRunner {
        let resolvedModel =
            model
            ?? (conversation.settings.model == .qwen4_35BA3B_oQ3e
                ? .qwen4_35BA3B_oQ3e : .qwen4_35BA3B)
        let memory = Qwen4MemorySettings.read(from: defaults)
        return Qwen4DecodeRunner(
            model: resolvedModel,
            chat: chat,
            residencyCeilingBytes: AppModel.residencyCeilingBytes,
            holdsRoutedExperts: memory.holdsRoutedExperts,
            draftsWithMTP: conversation.settings.resolvedDraftsAhead(
                legacySwitch: Qwen4MTPSetting.isEnabled(in: defaults)),
            locksResidentWeights: memory.locksResidentWeights,
            locksHeldExperts: memory.locksHeldExperts,
            heldExpertsByHand: memory.heldExpertsByHand,
            nativeDecode: Qwen4NativeDecodeSetting.isEnabled(in: defaults),
            nativeHitWhileMiss: Qwen4NativeHitWhileMissSetting.isEnabled(in: defaults),
            nativePrefetch: false,
            kvQuantMode: conversation.settings.qwen4KVQuantMode)
    }

    /// What a turn tells the runner about its conversation (``Qwen4ChatContext``):
    /// the history before and with the message it answers, the ids a continued
    /// turn feeds, the `.qwen4session` file path (if persistent), and the text
    /// the chat will record for an answer. Nil when the conversation does not
    /// end with a user message, which no turn answers.
    static func chatContext(
        for conversation: Conversation, tokenizer: any PromptTokenizing,
        sessionFile: URL? = nil,
        continuesAcrossThinkingSwitch: Bool = Qwen4ThinkingSwitchSetting.isEnabled()
    ) throws -> Qwen4ChatContext? {
        guard let last = conversation.messages.last, last.role == .user else { return nil }
        let effort = conversation.settings.qwen4ReasoningEffort
        let priorTurns = conversation.messages.dropLast().map {
            PromptTurn(role: $0.role, text: $0.text)
        }
        let before = historyKey(priorTurns, reasoningEffort: effort)
        let transcriptBefore = transcriptHistoryKey(priorTurns)
        let transcriptThrough = Qwen4ChatHistory.adding(
            role: Message.Role.user.rawValue, text: last.text, to: transcriptBefore)
        let qwenTokenizer = tokenizer as? Qwen4ProductTokenizer
        let continuation = try qwenTokenizer?.continuation(user: last.text)
        let switchContinuation =
            continuesAcrossThinkingSwitch
            ? try qwenTokenizer?.continuation(user: last.text, injectEffortSystemTurn: true)
            : nil
        let file = sessionFile.flatMap {
            ConversationSessionStore.ensureDirectory(for: $0) ? $0 : nil
        }
        return Qwen4ChatContext(
            conversationID: conversation.id.uuidString,
            historyKeyBeforeUser: before,
            historyKeyThroughUser: Qwen4ChatHistory.adding(
                role: Message.Role.user.rawValue, text: last.text, to: before),
            continuationTokenIDs: continuation ?? [],
            decodeAnswer: { [tokenizer] in tokenizer.decode(tokenIDs: $0) },
            reasoningEffort: effort,
            sessionFile: file,
            continuesAcrossThinkingSwitch: continuesAcrossThinkingSwitch,
            transcriptHistoryKeyBeforeUser: transcriptBefore,
            transcriptHistoryKeyThroughUser: transcriptThrough,
            thinkingSwitchContinuationTokenIDs: switchContinuation)
    }

    /// ``Qwen4ChatHistory`` over `turns` under one reasoning effort.
    static func historyKey(
        _ turns: [PromptTurn], reasoningEffort: Qwen4ReasoningEffort
    ) -> String {
        turns.reduce(Qwen4ChatHistory.start(template: reasoningEffort.rawValue)) {
            Qwen4ChatHistory.adding(role: $1.role.rawValue, text: $1.text, to: $0)
        }
    }

    /// Template-independent ``Qwen4ChatHistory`` over `turns`, used by opt-in
    /// mid-chat thinking-level continuation.
    static func transcriptHistoryKey(_ turns: [PromptTurn]) -> String {
        turns.reduce(Qwen4ChatHistory.transcriptStart()) {
            Qwen4ChatHistory.adding(role: $1.role.rawValue, text: $1.text, to: $0)
        }
    }
}

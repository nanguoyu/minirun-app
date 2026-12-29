import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters

/// The Qwen4 GSQ-RCO tokenizer loaded from the same fully verified v3 GGML
/// container the native Metal runner reads, with one conversation's chat
/// template setting.
final class Qwen4GGMLProductTokenizer: VerifiedPromptTokenizing, @unchecked Sendable {
    let verifiedIdentity: VerifiedTokenizerIdentity
    let provenance: String
    let appliesChatTemplate = true
    let reasoningEffort: Qwen4ReasoningEffort

    private let tokenizer: Qwen4Tokenizer

    init(artifact: ArtifactReference, reasoningEffort: Qwen4ReasoningEffort) throws {
        guard let authority = artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "Qwen4 GSQ-RCO tokenizer loading requires complete rooted verification authority")
        }
        let tokenizer = try Self.tokenizer(beneath: authority)
        let evidence = authority.evidence
        guard let identity = evidence.index.tokenizer else {
            throw RunError.artifactNotReady("the container states no Qwen4 GSQ-RCO tokenizer")
        }
        self.tokenizer = tokenizer
        self.reasoningEffort = reasoningEffort
        self.verifiedIdentity = VerifiedTokenizerIdentity(
            model: .qwen4_35BA3B_GSQRCO,
            artifactRepository: evidence.repository.repoID,
            artifactRevision: evidence.repository.revision,
            sourceRepository: identity.sourceRepo,
            sourceRevision: identity.sourceRevision,
            sha256: identity.sha256)
        self.provenance =
            "Qwen4 GSQ-RCO chat, reasoning effort \(reasoningEffort.rawValue), artifact "
            + "\(evidence.repository.repoID)@\(evidence.repository.revision.prefix(12)), "
            + "tokenizer \(identity.sourceRepo)@\(identity.sourceRevision.prefix(12)), SHA-256 "
            + "\(identity.sha256.prefix(12))…"
    }

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cached: (key: String, tokenizer: Qwen4Tokenizer)?

    /// The verified tokenizer of this exact tree, parsed once and revalidated
    /// against the live rooted binding on every cache hit.
    private static func tokenizer(beneath authority: ArtifactRuntimeAuthority) throws
        -> Qwen4Tokenizer
    {
        let key = Qwen4GGMLProductArtifact.artifactKey(authority)
        if let hit = cacheLock.withLock({ cached?.key == key ? cached?.tokenizer : nil }) {
            try Qwen4GGMLProductArtifact.validateExecutionEvidence(authority)
            try authority.validateCurrentBinding()
            return hit
        }
        let tokenizer = try Qwen4GGMLProductArtifact.loadTokenizer(authority)
        cacheLock.withLock { cached = (key, tokenizer) }
        return tokenizer
    }

    func encode(turns: [PromptTurn]) throws -> [Int] {
        try Qwen4ChatEncoding(
            messages: turns.map { (turn: PromptTurn) -> Qwen4ChatMessage in
                Qwen4ProductTokenizer.message(for: turn)
            },
            reasoningEffort: reasoningEffort
        ).encode(using: tokenizer)
    }

    /// The token IDs a continued turn feeds after the previous answer's closing
    /// token: the newline, `text` as the user turn, and the generation prompt.
    func continuation(user text: String, injectEffortSystemTurn: Bool = false) throws -> [Int] {
        try Qwen4ChatEncoding.continuation(
            user: text,
            reasoningEffort: reasoningEffort,
            injectEffortSystemTurn: injectEffortSystemTurn,
            using: tokenizer)
    }

    /// The reply text up to the end of the turn. A reply that thought keeps
    /// `</think>` between its reasoning and its answer so the next turn renders
    /// both where the template expects them.
    func decode(tokenIDs: [Int]) -> String {
        tokenizer.decode(
            Array(
                tokenIDs.prefix { (id: Int) -> Bool in
                    !Qwen4Tokenizer.stopTokenIDs.contains(id)
                }))
    }
}

extension Qwen4GGMLDecodeRunner: ProductRunnerFacade {}

enum Qwen4GGMLProductRuntimeProvider {
    /// Published product minimum budget for Qwen4 35B-A3B (3-bit) matching
    /// `model-catalog.json` and `CatalogFixtures.qwen4GSQRCO`.
    static let productMinimumBudgetBytes: UInt64 = 2_300_000_000

    /// Capabilities advertised by the product runtime and preview mock runner,
    /// carrying the published product minimum budget rather than the raw GPU
    /// non-weight reserve.
    static var productCapabilities: RunnerCapabilities {
        let base = Qwen4GGMLDecodeRunner(
            model: .qwen4_35BA3B_GSQRCO,
            layout: .qwen4GGMLContainer,
            policy: Self.policy()
        ).capabilities
        return RunnerCapabilities(
            model: base.model,
            layout: base.layout,
            supportedKnobs: base.supportedKnobs,
            minimumBudgetBytes: productMinimumBudgetBytes,
            maximumNewTokens: base.maximumNewTokens,
            defaultNewTokens: base.defaultNewTokens,
            acceptsTextPrompts: base.acceptsTextPrompts,
            requiresMLX: base.requiresMLX,
            supportsPinPlan: base.supportsPinPlan,
            tokenEventGranularity: base.tokenEventGranularity,
            thinkingLevels: base.thinkingLevels,
            thinkingMarkers: base.thinkingMarkers,
            hasDraftHead: base.hasDraftHead,
            supportsKVQuantization: base.supportsKVQuantization)
    }

    /// Device policy for Qwen4 GSQ-RCO dial inspection and execution.
    ///
    /// Keeps the default calibrated MTP gate (`mtpGate: .calibrated`). When
    /// `enableMTP` is `nil`, the planner automatically enables the MTP draft
    /// head whenever `mtp00` fits in the stated budget and falls back to plain
    /// decode at the tightest floor without disagreeing with `GGMLDialLadder`.
    /// Passing `false` disables MTP strictly.
    static func policy(
        residencyCeilingBytes: UInt64? = nil,
        enableMTP: Bool? = nil
    ) -> Qwen4GGMLMemoryPolicy {
        var resolved = Qwen4GGMLMemoryPolicy.current
        if let ceiling = residencyCeilingBytes {
            resolved.residencyCeilingBytes = ceiling
        }
        resolved.enableMTP = enableMTP
        return resolved
    }

    static let registration = ProductModelRuntimeProvider(model: .qwen4_35BA3B_GSQRCO) {
        ModelRuntime.verified(
            capabilities: Self.productCapabilities,
            acceptsArtifact: { (index: ArtifactIndexIdentity) -> Bool in
                Qwen4GGMLProductArtifact.accepts(index)
            },
            inspectArtifact: { (artifact: ArtifactReference) throws -> PreparedArtifactRuntimeInspection in
                guard let authority = artifact.runtimeAuthority else {
                    throw RunError.artifactNotReady(
                        "Qwen4 GSQ-RCO requires complete verification and a rooted runtime authority")
                }
                let container = try Qwen4GGMLProductArtifact.openContainer(authority)
                let ceiling = AppModel.ggmlResidencyCeilingBytes
                let ladder = try GGMLDialLadder(
                    container: container,
                    policy: Self.policy(residencyCeilingBytes: ceiling),
                    residencyCeilingBytes: ceiling)
                return PreparedArtifactRuntimeInspection(
                    census: nil,
                    ggmlLadder: ladder,
                    progressLayerCount: container.config.numberOfLayers,
                    promptTokenCeiling: container.config.maximumPositionCount - 1,
                    responseTokenCeiling: { (budget: UInt64, promptTokens: Int) -> Int in
                        ladder.replyCeiling(budgetBytes: budget, promptTokens: promptTokens)
                    })
            },
            makeConversationTokenizer: { (artifact: ArtifactReference, conversation: Conversation) throws -> any VerifiedPromptTokenizing in
                try Qwen4GGMLProductTokenizer(
                    artifact: artifact,
                    reasoningEffort: conversation.settings.qwen4ReasoningEffort)
            },
            makeConversationRunner: { (conversation: Conversation, context: RunnerContext) throws -> any ProductRunnerFacade in
                try runner(
                    for: conversation,
                    chat: try chatContext(
                        for: conversation,
                        tokenizer: context.tokenizer,
                        sessionFile: context.sessionFile))
            })
    }

    @MainActor
    static func runner(
        for conversation: Conversation,
        chat: Qwen4ChatContext?,
        defaults: UserDefaults = .standard
    ) throws -> Qwen4GGMLDecodeRunner {
        let draftsAhead = conversation.settings.resolvedDraftsAhead(
            legacySwitch: Qwen4MTPSetting.isEnabled(in: defaults))
        // `nil` auto-enables MTP whenever the budget admits it and falls back
        // cleanly at the floor rung so runner admission matches GGMLDialLadder;
        // `false` forces MTP off when the user disables Draft ahead.
        let runPolicy = Self.policy(
            residencyCeilingBytes: AppModel.ggmlResidencyCeilingBytes,
            enableMTP: draftsAhead ? nil : false)
        return Qwen4GGMLDecodeRunner(
            model: .qwen4_35BA3B_GSQRCO,
            layout: .qwen4GGMLContainer,
            hasDraftHead: true,
            chat: chat,
            policy: runPolicy)
    }

    /// Conversation continuation metadata for a Qwen4 GSQ-RCO turn.
    static func chatContext(
        for conversation: Conversation,
        tokenizer: any PromptTokenizing,
        sessionFile: URL? = nil,
        continuesAcrossThinkingSwitch: Bool = Qwen4ThinkingSwitchSetting.isEnabled()
    ) throws -> Qwen4ChatContext? {
        guard let last = conversation.messages.last, last.role == .user else { return nil }
        let effort = conversation.settings.qwen4ReasoningEffort
        let priorTurns = conversation.messages.dropLast().map { (message: Message) -> PromptTurn in
            PromptTurn(role: message.role, text: message.text)
        }
        let before = Qwen4ProductRuntimeProvider.historyKey(priorTurns, reasoningEffort: effort)
        let transcriptBefore = Qwen4ProductRuntimeProvider.transcriptHistoryKey(priorTurns)
        let transcriptThrough = Qwen4ChatHistory.adding(
            role: Message.Role.user.rawValue, text: last.text, to: transcriptBefore)
        let ggmlTokenizer = tokenizer as? Qwen4GGMLProductTokenizer
        let continuation = try ggmlTokenizer?.continuation(user: last.text)
        let switchContinuation =
            continuesAcrossThinkingSwitch
            ? try ggmlTokenizer?.continuation(user: last.text, injectEffortSystemTurn: true)
            : nil
        let file = sessionFile.flatMap { (url: URL) -> URL? in
            ConversationSessionStore.ensureDirectory(for: url) ? url : nil
        }
        return Qwen4ChatContext(
            conversationID: conversation.id.uuidString,
            historyKeyBeforeUser: before,
            historyKeyThroughUser: Qwen4ChatHistory.adding(
                role: Message.Role.user.rawValue, text: last.text, to: before),
            continuationTokenIDs: continuation ?? [],
            decodeAnswer: { [tokenizer] (ids: [Int]) -> String in
                tokenizer.decode(tokenIDs: ids)
            },
            reasoningEffort: effort,
            sessionFile: file,
            continuesAcrossThinkingSwitch: continuesAcrossThinkingSwitch,
            transcriptHistoryKeyBeforeUser: transcriptBefore,
            transcriptHistoryKeyThroughUser: transcriptThrough,
            thinkingSwitchContinuationTokenIDs: switchContinuation)
    }
}

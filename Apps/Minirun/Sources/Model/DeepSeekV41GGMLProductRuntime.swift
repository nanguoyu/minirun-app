import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters

/// The DeepSeek V4.1 GSQ-RCO tokenizer loaded from the same fully verified v2
/// GGML container the native Metal runner reads.
final class DeepSeekV41GGMLProductTokenizer: VerifiedPromptTokenizing, @unchecked Sendable {
    let verifiedIdentity: VerifiedTokenizerIdentity
    let provenance: String
    let appliesChatTemplate = true

    private let vocabulary: DeepSeekV4Vocabulary
    private let terminalTokenIDs: Set<Int>

    init(artifact: ArtifactReference) throws {
        guard let authority = artifact.runtimeAuthority else {
            throw RunError.artifactNotReady(
                "DeepSeek V4.1 GSQ-RCO tokenizer loading requires complete rooted verification authority")
        }
        let vocabulary = try Self.vocabulary(beneath: authority)
        let evidence = authority.evidence
        guard let identity = evidence.index.tokenizer else {
            throw RunError.artifactNotReady(
                "the container states no DeepSeek V4.1 GSQ-RCO tokenizer")
        }
        var controlIDs = Set<Int>()
        for control in DeepSeekV41ChatControl.allCases {
            controlIDs.insert(try vocabulary.id(for: control.rawValue))
        }
        self.vocabulary = vocabulary
        self.terminalTokenIDs = controlIDs
        self.verifiedIdentity = VerifiedTokenizerIdentity(
            model: .deepseekV41Flash_GSQRCO,
            artifactRepository: evidence.repository.repoID,
            artifactRevision: evidence.repository.revision,
            sourceRepository: identity.sourceRepo,
            sourceRevision: identity.sourceRevision,
            sha256: identity.sha256)
        self.provenance =
            "DeepSeek V4.1 GSQ-RCO no-thinking chat, artifact "
            + "\(evidence.repository.repoID)@\(evidence.repository.revision.prefix(12)), "
            + "tokenizer \(identity.sourceRepo)@\(identity.sourceRevision.prefix(12)), SHA-256 "
            + "\(identity.sha256.prefix(12))…"
    }

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cached: (key: String, vocabulary: DeepSeekV4Vocabulary)?

    /// The verified vocabulary of this exact tree, parsed once and revalidated
    /// against the live rooted binding on every cache hit.
    private static func vocabulary(beneath authority: ArtifactRuntimeAuthority) throws
        -> DeepSeekV4Vocabulary
    {
        let key = DeepSeekV41GGMLProductArtifact.artifactKey(authority)
        if let hit = cacheLock.withLock({ cached?.key == key ? cached?.vocabulary : nil }) {
            try DeepSeekV41GGMLProductArtifact.validateExecutionEvidence(authority)
            try authority.validateCurrentBinding()
            return hit
        }
        let vocabulary = try DeepSeekV41GGMLProductArtifact.loadTokenizer(authority)
        cacheLock.withLock { cached = (key, vocabulary) }
        return vocabulary
    }

    func encode(turns: [PromptTurn]) throws -> [Int] {
        let messages = turns.map { (turn: PromptTurn) -> DeepSeekV41NoThinkingChatPrompt.Message in
            DeepSeekV41NoThinkingChatPrompt.Message(
                role: turn.role == .user ? .user : .assistant,
                content: turn.text)
        }
        return try DeepSeekV41NoThinkingChatPrompt(
            messages: messages,
            addAssistantGenerationPrefix: true
        ).encode(using: vocabulary)
    }

    /// Token IDs a continued warm turn feeds after the previous assistant
    /// turn's closing `<｜end▁of▁sentence｜>` token:
    /// `<｜User｜>`, encoded `text`, `<｜Assistant｜>`, `</think>`.
    func continuation(user text: String) throws -> [Int] {
        var ids: [Int] = [try vocabulary.id(for: DeepSeekV41ChatControl.user.rawValue)]
        if !text.isEmpty {
            ids.append(contentsOf: try vocabulary.encode(text))
        }
        ids.append(try vocabulary.id(for: DeepSeekV41ChatControl.assistant.rawValue))
        ids.append(try vocabulary.id(for: DeepSeekV41ChatControl.thinkingEnd.rawValue))
        return ids
    }

    func decode(tokenIDs: [Int]) -> String {
        vocabulary.decode(
            Array(
                tokenIDs.prefix { (id: Int) -> Bool in
                    !terminalTokenIDs.contains(id)
                }))
    }
}

extension DeepSeekV41GGMLDecodeRunner: ProductRunnerFacade {}

enum DeepSeekV41GGMLProductRuntimeProvider {
    static let chatTemplateIdentifier = "no-thinking"
    /// Published product minimum budget for DeepSeek V4.1 Flash (2-bit) matching
    /// `model-catalog.json` and `CatalogFixtures.deepseekV41FlashGSQRCO`.
    static let productMinimumBudgetBytes: UInt64 = 3_410_000_000

    /// Capabilities advertised by the product runtime and preview mock runner,
    /// carrying the published product minimum budget rather than the raw GPU
    /// non-weight reserve.
    static var productCapabilities: RunnerCapabilities {
        let base = DeepSeekV41GGMLDecodeRunner(
            model: .deepseekV41Flash_GSQRCO,
            layout: .v41FlashGGMLContainer,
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

    static func policy(
        residencyCeilingBytes: UInt64? = nil
    ) -> DeepSeekV41GGMLMemoryPolicy {
        var resolved = DeepSeekV41GGMLMemoryPolicy.current
        if let ceiling = residencyCeilingBytes {
            resolved.residencyCeilingBytes = ceiling
        }
        return resolved
    }

    static let registration = ProductModelRuntimeProvider(model: .deepseekV41Flash_GSQRCO) {
        ModelRuntime.verified(
            capabilities: Self.productCapabilities,
            acceptsArtifact: { (index: ArtifactIndexIdentity) -> Bool in
                DeepSeekV41GGMLProductArtifact.accepts(index)
            },
            inspectArtifact: { (artifact: ArtifactReference) throws -> PreparedArtifactRuntimeInspection in
                guard let authority = artifact.runtimeAuthority else {
                    throw RunError.artifactNotReady(
                        "DeepSeek V4.1 GSQ-RCO requires complete verification and a rooted runtime authority")
                }
                let container = try DeepSeekV41GGMLProductArtifact.openContainer(authority)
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
            makeConversationTokenizer: { (artifact: ArtifactReference, _: Conversation) throws -> any VerifiedPromptTokenizing in
                try DeepSeekV41GGMLProductTokenizer(artifact: artifact)
            },
            makeConversationRunner: { (conversation: Conversation, context: RunnerContext) throws -> any ProductRunnerFacade in
                let chat = try chatContext(for: conversation, tokenizer: context.tokenizer)
                return DeepSeekV41GGMLDecodeRunner(
                    model: .deepseekV41Flash_GSQRCO,
                    layout: .v41FlashGGMLContainer,
                    chat: chat,
                    policy: Self.policy(residencyCeilingBytes: AppModel.ggmlResidencyCeilingBytes))
            })
    }

    /// Conversation continuation metadata for a DeepSeek V4.1 GSQ-RCO turn.
    static func chatContext(
        for conversation: Conversation,
        tokenizer: any PromptTokenizing
    ) throws -> DeepSeekV41GGMLChatContext? {
        guard let last = conversation.messages.last, last.role == .user else { return nil }
        let priorTurns = conversation.messages.dropLast().map { (message: Message) -> PromptTurn in
            PromptTurn(role: message.role, text: message.text)
        }
        let before = historyKey(priorTurns)
        let through = DeepSeekV41GGMLChatHistory.adding(
            role: Message.Role.user.rawValue, text: last.text, to: before)
        let continuation: [Int]
        if let ggmlTokenizer = tokenizer as? DeepSeekV41GGMLProductTokenizer {
            continuation = try ggmlTokenizer.continuation(user: last.text)
        } else {
            continuation = []
        }
        return DeepSeekV41GGMLChatContext(
            conversationID: conversation.id.uuidString,
            historyKeyBeforeUser: before,
            historyKeyThroughUser: through,
            continuationTokenIDs: continuation,
            decodeAnswer: { [tokenizer] (ids: [Int]) -> String in
                tokenizer.decode(tokenIDs: ids)
            })
    }

    static func historyKey(_ turns: [PromptTurn]) -> String {
        turns.reduce(DeepSeekV41GGMLChatHistory.start(template: chatTemplateIdentifier)) {
            (acc: String, turn: PromptTurn) -> String in
            DeepSeekV41GGMLChatHistory.adding(role: turn.role.rawValue, text: turn.text, to: acc)
        }
    }
}

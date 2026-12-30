import Foundation
import MLX
import MinirunKit
import MinirunServer
import ModelAdapters
import StorageCore

/// 1-slot budget-priced CoW snapshot of a Qwen4 model state right after a leading
/// system prompt prefix, enabling cross-conversation KV reuse when a new conversation
/// shares the same system prompt.
public struct Qwen4SystemCheckpoint {
    public let artifactKey: String
    public let kvQuantMode: Qwen4KVQuantMode
    public let tokenIDs: [Int]
    public let state: Qwen4ModelState

    public var residentBytes: UInt64 {
        UInt64(state.residentBytes)
    }

    public init(
        artifactKey: String,
        kvQuantMode: Qwen4KVQuantMode,
        tokenIDs: [Int],
        state: Qwen4ModelState
    ) {
        self.artifactKey = artifactKey
        self.kvQuantMode = kvQuantMode
        self.tokenIDs = tokenIDs
        self.state = state
    }
}

/// In-memory held state for Qwen4 OpenAI API turns.
final class Qwen4OpenAIHeldState {
    let artifactKey: String
    let declaredBudgetBytes: UInt64
    let kvQuantMode: Qwen4KVQuantMode
    let container: Qwen4Container
    var model: Qwen4Model
    var rung: Qwen4MemoryRung
    var session: Qwen4ChatSession
    /// Messages presented on the most recent completed turn (before its assistant reply).
    var lastRequestMessages: [Qwen4ChatMessage]
    var lastToolSchemas: [String]
    var lastAssistantContent: String?
    var lastAssistantReasoning: String?
    var lastAssistantToolCalls: [Qwen4ToolCall]?
    var lastReasoningEffort: Qwen4ReasoningEffort?
    /// Optional 1-slot system-prompt checkpoint (dropped on pressure or tight budget).
    var systemCheckpoint: Qwen4SystemCheckpoint?
    let entryFootprintBytes: UInt64
    let entryGPUAllocatedBytes: UInt64

    init(
        artifactKey: String,
        declaredBudgetBytes: UInt64,
        kvQuantMode: Qwen4KVQuantMode,
        container: Qwen4Container,
        model: Qwen4Model,
        rung: Qwen4MemoryRung,
        session: Qwen4ChatSession,
        lastRequestMessages: [Qwen4ChatMessage] = [],
        lastToolSchemas: [String] = [],
        lastAssistantContent: String? = nil,
        lastAssistantReasoning: String? = nil,
        lastAssistantToolCalls: [Qwen4ToolCall]? = nil,
        lastReasoningEffort: Qwen4ReasoningEffort? = nil,
        systemCheckpoint: Qwen4SystemCheckpoint? = nil,
        entryFootprintBytes: UInt64,
        entryGPUAllocatedBytes: UInt64 = 0
    ) {
        self.artifactKey = artifactKey
        self.declaredBudgetBytes = declaredBudgetBytes
        self.kvQuantMode = kvQuantMode
        self.container = container
        self.model = model
        self.rung = rung
        self.session = session
        self.lastRequestMessages = lastRequestMessages
        self.lastToolSchemas = lastToolSchemas
        self.lastAssistantContent = lastAssistantContent
        self.lastAssistantReasoning = lastAssistantReasoning
        self.lastAssistantToolCalls = lastAssistantToolCalls
        self.lastReasoningEffort = lastReasoningEffort
        self.systemCheckpoint = systemCheckpoint
        self.entryFootprintBytes = entryFootprintBytes
        self.entryGPUAllocatedBytes = entryGPUAllocatedBytes
    }
}

/// How an incoming stateless Qwen4 OpenAI chat request reuses (or rebuilds) KV state.
public enum Qwen4PrefixPlan: Equatable, Sendable {
    /// `session.consumedTokenIDs` (length `cachedTokens`) is a strict prefix of `promptIDs`.
    /// Feed ONLY `deltaTokenIDs = promptIDs[cachedTokens...]` directly onto `session.state`.
    case exactTokenPrefix(cachedTokens: Int, deltaTokenIDs: [Int])
    /// Incoming messages extend the exact prior turn's messages + whitespace-normalized
    /// assistant reply with the same reasoning effort. Feed `continuationTokenIDs` via
    /// `session.respond(to:)` (preserving canonical un-re-encoded assistant tokens).
    case canonicalMessageContinuation(cachedTokens: Int, continuationTokenIDs: [Int])
    /// The 1-slot system-prompt CoW checkpoint is a strict prefix of `promptIDs`.
    /// Restore from the checkpoint and feed ONLY `deltaTokenIDs = promptIDs[cachedTokens...]`.
    case systemCheckpoint(cachedTokens: Int, deltaTokenIDs: [Int])
    /// The bounded L2 disk prefix-state cache holds a verified single-file snapshot
    /// matching `promptIDs[..<cachedTokens]` on the exact chunk grid. Restore from disk
    /// and feed ONLY `deltaTokenIDs = promptIDs[cachedTokens...]`.
    case diskPrefixCache(cachedTokens: Int, deltaTokenIDs: [Int])
    /// Full prefill from position 0. `systemPrefixLength` is non-nil when the prompt has
    /// a leading system prefix eligible for 1-slot checkpointing if budget headroom allows.
    case fullPrefill(systemPrefixLength: Int?)
}

/// Pure prefix-matching logic for Qwen4 stateless OpenAI requests.
public enum Qwen4PrefixMatcher {
    /// Default minimum leading system prefix token count before creating a 1-slot checkpoint.
    public static let defaultSystemCheckpointMinimumTokens = 256
    /// Default free headroom required above `plan.requiredBytes + mtp.bytes` before
    /// retaining a 1-slot system checkpoint (`64.54 MB` Gated DeltaNet + PLE + margin).
    public static let defaultSystemCheckpointRequiredHeadroomBytes: UInt64 = 80 << 20

    public struct PriorTurnSnapshot: Sendable, Equatable {
        public let consumedTokenIDs: [Int]
        public let isUsable: Bool
        public let requestMessages: [Qwen4ChatMessage]
        public let toolSchemas: [String]
        public let assistantContent: String?
        public let assistantReasoning: String?
        public let assistantToolCalls: [Qwen4ToolCall]?
        public let reasoningEffort: Qwen4ReasoningEffort?

        public init(
            consumedTokenIDs: [Int],
            isUsable: Bool,
            requestMessages: [Qwen4ChatMessage],
            toolSchemas: [String] = [],
            assistantContent: String?,
            assistantReasoning: String?,
            assistantToolCalls: [Qwen4ToolCall]? = nil,
            reasoningEffort: Qwen4ReasoningEffort?
        ) {
            self.consumedTokenIDs = consumedTokenIDs
            self.isUsable = isUsable
            self.requestMessages = requestMessages
            self.toolSchemas = toolSchemas
            self.assistantContent = assistantContent
            self.assistantReasoning = assistantReasoning
            self.assistantToolCalls = assistantToolCalls
            self.reasoningEffort = reasoningEffort
        }
    }

    /// Resolve whether `promptIDs` can continue an in-memory session, match via canonical
    /// whitespace-normalized assistant continuation, restore from a 1-slot system checkpoint,
    /// or must prefill from position 0.
    public static func resolve(
        promptIDs: [Int],
        messages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort,
        toolSchemas: [String] = [],
        prior: PriorTurnSnapshot?,
        systemCheckpointTokenIDs: [Int]?,
        systemPrefixTokenCount: Int?,
        encodeContinuationSuffix: ([Qwen4ChatMessage], Qwen4ReasoningEffort) throws -> [Int],
        systemCheckpointMinimumTokens: Int = defaultSystemCheckpointMinimumTokens,
        chunkWidth: Int? = nil,
        diskPrefixMinimumTokens: Int? = nil,
        diskPrefixCacheLookup: (([Int]) -> Bool)? = nil
    ) throws -> Qwen4PrefixPlan {
        // 1. Strict token-ID prefix match against live session state.
        if let prior, prior.isUsable, !prior.consumedTokenIDs.isEmpty,
            promptIDs.count > prior.consumedTokenIDs.count,
            promptIDs.prefix(prior.consumedTokenIDs.count).elementsEqual(prior.consumedTokenIDs)
        {
            let cached = prior.consumedTokenIDs.count
            return .exactTokenPrefix(
                cachedTokens: cached,
                deltaTokenIDs: Array(promptIDs[cached...]))
        }

        // 2. Canonical message-prefix continuation (handles assistant whitespace normalization).
        if let prior, prior.isUsable, !prior.consumedTokenIDs.isEmpty,
            prior.reasoningEffort == reasoningEffort,
            prior.toolSchemas == toolSchemas,
            let priorAssistantContent = prior.assistantContent,
            messages.count > prior.requestMessages.count + 1,
            Array(messages.prefix(prior.requestMessages.count)) == prior.requestMessages
        {
            let assistantMsg = messages[prior.requestMessages.count]
            if assistantMsg.role == .assistant,
                Qwen4ChatEncoding.pythonStrip(assistantMsg.content)
                    == Qwen4ChatEncoding.pythonStrip(priorAssistantContent),
                Qwen4ChatEncoding.pythonStrip(assistantMsg.reasoning ?? "")
                    == Qwen4ChatEncoding.pythonStrip(prior.assistantReasoning ?? ""),
                Self.toolCallsMatchIgnoringIDs(assistantMsg.toolCalls, prior.assistantToolCalls)
            {
                let remaining = Array(messages[(prior.requestMessages.count + 1)...])
                let suffixIDs = try encodeContinuationSuffix(remaining, reasoningEffort)
                if !suffixIDs.isEmpty {
                    return .canonicalMessageContinuation(
                        cachedTokens: prior.consumedTokenIDs.count,
                        continuationTokenIDs: suffixIDs)
                }
            }
        }

        // 3. 1-slot system-prompt checkpoint match.
        if let ckptIDs = systemCheckpointTokenIDs, !ckptIDs.isEmpty,
            promptIDs.count > ckptIDs.count,
            promptIDs.prefix(ckptIDs.count).elementsEqual(ckptIDs)
        {
            return .systemCheckpoint(
                cachedTokens: ckptIDs.count,
                deltaTokenIDs: Array(promptIDs[ckptIDs.count...]))
        }

        // 4. Optional L2 bounded disk prefix-state cache match (chunk-grid aligned).
        if let diskLookup = diskPrefixCacheLookup,
            let prefixLen = systemPrefixTokenCount,
            let alignedLen = LongPrefixDiskCache.alignedPrefixLength(
                prefixTokenCount: prefixLen,
                promptTokenCount: promptIDs.count,
                chunkWidth: chunkWidth,
                minimumTokens: diskPrefixMinimumTokens ?? systemCheckpointMinimumTokens),
            diskLookup(Array(promptIDs[..<alignedLen]))
        {
            return .diskPrefixCache(
                cachedTokens: alignedLen,
                deltaTokenIDs: Array(promptIDs[alignedLen...]))
        }

        // 5. Full prefill from position 0 (optionally snapshotting a qualifying leading system prefix).
        let eligibleSystemPrefix: Int?
        if let prefixLen = systemPrefixTokenCount,
            prefixLen >= systemCheckpointMinimumTokens,
            prefixLen < promptIDs.count
        {
            eligibleSystemPrefix = prefixLen
        } else {
            eligibleSystemPrefix = nil
        }
        return .fullPrefill(systemPrefixLength: eligibleSystemPrefix)
    }

    /// Encode the continuation tokens following `<|im_end|>` for one or more trailing
    /// messages (system/user/assistant/tool) plus the generation prompt.
    public static func encodeContinuationSuffix(
        remainingMessages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort,
        precedingToolCalls: [Qwen4ToolCall]? = nil,
        using tokenizer: Qwen4Tokenizer
    ) throws -> [Int] {
        guard !remainingMessages.isEmpty else { return [] }
        if remainingMessages.count == 1, remainingMessages[0].role == .user {
            return try Qwen4ChatEncoding.continuation(
                user: remainingMessages[0].content,
                reasoningEffort: reasoningEffort,
                using: tokenizer)
        }
        return try Qwen4ChatEncoding.encodeContinuation(
            remainingMessages: remainingMessages,
            reasoningEffort: reasoningEffort,
            precedingToolCalls: precedingToolCalls,
            using: tokenizer)
    }

    /// Token count of the leading system turns (reasoning-effort turn + optional tools block +
    /// consecutive leading `.system` messages) if the conversation begins with at least one
    /// explicit `.system` message or non-empty `toolSchemas`.
    public static func leadingSystemPrefixTokenCount(
        messages: [Qwen4ChatMessage],
        reasoningEffort: Qwen4ReasoningEffort,
        toolSchemas: [String] = [],
        using tokenizer: Qwen4Tokenizer
    ) throws -> Int? {
        let leadingSystems = Array(messages.prefix { $0.role == .system })
        guard !leadingSystems.isEmpty || !toolSchemas.isEmpty else { return nil }
        let encoding = Qwen4ChatEncoding(
            messages: leadingSystems,
            reasoningEffort: reasoningEffort,
            addGenerationPrompt: false,
            toolSchemas: toolSchemas)
        return try encoding.encode(using: tokenizer).count
    }

    /// Map OpenAI wire `OpenAIReasoningEffort` to Qwen4's native `Qwen4ReasoningEffort`.
    public static func mapReasoningEffort(
        _ requested: OpenAIReasoningEffort?,
        default defaultEffort: Qwen4ReasoningEffort = .off
    ) -> Qwen4ReasoningEffort {
        guard let requested else { return defaultEffort }
        switch requested {
        case .off, .none: return .off
        case .low: return .low
        case .medium, .high: return .high
        case .xhigh: return .xhigh
        }
    }

    /// Convert OpenAI chat messages (mapping `developer` -> `system`, preserving `tool`
    /// and assistant `tool_calls`) to `Qwen4ChatMessage`.
    public static func convertMessages(_ messages: [OpenAIChatMessage]) -> [Qwen4ChatMessage] {
        messages.map { msg in
            switch msg.role {
            case .system, .developer:
                return .system(msg.content)
            case .user:
                return .user(msg.content)
            case .assistant:
                let calls = msg.toolCalls?.map {
                    Qwen4ToolCall(id: $0.id, name: $0.function.name, arguments: $0.function.arguments)
                }
                return .assistant(msg.content, reasoning: msg.reasoningContent, toolCalls: calls)
            case .tool:
                return .tool(msg.content, toolCallID: msg.toolCallId, name: msg.name)
            }
        }
    }

    private static func toolCallsMatchIgnoringIDs(
        _ lhs: [Qwen4ToolCall]?, _ rhs: [Qwen4ToolCall]?
    ) -> Bool {
        let left = lhs ?? []
        let right = rhs ?? []
        guard left.count == right.count else { return false }
        for (l, r) in zip(left, right) {
            guard l.name == r.name else { return false }
            let lCanon = canonicalArgumentsString(l.arguments)
            let rCanon = canonicalArgumentsString(r.arguments)
            if lCanon != rCanon { return false }
        }
        return true
    }

    private static func canonicalArgumentsString(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let parsed = try? JSONDecoder().decode(OpenAIJSONValue.self, from: Data(trimmed.utf8)) {
            return parsed.compactJSONString()
        }
        return trimmed
    }
}

/// Reusable direct-model Qwen4 OpenAI turn executor (used by both `OpenAIRunnerCoordinator`
/// and synthetic-fixture unit tests in `MinirunRunnersTests`).
public struct Qwen4OpenAITurnOutcome: Sendable, Equatable {
    public let generatedTokenIDs: [Int]
    public let finishReason: String
    public let promptTokens: Int
    public let cachedTokens: Int
    public let completionTokens: Int
    public let plan: Qwen4PrefixPlan
    public let createdSystemCheckpoint: Bool
    public let restoredFromDiskCache: Bool
    public let savedToDiskCache: Bool

    public init(
        generatedTokenIDs: [Int],
        finishReason: String,
        promptTokens: Int,
        cachedTokens: Int,
        completionTokens: Int,
        plan: Qwen4PrefixPlan,
        createdSystemCheckpoint: Bool,
        restoredFromDiskCache: Bool = false,
        savedToDiskCache: Bool = false
    ) {
        self.generatedTokenIDs = generatedTokenIDs
        self.finishReason = finishReason
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.completionTokens = completionTokens
        self.plan = plan
        self.createdSystemCheckpoint = createdSystemCheckpoint
        self.restoredFromDiskCache = restoredFromDiskCache
        self.savedToDiskCache = savedToDiskCache
    }
}

public enum Qwen4OpenAITurnExecutor {
    /// Execute one stateless Qwen4 turn against `model`, reusing `session`,
    /// `systemCheckpoint`, or `diskPrefixCache` according to `plan`, and
    /// optionally capturing a new 1-slot `systemCheckpoint` (when
    /// `maxSystemCheckpointBytes` covers `residentBytes`) and/or a single-file
    /// `LongPrefixDiskCache` snapshot (when `diskPrefixCache` is provided and
    /// the chunk-aligned prefix meets `diskPrefixCache.minimumPrefixTokens`).
    public static func execute(
        model: Qwen4Model,
        artifactKey: String,
        kvQuantMode: Qwen4KVQuantMode,
        promptIDs: [Int],
        plan: Qwen4PrefixPlan,
        session: inout Qwen4ChatSession?,
        systemCheckpoint: inout Qwen4SystemCheckpoint?,
        maxSystemCheckpointBytes: UInt64?,
        maxNewTokens: Int,
        passTokens: Int?,
        stopTokenIDs: [Int] = Qwen4Conversation.endOfTurnTokenIDs,
        mtpDepth: Int = 0,
        mtpGate: Qwen4MTPGate? = nil,
        sampling: SamplingParameters = .greedy,
        observer: Qwen4ChatSession.Observer = Qwen4ChatSession.Observer(),
        diskPrefixCache: LongPrefixDiskCache? = nil,
        diskPrefixChunkWidth: Int? = nil,
        diskPrefixMinimumTokens: Int? = nil,
        sessionBinding: Qwen4SessionBinding? = nil,
        onResolvedPlan: ((_ effectivePlan: Qwen4PrefixPlan, _ cachedTokens: Int) -> Void)? = nil
    ) throws -> Qwen4OpenAITurnOutcome {
        var createdCheckpoint = false
        var restoredFromDisk = false
        var savedToDisk = false
        var effectivePlan = plan
        let turn: Qwen4ChatSession.Turn
        let cachedTokens: Int

        let resolvedDiskChunkWidth = diskPrefixChunkWidth ?? passTokens
        let resolvedDiskMinTokens = diskPrefixCache.map {
            Swift.max($0.minimumPrefixTokens, diskPrefixMinimumTokens ?? $0.minimumPrefixTokens)
        }
        // Only save a disk snapshot when the budgeted execution `passTokens` covers
        // the fixed `resolvedDiskChunkWidth` (never exceed `passTokens` and never
        // save a differently-chunked state under `resolvedDiskChunkWidth`).
        let canSaveToDisk: Bool = {
            guard diskPrefixCache != nil else { return false }
            if let maxPass = passTokens {
                guard let diskWidth = resolvedDiskChunkWidth, diskWidth > 0 else {
                    return false
                }
                return maxPass >= diskWidth
            }
            return true
        }()

        func resolvedBinding() -> Qwen4SessionBinding {
            sessionBinding ?? Qwen4SessionBinding.forContainer(model.container)
        }

        func runFullPrefill(
            systemPrefixLength: Int?,
            session: inout Qwen4ChatSession?,
            systemCheckpoint: inout Qwen4SystemCheckpoint?
        ) throws -> Qwen4ChatSession.Turn {
            // Drop prior session KV AND any stale system checkpoint BEFORE prefilling
            // fresh so an old System Prompt A checkpoint never coexists with System Prompt B.
            session = nil
            if systemCheckpoint != nil {
                systemCheckpoint = nil
                MLX.Memory.clearCache()
            }
            let fresh = try Qwen4ChatSession(model: model, stopTokenIDs: stopTokenIDs)
            session = fresh

            let diskAlignedLen: Int? = {
                guard canSaveToDisk,
                    let minTokens = resolvedDiskMinTokens,
                    let rawLen = systemPrefixLength
                else { return nil }
                return LongPrefixDiskCache.alignedPrefixLength(
                    prefixTokenCount: rawLen,
                    promptTokenCount: promptIDs.count,
                    chunkWidth: resolvedDiskChunkWidth,
                    minimumTokens: minTokens)
            }()

            let splitPrefixLen: Int?
            let prefixPassTokens: Int?
            if let aligned = diskAlignedLen {
                splitPrefixLen = aligned
                prefixPassTokens = resolvedDiskChunkWidth ?? passTokens
            } else if maxSystemCheckpointBytes != nil,
                let rawLen = systemPrefixLength,
                rawLen > 0,
                rawLen < promptIDs.count
            {
                splitPrefixLen = rawLen
                prefixPassTokens = passTokens
            } else {
                splitPrefixLen = nil
                prefixPassTokens = passTokens
            }

            if let prefixLen = splitPrefixLen {
                let prefixIDs = Array(promptIDs[..<prefixLen])
                let restIDs = Array(promptIDs[prefixLen...])
                try fresh.prefillPrefix(
                    model: model,
                    tokenIDs: prefixIDs,
                    passTokens: prefixPassTokens,
                    observer: observer)
                if let diskPrefixCache, diskAlignedLen != nil {
                    if let saved = try? diskPrefixCache.save(
                        state: fresh.state,
                        prefixTokenIDs: prefixIDs,
                        artifactKey: artifactKey,
                        kvQuantMode: kvQuantMode,
                        chunkWidth: resolvedDiskChunkWidth,
                        model: model,
                        binding: resolvedBinding()),
                        saved != nil
                    {
                        savedToDisk = true
                    }
                }
                // Price the exact materialized prefix state against free budget headroom
                // before retaining a 1-slot CoW snapshot (never overshoot declaredBudgetBytes).
                if let maxCheckpointBytes = maxSystemCheckpointBytes,
                    UInt64(fresh.state.residentBytes) <= maxCheckpointBytes
                {
                    systemCheckpoint = Qwen4SystemCheckpoint(
                        artifactKey: artifactKey,
                        kvQuantMode: kvQuantMode,
                        tokenIDs: prefixIDs,
                        state: fresh.state)
                    createdCheckpoint = true
                }
                return try fresh.respondDirect(
                    model: model,
                    deltaTokenIDs: restIDs,
                    maxNewTokens: maxNewTokens,
                    passTokens: passTokens,
                    mtpDepth: mtpDepth,
                    mtpGate: mtpGate,
                    sampling: sampling,
                    observer: observer)
            } else {
                return try fresh.respond(
                    model: model,
                    to: promptIDs,
                    maxNewTokens: maxNewTokens,
                    passTokens: passTokens,
                    mtpDepth: mtpDepth,
                    mtpGate: mtpGate,
                    sampling: sampling,
                    observer: observer)
            }
        }

        switch plan {
        case .exactTokenPrefix(let cached, let delta):
            guard let live = session, live.isUsable else {
                throw Qwen4Error.configuration("exact prefix plan requires a usable held session")
            }
            cachedTokens = cached
            onResolvedPlan?(effectivePlan, cachedTokens)
            turn = try live.respondDirect(
                model: model,
                deltaTokenIDs: delta,
                maxNewTokens: maxNewTokens,
                passTokens: passTokens,
                mtpDepth: mtpDepth,
                mtpGate: mtpGate,
                sampling: sampling,
                observer: observer)

        case .canonicalMessageContinuation(let cached, let continuation):
            guard let live = session, live.isUsable else {
                throw Qwen4Error.configuration("canonical continuation requires a usable held session")
            }
            cachedTokens = cached
            onResolvedPlan?(effectivePlan, cachedTokens)
            turn = try live.respond(
                model: model,
                to: continuation,
                maxNewTokens: maxNewTokens,
                passTokens: passTokens,
                mtpDepth: mtpDepth,
                mtpGate: mtpGate,
                sampling: sampling,
                observer: observer)

        case .systemCheckpoint(let cached, let delta):
            guard let ckpt = systemCheckpoint, ckpt.tokenIDs.count == cached else {
                throw Qwen4Error.configuration("system checkpoint plan requires a matching checkpoint")
            }
            // Drop old session KV before restoring checkpoint so only one live session exists.
            session = nil
            let restored = try Qwen4ChatSession(
                snapshot: ckpt.state,
                consumedTokenIDs: ckpt.tokenIDs,
                pendingTokenID: nil,
                turnCount: 0,
                stopTokenIDs: stopTokenIDs)
            session = restored
            cachedTokens = cached
            onResolvedPlan?(effectivePlan, cachedTokens)
            turn = try restored.respondDirect(
                model: model,
                deltaTokenIDs: delta,
                maxNewTokens: maxNewTokens,
                passTokens: passTokens,
                mtpDepth: mtpDepth,
                mtpGate: mtpGate,
                sampling: sampling,
                observer: observer)

        case .diskPrefixCache(let cached, let delta):
            guard cached > 0, cached < promptIDs.count else {
                throw Qwen4Error.configuration(
                    "disk prefix cache plan has invalid cachedTokens \(cached) for prompt length \(promptIDs.count)")
            }
            // Drop prior session KV and stale checkpoint before restoring from disk.
            session = nil
            if systemCheckpoint != nil {
                systemCheckpoint = nil
                MLX.Memory.clearCache()
            }
            let prefixIDs = Array(promptIDs[..<cached])
            let diskKey = LongPrefixDiskCache.makeKey(
                artifactKey: artifactKey,
                inferenceRevision: Qwen4SessionState.inferenceRevision,
                kvQuantMode: kvQuantMode,
                chunkWidth: resolvedDiskChunkWidth,
                prefixTokenIDs: prefixIDs)
            if let diskPrefixCache,
                let restoredSnapshot = diskPrefixCache.restore(
                    key: diskKey,
                    expectedPrefixTokenIDs: prefixIDs,
                    model: model,
                    binding: resolvedBinding())
            {
                let restored = try Qwen4ChatSession(
                    restored: restoredSnapshot,
                    stopTokenIDs: stopTokenIDs)
                session = restored
                if let maxCheckpointBytes = maxSystemCheckpointBytes,
                    UInt64(restored.state.residentBytes) <= maxCheckpointBytes
                {
                    systemCheckpoint = Qwen4SystemCheckpoint(
                        artifactKey: artifactKey,
                        kvQuantMode: kvQuantMode,
                        tokenIDs: prefixIDs,
                        state: restored.state)
                    createdCheckpoint = true
                }
                restoredFromDisk = true
                cachedTokens = cached
                onResolvedPlan?(effectivePlan, cachedTokens)
                turn = try restored.respondDirect(
                    model: model,
                    deltaTokenIDs: delta,
                    maxNewTokens: maxNewTokens,
                    passTokens: passTokens,
                    mtpDepth: mtpDepth,
                    mtpGate: mtpGate,
                    sampling: sampling,
                    observer: observer)
            } else {
                // Corrupt or vanished disk snapshot was self-healed (deleted); fall back
                // cleanly to live prefill and re-populate the cache.
                effectivePlan = .fullPrefill(systemPrefixLength: cached)
                cachedTokens = 0
                onResolvedPlan?(effectivePlan, cachedTokens)
                turn = try runFullPrefill(
                    systemPrefixLength: cached,
                    session: &session,
                    systemCheckpoint: &systemCheckpoint)
            }

        case .fullPrefill(let systemPrefixLength):
            cachedTokens = 0
            onResolvedPlan?(effectivePlan, cachedTokens)
            turn = try runFullPrefill(
                systemPrefixLength: systemPrefixLength,
                session: &session,
                systemCheckpoint: &systemCheckpoint)
        }

        let finishReason = turn.finishReason == "eos" ? "stop" : turn.finishReason
        return Qwen4OpenAITurnOutcome(
            generatedTokenIDs: turn.generatedTokenIDs,
            finishReason: finishReason,
            promptTokens: promptIDs.count,
            cachedTokens: cachedTokens,
            completionTokens: turn.generatedTokenIDs.count,
            plan: effectivePlan,
            createdSystemCheckpoint: createdCheckpoint,
            restoredFromDiskCache: restoredFromDisk,
            savedToDiskCache: savedToDisk)
    }
}

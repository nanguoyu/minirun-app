import Darwin
import Foundation
import MLX
import MinirunKit
import MinirunServer
import ModelAdapters
import StorageCore

/// One verified local model registered with ``OpenAIRunnerCoordinator``.
public struct OpenAIRegisteredModel: Sendable {
    /// Model identifier exposed in `/v1/models` and matched against `request.model`.
    public let id: String
    /// Internal catalog model identifier (`.qwen4_35BA3B`, `.qwen4_35BA3B_oQ3e`, or `.deepseekV41Flash`).
    public let modelID: ModelID
    public let ownedBy: String
    public let artifact: ArtifactReference
    /// Declared memory budget enforced before opening weights (`DECISIONS.md` entry 1).
    public let memoryBudgetBytes: UInt64
    public let defaultMaxTokens: Int
    public let qwen4KVQuantMode: Qwen4KVQuantMode
    public let qwen4DefaultReasoningEffort: Qwen4ReasoningEffort
    public let qwen4Source: Qwen4ContainerSource
    public let qwen4Publication: HuggingFaceRepoRef
    public let qwen4Policy: Qwen4MemoryPolicy
    public let residencyCeilingBytes: UInt64?
    public let systemCheckpointMinimumTokens: Int
    public let systemCheckpointRequiredHeadroomBytes: UInt64

    public init(
        id: String,
        modelID: ModelID,
        ownedBy: String = "minirun",
        artifact: ArtifactReference,
        memoryBudgetBytes: UInt64,
        defaultMaxTokens: Int = 512,
        qwen4KVQuantMode: Qwen4KVQuantMode = .bf16,
        qwen4DefaultReasoningEffort: Qwen4ReasoningEffort = .off,
        qwen4Source: Qwen4ContainerSource? = nil,
        qwen4Publication: HuggingFaceRepoRef? = nil,
        qwen4Policy: Qwen4MemoryPolicy = .current,
        residencyCeilingBytes: UInt64? = GPUResidencyLimits.current().residencyCeilingBytes,
        systemCheckpointMinimumTokens: Int = Qwen4PrefixMatcher.defaultSystemCheckpointMinimumTokens,
        systemCheckpointRequiredHeadroomBytes: UInt64 =
            Qwen4PrefixMatcher.defaultSystemCheckpointRequiredHeadroomBytes
    ) {
        self.id = id
        self.modelID = modelID
        self.ownedBy = ownedBy
        self.artifact = artifact
        self.memoryBudgetBytes = memoryBudgetBytes
        self.defaultMaxTokens = max(1, defaultMaxTokens)
        self.qwen4KVQuantMode = qwen4KVQuantMode
        self.qwen4DefaultReasoningEffort = qwen4DefaultReasoningEffort
        self.qwen4Source = qwen4Source ?? Qwen4ProductArtifact.defaultSource(for: modelID)
        self.qwen4Publication =
            qwen4Publication ?? Qwen4ProductArtifact.defaultPublication(for: modelID)
        self.qwen4Policy = qwen4Policy
        self.residencyCeilingBytes = residencyCeilingBytes
        self.systemCheckpointMinimumTokens = systemCheckpointMinimumTokens
        self.systemCheckpointRequiredHeadroomBytes = systemCheckpointRequiredHeadroomBytes
    }
}

/// Bridges `MinirunServer.LocalAPIBackend` to Qwen4 and DeepSeek V4.1 MLX runners,
/// enforcing declared memory budgets, single-active-model residency (`ActiveHeldModelStore`),
/// strict token-ID prefix KV reuse, and seeded host sampling.
public final class OpenAIRunnerCoordinator: LocalAPIBackend, @unchecked Sendable {
    private let lock = NSLock()
    private var modelsByID: [String: OpenAIRegisteredModel]
    private var orderedIDs: [String]
    private var cachedQwen4Tokenizers: [String: Qwen4Tokenizer] = [:]
    private let createdTimestamp: Int
    /// Optional bounded L2 single-file disk prefix-state cache (`nil` by default so unit
    /// tests never pollute user caches unless injected).
    public let prefixDiskCache: LongPrefixDiskCache?

    /// Internal prompt/token codec seam for synthetic-fixture end-to-end tests whose
    /// tiny container vocabulary (`1024`) cannot index real `tiktoken.model` special IDs.
    /// Production always leaves this `nil` and loads the verified `Qwen4Tokenizer`.
    struct Qwen4PromptCodec: Sendable {
        let stopTokenIDs: [Int]
        let encodePrompt: @Sendable ([Qwen4ChatMessage], Qwen4ReasoningEffort, [String]) throws -> [Int]
        let leadingSystemPrefixTokenCount:
            @Sendable ([Qwen4ChatMessage], Qwen4ReasoningEffort, [String]) throws -> Int?
        let encodeContinuationSuffix:
            @Sendable ([Qwen4ChatMessage], Qwen4ReasoningEffort, [Qwen4ToolCall]?) throws -> [Int]
        let decodeTokens: @Sendable ([Int]) -> String
    }

    /// Internal planning telemetry emitted once per Qwen4 turn for end-to-end tests.
    struct Qwen4TurnPlanObservation: Equatable, Sendable {
        let initialPrefixPlan: Qwen4PrefixPlan
        let finalPrefixPlan: Qwen4PrefixPlan
        let blockTokens: Int
        let planPassTokens: Int
        let planPassLimit: Qwen4PassLimit
        let diskCacheChunkWidth: Int
        let promptTokenCount: Int
    }

    private let qwen4PromptCodec: Qwen4PromptCodec?
    private let onQwen4TurnPlanned: (@Sendable (Qwen4TurnPlanObservation) -> Void)?

    public convenience init(
        models: [OpenAIRegisteredModel],
        createdTimestamp: Int = Int(Date().timeIntervalSince1970),
        prefixDiskCacheDirectory: URL? = nil,
        prefixDiskCacheMaxEntries: Int = LongPrefixDiskCache.defaultMaxEntries,
        prefixDiskCacheMaxTotalBytes: UInt64 = LongPrefixDiskCache.defaultMaxTotalBytes,
        prefixDiskCacheMinimumTokens: Int = LongPrefixDiskCache.defaultMinimumPrefixTokens
    ) {
        self.init(
            models: models,
            createdTimestamp: createdTimestamp,
            prefixDiskCacheDirectory: prefixDiskCacheDirectory,
            prefixDiskCacheMaxEntries: prefixDiskCacheMaxEntries,
            prefixDiskCacheMaxTotalBytes: prefixDiskCacheMaxTotalBytes,
            prefixDiskCacheMinimumTokens: prefixDiskCacheMinimumTokens,
            qwen4PromptCodec: nil,
            onQwen4TurnPlanned: nil)
    }

    init(
        models: [OpenAIRegisteredModel],
        createdTimestamp: Int = Int(Date().timeIntervalSince1970),
        prefixDiskCacheDirectory: URL? = nil,
        prefixDiskCacheMaxEntries: Int = LongPrefixDiskCache.defaultMaxEntries,
        prefixDiskCacheMaxTotalBytes: UInt64 = LongPrefixDiskCache.defaultMaxTotalBytes,
        prefixDiskCacheMinimumTokens: Int = LongPrefixDiskCache.defaultMinimumPrefixTokens,
        qwen4PromptCodec: Qwen4PromptCodec?,
        onQwen4TurnPlanned: (@Sendable (Qwen4TurnPlanObservation) -> Void)?
    ) {
        var map: [String: OpenAIRegisteredModel] = [:]
        var order: [String] = []
        for entry in models {
            if map[entry.id] == nil {
                order.append(entry.id)
            }
            map[entry.id] = entry
        }
        self.modelsByID = map
        self.orderedIDs = order
        self.createdTimestamp = createdTimestamp
        self.qwen4PromptCodec = qwen4PromptCodec
        self.onQwen4TurnPlanned = onQwen4TurnPlanned
        if let dir = prefixDiskCacheDirectory {
            self.prefixDiskCache = try? LongPrefixDiskCache(
                directory: dir,
                maxEntries: prefixDiskCacheMaxEntries,
                maxTotalBytes: prefixDiskCacheMaxTotalBytes,
                minimumPrefixTokens: prefixDiskCacheMinimumTokens)
        } else {
            self.prefixDiskCache = nil
        }
    }

    public func updateModels(_ models: [OpenAIRegisteredModel]) {
        lock.withLock {
            modelsByID.removeAll()
            orderedIDs.removeAll()
            for entry in models {
                if modelsByID[entry.id] == nil {
                    orderedIDs.append(entry.id)
                }
                modelsByID[entry.id] = entry
            }
        }
    }

    public func listModels() async -> [OpenAIModelObject] {
        lock.withLock {
            orderedIDs.compactMap { id in
                guard let entry = modelsByID[id] else { return nil }
                return OpenAIModelObject(
                    id: entry.id, created: createdTimestamp, ownedBy: entry.ownedBy)
            }
        }
    }

    public func startsInsideThinking(for request: ValidatedChatCompletionRequest) async -> Bool {
        guard let entry = registeredModel(named: request.model) else { return false }
        switch entry.modelID {
        case .qwen4_35BA3B, .qwen4_35BA3B_oQ3e:
            let effort = Qwen4PrefixMatcher.mapReasoningEffort(
                request.reasoningEffort, default: entry.qwen4DefaultReasoningEffort)
            return effort != .off
        default:
            return false
        }
    }

    public func toolCallFormat(for request: ValidatedChatCompletionRequest) async
        -> OpenAIToolCallFormat
    {
        guard let entry = registeredModel(named: request.model) else { return .auto }
        switch entry.modelID {
        case .qwen4_35BA3B, .qwen4_35BA3B_oQ3e:
            return .qwenXML
        case .deepseekV41Flash:
            return .deepSeekDSML
        default:
            return .auto
        }
    }

    public func executeChatCompletion(
        _ request: ValidatedChatCompletionRequest,
        cancellation: LocalAPICancellationToken,
        onAccepted: @escaping @Sendable () -> Void,
        onTextDelta: @escaping @Sendable (String) -> Void
    ) async throws -> LocalAPIChatCompletionResult {
        guard let entry = registeredModel(named: request.model) else {
            throw OpenAIAPIError.modelNotFound(request.model)
        }
        if cancellation.isCancelled {
            throw CancellationError()
        }

        return try await withCheckedThrowingContinuation { continuation in
            let thread = Thread {
                autoreleasepool {
                    do {
                        let result: LocalAPIChatCompletionResult
                        switch entry.modelID {
                        case .qwen4_35BA3B, .qwen4_35BA3B_oQ3e:
                            result = try self.runQwen4(
                                entry: entry,
                                request: request,
                                cancellation: cancellation,
                                onAccepted: onAccepted,
                                onTextDelta: onTextDelta)
                        case .deepseekV41Flash:
                            result = try self.runDeepSeekV41(
                                entry: entry,
                                request: request,
                                cancellation: cancellation,
                                onAccepted: onAccepted,
                                onTextDelta: onTextDelta)
                        default:
                            throw OpenAIAPIError.invalidRequest(
                                "Model '\(entry.id)' (\(entry.modelID.rawValue)) is not supported by the OpenAI API server",
                                param: "model")
                        }
                        continuation.resume(returning: result)
                    } catch {
                        continuation.resume(throwing: Self.mapError(error))
                    }
                }
            }
            thread.name = "minirun.openai.\(entry.modelID.rawValue)"
            thread.qualityOfService = .userInitiated
            thread.stackSize = 8 << 20
            thread.start()
        }
    }

    // MARK: - Qwen4 Execution

    private func runQwen4(
        entry: OpenAIRegisteredModel,
        request: ValidatedChatCompletionRequest,
        cancellation: LocalAPICancellationToken,
        onAccepted: @escaping @Sendable () -> Void,
        onTextDelta: @escaping @Sendable (String) -> Void
    ) throws -> LocalAPIChatCompletionResult {
        #if !arch(arm64)
            throw OpenAIAPIError.serverError("Qwen4 MLX execution requires Apple silicon")
        #else
            guard let authority = entry.artifact.runtimeAuthority else {
                throw RunError.artifactNotReady(
                    "Qwen4 requires complete verification and a rooted runtime authority")
            }
            try Qwen4ProductArtifact.validateExecutionEvidence(
                authority, source: entry.qwen4Source, publication: entry.qwen4Publication,
                model: entry.modelID)
            try authority.validateCurrentBinding()

            let artifactKey = Qwen4ProductArtifact.artifactKey(authority)
            let tokenizer: Qwen4Tokenizer?
            if qwen4PromptCodec != nil {
                tokenizer = nil
            } else {
                tokenizer = try loadQwen4Tokenizer(
                    authority: authority, artifactKey: artifactKey, source: entry.qwen4Source,
                    publication: entry.qwen4Publication, model: entry.modelID)
            }

            let effort = Qwen4PrefixMatcher.mapReasoningEffort(
                request.reasoningEffort, default: entry.qwen4DefaultReasoningEffort)
            let qwenMessages = Qwen4PrefixMatcher.convertMessages(request.messages)
            let effectiveToolSchemas = Self.effectiveToolSchemas(for: request)
            let promptIDs: [Int]
            if let codec = qwen4PromptCodec {
                promptIDs = try codec.encodePrompt(qwenMessages, effort, effectiveToolSchemas)
            } else {
                promptIDs = try Qwen4ChatEncoding(
                    messages: qwenMessages,
                    reasoningEffort: effort,
                    addGenerationPrompt: true,
                    toolSchemas: effectiveToolSchemas
                ).encode(using: tokenizer!)
            }

            guard !promptIDs.isEmpty else {
                throw OpenAIAPIError.invalidRequest("Encoded prompt is empty", param: "messages")
            }
            let maxNewTokens = request.maxTokens ?? entry.defaultMaxTokens
            let sampling = SamplingParameters(
                temperature: request.temperature, topP: request.topP, seed: request.seed)
            let budget = entry.memoryBudgetBytes
            var policy = entry.qwen4Policy.withKVQuantMode(entry.qwen4KVQuantMode)
            if policy.nativeDecode == nil {
                policy.nativeDecode = true
            }
            let kvMode = policy.resolvedKVQuantMode
            let diskCacheChunkWidth = LongPrefixDiskCache.resolvedChunkAlignment(
                statedPassTokens: policy.statedPassTokens)
            let effectiveDiskMinTokens: Int? = prefixDiskCache.map {
                Swift.max(entry.systemCheckpointMinimumTokens, $0.minimumPrefixTokens)
            }

            _ = ProcessFileLimit.raiseIfNeeded()
            if cancellation.isCancelled { throw CancellationError() }

            // Strictly one held model across the process: drops App Qwen4 or V4.1 first.
            var held = ActiveHeldModelStore.takeQwen4OpenAI(
                artifactKey: artifactKey, declaredBudgetBytes: budget, kvQuantMode: kvMode)

            let atStart: ProcessFootprint?
            if held == nil, let settled = Qwen4EntryFootprint.settled() {
                atStart = settled.footprint
            } else {
                atStart = ProcessFootprint.current()
            }
            let entryFootprint = held?.entryFootprintBytes ?? atStart?.footprintBytes ?? 0
            let entryGPUAllocated =
                held?.entryGPUAllocatedBytes ?? Qwen4GPUResidencyAccounting.currentGPUAllocatedBytes()

            let container = try held?.container
                ?? Qwen4ProductArtifact.openContainer(
                    authority, source: entry.qwen4Source, publication: entry.qwen4Publication,
                    model: entry.modelID)

            let effectiveResidencyCeiling = Qwen4DecodeRunner.effectiveResidencyCeilingBytes(
                entry.residencyCeilingBytes,
                entryFootprintBytes: entryFootprint,
                entryGPUAllocatedBytes: entryGPUAllocated)
            let ladder = try Qwen4DialLadder(
                container: container,
                policy: policy,
                residencyCeilingBytes: effectiveResidencyCeiling,
                mapsCleanFiles: true)

            // Resolve prefix reuse plan (exact token-ID -> canonical message -> 1-slot system ckpt -> L2 disk cache -> full)
            // BEFORE `ladder.mtpChoice` so disk prefix cache hits price `blockTokens = delta.count`.
            let priorSnapshot: Qwen4PrefixMatcher.PriorTurnSnapshot? = held.map { h in
                Qwen4PrefixMatcher.PriorTurnSnapshot(
                    consumedTokenIDs: h.session.consumedTokenIDs,
                    isUsable: h.session.isUsable && h.session.matchesKVQuantMode(kvMode),
                    requestMessages: h.lastRequestMessages,
                    toolSchemas: h.lastToolSchemas,
                    assistantContent: h.lastAssistantContent,
                    assistantReasoning: h.lastAssistantReasoning,
                    assistantToolCalls: h.lastAssistantToolCalls,
                    reasoningEffort: h.lastReasoningEffort)
            }
            let systemPrefixCount: Int?
            if let codec = qwen4PromptCodec {
                systemPrefixCount = try codec.leadingSystemPrefixTokenCount(
                    qwenMessages, effort, effectiveToolSchemas)
            } else {
                systemPrefixCount = try Qwen4PrefixMatcher.leadingSystemPrefixTokenCount(
                    messages: qwenMessages,
                    reasoningEffort: effort,
                    toolSchemas: effectiveToolSchemas,
                    using: tokenizer!)
            }
            let precedingAssistantToolCalls: [Qwen4ToolCall]? = {
                guard let prior = priorSnapshot,
                    qwenMessages.count > prior.requestMessages.count
                else { return nil }
                return qwenMessages[prior.requestMessages.count].toolCalls
            }()

            let sessionBinding = Qwen4SessionBinding(
                sourceRepository: container.manifest.sourceRepository,
                sourceRevision: container.manifest.sourceRevision,
                publicationRevision: authority.evidence.repository.revision,
                treeIdentity: authority.evidence.treeIdentity)

            var validatedDiskEntries: [LongPrefixDiskCache.Key: LongPrefixDiskCache.EntryInfo] = [:]

            func validateDiskCacheEntry(prefixIDs: [Int], maxPositions: Int) -> Bool {
                guard let diskCache = prefixDiskCache,
                    let minTokens = effectiveDiskMinTokens,
                    prefixIDs.count >= minTokens,
                    prefixIDs.count < promptIDs.count,
                    prefixIDs.count <= maxPositions
                else { return false }
                let diskKey = LongPrefixDiskCache.makeKey(
                    artifactKey: artifactKey,
                    inferenceRevision: Qwen4SessionState.inferenceRevision,
                    kvQuantMode: kvMode,
                    chunkWidth: diskCacheChunkWidth,
                    prefixTokenIDs: prefixIDs)
                let info: LongPrefixDiskCache.EntryInfo
                if let cached = validatedDiskEntries[diskKey],
                    let current = diskCache.entryInfo(for: diskKey),
                    current == cached
                {
                    info = cached
                } else {
                    guard
                        let verified = diskCache.validateSnapshot(
                            for: diskKey,
                            expectedPrefixTokenIDs: prefixIDs,
                            container: container,
                            binding: sessionBinding)
                    else {
                        validatedDiskEntries.removeValue(forKey: diskKey)
                        return false
                    }
                    validatedDiskEntries[diskKey] = verified
                    info = verified
                }
                return info.key.kvQuantMode == kvMode
                    && info.key.chunkWidth == diskCacheChunkWidth
                    && info.prefixTokenCount == prefixIDs.count
                    && info.fileBytes > 0
                    && info.fileBytes <= budget
            }

            let initialPrefixPlan = try Qwen4PrefixMatcher.resolve(
                promptIDs: promptIDs,
                messages: qwenMessages,
                reasoningEffort: effort,
                toolSchemas: effectiveToolSchemas,
                prior: priorSnapshot,
                systemCheckpointTokenIDs: held?.systemCheckpoint?.tokenIDs,
                systemPrefixTokenCount: systemPrefixCount,
                encodeContinuationSuffix: { remaining, reqEffort in
                    if let codec = self.qwen4PromptCodec {
                        return try codec.encodeContinuationSuffix(
                            remaining, reqEffort, precedingAssistantToolCalls)
                    }
                    return try Qwen4PrefixMatcher.encodeContinuationSuffix(
                        remainingMessages: remaining,
                        reasoningEffort: reqEffort,
                        precedingToolCalls: precedingAssistantToolCalls,
                        using: tokenizer!)
                },
                systemCheckpointMinimumTokens: entry.systemCheckpointMinimumTokens,
                chunkWidth: prefixDiskCache != nil ? diskCacheChunkWidth : nil,
                diskPrefixMinimumTokens: effectiveDiskMinTokens,
                diskPrefixCacheLookup: prefixDiskCache == nil
                    ? nil
                    : { prefixIDs in
                        validateDiskCacheEntry(
                            prefixIDs: prefixIDs,
                            maxPositions: container.config.maximumPositionCount)
                    })

            let fallbackSystemPrefix: Int? = {
                guard let len = systemPrefixCount,
                    len >= entry.systemCheckpointMinimumTokens,
                    len < promptIDs.count
                else { return nil }
                return len
            }()

            func plannedPositionsAndBlockTokens(
                for candidatePlan: Qwen4PrefixPlan
            ) -> (positions: Int, blockTokens: Int) {
                switch candidatePlan {
                case .exactTokenPrefix(let cached, let delta):
                    return (cached + delta.count + max(1, maxNewTokens) - 1, delta.count)
                case .canonicalMessageContinuation(_, let continuation):
                    guard let live = held?.session else {
                        return (promptIDs.count + max(1, maxNewTokens) - 1, promptIDs.count)
                    }
                    return (
                        live.positions(afterTurnOf: continuation, maxNewTokens: maxNewTokens),
                        live.fedTokenIDs(for: continuation).count
                    )
                case .systemCheckpoint(let cached, let delta),
                    .diskPrefixCache(let cached, let delta):
                    return (cached + delta.count + max(1, maxNewTokens) - 1, delta.count)
                case .fullPrefill:
                    return (promptIDs.count + max(1, maxNewTokens) - 1, promptIDs.count)
                }
            }

            func fallbackPlanAfterInRAMLoss(maxPositions: Int) -> Qwen4PrefixPlan {
                if prefixDiskCache != nil,
                    let minTokens = effectiveDiskMinTokens,
                    let rawPrefixCount = systemPrefixCount,
                    let alignedLen = LongPrefixDiskCache.alignedPrefixLength(
                        prefixTokenCount: rawPrefixCount,
                        promptTokenCount: promptIDs.count,
                        chunkWidth: diskCacheChunkWidth,
                        minimumTokens: minTokens),
                    validateDiskCacheEntry(
                        prefixIDs: Array(promptIDs[..<alignedLen]),
                        maxPositions: maxPositions)
                {
                    return .diskPrefixCache(
                        cachedTokens: alignedLen,
                        deltaTokenIDs: Array(promptIDs[alignedLen...]))
                }
                return .fullPrefill(systemPrefixLength: fallbackSystemPrefix)
            }

            let draftsWithMTP = Self.shouldDraftWithMTP(
                hasMTPExpertUnits: !container.mtpExpertUnits.isEmpty, sampling: sampling)
            let mtpEvidence = Qwen4MTPEvidence.forHead(
                sourceRevision: container.manifest.sourceRevision,
                thinking: effort != .off)

            func chooseLadderPlan(
                positions: Int,
                blockTokens: Int,
                previousHeldExperts: Int
            ) throws -> (plan: Qwen4MemoryPlan, mtp: Qwen4MTPPlan) {
                if positions > container.config.maximumPositionCount {
                    if let held { ActiveHeldModelStore.holdQwen4OpenAI(held) }
                    throw RunError.promptNotSupported(
                        reason: "this conversation would reach \(positions) positions; Qwen4 holds "
                            + "\(container.config.maximumPositionCount)")
                }
                guard
                    let chosen = ladder.mtpChoice(
                        budgetBytes: budget,
                        positions: positions,
                        blockTokens: blockTokens,
                        holdsExperts: true,
                        previousHeldExpertsPerLayer: previousHeldExperts,
                        enabled: draftsWithMTP,
                        evidence: mtpEvidence)
                else {
                    if let held { ActiveHeldModelStore.holdQwen4OpenAI(held) }
                    let floor = ladder.withoutNativePass.plan(.floor, positions: positions)
                    throw RunError.budgetBelowMinimum(
                        declared: budget, minimum: floor.requiredBytes, model: entry.modelID)
                }
                return chosen
            }

            var prefixPlan = initialPrefixPlan
            var (positions, plannedBlockTokens) = plannedPositionsAndBlockTokens(for: prefixPlan)
            var chosen = try chooseLadderPlan(
                positions: positions,
                blockTokens: plannedBlockTokens,
                previousHeldExperts: held?.rung == .layerDenseAndHead
                    ? (held?.model.experts.held?.width ?? 0) : 0)

            // Converge `prefixPlan` and `ladder.mtpChoice` across any post-ladder downgrade
            // (rung switch, RAM system-checkpoint headroom eviction, or disk-cache/plan
            // incompatibility) BEFORE opening or mutating `Qwen4Model`, so `plan.passTokens`
            // and `minimumPassTokens` admission always reflect the final `blockTokens`.
            var droppedHeldForRungSwitch = false
            var droppedSystemCheckpointForHeadroom = false
            for _ in 0..<4 {
                let candidatePlan = chosen.plan
                let candidateMTP = chosen.mtp
                let requiredWithMTP = candidatePlan.requiredBytes &+ candidateMTP.bytes
                let freeHeadroom = budget > requiredWithMTP ? budget - requiredWithMTP : 0
                var nextPrefixPlan = prefixPlan

                if let current = held, current.rung != candidatePlan.rung {
                    droppedHeldForRungSwitch = true
                    switch nextPrefixPlan {
                    case .exactTokenPrefix, .canonicalMessageContinuation, .systemCheckpoint:
                        nextPrefixPlan = fallbackPlanAfterInRAMLoss(
                            maxPositions: candidatePlan.contextPositions)
                    case .diskPrefixCache, .fullPrefill:
                        break
                    }
                }

                if !droppedHeldForRungSwitch,
                    let existingCkpt = held?.systemCheckpoint,
                    existingCkpt.residentBytes > freeHeadroom
                {
                    droppedSystemCheckpointForHeadroom = true
                    if case .systemCheckpoint = nextPrefixPlan {
                        nextPrefixPlan = fallbackPlanAfterInRAMLoss(
                            maxPositions: candidatePlan.contextPositions)
                    }
                }

                if case .diskPrefixCache(let cached, _) = nextPrefixPlan {
                    let compatible =
                        cached > 0
                        && cached < promptIDs.count
                        && cached <= candidatePlan.contextPositions
                        && candidatePlan.policy.resolvedKVQuantMode == kvMode
                        && validateDiskCacheEntry(
                            prefixIDs: Array(promptIDs[..<cached]),
                            maxPositions: candidatePlan.contextPositions)
                    if !compatible {
                        nextPrefixPlan = .fullPrefill(systemPrefixLength: fallbackSystemPrefix)
                    }
                }

                if nextPrefixPlan == prefixPlan {
                    break
                }

                prefixPlan = nextPrefixPlan
                let updated = plannedPositionsAndBlockTokens(for: prefixPlan)
                if updated.blockTokens != plannedBlockTokens
                    || updated.positions != candidatePlan.contextPositions
                {
                    positions = updated.positions
                    plannedBlockTokens = updated.blockTokens
                    let prevHeld =
                        (!droppedHeldForRungSwitch && held?.rung == .layerDenseAndHead)
                        ? (held?.model.experts.held?.width ?? 0) : 0
                    chosen = try chooseLadderPlan(
                        positions: positions,
                        blockTokens: plannedBlockTokens,
                        previousHeldExperts: prevHeld)
                }
            }

            var plan = chosen.plan
            var mtp = chosen.mtp
            var turnIsNative = plan.nativeDecodeBytes != nil
            let requiredWithMTP = plan.requiredBytes &+ mtp.bytes
            let freeHeadroom = budget > requiredWithMTP ? budget - requiredWithMTP : 0
            var maxSystemCheckpointBytes: UInt64? =
                freeHeadroom >= entry.systemCheckpointRequiredHeadroomBytes ? freeHeadroom : nil

            // Release unbudgeted native decode/verify buffers on a warm model before
            // checking headroom or executing (matches `Qwen4DecodeRunner`).
            if !turnIsNative, let warmModel = held?.model, warmModel.nativeDecodeBytes > 0 {
                warmModel.releaseNativeDecode()
            }
            if mtp.depth == 0, let warmModel = held?.model, warmModel.nativeVerifyBytes > 0 {
                warmModel.releaseNativeVerifyRows()
            }

            // Apply RAM system-checkpoint headroom eviction decided during convergence.
            if droppedSystemCheckpointForHeadroom, held?.systemCheckpoint != nil {
                held?.systemCheckpoint = nil
                MLX.Memory.clearCache()
            }

            var streamingSlots =
                mtp.expertPoolSlots > 0
                ? mtp.expertPoolSlots : (plan.expertPoolSlots > 0 ? plan.expertPoolSlots : nil)
            MLX.Memory.cacheLimit = Int(clamping: plan.mlxCacheBytes)
            if turnIsNative { MLX.Memory.clearCache() }

            let model: Qwen4Model
            var activeSession: Qwen4ChatSession? = held?.session
            var activeCheckpoint: Qwen4SystemCheckpoint? = held?.systemCheckpoint

            if !droppedHeldForRungSwitch, let current = held, current.rung == plan.rung {
                model = current.model
                if model.streamSchedule != plan.streamSchedule {
                    try model.setStreamSchedule(plan.streamSchedule)
                }
                try Self.reconcileMTPHead(on: model, targetDepth: mtp.depth)
                let currentHeld = model.experts.held?.width ?? 0
                let currentSlots = model.experts.streamingPoolSlots
                if currentHeld != plan.heldExpertsPerLayer
                    || (plan.heldExpertsPerLayer == 0 && streamingSlots != nil
                        && currentSlots != streamingSlots)
                {
                    MLX.Memory.clearCache()
                    if currentHeld > 0, plan.heldExpertsPerLayer > 0 {
                        let liveWithOldAndNewLayer = Qwen4RunEngine.liveBytesDuringHeldResize(
                            pinnedBytes: plan.pinnedBytes,
                            mappedResidentBytes: plan.mappedResidentBytes,
                            sessionStateBytes: UInt64(current.session.state.residentBytes),
                            currentHeldBytes: ladder.census.heldExpertBytes(width: currentHeld),
                            heldExpertResizeBytes: plan.heldExpertResizeBytes,
                            nativeBytes: UInt64(model.nativeDecodeBytes + model.nativeVerifyBytes))
                        if liveWithOldAndNewLayer > budget {
                            try model.setHeldExpertsPerLayer(0)
                        }
                    }
                    try model.setHeldExpertsPerLayer(
                        plan.heldExpertsPerLayer, streamingSlots: streamingSlots)
                }
                if model.options.nativeDecode != turnIsNative {
                    model.setNativeDecode(turnIsNative)
                }
            } else {
                // Switching rungs: drop prior held model + checkpoint before loading new weights.
                activeSession = nil
                activeCheckpoint = nil
                if held != nil {
                    held = nil
                    MLX.Memory.clearCache()
                }
                guard let residency = plan.rung.residency else {
                    throw RunError.pinPlanUnitUnsupported(plan.rung.rawValue)
                }
                var options = Qwen4ModelOptions()
                options.kvQuantMode = kvMode
                options.residency = residency
                options.expertPoolSlots = streamingSlots
                options.heldExpertsPerLayer = plan.heldExpertsPerLayer
                options.loadsMTPHead = mtp.depth > 0
                options.verifyRows = container.mtpExpertUnits.isEmpty ? 0 : Qwen4MTPPlan.verifyRows
                options.verifiesTileDigests = false
                options.streamSchedule = plan.streamSchedule
                options.expertsBypassFileCache = policy.resolvedExpertsBypassFileCache(
                    routedExpertBytes: ladder.census.routedExpertBytes,
                    nonExpertModelBytes: ladder.census.nonExpertModelBytes,
                    isResident: residency.pinsExperts)
                options.expertsUseUBCVictimCache = policy.resolvedExpertsUseUBCVictimCache(
                    routedExpertBytes: ladder.census.routedExpertBytes,
                    nonExpertModelBytes: ladder.census.nonExpertModelBytes,
                    isResident: residency.pinsExperts)
                options.mapsCleanResidentTensors = container.isOnInternalNonRemovableStorage
                options.nativeDecode = turnIsNative
                options.residencyReservedHeadroomBytes =
                    Qwen4GPUResidencyAccounting.totalReservedHeadroomBytes(
                        entryFootprintBytes: entryFootprint,
                        entryGPUAllocatedBytes: entryGPUAllocated)
                model = try Qwen4Model(container: container, options: options)
            }

            // Reconcile clean-mmap shortfall against the held-expert pool (or refuse),
            // matching `Qwen4DecodeRunner`.
            let plannedMapped =
                plan.mappedResidentBytes
                + (mtp.depth > 0 ? ladder.census.cleanMapping.mtpDenseBytes : 0)
            let actualMapped = UInt64(model.mappedResidentBytes)
            if actualMapped < plannedMapped {
                let shortfall = plannedMapped - actualMapped
                guard
                    let width = Qwen4RunEngine.heldWidthCoveringMappingShortfall(
                        plan: plan, mtpBytes: mtp.bytes, census: ladder.census,
                        budgetBytes: budget, shortfallBytes: shortfall)
                else {
                    activeSession = nil
                    activeCheckpoint = nil
                    held = nil
                    MLX.Memory.clearCache()
                    throw RunError.budgetBelowMinimum(
                        declared: budget, minimum: plan.requiredBytes + mtp.bytes + shortfall,
                        model: entry.modelID)
                }
                if width != (model.experts.held?.width ?? 0) {
                    MLX.Memory.clearCache()
                    try model.setHeldExpertsPerLayer(width, streamingSlots: streamingSlots)
                }
                let effectiveHeldBytes = ladder.census.heldExpertBytes(width: width)
                let adjustedRequired =
                    (plan.requiredBytes - plan.heldExpertBytes)
                    &+ effectiveHeldBytes &+ mtp.bytes &+ shortfall
                let adjustedFreeHeadroom =
                    budget > adjustedRequired ? budget - adjustedRequired : 0
                maxSystemCheckpointBytes =
                    adjustedFreeHeadroom >= entry.systemCheckpointRequiredHeadroomBytes
                    ? adjustedFreeHeadroom : nil
                if let existingCkpt = activeCheckpoint,
                    existingCkpt.residentBytes > adjustedFreeHeadroom
                {
                    activeCheckpoint = nil
                    held?.systemCheckpoint = nil
                    MLX.Memory.clearCache()
                    if case .systemCheckpoint = prefixPlan {
                        prefixPlan = fallbackPlanAfterInRAMLoss(maxPositions: plan.contextPositions)
                        let updated = plannedPositionsAndBlockTokens(for: prefixPlan)
                        if updated.blockTokens > plannedBlockTokens {
                            guard
                                let replanned = ladder.mtpChoice(
                                    budgetBytes: budget,
                                    positions: updated.positions,
                                    blockTokens: updated.blockTokens,
                                    holdsExperts: true,
                                    previousHeldExpertsPerLayer: model.experts.held?.width ?? 0,
                                    enabled: draftsWithMTP,
                                    evidence: mtpEvidence),
                                replanned.plan.rung == plan.rung,
                                let replanWidth = Qwen4RunEngine.heldWidthCoveringMappingShortfall(
                                    plan: replanned.plan, mtpBytes: replanned.mtp.bytes,
                                    census: ladder.census, budgetBytes: budget,
                                    shortfallBytes: shortfall)
                            else {
                                activeSession = nil
                                activeCheckpoint = nil
                                held = nil
                                MLX.Memory.clearCache()
                                let floor = ladder.withoutNativePass.plan(
                                    .floor, positions: updated.positions)
                                throw RunError.budgetBelowMinimum(
                                    declared: budget,
                                    minimum: floor.requiredBytes &+ shortfall,
                                    model: entry.modelID)
                            }
                            plan = replanned.plan
                            mtp = replanned.mtp
                            turnIsNative = plan.nativeDecodeBytes != nil
                            plannedBlockTokens = updated.blockTokens
                            streamingSlots =
                                mtp.expertPoolSlots > 0
                                ? mtp.expertPoolSlots
                                : (plan.expertPoolSlots > 0 ? plan.expertPoolSlots : nil)
                            let currentHeldWidth = model.experts.held?.width ?? 0
                            let currentStreamSlots = model.experts.streamingPoolSlots
                            if replanWidth != currentHeldWidth
                                || (replanWidth == 0 && streamingSlots != nil
                                    && currentStreamSlots != streamingSlots)
                            {
                                MLX.Memory.clearCache()
                                try model.setHeldExpertsPerLayer(
                                    replanWidth, streamingSlots: streamingSlots)
                            }
                            try Self.reconcileMTPHead(on: model, targetDepth: mtp.depth)
                            if model.streamSchedule != plan.streamSchedule {
                                try model.setStreamSchedule(plan.streamSchedule)
                            }
                            if model.options.nativeDecode != turnIsNative {
                                model.setNativeDecode(turnIsNative)
                            }
                            if !turnIsNative, model.nativeDecodeBytes > 0 {
                                model.releaseNativeDecode()
                            }
                            if mtp.depth == 0, model.nativeVerifyBytes > 0 {
                                model.releaseNativeVerifyRows()
                            }
                            MLX.Memory.cacheLimit = Int(clamping: plan.mlxCacheBytes)
                            let replanHeldBytes = ladder.census.heldExpertBytes(width: replanWidth)
                            let replanRequired =
                                (plan.requiredBytes - plan.heldExpertBytes)
                                &+ replanHeldBytes &+ mtp.bytes &+ shortfall
                            let replanFree = budget > replanRequired ? budget - replanRequired : 0
                            maxSystemCheckpointBytes =
                                replanFree >= entry.systemCheckpointRequiredHeadroomBytes
                                ? replanFree : nil
                        }
                    }
                }
            }

            let wiredLimitTarget = Qwen4WiredMemory.recommendedLimitBytes(
                pinnedBytes: plan.pinnedBytes + (mtp.depth > 0 ? ladder.census.mtpDenseBytes : 0),
                heldExpertBytes: plan.heldExpertBytes,
                mlxCacheBytes: plan.mlxCacheBytes,
                holdsRoutedExperts: plan.heldExpertsPerLayer > 0,
                residencyCeilingBytes: effectiveResidencyCeiling,
                budgetBytes: budget,
                isGPU: Device.defaultDevice().deviceType == .gpu)
            let wiredLease = Qwen4WiredMemoryLease.acquire(bytes: wiredLimitTarget)
            defer { wiredLease?.release() }

            let sentry = Qwen4BudgetSentry(declaredBudgetBytes: budget, floorBytes: entryFootprint)
            do {
                try sentry.check()
            } catch {
                activeSession = nil
                activeCheckpoint = nil
                held = nil
                MLX.Memory.clearCache()
                throw error
            }
            if cancellation.isCancelled { throw CancellationError() }

            // Request passed admission and budget check: signal server to open SSE stream.
            onAccepted()

            var streamingDecoder = tokenizer?.streamingDecoder()
            var emittedTokens: [Int] = []
            let stopTokenIDs = qwen4PromptCodec?.stopTokenIDs ?? Qwen4Conversation.endOfTurnTokenIDs
            let stopSet = Set(stopTokenIDs)

            let observer = Qwen4ChatSession.Observer(
                checkpoint: {
                    if cancellation.isCancelled { throw CancellationError() }
                    try sentry.check()
                },
                token: { _, tokenID, _ in
                    emittedTokens.append(tokenID)
                    guard !stopSet.contains(tokenID) else { return }
                    let piece: String
                    if let codec = self.qwen4PromptCodec {
                        piece = codec.decodeTokens([tokenID])
                    } else {
                        piece = streamingDecoder?.append(tokenID) ?? ""
                    }
                    if !piece.isEmpty {
                        onTextDelta(piece)
                    }
                })

            onQwen4TurnPlanned?(
                Qwen4TurnPlanObservation(
                    initialPrefixPlan: initialPrefixPlan,
                    finalPrefixPlan: prefixPlan,
                    blockTokens: plannedBlockTokens,
                    planPassTokens: plan.passTokens,
                    planPassLimit: plan.passLimit,
                    diskCacheChunkWidth: diskCacheChunkWidth,
                    promptTokenCount: promptIDs.count))

            func decodeReplyTokens(_ tokenIDs: [Int]) -> String {
                let visible = Array(tokenIDs.prefix { !stopSet.contains($0) })
                if let codec = qwen4PromptCodec {
                    return codec.decodeTokens(visible)
                }
                return tokenizer?.decode(visible) ?? ""
            }

            var resolvedCachedTokens = 0
            let outcome: Qwen4OpenAITurnOutcome
            do {
                outcome = try Qwen4OpenAITurnExecutor.execute(
                    model: model,
                    artifactKey: artifactKey,
                    kvQuantMode: kvMode,
                    promptIDs: promptIDs,
                    plan: prefixPlan,
                    session: &activeSession,
                    systemCheckpoint: &activeCheckpoint,
                    maxSystemCheckpointBytes: maxSystemCheckpointBytes,
                    maxNewTokens: maxNewTokens,
                    passTokens: plan.passTokens,
                    stopTokenIDs: stopTokenIDs,
                    mtpDepth: mtp.depth,
                    mtpGate: mtp.gate,
                    sampling: sampling,
                    observer: observer,
                    diskPrefixCache: prefixDiskCache,
                    diskPrefixChunkWidth: prefixDiskCache != nil ? diskCacheChunkWidth : nil,
                    diskPrefixMinimumTokens: effectiveDiskMinTokens,
                    sessionBinding: sessionBinding,
                    onResolvedPlan: { _, cached in
                        resolvedCachedTokens = cached
                    })
            } catch let stopped as Qwen4ChatSession.Stopped
                where stopped.underlying is CancellationError
            {
                let tail = streamingDecoder?.finish() ?? ""
                if !tail.isEmpty { onTextDelta(tail) }
                if stopped.prefillCompleted, let live = activeSession, live.isUsable {
                    let fullRaw = decodeReplyTokens(stopped.generatedTokenIDs)
                    let parsedReply = Self.splitQwen4Reply(
                        fullRaw,
                        startsInsideThinking: effort != .off,
                        tools: effectiveToolSchemas.isEmpty ? [] : request.tools)
                    ActiveHeldModelStore.holdQwen4OpenAI(
                        Qwen4OpenAIHeldState(
                            artifactKey: artifactKey,
                            declaredBudgetBytes: budget,
                            kvQuantMode: kvMode,
                            container: container,
                            model: model,
                            rung: plan.rung,
                            session: live,
                            lastRequestMessages: qwenMessages,
                            lastToolSchemas: effectiveToolSchemas,
                            lastAssistantContent: parsedReply.content,
                            lastAssistantReasoning: parsedReply.reasoning,
                            lastAssistantToolCalls: parsedReply.toolCalls,
                            lastReasoningEffort: effort,
                            systemCheckpoint: activeCheckpoint,
                            entryFootprintBytes: entryFootprint,
                            entryGPUAllocatedBytes: entryGPUAllocated))
                    return LocalAPIChatCompletionResult(
                        finishReason: "stop",
                        promptTokens: promptIDs.count,
                        cachedTokens: resolvedCachedTokens,
                        completionTokens: stopped.generatedTokenIDs.count)
                }
                activeSession = nil
                activeCheckpoint = nil
                held = nil
                MLX.Memory.clearCache()
                throw CancellationError()
            } catch {
                // Drop over-budget / failed model state immediately rather than re-holding.
                activeSession = nil
                activeCheckpoint = nil
                held = nil
                MLX.Memory.clearCache()
                throw error
            }

            let tail = streamingDecoder?.finish() ?? ""
            if !tail.isEmpty {
                onTextDelta(tail)
            }

            if let live = activeSession, live.isUsable {
                let fullRaw = decodeReplyTokens(outcome.generatedTokenIDs)
                let parsedReply = Self.splitQwen4Reply(
                    fullRaw,
                    startsInsideThinking: effort != .off,
                    tools: effectiveToolSchemas.isEmpty ? [] : request.tools)
                ActiveHeldModelStore.holdQwen4OpenAI(
                    Qwen4OpenAIHeldState(
                        artifactKey: artifactKey,
                        declaredBudgetBytes: budget,
                        kvQuantMode: kvMode,
                        container: container,
                        model: model,
                        rung: plan.rung,
                        session: live,
                        lastRequestMessages: qwenMessages,
                        lastToolSchemas: effectiveToolSchemas,
                        lastAssistantContent: parsedReply.content,
                        lastAssistantReasoning: parsedReply.reasoning,
                        lastAssistantToolCalls: parsedReply.toolCalls,
                        lastReasoningEffort: effort,
                        systemCheckpoint: activeCheckpoint,
                        entryFootprintBytes: entryFootprint,
                        entryGPUAllocatedBytes: entryGPUAllocated))
            }

            return LocalAPIChatCompletionResult(
                finishReason: outcome.finishReason,
                promptTokens: outcome.promptTokens,
                cachedTokens: outcome.cachedTokens,
                completionTokens: outcome.completionTokens)
        #endif
    }

    // MARK: - DeepSeek V4.1 Execution

    private func runDeepSeekV41(
        entry: OpenAIRegisteredModel,
        request: ValidatedChatCompletionRequest,
        cancellation: LocalAPICancellationToken,
        onAccepted: @escaping @Sendable () -> Void,
        onTextDelta: @escaping @Sendable (String) -> Void
    ) throws -> LocalAPIChatCompletionResult {
        #if !arch(arm64)
            throw OpenAIAPIError.serverError("DeepSeek V4.1 MLX execution requires Apple silicon")
        #else
            guard let authority = entry.artifact.runtimeAuthority else {
                throw RunError.artifactNotReady(
                    "DeepSeek V4.1 requires complete verification and a rooted runtime authority")
            }
            try DeepSeekV41DecodeRunner.validateExecutionEvidence(authority)
            try authority.validateCurrentBinding()

            let artifactKey =
                "\(authority.rootURL.standardizedFileURL.path)\u{0}"
                + "\(authority.evidence.repository.repoID)@\(authority.evidence.repository.revision)\u{0}"
                + authority.evidence.treeIdentity
            let budget = entry.memoryBudgetBytes
            guard budget >= DeepSeekV41ProductMemoryBudget.minimumBudgetBytes else {
                throw RunError.budgetBelowMinimum(
                    declared: budget,
                    minimum: DeepSeekV41ProductMemoryBudget.minimumBudgetBytes,
                    model: .deepseekV41Flash)
            }
            let maxNewTokens = request.maxTokens ?? entry.defaultMaxTokens
            let sampling = SamplingParameters(
                temperature: request.temperature, topP: request.topP, seed: request.seed)

            _ = ProcessFileLimit.raiseIfNeeded()
            if cancellation.isCancelled { throw CancellationError() }

            // Strictly one held model across the process: drops App/API Qwen4 first.
            let held: DeepSeekV41HeldSession
            if let existing = ActiveHeldModelStore.takeDeepSeekV41OpenAI(
                artifactKey: artifactKey, declaredBudgetBytes: budget)
            {
                held = existing
            } else {
                held = try openDeepSeekV41HeldSession(
                    authority: authority,
                    artifactKey: artifactKey,
                    declaredBudgetBytes: budget,
                    cancellation: cancellation)
            }

            guard let vocabulary = held.vocabulary else {
                held.release()
                throw RunError.artifactNotReady("DeepSeek V4.1 held session has no tokenizer")
            }

            let v41Messages = Self.convertDeepSeekV41Messages(request.messages)
            let effectiveToolSchemas = Self.effectiveDeepSeekV41ToolSchemas(for: request)
            let promptIDs = try DeepSeekV41NoThinkingChatPrompt(
                messages: v41Messages,
                addAssistantGenerationPrefix: true,
                toolSchemas: effectiveToolSchemas
            ).encode(using: vocabulary)
            guard !promptIDs.isEmpty else {
                ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                throw OpenAIAPIError.invalidRequest("Encoded prompt is empty", param: "messages")
            }

            // Capture prefix-hit token count BEFORE planning/running so both
            // `laterBlockTokenCount` and cancellation reporting see the exact prefix reused.
            let preTurnCachedTokens: Int
            if case .continued(let reused, _) = DeepSeekV41Model.sessionPath(
                consumed: held.state?.tokenIDs, prompt: promptIDs)
            {
                preTurnCachedTokens = reused
            } else {
                preTurnCachedTokens = 0
            }
            let firstBlockTokenCount =
                preTurnCachedTokens > 0
                ? (held.state?.firstBlockTokens ?? preTurnCachedTokens)
                : promptIDs.count
            let laterBlockTokenCount =
                preTurnCachedTokens > 0 ? (promptIDs.count - preTurnCachedTokens) : 0

            // Plan & enforce budget for this turn's total context positions before running.
            let knobs = try DeepSeekV41EffectiveKnobs.resolve(
                RunKnobs(), scale: .product, declaredBudgetBytes: budget)
            guard let cacheBytes = UInt64(exactly: knobs.mlxCacheLimitBytes) else {
                ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                throw RunError.knobOutOfRange(
                    name: "mlxCacheLimitBytes", value: "\(knobs.mlxCacheLimitBytes)",
                    allowed: "a non-negative UInt64 byte count")
            }
            let expertPoolBytes = held.artifact?.expertPoolBudgetBytes ?? 0
            let retainedHostBytes = held.artifact?.hostRetainedMemory.totalBytes ?? 0
            let pinnedBytes = held.artifact?.pinnedResidentBytes ?? 0
            let expertTileStrideBytes = UInt64((try? held.artifact?.expertTileStrideBytes()) ?? 0)
            let plan = try DeepSeekV41ProductMemoryBudget.plan(
                declaredBudgetBytes: budget,
                config: held.model.config,
                promptTokenCount: promptIDs.count,
                maximumNewTokens: maxNewTokens,
                expertPoolBytes: expertPoolBytes,
                mlxCacheBytes: cacheBytes,
                pinnedDeterministicBytes: pinnedBytes,
                expertTileStrideBytes: expertTileStrideBytes,
                retainedHostBytes: retainedHostBytes,
                gatherStacksOperands: !(held.artifact?.usesExpertSlab ?? false),
                firstBlockTokenCount: firstBlockTokenCount,
                laterBlockTokenCount: laterBlockTokenCount)
            if plan.requiredBudgetBytes > budget {
                ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                throw RunError.budgetBelowMinimum(
                    declared: budget, minimum: plan.requiredBudgetBytes, model: .deepseekV41Flash)
            }

            // Gate `DeepSeekV41NativeChain` installation/retention on `lendsNativePass`
            // (matching `DeepSeekV41RunEngine`), releasing unbudgeted chain buffers when
            // this turn's envelope cannot lend them.
            let totalPositions = promptIDs.count + maxNewTokens - 1
            let neededAtStart = Swift.min(totalPositions, promptIDs.count + 1)
            let steppedCap = DeepSeekV41NativeChain.steppedCapacity(
                forNeededPositions: neededAtStart, positionLimit: totalPositions)
            let chainHeldBytes = DeepSeekV41NativeChain.heldBytes(
                config: held.model.config, positions: steppedCap)
            let canLendNativeChain = Self.canLendV41NativeChain(
                heldBytes: chainHeldBytes,
                denseReadAheadBytes: plan.denseReadAheadBytes,
                pinning: pinnedBytes > 0)
            if canLendNativeChain {
                if held.model.nativeChain == nil,
                    DeepSeekV41NativeChain.isEnabled(stated: nil),
                    let chain = DeepSeekV41NativeChain(
                        config: held.model.config,
                        preAttnStageTopK: held.preAttnStageTopK,
                        environment: [:])
                {
                    held.model.nativeChain = chain
                }
            } else if held.model.nativeChain != nil {
                held.model.nativeChain?.releaseCaches()
                held.model.nativeChain = nil
                MLX.Memory.clearCache()
            }

            let breachBox = V41BudgetBreachBox()
            let sentry = DeepSeekV41BudgetSentry(
                declaredBudgetBytes: budget,
                cancellationCheck: {
                    if let peak = breachBox.peakBytes {
                        throw RunError.budgetExceeded(peakBytes: peak, declaredBytes: budget)
                    }
                    if cancellation.isCancelled { throw CancellationError() }
                },
                exceeded: { added in
                    breachBox.record(peakBytes: added)
                    cancellation.cancel()
                })
            sentry.setFloor(held.entryFootprintBytes)
            do {
                try sentry.check()
            } catch {
                if let peak = breachBox.peakBytes {
                    held.release()
                    MLX.Memory.clearCache()
                    throw RunError.budgetExceeded(peakBytes: peak, declaredBytes: budget)
                }
                ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                throw error
            }

            // Request passed admission and budget check.
            onAccepted()

            var decoder = vocabulary.streamingDecoder()
            var emittedCount = 0
            let eosSet = held.eosTokenIDs

            do {
                let turn = try held.runTurn(
                    promptIDs: promptIDs,
                    maxNewTokens: maxNewTokens,
                    passTokens: plan.prefillPassTokens,
                    sampling: sampling,
                    cancellationCheck: {
                        try sentry.check()
                    },
                    onToken: { _, tokenID in
                        emittedCount += 1
                        guard !eosSet.contains(tokenID) else { return }
                        let piece = decoder.append(tokenID)
                        if !piece.isEmpty {
                            onTextDelta(piece)
                        }
                    })
                if let peak = breachBox.peakBytes {
                    held.release()
                    MLX.Memory.clearCache()
                    throw RunError.budgetExceeded(peakBytes: peak, declaredBytes: budget)
                }
                let tail = decoder.finish()
                if !tail.isEmpty { onTextDelta(tail) }
                ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                return LocalAPIChatCompletionResult(
                    finishReason: turn.finishReason,
                    promptTokens: turn.promptTokens,
                    cachedTokens: turn.cachedTokens,
                    completionTokens: turn.completionTokens)
            } catch {
                if let peak = breachBox.peakBytes {
                    // Budget breach: evict over-budget session immediately and propagate
                    // `RunError.budgetExceeded` (mapped to 503 insufficient_memory_budget),
                    // never treating a budget breach as a normal stop or re-holding it.
                    held.release()
                    MLX.Memory.clearCache()
                    throw RunError.budgetExceeded(peakBytes: peak, declaredBytes: budget)
                }
                if error is CancellationError {
                    let tail = decoder.finish()
                    if !tail.isEmpty { onTextDelta(tail) }
                    ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                    if emittedCount > 0 {
                        return LocalAPIChatCompletionResult(
                            finishReason: "stop",
                            promptTokens: promptIDs.count,
                            cachedTokens: preTurnCachedTokens,
                            completionTokens: emittedCount)
                    }
                    throw CancellationError()
                }
                ActiveHeldModelStore.holdDeepSeekV41OpenAI(held)
                throw error
            }
        #endif
    }

    private func openDeepSeekV41HeldSession(
        authority: ArtifactRuntimeAuthority,
        artifactKey: String,
        declaredBudgetBytes: UInt64,
        cancellation: LocalAPICancellationToken
    ) throws -> DeepSeekV41HeldSession {
        let identity = authority.evidence.index
        guard let configurationIdentity = identity.configuration,
            let tokenizerIdentity = identity.tokenizer
        else {
            throw RunError.artifactNotReady("the V4.1 index omits config or tokenizer identity")
        }
        let huggingFaceData = try Self.verifiedV41Data(
            file: configurationIdentity.file, expectedBytes: configurationIdentity.bytes,
            expectedSHA256: configurationIdentity.sha256, beneath: authority, maximumBytes: 1 << 20)
        let tokenizerData = try Self.verifiedV41Data(
            file: tokenizerIdentity.file, expectedBytes: tokenizerIdentity.bytes,
            expectedSHA256: tokenizerIdentity.sha256, beneath: authority, maximumBytes: 32 << 20)
        let indexData = try authority.openFile("index.json").readAll(maximumBytes: 8 << 20)
        let index = try DeepSeekV41ArtifactIndex(json: indexData)
        let inferenceData = try authority.openFile(index.argumentsFile).readAll(
            maximumBytes: 1 << 20)

        let config = try DeepSeekV41Config(
            inferenceJSON: inferenceData, huggingFaceJSON: huggingFaceData)
        let vocabulary = try autoreleasepool { try DeepSeekV4Vocabulary(data: tokenizerData) }
        let endOfSentence = try vocabulary.id(
            for: DeepSeekV41ChatControl.endOfSentence.rawValue)

        let entryFootprint =
            Qwen4EntryFootprint.settled()?.footprint.footprintBytes
            ?? ProcessFootprint.current()?.footprintBytes ?? 0

        let knobs = try DeepSeekV41EffectiveKnobs.resolve(
            RunKnobs(), scale: .product, declaredBudgetBytes: declaredBudgetBytes)
        let layer12 = try DeepSeekV41Layer12Configuration.resolve(
            artifactRoot: authority.rootURL,
            allowsAdaptivePerLayerSlab: false,
            knobs: knobs,
            declaredBudgetBytes: declaredBudgetBytes,
            expertCount: config.routedExpertCount,
            environment: nil)
        let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) { path in
            try authority.openFileDescriptor(path)
        }
        // Install a turn-scoped check box so Turn 1's cancellation token is never
        // retained permanently inside `DeepSeekV41ModelArtifact`.
        let artifactCheckBox = DeepSeekV41HeldSession.TurnCheckBox()
        artifactCheckBox.set {
            if cancellation.isCancelled { throw CancellationError() }
        }
        defer { artifactCheckBox.set(nil) }

        let artifact = try DeepSeekV41ModelArtifact(
            config: config,
            indexData: indexData,
            fileAccess: access,
            expertPoolSlots: knobs.expertPoolSlots,
            expertQueueDepth: knobs.queueDepth,
            verifiesTileDigests: false,
            adoptsExpertOperands: knobs.expertTileAdoption,
            expertSlabSlotsPerProjection: knobs.expertSlabPool
                ? knobs.expertSlabSlotsPerProjection : nil,
            expertSpareEntryBuffers: DeepSeekV41ProductMemoryBudget.currentPolicy
                .expertSpareEntryBuffers,
            headWindowRows: knobs.logitChunkRows,
            boundsLiveOperands: knobs.boundsLiveOperands,
            readAccounting: DeepSeekV4ReadAccounting(),
            phaseAccounting: DeepSeekV4PhaseAccounting(),
            diagnostics: .off,
            cancellationCheck: {
                try artifactCheckBox.check()
            },
            denseReadDepth: knobs.denseReadDepth,
            expertCachePolicy: layer12.expertCachePolicy,
            expertsBypassFileCache: layer12.expertsBypassFileCache,
            expertsUseUBCVictimCache: layer12.expertsUseUBCVictimCache,
            ubcVictimCacheConfiguration: layer12.ubcVictimCacheConfiguration,
            mapsCleanDenseWeights: layer12.mapsCleanDenseWeights,
            loadManifest: { unitID in
                try authority.openFile("\(unitID)/manifest.json").readAll(maximumBytes: 8 << 20)
            })

        let tokenMap = try DeepSeekV41EngramTokenMap.build(vocabulary: vocabulary)
        // `DeepSeekV41RotaryTable` uses `onDemand: true` (zero eager allocation), so passing
        // `config.maximumPositionCount` allows the warm model to serve growing multi-turn contexts.
        let model = try DeepSeekV41Model(
            config: config,
            source: artifact,
            engramIndices: {
                try DeepSeekV41PublishedEngramIndexSource(map: tokenMap, config: config)
            },
            positionCount: config.maximumPositionCount,
            expertActivation: .referenceFP8,
            boundsLiveOperands: knobs.boundsLiveOperands,
            expertSchedule: knobs.expertSchedule,
            phaseAccounting: artifact.phaseAccounting,
            diagnostics: .off)
        model.enablesCEDPrefill = layer12.enablesCEDPrefill
        model.enablesEngramDeduplication = layer12.enablesEngramDeduplication
        // `DeepSeekV41NativeChain` is gated per turn by `lendsNativePass` in `runDeepSeekV41`
        // rather than unconditionally allocated here.

        MLX.Memory.cacheLimit = knobs.mlxCacheLimitBytes
        return DeepSeekV41HeldSession(
            artifactKey: artifactKey,
            declaredBudgetBytes: declaredBudgetBytes,
            model: model,
            artifact: artifact,
            authority: authority,
            vocabulary: vocabulary,
            eosTokenIDs: [endOfSentence],
            entryFootprintBytes: entryFootprint,
            preAttnStageTopK: layer12.preAttnStageTopK,
            artifactCheckBox: artifactCheckBox)
    }

    // MARK: - Helpers

    private func registeredModel(named id: String) -> OpenAIRegisteredModel? {
        lock.withLock { modelsByID[id] }
    }

    private func loadQwen4Tokenizer(
        authority: ArtifactRuntimeAuthority,
        artifactKey: String,
        source: Qwen4ContainerSource,
        publication: HuggingFaceRepoRef,
        model: ModelID
    ) throws -> Qwen4Tokenizer {
        let cacheKey = "\(model.rawValue)\u{0}\(artifactKey)"
        if let cached = lock.withLock({ cachedQwen4Tokenizers[cacheKey] }) {
            try authority.validateCurrentBinding()
            return cached
        }
        let loaded = try Qwen4ProductArtifact.loadTokenizer(
            authority, source: source, publication: publication, model: model)
        lock.withLock { cachedQwen4Tokenizers[cacheKey] = loaded }
        return loaded
    }

    static func effectiveToolSchemas(for request: ValidatedChatCompletionRequest) -> [String] {
        guard request.allowsToolCalls else { return [] }
        return request.tools.map { $0.canonicalJSONString() }
    }

    static func effectiveDeepSeekV41ToolSchemas(
        for request: ValidatedChatCompletionRequest
    ) -> [String] {
        guard request.allowsToolCalls else { return [] }
        return request.tools.map { $0.canonicalFunctionJSONString() }
    }

    static func convertDeepSeekV41Messages(
        _ messages: [OpenAIChatMessage]
    ) -> [DeepSeekV41NoThinkingChatPrompt.Message] {
        messages.map { msg in
            switch msg.role {
            case .system, .developer:
                return .init(role: .system, content: msg.content)
            case .user:
                return .init(role: .user, content: msg.content)
            case .assistant:
                let calls = msg.toolCalls?.map {
                    DeepSeekV41NoThinkingChatPrompt.ToolCall(
                        id: $0.id, name: $0.function.name, arguments: $0.function.arguments)
                }
                return .init(role: .assistant, content: msg.content, toolCalls: calls)
            case .tool:
                return .init(
                    role: .tool,
                    content: msg.content,
                    toolCallID: msg.toolCallId,
                    name: msg.name)
            }
        }
    }

    private static func splitQwen4Reply(
        _ raw: String,
        startsInsideThinking: Bool,
        tools: [OpenAIToolDefinition] = []
    ) -> (content: String, reasoning: String?, toolCalls: [Qwen4ToolCall]?) {
        var splitter = ThinkingStreamSplitter(startsInsideThinking: startsInsideThinking)
        var reasoning = ""
        var rawContent = ""
        for seg in splitter.push(raw) + splitter.finish() {
            switch seg.channel {
            case .reasoning: reasoning.append(seg.text)
            case .content: rawContent.append(seg.text)
            }
        }
        guard !tools.isEmpty else {
            return (rawContent, reasoning.isEmpty ? nil : reasoning, nil)
        }
        var parser = ToolCallStreamParser(format: .qwenXML, tools: tools)
        var content = ""
        var builders: [(id: String, name: String, arguments: String)] = []
        for event in parser.push(rawContent) + parser.finish() {
            switch event {
            case .content(let text):
                content.append(text)
            case .toolCallStart(let index, let id, let name):
                while builders.count <= index {
                    builders.append((id: id, name: name, arguments: ""))
                }
                builders[index] = (id: id, name: name, arguments: "")
            case .toolCallArgumentsDelta(let index, let arguments):
                if index < builders.count {
                    builders[index].arguments.append(arguments)
                }
            }
        }
        let calls: [Qwen4ToolCall]? =
            builders.isEmpty
            ? nil
            : builders.map { Qwen4ToolCall(id: $0.id, name: $0.name, arguments: $0.arguments) }
        return (content, reasoning.isEmpty ? nil : reasoning, calls)
    }

    private static func verifiedV41Data(
        file: String, expectedBytes: UInt64, expectedSHA256: String,
        beneath authority: ArtifactRuntimeAuthority, maximumBytes: UInt64
    ) throws -> Data {
        let data = try authority.openFile(file).readAll(maximumBytes: maximumBytes)
        guard UInt64(data.count) == expectedBytes,
            SHA256.hexString(SHA256.hash(data)) == expectedSHA256.lowercased()
        else {
            throw RunError.artifactNotReady(
                "\(file) does not match the size and SHA-256 recorded by index.json")
        }
        return data
    }

    /// Thread-safe recorder for a `DeepSeekV41BudgetSentry` breach so a budget
    /// overrun is never mistaken for a client disconnect or stop-sequence cancel.
    final class V41BudgetBreachBox: @unchecked Sendable {
        private let lock = NSLock()
        private var peak: UInt64?

        func record(peakBytes: UInt64) {
            lock.withLock {
                peak = max(peak ?? 0, peakBytes)
            }
        }

        var peakBytes: UInt64? {
            lock.withLock { peak }
        }
    }

    /// Evaluates whether the V4.1 envelope can lend `DeepSeekV41NativeChain`'s
    /// held bytes beside `denseReadAheadBytes` (matching `DeepSeekV41RunEngine`).
    static func canLendV41NativeChain(
        heldBytes: UInt64,
        denseReadAheadBytes: UInt64,
        pinning: Bool
    ) -> Bool {
        DeepSeekV41ProductMemoryBudget.lendsNativePass(
            heldBytes: heldBytes,
            denseReadAheadBytes: denseReadAheadBytes,
            pinning: pinning)
    }

    /// Whether Qwen4 speculative MTP drafting should be enabled for this turn.
    ///
    /// Lossless deterministic-draft rejection sampling supports both greedy
    /// (`temperature <= 0`) and stochastic (`temperature > 0`) turns without
    /// unloading or reloading `mtpHead` across mixed-temperature API traffic.
    static func shouldDraftWithMTP(
        hasMTPExpertUnits: Bool,
        sampling: SamplingParameters
    ) -> Bool {
        _ = sampling
        return hasMTPExpertUnits
    }

    /// Reconciles `model.mtpHead` residency against `targetDepth`, calling
    /// `setLoadsMTPHead` only on actual state transitions. Returns `true` if a
    /// load or unload occurred.
    @discardableResult
    static func reconcileMTPHead(on model: Qwen4Model, targetDepth: Int) throws -> Bool {
        let wantsHead = targetDepth > 0
        guard (model.mtpHead != nil) != wantsHead else { return false }
        try model.setLoadsMTPHead(wantsHead)
        return true
    }

    static func mapError(_ error: Error) -> Error {
        if let stopped = error as? Qwen4ChatSession.Stopped {
            return mapError(stopped.underlying)
        }
        if error is OpenAIAPIError || error is CancellationError {
            return error
        }
        if let runError = error as? RunError {
            switch runError {
            case .budgetBelowMinimum, .budgetExceeded:
                return OpenAIAPIError.insufficientMemory(runError.localizedDescription)
            case .promptNotSupported:
                return OpenAIAPIError.invalidRequest(
                    runError.localizedDescription, param: "messages")
            default:
                return OpenAIAPIError.serverError(runError.localizedDescription)
            }
        }
        return OpenAIAPIError.serverError(String(describing: error))
    }
}

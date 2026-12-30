import Foundation
import Metal
import MinirunKit
import ModelAdapters
import StorageCore

// MARK: - Chat Continuation Context (Zero MLX)

/// Conversation continuation metadata passed to ``DeepSeekV41GGMLDecodeRunner``
/// so subsequent turns reuse a warm held ``DeepSeekV41GGMLSession`` instead of
/// re-prefilling from position 0.
public struct DeepSeekV41GGMLChatContext: Sendable {
    public let conversationID: String
    public let historyKeyBeforeUser: String
    public let historyKeyThroughUser: String
    public let continuationTokenIDs: [Int]
    public let decodeAnswer: @Sendable ([Int]) -> String

    public init(
        conversationID: String,
        historyKeyBeforeUser: String,
        historyKeyThroughUser: String,
        continuationTokenIDs: [Int],
        decodeAnswer: @escaping @Sendable ([Int]) -> String
    ) {
        self.conversationID = conversationID
        self.historyKeyBeforeUser = historyKeyBeforeUser
        self.historyKeyThroughUser = historyKeyThroughUser
        self.continuationTokenIDs = continuationTokenIDs
        self.decodeAnswer = decodeAnswer
    }
}

/// Deterministic chain digest over a DeepSeek-V4.1 conversation's message history.
public enum DeepSeekV41GGMLChatHistory {
    public static func start(template: String) -> String {
        FileDigestComputer.sha256(of: Data("minirun-v41-ggml-chat-v1\u{0}\(template)".utf8))
    }

    public static func adding(role: String, text: String, to key: String) -> String {
        var data = Data(key.utf8)
        data.append(0)
        data.append(Data(role.utf8))
        data.append(0)
        data.append(Data(text.utf8))
        return FileDigestComputer.sha256(of: data)
    }
}

// MARK: - Held Conversation Store (Zero MLX)

/// Holds the single warm ``DeepSeekV41GGMLSession`` for the most recent conversation
/// so subsequent turns continue its sliding-window, compressed-KV, compressor-pending,
/// and Engram lookback state without re-prefilling or reloading weights.
///
/// Evicting, replacing, or releasing a held session always calls
/// ``DeepSeekV41GGMLSession/shutdown()`` immediately so two GPU models are never
/// resident at the same time. Zero MLX dependency.
public enum DeepSeekV41GGMLHeldSessions {
    final class Held {
        let conversationID: String
        let artifactKey: String
        let session: DeepSeekV41GGMLSession
        let historyKey: String
        let entryFootprintBytes: UInt64
        let entryGPUAllocatedBytes: UInt64

        init(
            conversationID: String,
            artifactKey: String,
            session: DeepSeekV41GGMLSession,
            historyKey: String,
            entryFootprintBytes: UInt64,
            entryGPUAllocatedBytes: UInt64 = 0
        ) {
            self.conversationID = conversationID
            self.artifactKey = artifactKey
            self.session = session
            self.historyKey = historyKey
            self.entryFootprintBytes = entryFootprintBytes
            self.entryGPUAllocatedBytes = entryGPUAllocatedBytes
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var held: Held?

    /// Takes the held session if it belongs to `(conversationID, artifactKey)`;
    /// otherwise shuts down and drops whatever was held before returning `nil`.
    /// Also releases every other held model (App, OpenAI, Qwen4 GGML) so strictly
    /// one GPU model stays resident.
    static func take(conversationID: String, artifactKey: String) -> Held? {
        ActiveHeldModelStore.releaseOtherHeldModels(except: .deepseekV41GGML)
        lock.lock()
        let current = held
        held = nil
        lock.unlock()
        guard let current else { return nil }
        guard current.conversationID == conversationID, current.artifactKey == artifactKey else {
            current.session.shutdown()
            return nil
        }
        return current
    }

    static func hold(_ next: Held) {
        ActiveHeldModelStore.releaseOtherHeldModels(except: .deepseekV41GGML)
        lock.lock()
        let previous = held
        held = next
        lock.unlock()
        if let previous, previous.session !== next.session {
            previous.session.shutdown()
        }
    }

    /// Conversation ID currently held in memory, if any.
    public static var heldConversationID: String? {
        lock.withLock { held?.conversationID }
    }

    /// Shuts down and releases any held V4.1 GGML session without recursing into
    /// ``ActiveHeldModelStore``.
    static func releaseGGMLOnly() {
        lock.lock()
        let dropped = held
        held = nil
        lock.unlock()
        dropped?.session.shutdown()
    }

    /// Shuts down and releases every held session across all model surfaces.
    public static func releaseAll() {
        release(except: nil)
    }

    /// Shuts down and releases any held V4.1 GGML session unless it belongs to
    /// `conversationID`, and evicts every other held model surface.
    public static func release(except conversationID: String?) {
        lock.lock()
        let dropped: Held?
        if let current = held, current.conversationID != conversationID {
            held = nil
            dropped = current
        } else {
            dropped = nil
        }
        lock.unlock()
        dropped?.session.shutdown()
        ActiveHeldModelStore.releaseOtherHeldModels(except: .deepseekV41GGML)
    }
}

// MARK: - Direct Container Session API (Zero MLX)

/// Direct stateful session over a `format_version: 2` (`layout: "gguf"`)
/// ``DeepSeekV41GGMLContainer`` and ``DeepSeekV41GGMLPass``.
///
/// Supports chunked prefill bounded by ``DeepSeekV41GGMLMemoryPlan/prefillPassTokens``,
/// deterministic greedy and seeded temperature/`top_p`/repetition-penalty decoding,
/// multi-turn state continuation, stop-token termination, thread-safe cancellation,
/// and deterministic ``shutdown()``. Zero MLX dependency.
public final class DeepSeekV41GGMLSession: @unchecked Sendable {
    /// Cumulative delta of ``GGMLExpertSlabPool`` counters over one turn.
    public struct ExpertPoolDelta: Sendable, Equatable {
        public let bundleReads: Int
        public let expertHits: Int
        public let expertEvictions: Int
        public let bytesRead: UInt64
        /// The early reads of guessed experts, part of `bundleReads` and `bytesRead`.
        public let guesses: GGMLExpertSlabPool.GuessTelemetry

        /// Experts read because a layer asked for them: a guess it did not use is none.
        public var expertMisses: Int { bundleReads - (guesses.read - guesses.used) }
        public var totalRequests: Int { expertMisses + expertHits }

        public var hitRate: Double {
            let total = totalRequests
            return total > 0 ? Double(expertHits) / Double(total) : 1.0
        }

        public init(
            bundleReads: Int, expertHits: Int, expertEvictions: Int, bytesRead: UInt64,
            guesses: GGMLExpertSlabPool.GuessTelemetry = .init()
        ) {
            self.bundleReads = bundleReads
            self.expertHits = expertHits
            self.expertEvictions = expertEvictions
            self.bytesRead = bytesRead
            self.guesses = guesses
        }
    }

    /// Structured output of one generation turn.
    public struct TurnResult: Sendable {
        public let turnIndex: Int
        public let startPosition: Int
        public let endPosition: Int
        public let fedTokenIDs: [Int]
        public let prefillChunkSizes: [Int]
        public let generatedTokenIDs: [Int]
        public let decodedText: String?
        /// `"eos"` when terminated by a stop token; `"length"` when capped by
        /// `maxNewTokens` or `maximumPositionCount`.
        public let finishReason: String
        public let prefillSeconds: Double
        public let decodeSeconds: [Double]
        public let lastTokenLogits: [Float]
        public let lastLogitsDigest: String
        public let expertPoolDelta: ExpertPoolDelta
        public let memoryAccounting: DeepSeekV41GGMLPass.MemoryAccounting

        public var totalDecodeSeconds: Double { decodeSeconds.reduce(0, +) }

        public var prefillTokensPerSecond: Double? {
            guard prefillSeconds > 0, !fedTokenIDs.isEmpty else { return nil }
            return Double(fedTokenIDs.count) / prefillSeconds
        }

        public var decodeTokensPerSecond: Double? {
            let decodeCount = Swift.max(0, generatedTokenIDs.count - 1)
            let secs = totalDecodeSeconds
            guard decodeCount > 0, secs > 0 else { return nil }
            return Double(decodeCount) / secs
        }
    }

    /// Thrown when ``generate`` is interrupted by cancellation or a checkpoint error.
    public struct Stopped: Error {
        public let underlying: Error
        public let generatedTokenIDs: [Int]
        public let lastTokenLogits: [Float]
        public let prefillSeconds: Double
        public let decodeSeconds: [Double]
        /// True when prefill finished and the session's sequence state remains usable.
        public let prefillCompleted: Bool
    }

    public let container: DeepSeekV41GGMLContainer
    public let plan: DeepSeekV41GGMLMemoryPlan
    public let pass: DeepSeekV41GGMLPass
    public let vocabulary: DeepSeekV4Vocabulary?
    public let stopTokenIDs: [Int]
    public var closingTokenID: Int { stopTokenIDs[0] }

    private let lifecycleLock = NSLock()
    private var _isShutDown = false

    /// Every token ID consumed into ``pass`` since init or last ``reset()``.
    public private(set) var consumedTokenIDs: [Int] = []
    /// Last generated token ID of the previous turn (not yet fed into ``pass``).
    public private(set) var pendingTokenID: Int?
    public private(set) var turnCount: Int = 0
    /// False if a turn failed or was cancelled mid-prefill, or after ``shutdown()``.
    public private(set) var isUsable: Bool = true

    public var isShutDown: Bool {
        lifecycleLock.withLock { _isShutDown }
    }

    public var position: Int { pass.position }

    public init(
        container: DeepSeekV41GGMLContainer,
        plan: DeepSeekV41GGMLMemoryPlan,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        vocabulary: DeepSeekV4Vocabulary? = nil,
        stopTokenIDs: [Int]? = nil,
        pipelineCacheDirectory: URL? = nil,
        expertSlabLockCalls: MemoryLockCalls = .system
    ) throws {
        let resolvedStops = Self.resolveStopTokenIDs(
            override: stopTokenIDs, config: container.config, vocabulary: vocabulary)
        let pass = try DeepSeekV41GGMLPass(
            container: container,
            configuration: plan.passConfiguration(pipelineCacheDirectory: pipelineCacheDirectory),
            device: device,
            expertSlabLockCalls: expertSlabLockCalls)
        self.container = container
        self.plan = plan
        self.pass = pass
        self.vocabulary = vocabulary
        self.stopTokenIDs = resolvedStops
    }

    /// Opens a v2 GGUF DeepSeek-V4.1 container directory, plans memory for
    /// `(budgetBytes, plannedPositions)`, and initializes ``DeepSeekV41GGMLPass``.
    public convenience init(
        directory: URL,
        budgetBytes: UInt64,
        plannedPositions: Int = 4_096,
        policy: DeepSeekV41GGMLMemoryPolicy = .current,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        loadVocabulary: Bool = false,
        stopTokenIDs: [Int]? = nil,
        pipelineCacheDirectory: URL? = nil
    ) throws {
        let container = try DeepSeekV41GGMLContainer(directory: directory)
        let clampedPositions = Swift.min(plannedPositions, container.config.maximumPositionCount)
        let plan = try DeepSeekV41GGMLMemoryPlan.plan(
            container: container,
            budgetBytes: budgetBytes,
            plannedPositions: clampedPositions,
            policy: policy)
        let vocabulary = loadVocabulary ? try container.loadVocabulary() : nil
        try self.init(
            container: container,
            plan: plan,
            device: device,
            vocabulary: vocabulary,
            stopTokenIDs: stopTokenIDs,
            pipelineCacheDirectory: pipelineCacheDirectory)
    }

    deinit {
        shutdown()
    }

    /// Resolves the ordered stop-token list (closing `<｜end▁of▁sentence｜>` / `eosTokenID` first).
    public static func resolveStopTokenIDs(
        override: [Int]?,
        config: DeepSeekV41Config,
        vocabulary: DeepSeekV4Vocabulary? = nil
    ) -> [Int] {
        if let override, !override.isEmpty {
            return override
        }
        var stops = [config.eosTokenID]
        if let vocabEOS = try? vocabulary?.id(for: DeepSeekV4ChatControl.endOfSentence.rawValue),
            !stops.contains(vocabEOS)
        {
            stops.append(vocabEOS)
        }
        return stops
    }

    /// Tokens this turn feeds into ``pass``: the previous answer's pending token
    /// (plus ``closingTokenID`` if the previous turn stopped on length), then `inputTokenIDs`.
    public func fedTokenIDs(for inputTokenIDs: [Int]) -> [Int] {
        guard let pending = pendingTokenID else { return inputTokenIDs }
        return pending == closingTokenID
            ? [pending] + inputTokenIDs
            : [pending, closingTokenID] + inputTokenIDs
    }

    /// Maximum sequence positions reached after feeding `inputTokenIDs` and
    /// generating up to `maxNewTokens` tokens (the final generated token is
    /// left pending and not fed during this turn).
    public func positions(
        afterTurnOf inputTokenIDs: [Int],
        maxNewTokens: Int,
        feedContinuationDirectly: Bool = false
    ) -> Int {
        let fed = feedContinuationDirectly ? inputTokenIDs : fedTokenIDs(for: inputTokenIDs)
        return consumedTokenIDs.count + fed.count + Swift.max(1, maxNewTokens) - 1
    }

    /// Resets sequence state (`position == 0`) while keeping weights, slab pool,
    /// and compiled Metal pipelines warm.
    public func reset() {
        guard !isShutDown else { return }
        pass.reset()
        consumedTokenIDs.removeAll(keepingCapacity: false)
        pendingTokenID = nil
        turnCount = 0
        isUsable = true
    }

    /// Deterministically releases all GPU buffers and shuts down the expert pool.
    /// Idempotent and thread-safe.
    public func shutdown() {
        let shouldShutDown: Bool = lifecycleLock.withLock {
            guard !_isShutDown else { return false }
            _isShutDown = true
            return true
        }
        guard shouldShutDown else { return }
        isUsable = false
        pass.shutdown()
    }

    /// Runs one complete prefill + autoregressive decode turn on ``pass``.
    public func generate(
        inputTokenIDs: [Int],
        maxNewTokens: Int,
        sampling: SamplingParameters = .greedy,
        repetitionPenalty: Float = 1.0,
        stopTokenIDs overrideStops: [Int]? = nil,
        prefillChunkTokens: Int? = nil,
        feedContinuationDirectly: Bool = false,
        cancellation: RunCancellationLatch? = nil,
        checkpoint: (() throws -> Void)? = nil,
        onPrefillPass: ((_ passIndex: Int, _ totalPasses: Int) -> Void)? = nil,
        onToken: ((_ index: Int, _ tokenID: Int, _ seconds: Double) -> Void)? = nil
    ) throws -> TurnResult {
        guard !isShutDown else {
            throw DeepSeekV41GGMLPassError.shutDown
        }
        guard isUsable else {
            throw DeepSeekV41Error.configuration(
                "DeepSeekV41GGMLSession state was left unusable after an incomplete prefill")
        }
        guard maxNewTokens >= 1 else {
            throw RunError.knobOutOfRange(
                name: "maxNewTokens", value: "\(maxNewTokens)", allowed: ">= 1")
        }
        guard repetitionPenalty.isFinite, repetitionPenalty > 0 else {
            throw RunError.knobOutOfRange(
                name: "repetitionPenalty", value: "\(repetitionPenalty)", allowed: "> 0")
        }

        let fed = feedContinuationDirectly ? inputTokenIDs : fedTokenIDs(for: inputTokenIDs)
        guard !fed.isEmpty else {
            throw RunError.promptNotSupported(reason: "the prompt has no tokens")
        }
        let maxPos = container.config.maximumPositionCount
        let startPosition = pass.position
        guard fed.count <= maxPos - startPosition else {
            throw RunError.promptNotSupported(
                reason: "prompt length \(startPosition + fed.count) exceeds maximumPositionCount \(maxPos)")
        }

        let effectiveStopSet = Set(overrideStops ?? stopTokenIDs)
        let poolBefore = pass.expertPool.telemetry
        let usesRepetitionPenalty = repetitionPenalty != 1.0
        let greedyFastPath = sampling.isGreedy && !usesRepetitionPenalty

        // Wire streamed expert slabs only for the duration of this reply (released
        // immediately via `defer` on completion/stop/error, or earlier on memory pressure).
        _ = try pass.beginReplySlabLock()
        defer { pass.endReplySlabLock() }

        // 1. Chunked prefill bounded by `prefillChunkTokens ?? plan.prefillPassTokens`.
        let chunkWidth = Swift.max(1, prefillChunkTokens ?? plan.prefillPassTokens)
        let chunks: [Range<Int>] = stride(from: 0, to: fed.count, by: chunkWidth).map {
            $0..<Swift.min(fed.count, $0 + chunkWidth)
        }
        let totalChunks = chunks.count
        var chunkSizes: [Int] = []
        chunkSizes.reserveCapacity(totalChunks)

        var lastStep: DeepSeekV41GGMLPass.ForwardOutput?
        var prefillSeconds: Double = 0

        do {
            for (chunkIndex, range) in chunks.enumerated() {
                try cancellation?.check()
                try checkpoint?()
                onPrefillPass?(chunkIndex + 1, totalChunks)
                let slice = Array(fed[range])
                let isLastChunk = (chunkIndex + 1 == totalChunks)
                let copyLogits = isLastChunk && !greedyFastPath
                isUsable = false
                let t0 = MonotonicClock.now()
                let output = try pass.forward(
                    tokens: slice, allTokenLogits: false, copyLogitsToHost: copyLogits,
                    tokensFollowing: fed.count - range.upperBound)
                prefillSeconds += MonotonicClock.seconds(since: t0)
                consumedTokenIDs.append(contentsOf: slice)
                chunkSizes.append(slice.count)
                lastStep = output
                if isLastChunk {
                    isUsable = true
                }
            }
        } catch {
            throw Stopped(
                underlying: error,
                generatedTokenIDs: [],
                lastTokenLogits: [],
                prefillSeconds: prefillSeconds,
                decodeSeconds: [],
                prefillCompleted: false)
        }

        guard var current = lastStep else {
            throw DeepSeekV41Error.configuration("DeepSeekV41GGMLSession prefill produced no logits")
        }
        pendingTokenID = nil

        // 2. Autoregressive decode loop.
        var generated: [Int] = []
        generated.reserveCapacity(Swift.min(maxNewTokens, 1024))
        var decodeSeconds: [Double] = []
        var finishReason = "length"
        var sampler = HostTokenSampler(parameters: sampling)
        var stepSeconds = prefillSeconds
        var seenTokens: Set<Int> = usesRepetitionPenalty ? Set(consumedTokenIDs) : []

        while true {
            let token: Int
            if greedyFastPath {
                token = current.lastTokenArgmax
            } else {
                var logits = current.lastTokenLogits
                if usesRepetitionPenalty {
                    Self.applyRepetitionPenalty(
                        &logits, seenTokens: seenTokens, penalty: repetitionPenalty)
                }
                if sampling.isGreedy {
                    token = Self.argmax(logits)
                } else {
                    token = sampler.sample(logits: logits, greedyFallback: current.lastTokenArgmax)
                }
            }

            generated.append(token)
            if usesRepetitionPenalty {
                seenTokens.insert(token)
            }
            onToken?(generated.count - 1, token, stepSeconds)

            if effectiveStopSet.contains(token) {
                finishReason = "eos"
                break
            }
            if generated.count >= maxNewTokens {
                finishReason = "length"
                break
            }
            if pass.position >= maxPos {
                finishReason = "length"
                break
            }

            do {
                try cancellation?.check()
                try checkpoint?()
            } catch {
                pendingTokenID = token
                turnCount += 1
                let stoppedLogits: [Float] = current.lastTokenLogits.isEmpty
                    ? ((try? pass.readLastTokenLogits()) ?? [])
                    : current.lastTokenLogits
                throw Stopped(
                    underlying: error,
                    generatedTokenIDs: generated,
                    lastTokenLogits: stoppedLogits,
                    prefillSeconds: prefillSeconds,
                    decodeSeconds: decodeSeconds,
                    prefillCompleted: true)
            }

            let t0 = MonotonicClock.now()
            do {
                current = try pass.decode(token: token, copyLogitsToHost: !greedyFastPath)
            } catch {
                isUsable = false
                throw error
            }
            stepSeconds = MonotonicClock.seconds(since: t0)
            consumedTokenIDs.append(token)
            decodeSeconds.append(stepSeconds)
        }

        pendingTokenID = generated.last
        let thisTurnIndex = turnCount
        turnCount += 1

        let poolAfter = pass.expertPool.telemetry
        let poolDelta = ExpertPoolDelta(
            bundleReads: Swift.max(0, poolAfter.bundleReads - poolBefore.bundleReads),
            expertHits: Swift.max(0, poolAfter.expertHits - poolBefore.expertHits),
            expertEvictions: Swift.max(0, poolAfter.expertEvictions - poolBefore.expertEvictions),
            bytesRead: poolAfter.bytesRead >= poolBefore.bytesRead
                ? poolAfter.bytesRead - poolBefore.bytesRead : 0,
            guesses: poolAfter.guesses.since(poolBefore.guesses))

        let decodedText = vocabulary?.decode(generated)
        let finalLogits: [Float] = current.lastTokenLogits.isEmpty
            ? ((try? pass.readLastTokenLogits()) ?? [])
            : current.lastTokenLogits
        let digest = Self.logitsDigest(finalLogits)

        return TurnResult(
            turnIndex: thisTurnIndex,
            startPosition: startPosition,
            endPosition: pass.position,
            fedTokenIDs: fed,
            prefillChunkSizes: chunkSizes,
            generatedTokenIDs: generated,
            decodedText: decodedText,
            finishReason: finishReason,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            lastTokenLogits: finalLogits,
            lastLogitsDigest: digest,
            expertPoolDelta: poolDelta,
            memoryAccounting: pass.memoryAccounting)
    }

    /// Computes canonical SHA-256 hex digest of little-endian IEEE-754 float32 logits.
    public static func logitsDigest(_ logits: [Float]) -> String {
        var bytes = [UInt8]()
        bytes.reserveCapacity(logits.count * 4)
        for value in logits {
            var bits = value.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { (raw: UnsafeRawBufferPointer) -> Void in
                bytes.append(contentsOf: raw)
            }
        }
        return SHA256.hexString(SHA256.hash(Data(bytes)))
    }

    static func applyRepetitionPenalty(
        _ logits: inout [Float],
        seenTokens: Set<Int>,
        penalty: Float
    ) {
        guard penalty != 1.0, penalty.isFinite, penalty > 0 else { return }
        for id in seenTokens where id >= 0 && id < logits.count {
            let v = logits[id]
            guard v.isFinite else { continue }
            logits[id] = v > 0 ? (v / penalty) : (v * penalty)
        }
    }

    private static func argmax(_ values: [Float]) -> Int {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for (i, v) in values.enumerated() {
            if v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return bestIdx
    }
}

// MARK: - RunnerFacade Implementation (Zero MLX)

/// Zero-MLX `RunnerFacade` implementation for `format_version: 2` (`layout: "gguf"`)
/// DeepSeek-V4.1 GSQ-RCO containers backed by ``DeepSeekV41GGMLContainer``,
/// ``DeepSeekV41GGMLPass``, ``DeepSeekV41GGMLMemoryPlan``, and ``DeepSeekV4Vocabulary``.
public struct DeepSeekV41GGMLDecodeRunner: RunnerFacade {
    public static let modelPositionLimit = 1_048_576
    public static let defaultNewTokens = 4_096

    public let model: ModelID
    public let layout: ArtifactLayout
    public let chat: DeepSeekV41GGMLChatContext?
    public let policy: DeepSeekV41GGMLMemoryPolicy
    public let sampling: SamplingParameters
    public let repetitionPenalty: Float
    public let stopTokenIDs: [Int]?
    public let decodesTokenText: Bool
    public let pipelineCacheDirectory: URL?
    public let device: MTLDevice?

    public init(
        model: ModelID = .deepseekV41Flash,
        layout: ArtifactLayout = .v41FlashUnitBundle,
        chat: DeepSeekV41GGMLChatContext? = nil,
        policy: DeepSeekV41GGMLMemoryPolicy = .current,
        sampling: SamplingParameters = .greedy,
        repetitionPenalty: Float = 1.0,
        stopTokenIDs: [Int]? = nil,
        decodesTokenText: Bool = false,
        pipelineCacheDirectory: URL? = nil,
        device: MTLDevice? = nil
    ) {
        self.model = model
        self.layout = layout
        self.chat = chat
        self.policy = policy
        self.sampling = sampling
        self.repetitionPenalty = repetitionPenalty
        self.stopTokenIDs = stopTokenIDs
        self.decodesTokenText = decodesTokenText
        self.pipelineCacheDirectory = pipelineCacheDirectory
        self.device = device
    }

    public var capabilities: RunnerCapabilities {
        RunnerCapabilities(
            model: model,
            layout: layout,
            supportedKnobs: [],
            minimumBudgetBytes: policy.nonWeightGPUReserveBytes,
            maximumNewTokens: Self.modelPositionLimit - 1,
            defaultNewTokens: Self.defaultNewTokens,
            acceptsTextPrompts: true,
            requiresMLX: false,
            supportsPinPlan: false,
            tokenEventGranularity: .perToken,
            thinkingLevels: [],
            thinkingMarkers: ThinkingMarkers(open: "<think>", close: "</think>"),
            hasDraftHead: false,
            supportsKVQuantization: false)
    }

    public func validate(_ request: RunRequest) throws {
        try validateCommon(request)
        guard repetitionPenalty.isFinite, repetitionPenalty > 0 else {
            throw RunError.knobOutOfRange(
                name: "repetitionPenalty", value: "\(repetitionPenalty)", allowed: "> 0")
        }
        if request.artifact.scope?.isReleased == true {
            throw RunError.scopeRefused(path: request.artifact.root.path)
        }
        if let authority = request.artifact.runtimeAuthority {
            guard authority.rootURL.standardizedFileURL.path
                == request.artifact.root.standardizedFileURL.path
            else {
                throw RunError.artifactNotReady(
                    "the rooted runtime authority does not name the requested DeepSeek V4.1 GGML artifact")
            }
            if capabilities.model == .deepseekV41Flash_GSQRCO {
                try DeepSeekV41GGMLProductArtifact.validateExecutionEvidence(authority)
            }
            try authority.validateCurrentBinding()
        } else {
            guard capabilities.model != .deepseekV41Flash_GSQRCO else {
                throw RunError.artifactNotReady(
                    "DeepSeek V4.1 GSQ-RCO execution requires complete rooted verification authority")
            }
            let root = request.artifact.root
            let configPath = root.appendingPathComponent("config.json").path
            let manifestPath = root.appendingPathComponent("manifest.json").path
            let fm = FileManager.default
            guard fm.fileExists(atPath: configPath), fm.fileExists(atPath: manifestPath) else {
                throw RunError.artifactNotReady(
                    "missing config.json or manifest.json at '\(root.path)'")
            }
        }
    }

    public func start(_ request: RunRequest) throws -> RunSession {
        try validate(request)
        let handle = RunHandleID()
        let latch = RunCancellationLatch()
        let (events, continuation) = AsyncThrowingStream<RunEvent, Error>.makeStream()
        let runReads = DeepSeekV41GGMLRunReads()
        let payloadFlow = RunPayloadFlowMeter(cumulative: { runReads.cumulative })

        let engine = DeepSeekV41GGMLRunEngine(
            model: model,
            request: request,
            handle: handle,
            chat: chat,
            policy: policy,
            sampling: sampling,
            repetitionPenalty: repetitionPenalty,
            stopTokenIDs: stopTokenIDs,
            decodesTokenText: decodesTokenText,
            pipelineCacheDirectory: pipelineCacheDirectory,
            device: device,
            latch: latch,
            runReads: runReads,
            payloadFlow: payloadFlow,
            continuation: continuation)

        continuation.onTermination = { _ in latch.cancel() }

        let thread = Thread {
            autoreleasepool {
                engine.run()
            }
        }
        thread.name = "minirun.v41-ggml-decode"
        thread.qualityOfService = .userInteractive
        thread.stackSize = 8 << 20
        thread.start()

        return RunSession(
            handle: handle,
            events: events,
            payloadFlow: payloadFlow.stream,
            cancel: { latch.cancel() })
    }

    /// Whether an already-loaded warm held session's plan and live buffer
    /// accounting fit strictly within a new turn's `candidate` plan without
    /// rebuilding the session.
    static func canReuseHeldPlan(
        _ held: DeepSeekV41GGMLMemoryPlan,
        for candidate: DeepSeekV41GGMLMemoryPlan,
        liveWorkspaceBytes: UInt64,
        liveStateBufferBytes: UInt64
    ) -> Bool {
        held.expertSlabWidth == candidate.expertSlabWidth
            && held.residentDenseStreams == candidate.residentDenseStreams
            && held.headMode == candidate.headMode
            && held.denseStreamBytes <= candidate.denseStreamBytes
            && held.headBufferBytes <= candidate.headBufferBytes
            && held.locksExpertSlabs == candidate.locksExpertSlabs
            && held.residentWorkspaceBytes <= candidate.residentWorkspaceBytes
            && liveWorkspaceBytes <= candidate.residentWorkspaceBytes
            && liveStateBufferBytes <= candidate.stateBufferBytes
    }
}

// MARK: - Internal Run Engine (Zero MLX)

private final class DeepSeekV41GGMLRunReads: @unchecked Sendable {
    private let lock = NSLock()
    private var source: (() -> ByteAccounting)?

    func set(_ source: @escaping () -> ByteAccounting) {
        lock.withLock { self.source = source }
    }

    var accounting: ByteAccounting? {
        lock.withLock { source }?()
    }

    var cumulative: (deterministic: UInt64, expert: UInt64) {
        guard let accounting else { return (0, 0) }
        return (accounting.deterministicBytesRead ?? 0, accounting.expertBytesRead ?? 0)
    }
}

private final class DeepSeekV41GGMLRunEngine: @unchecked Sendable {
    let model: ModelID
    let request: RunRequest
    let handle: RunHandleID
    let chat: DeepSeekV41GGMLChatContext?
    let policy: DeepSeekV41GGMLMemoryPolicy
    let sampling: SamplingParameters
    let repetitionPenalty: Float
    let stopTokenIDs: [Int]?
    let decodesTokenText: Bool
    let pipelineCacheDirectory: URL?
    let device: MTLDevice?
    let latch: RunCancellationLatch
    let runReads: DeepSeekV41GGMLRunReads
    let payloadFlow: RunPayloadFlowMeter
    let continuation: AsyncThrowingStream<RunEvent, Error>.Continuation

    private let started = MonotonicClock.now()
    private let startedAt = Date()
    private var generated: [Int] = []
    private var generatedTextPieces: [String] = []
    private var streamingDecoder: DeepSeekV4StreamingDecoder?
    private var prefillSeconds: Double?
    private var decodeSeconds: Double = 0
    private var reads: (() -> ByteAccounting)?
    private var prefillBytes: ByteAccounting?
    private var activeSession: DeepSeekV41GGMLSession?
    private var activePlan: DeepSeekV41GGMLMemoryPlan?
    private var poolStart: GGMLExpertSlabPool.Telemetry?
    private var sentry: Qwen4BudgetSentry?
    private var thermalTrail: [ThermalTransition] = []
    private var lines: [String] = []
    private var lastLogits: [Float] = []
    private var finishReason: String?

    init(
        model: ModelID,
        request: RunRequest,
        handle: RunHandleID,
        chat: DeepSeekV41GGMLChatContext?,
        policy: DeepSeekV41GGMLMemoryPolicy,
        sampling: SamplingParameters,
        repetitionPenalty: Float,
        stopTokenIDs: [Int]?,
        decodesTokenText: Bool,
        pipelineCacheDirectory: URL?,
        device: MTLDevice?,
        latch: RunCancellationLatch,
        runReads: DeepSeekV41GGMLRunReads,
        payloadFlow: RunPayloadFlowMeter,
        continuation: AsyncThrowingStream<RunEvent, Error>.Continuation
    ) {
        self.model = model
        self.request = request
        self.handle = handle
        self.chat = chat
        self.policy = policy
        self.sampling = sampling
        self.repetitionPenalty = repetitionPenalty
        self.stopTokenIDs = stopTokenIDs
        self.decodesTokenText = decodesTokenText
        self.pipelineCacheDirectory = pipelineCacheDirectory
        self.device = device
        self.latch = latch
        self.runReads = runReads
        self.payloadFlow = payloadFlow
        self.continuation = continuation
    }

    private var elapsed: Double { MonotonicClock.seconds(since: started) }

    func run() {
        var sessionToHold: DeepSeekV41GGMLHeldSessions.Held?
        var ownedSession: DeepSeekV41GGMLSession?
        defer {
            if let owned = ownedSession, sessionToHold?.session !== owned {
                owned.shutdown()
            }
            request.artifact.scope?.release()
        }

        do {
            let result = try runTurn(ownedSession: &ownedSession)
            sessionToHold = result
            if let sessionToHold {
                DeepSeekV41GGMLHeldSessions.hold(sessionToHold)
            }
            payloadFlow.finish()
            continuation.yield(.finished(summary(cancelled: false)))
            continuation.finish()
        } catch let stopped as DeepSeekV41GGMLSession.Stopped
            where stopped.underlying is RunError && (stopped.underlying as? RunError) == .cancelled
        {
            if let held = maybeHoldAfterCancel(stopped: stopped, ownedSession: ownedSession) {
                sessionToHold = held
                DeepSeekV41GGMLHeldSessions.hold(held)
            }
            payloadFlow.finish()
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch RunError.cancelled {
            payloadFlow.finish()
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch let stopped as DeepSeekV41GGMLSession.Stopped {
            payloadFlow.finish()
            continuation.finish(throwing: mapError(stopped.underlying))
        } catch {
            payloadFlow.finish()
            continuation.finish(throwing: mapError(error))
        }
    }

    private var pendingHoldContext: (
        chat: DeepSeekV41GGMLChatContext,
        artifactKey: String,
        entryFootprint: UInt64,
        entryGPUAllocated: UInt64
    )?

    private func maybeHoldAfterCancel(
        stopped: DeepSeekV41GGMLSession.Stopped,
        ownedSession: DeepSeekV41GGMLSession?
    ) -> DeepSeekV41GGMLHeldSessions.Held? {
        guard stopped.prefillCompleted,
            let session = ownedSession,
            session.isUsable,
            let ctx = pendingHoldContext
        else { return nil }
        let answerText = ctx.chat.decodeAnswer(stopped.generatedTokenIDs)
        let nextHistoryKey = DeepSeekV41GGMLChatHistory.adding(
            role: "assistant", text: answerText, to: ctx.chat.historyKeyThroughUser)
        return DeepSeekV41GGMLHeldSessions.Held(
            conversationID: ctx.chat.conversationID,
            artifactKey: ctx.artifactKey,
            session: session,
            historyKey: nextHistoryKey,
            entryFootprintBytes: ctx.entryFootprint,
            entryGPUAllocatedBytes: ctx.entryGPUAllocated)
    }

    private func runTurn(
        ownedSession: inout DeepSeekV41GGMLSession?
    ) throws -> DeepSeekV41GGMLHeldSessions.Held? {
        _ = ProcessFileLimit.raiseIfNeeded()
        emitPhase("preparing", stage: .preparing, detail: "opening v2 GGML V4.1 container")
        try latch.check()

        let artifactKey = Self.artifactKey(for: request.artifact)
        var held = chat.flatMap {
            DeepSeekV41GGMLHeldSessions.take(
                conversationID: $0.conversationID, artifactKey: artifactKey)
        }
        if chat == nil {
            DeepSeekV41GGMLHeldSessions.releaseAll()
        }

        var continuingHeld = false
        if let current = held, let chat {
            if current.session.isUsable,
                !current.session.isShutDown,
                current.historyKey == chat.historyKeyBeforeUser,
                !chat.continuationTokenIDs.isEmpty
            {
                continuingHeld = true
            } else {
                lines.append("held V4.1 GGML session does not continue this history; shutting down and re-prefilling")
                current.session.shutdown()
                held = nil
            }
        }

        let entryFootprint =
            held?.entryFootprintBytes ?? (ProcessFootprint.current()?.footprintBytes ?? 0)
        let entryGPUAllocated =
            held?.entryGPUAllocatedBytes
            ?? NativeGPUResidencyAccounting.currentGPUAllocatedBytes(device: device)

        // Open container (or reuse held session's container).
        let container: DeepSeekV41GGMLContainer
        if let current = held {
            container = current.session.container
        } else {
            container = try Self.openContainer(request.artifact, model: model)
        }

        // Load vocabulary when prompt is `.text` or text decoding is requested.
        let needsVocabulary: Bool
        if case .text = request.prompt {
            needsVocabulary = true
        } else {
            needsVocabulary = decodesTokenText
        }
        let vocabulary: DeepSeekV4Vocabulary?
        if let existingVocab = held?.session.vocabulary {
            vocabulary = existingVocab
        } else if needsVocabulary {
            if model == .deepseekV41Flash_GSQRCO {
                guard let authority = request.artifact.runtimeAuthority else {
                    throw RunError.artifactNotReady(
                        "DeepSeek V4.1 GSQ-RCO execution requires complete rooted verification authority")
                }
                vocabulary = try DeepSeekV41GGMLProductArtifact.loadTokenizer(authority)
            } else {
                vocabulary = try container.loadVocabulary()
            }
        } else {
            vocabulary = nil
        }

        // Resolve prompt token IDs.
        let fullPromptIDs: [Int]
        switch request.prompt {
        case .tokenIDs(let ids):
            fullPromptIDs = ids
        case .text(let text):
            guard let vocabulary else {
                throw RunError.promptNotSupported(reason: "vocabulary unavailable for text prompt")
            }
            let encoded = try vocabulary.encode(text)
            guard !encoded.isEmpty else {
                throw RunError.promptNotSupported(reason: "the prompt encoded to zero tokens")
            }
            fullPromptIDs = encoded
        }

        // Resolve input IDs and planned total positions.
        let inputIDs: [Int]
        let plannedPositions: Int
        if continuingHeld, let current = held, let chat {
            inputIDs = chat.continuationTokenIDs
            plannedPositions = current.session.positions(
                afterTurnOf: inputIDs, maxNewTokens: request.maximumNewTokens)
        } else {
            inputIDs = fullPromptIDs
            plannedPositions = fullPromptIDs.count + request.maximumNewTokens - 1
        }
        let freshPositions = fullPromptIDs.count + request.maximumNewTokens - 1

        // Pass live `entryFootprintBytes` for the `3/4` process-limit working-set margin, and
        // deduct live entry baseline from `residencyCeilingBytes` only (`nonWeightReserveBytes: 0`),
        // since `DeepSeekV41GGMLMemoryPlan.plan` prices `policy.nonWeightGPUReserveBytes` once.
        var effectivePolicy = policy
        effectivePolicy.entryFootprintBytes = Swift.max(policy.entryFootprintBytes, entryFootprint)
        if let rawResidency = policy.residencyCeilingBytes {
            effectivePolicy.residencyCeilingBytes =
                NativeGPUResidencyAccounting.effectiveResidencyCeilingBytes(
                    rawResidency,
                    entryFootprintBytes: entryFootprint,
                    entryGPUAllocatedBytes: entryGPUAllocated,
                    nonWeightReserveBytes: 0)
        }

        // Plan memory strictly from `container.byteBudget(...)` + KV/workspace/transient accounting.
        // Reuse held session only when its live KV capacity covers `plannedPositions` AND its
        // residency rung (slab width, dense streaming mode, head mode), workspace, and live state
        // all fit inside the new turn's plan.
        let canTryReuse =
            continuingHeld
            && held != nil
            && plannedPositions <= held!.session.plan.initialKVCapacity
        let plan: DeepSeekV41GGMLMemoryPlan
        var reuseHeld = false
        if canTryReuse, let current = held,
            let candidate = try? DeepSeekV41GGMLMemoryPlan.plan(
                container: container,
                budgetBytes: request.memoryBudgetBytes,
                plannedPositions: current.session.plan.initialKVCapacity,
                policy: effectivePolicy),
            DeepSeekV41GGMLDecodeRunner.canReuseHeldPlan(
                current.session.plan,
                for: candidate,
                liveWorkspaceBytes: UInt64(current.session.pass.memoryAccounting.workspaceBytes),
                liveStateBufferBytes: UInt64(current.session.pass.memoryAccounting.stateBufferBytes))
        {
            plan = candidate
            reuseHeld = true
        } else {
            do {
                plan = try DeepSeekV41GGMLMemoryPlan.plan(
                    container: container,
                    budgetBytes: request.memoryBudgetBytes,
                    plannedPositions: freshPositions,
                    policy: effectivePolicy)
            } catch {
                if let current = held {
                    DeepSeekV41GGMLHeldSessions.hold(current)
                }
                throw error
            }
        }

        let session: DeepSeekV41GGMLSession
        if reuseHeld, let current = held {
            session = current.session
            ownedSession = session
        } else {
            if let current = held {
                current.session.shutdown()
                held = nil
                continuingHeld = false
            }
            emitPhase(
                "preparing", stage: .preparing,
                detail: "loading \(plan.rung.rawValue) (slab \(plan.expertSlabWidth)/\(plan.routedExpertCount))")
            try latch.check()
            session = try DeepSeekV41GGMLSession(
                container: container,
                plan: plan,
                device: device,
                vocabulary: vocabulary,
                stopTokenIDs: stopTokenIDs,
                pipelineCacheDirectory: pipelineCacheDirectory)
            ownedSession = session
        }

        let effectiveInputIDs = continuingHeld ? inputIDs : fullPromptIDs
        activeSession = session
        activePlan = plan
        poolStart = session.pass.expertPool.telemetry
        streamingDecoder = decodesTokenText ? vocabulary?.streamingDecoder() : nil

        let headLabel: String
        switch plan.headMode {
        case .resident:
            headLabel = "resident"
        case .streamed(let rows):
            headLabel = "streamed(\(rows) rows)"
        }
        let denseLabel = plan.residentDenseStreams ? "resident" : "streamed"
        let slabLockLabel = plan.locksExpertSlabs ? "wired-per-reply" : "not wired"
        let planLine =
            "plan: \(plan.rung.rawValue), slab \(plan.expertSlabWidth)/\(plan.routedExpertCount) "
            + "(fullResidency=\(plan.isFullResidency)), dense \(denseLabel), head \(headLabel), "
            + "kvCap \(plan.initialKVCapacity), prefillChunk \(plan.prefillPassTokens), "
            + "requires \(plan.requiredBytes) B of \(request.memoryBudgetBytes) B, "
            + "slabs \(slabLockLabel); "
            + (continuingHeld ? "continued from held V4.1 GGML state" : "prefilled from scratch")
        lines.append(planLine)
        continuation.yield(.log(planLine))

        // Wire cumulative byte accounting (deterministic streams/head/embed/engram + expert slabs).
        let readCounter = container.reads
        let denseBytesAtStart = readCounter.snapshot.totalBytes
        let poolBytesAtStart = session.pass.expertPool.bytesRead
        let accountingClosure: () -> ByteAccounting = { [weak session] in
            let denseNow = readCounter.snapshot.totalBytes
            let dense = denseNow >= denseBytesAtStart ? denseNow - denseBytesAtStart : 0
            let poolNow = session?.pass.expertPool.bytesRead ?? poolBytesAtStart
            let expert = poolNow >= poolBytesAtStart ? poolNow - poolBytesAtStart : 0
            return ByteAccounting(
                totalBytesRead: dense + expert,
                deterministicBytesRead: dense,
                expertBytesRead: expert)
        }
        reads = accountingClosure
        runReads.set(accountingClosure)

        // Emit RunAcceptance with exact RunResidency from live Metal accounting.
        var effectiveKnobs = request.knobs
        if case .streamed(let rows) = plan.headMode {
            effectiveKnobs.logitChunkRows = rows
        }
        continuation.yield(
            .accepted(
                RunAcceptance(
                    handle: handle,
                    model: model,
                    declaredBudgetBytes: request.memoryBudgetBytes,
                    effectiveKnobs: effectiveKnobs,
                    artifactRoot: request.artifact.root.path,
                    startedAt: startedAt,
                    residency: Self.residency(plan: plan, accounting: session.pass.memoryAccounting))))

        let sentry = Qwen4BudgetSentry(
            declaredBudgetBytes: request.memoryBudgetBytes,
            floorBytes: entryFootprint)
        self.sentry = sentry
        try sentry.check()

        if let chat {
            pendingHoldContext = (
                chat: chat, artifactKey: artifactKey,
                entryFootprint: entryFootprint, entryGPUAllocated: entryGPUAllocated)
        }

        let turnResult = try session.generate(
            inputTokenIDs: effectiveInputIDs,
            maxNewTokens: request.maximumNewTokens,
            sampling: sampling,
            repetitionPenalty: repetitionPenalty,
            stopTokenIDs: stopTokenIDs,
            prefillChunkTokens: Swift.min(session.plan.prefillPassTokens, plan.prefillPassTokens),
            cancellation: latch,
            checkpoint: {
                try sentry.check()
            },
            onPrefillPass: { [self] passIdx, totalPasses in
                emitPhase(
                    "prefill",
                    stage: .prefill,
                    fraction: Double(passIdx - 1) / Double(Swift.max(1, totalPasses)),
                    detail: "pass \(passIdx) of \(totalPasses)",
                    promptPass: RunPromptPassProgress(pass: passIdx, of: totalPasses))
            },
            onToken: { [self] index, tokenID, seconds in
                generated.append(tokenID)
                let piece: String?
                if streamingDecoder != nil {
                    let delta = streamingDecoder!.append(tokenID)
                    if !delta.isEmpty {
                        generatedTextPieces.append(delta)
                        piece = delta
                    } else {
                        piece = nil
                    }
                } else {
                    piece = nil
                }
                if index == 0 {
                    prefillSeconds = seconds
                    prefillBytes = reads?()
                } else {
                    decodeSeconds += seconds
                }
                continuation.yield(
                    .token(
                        TokenEvent(
                            index: index,
                            tokenID: tokenID,
                            text: piece,
                            secondsSincePreviousToken: seconds,
                            isPrefillToken: index == 0)))
                continuation.yield(.telemetry(telemetry(phase: index == 0 ? "prefill" : "decode")))
                if index + 1 < request.maximumNewTokens {
                    emitPhase(
                        "decode token \(index + 2)",
                        stage: .decode,
                        fraction: nil,
                        detail: "native V4.1 GGML Metal decode")
                }
            })

        lastLogits = turnResult.lastTokenLogits
        finishReason = turnResult.finishReason

        let hitPct = String(format: "%.1f%%", turnResult.expertPoolDelta.hitRate * 100.0)
        let prefillTps = turnResult.prefillTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        let decodeTps = turnResult.decodeTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        lines.append(
            "turn \(turnResult.turnIndex + 1): fed \(turnResult.fedTokenIDs.count) tokens "
            + "(chunks \(turnResult.prefillChunkSizes)), generated \(turnResult.generatedTokenIDs.count) "
            + "(\(turnResult.finishReason)), positions \(turnResult.startPosition)..\(turnResult.endPosition)")
        lines.append(
            "v41-ggml: prefill \(prefillTps) tok/s, decode \(decodeTps) tok/s, "
            + "expert hit rate \(hitPct) (\(turnResult.expertPoolDelta.expertHits)/\(turnResult.expertPoolDelta.totalRequests)), "
            + "resident Metal \(turnResult.memoryAccounting.totalResidentBytes) B")

        guard let chat else { return nil }
        let answerText = chat.decodeAnswer(turnResult.generatedTokenIDs)
        let nextHistoryKey = DeepSeekV41GGMLChatHistory.adding(
            role: "assistant", text: answerText, to: chat.historyKeyThroughUser)
        return DeepSeekV41GGMLHeldSessions.Held(
            conversationID: chat.conversationID,
            artifactKey: artifactKey,
            session: session,
            historyKey: nextHistoryKey,
            entryFootprintBytes: entryFootprint,
            entryGPUAllocatedBytes: entryGPUAllocated)
    }

    private static func openContainer(
        _ artifact: ArtifactReference,
        model: ModelID
    ) throws -> DeepSeekV41GGMLContainer {
        if model == .deepseekV41Flash_GSQRCO {
            guard let authority = artifact.runtimeAuthority else {
                throw RunError.artifactNotReady(
                    "DeepSeek V4.1 GSQ-RCO execution requires complete rooted verification authority")
            }
            return try DeepSeekV41GGMLProductArtifact.openContainer(authority)
        }
        if let authority = artifact.runtimeAuthority {
            let configData = try authority.openFile("config.json").readAll(maximumBytes: 4 << 20)
            let manifestData = try authority.openFile("manifest.json").readAll(maximumBytes: 64 << 20)
            let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) { (path: String) throws -> Int32 in
                try authority.openFileDescriptor(path)
            }
            let container = try DeepSeekV41GGMLContainer(
                config: configData,
                manifest: manifestData,
                fileAccess: access,
                referencePrefix: "",
                storageDirectory: authority.rootURL)
            try authority.validateCurrentBinding()
            return container
        }
        return try DeepSeekV41GGMLContainer(directory: artifact.root)
    }

    private static func artifactKey(for artifact: ArtifactReference) -> String {
        if let authority = artifact.runtimeAuthority {
            return DeepSeekV41GGMLProductArtifact.artifactKey(authority)
        }
        return artifact.root.standardizedFileURL.path
    }

    private static func residency(
        plan: DeepSeekV41GGMLMemoryPlan,
        accounting: DeepSeekV41GGMLPass.MemoryAccounting
    ) -> RunResidency {
        var resident: [String: UInt64] = [:]
        if accounting.denseStreamBytes > 0 {
            resident["layerDense"] = UInt64(accounting.denseStreamBytes)
        }
        if accounting.headBufferBytes > 0 {
            resident["head"] = UInt64(accounting.headBufferBytes)
        }
        if accounting.expertSlabBytes > 0 {
            resident["experts"] = UInt64(accounting.expertSlabBytes)
        }
        if accounting.stateBufferBytes > 0 {
            resident["state"] = UInt64(accounting.stateBufferBytes)
        }
        if accounting.workspaceBytes > 0 {
            resident["workspace"] = UInt64(accounting.workspaceBytes)
        }
        var streams = ["embedding", "engram"]
        if !plan.residentDenseStreams {
            streams.append("layerDense")
        }
        if plan.headMode != .resident {
            streams.append("head")
        }
        if !plan.isFullResidency {
            streams.append("experts")
        }
        return RunResidency(
            plan: plan.rung.rawValue,
            residentBytes: resident,
            streams: streams,
            requiredBytes: plan.requiredBytes,
            heldExpertsPerLayer: plan.isFullResidency ? nil : plan.expertSlabWidth,
            heldExpertBytes: plan.isFullResidency ? nil : plan.expertSlabBytes)
    }

    private func emitPhase(
        _ name: String,
        stage: RunGenerationStage,
        fraction: Double? = nil,
        detail: String = "",
        promptPass: RunPromptPassProgress? = nil
    ) {
        continuation.yield(
            .phase(
                RunPhase(
                    name: name,
                    generationStage: stage,
                    fraction: fraction,
                    detail: detail,
                    promptPass: promptPass)))
    }

    private func telemetry(phase: String) -> RunTelemetry {
        let footprint = ProcessFootprint.current()
        let usage = MemoryUsage.current()
        let accounting =
            reads?() ?? ByteAccounting(
                totalBytesRead: 0, deterministicBytesRead: 0, expertBytesRead: 0)
        let decodeTokens = Swift.max(0, generated.count - 1)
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
        if let session = activeSession, let start = poolStart {
            let now = session.pass.expertPool.telemetry
            let hits = Swift.max(0, now.expertHits - start.expertHits)
            // An early read its layer did not use is no miss.
            let guesses = now.guesses.since(start.guesses)
            let misses = Swift.max(
                0, now.bundleReads - start.bundleReads - (guesses.read - guesses.used))
            let evictions = Swift.max(0, now.expertEvictions - start.expertEvictions)
            let bytesRead = now.bytesRead >= start.bytesRead ? now.bytesRead - start.bytesRead : 0
            let readSecs = now.readNanoseconds >= start.readNanoseconds
                ? Double(now.readNanoseconds - start.readNanoseconds) / 1e9 : 0
            expertTelemetry = RunExpertTelemetry(
                phaseSeconds: readSecs,
                ioWaitSeconds: readSecs,
                bytesRead: bytesRead,
                cachePolicy: session.plan.isFullResidency ? "full-residency" : "slru",
                cacheHits: hits,
                cacheMisses: misses,
                cacheEvictions: evictions,
                cacheRejectedAdmissions: 0,
                pinnedExpertCount: session.plan.expertSlabWidth * session.container.routedExpertUnits.count)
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
            at: Date(),
            elapsed: elapsed,
            phase: phase,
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
            mlxActiveBytes: 0,
            mlxCacheBytes: 0,
            mlxPeakBytes: 0,
            thermalState: thermal,
            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled,
            batteryLevel: nil,
            instrumentation: instrumentation)
    }

    private func summary(cancelled: Bool) -> RunSummary {
        let final = telemetry(phase: cancelled ? "cancelled" : "finished")
        let wall = elapsed
        let decodeTokens = Swift.max(0, generated.count - 1)
        let digest = !cancelled && !lastLogits.isEmpty && !generated.isEmpty
            ? RunLogitsDigest(
                tokenIndex: generated.count - 1,
                hex: DeepSeekV41GGMLSession.logitsDigest(lastLogits))
            : nil
        if let tail = streamingDecoder?.finish(), !tail.isEmpty {
            generatedTextPieces.append(tail)
        }
        let text: String? = decodesTokenText && !generatedTextPieces.isEmpty
            ? generatedTextPieces.joined() : nil
        let residentBytes = activeSession?.pass.memoryAccounting.totalResidentBytes ?? 0
        let plannedBytes = activePlan?.totalResidentMetalBytes
            ?? activeSession?.plan.totalResidentMetalBytes ?? 0

        var summary = RunSummary(
            handle: handle,
            model: model,
            tokenIDs: generated,
            text: text,
            wallSeconds: wall,
            tokensPerSecond: decodeTokens > 0 && decodeSeconds > 0
                ? Double(decodeTokens) / decodeSeconds : nil,
            finalTelemetry: final,
            peakFootprintBytes: final.peakFootprintBytes,
            budgetRespected: final.budgetRespected,
            thermalTrail: thermalTrail,
            logitsDigest: digest,
            resultJSON: nil,
            resultJSONFilename: nil,
            headline: cancelled
                ? "DeepSeek V4.1 GGML stopped after \(generated.count) token(s)"
                : "DeepSeek V4.1 GGML generated \(generated.count) token(s)",
            lines: lines,
            gitRevision: BuildInfo.gitRevision,
            finishReason: cancelled ? nil : finishReason)
        summary.decodePass = RunDecodePass(
            pass: .native,
            nativeSteps: decodeTokens,
            fallbackSteps: 0,
            verifyPasses: 0,
            nativeBytes: UInt64(residentBytes),
            plannedNativeBytes: plannedBytes)
        summary.gpuCapabilities = MetalCapabilities.current()
        return summary
    }

    private func mapError(_ error: Error) -> Error {
        if case RunError.budgetBelowMinimum(let declared, let minimum, _) = error {
            return RunError.budgetBelowMinimum(declared: declared, minimum: minimum, model: model)
        }
        if error is RunError { return error }
        return RunError.underlying(String(describing: error))
    }
}

// MARK: - Reference Trace Schema & Parity Verification Harness

/// Decodable schema matching the reference `traces_V41_<QUANT>.json` trace suite
/// (`traces.<name>.turns[i].{prompt_token_ids, generated_token_ids, steps}`).
public struct DeepSeekV41GGMLTraceSuite: Decodable, Sendable {
    public struct TopLogprob: Decodable, Sendable, Equatable {
        public let id: Int
        public let token: String?
        public let logprob: Double
    }

    public struct Step: Decodable, Sendable, Equatable {
        public let step: Int
        public let id: Int
        public let token: String?
        public let logprob: Double?
        public let margin_top1_top2: Double?
        public let top_logprobs: [TopLogprob]?
    }

    public struct Timings: Decodable, Sendable, Equatable {
        public let prompt_per_second: Double?
        public let predicted_per_second: Double?
    }

    public struct Turn: Decodable, Sendable, Equatable {
        public let turn: Int
        public let prompt_token_count: Int?
        public let prompt_token_ids: [Int]
        public let prompt_token_ids_sha256: String?
        public let generated_token_count: Int?
        public let generated_token_ids: [Int]
        public let generated_token_ids_sha256: String?
        public let generated_text: String?
        public let stop_type: String?
        public let elapsed_s: Double?
        public let timings: Timings?
        public let steps: [Step]?
    }

    public struct TraceEntry: Decodable, Sendable, Equatable {
        public let kind: String?
        public let turns: [Turn]
    }

    public let model_family: String?
    public let variant: String?
    public let reasoning_effort: String?
    public let temperature: Double?
    public let n_predict: Int?
    public let traces: [String: TraceEntry]

    public static func load(from url: URL) throws -> DeepSeekV41GGMLTraceSuite {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(DeepSeekV41GGMLTraceSuite.self, from: data)
    }
}

/// Token-by-token parity & throughput report produced by ``DeepSeekV41GGMLTraceVerifier``.
public struct DeepSeekV41GGMLTraceVerificationReport: Sendable, Equatable {
    public let traceName: String
    public let turnIndex: Int
    public let promptTokenCount: Int
    public let comparedTokens: Int
    public let matchedPrefixTokens: Int
    public let firstMismatchIndex: Int?
    public let firstMismatchExpected: Int?
    public let firstMismatchActual: Int?
    public let firstMismatchReferenceMargin: Double?
    public let prefillSeconds: Double
    public let decodeSeconds: Double
    public let prefillTokensPerSecond: Double?
    public let decodeTokensPerSecond: Double?
    public let expertHits: Int
    public let expertMisses: Int
    public let expertHitRate: Double
    public let residentMetalBytes: Int
    public let planRung: DeepSeekV41GGMLMemoryRung
    public let residentDenseStreams: Bool
    public let expertSlabWidth: Int
    public let headMode: DeepSeekV41GGMLPass.HeadMode
    public let logitsDigest: String

    public var isExactMatch: Bool { firstMismatchIndex == nil }

    public var summaryLine: String {
        let pTps = prefillTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        let dTps = decodeTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        let hitPct = String(format: "%.1f%%", expertHitRate * 100.0)
        let matchText: String
        if isExactMatch {
            matchText = "EXACT \(matchedPrefixTokens)/\(comparedTokens)"
        } else {
            let marginStr =
                firstMismatchReferenceMargin.map { String(format: " (ref margin=%.4f)", $0) } ?? ""
            matchText =
                "MISMATCH at step \(firstMismatchIndex ?? -1): expected \(firstMismatchExpected ?? -1), "
                + "got \(firstMismatchActual ?? -1)\(marginStr)"
        }
        return "[\(traceName)#\(turnIndex)] \(matchText) | prefill=\(pTps) tok/s | decode=\(dTps) tok/s | "
            + "expertHit=\(hitPct) (\(expertHits)/\(expertHits + expertMisses)) | "
            + "residentMetal=\(residentMetalBytes) B | rung=\(planRung.rawValue) "
            + "dense=\(residentDenseStreams ? "resident" : "streamed") slab=\(expertSlabWidth)"
    }
}

/// Executes a ``DeepSeekV41GGMLTraceSuite`` turn on a ``DeepSeekV41GGMLSession``
/// and verifies token-by-token parity while reporting prefill/decode tok/s,
/// expert hit rate, and resident Metal bytes.
public enum DeepSeekV41GGMLTraceVerifier {
    public static func verify(
        session: DeepSeekV41GGMLSession,
        traceName: String,
        turn: DeepSeekV41GGMLTraceSuite.Turn,
        maxTokens: Int? = nil,
        resetSessionBeforeTurn: Bool = true
    ) throws -> DeepSeekV41GGMLTraceVerificationReport {
        if resetSessionBeforeTurn {
            session.reset()
        }
        let targetCount = Swift.min(
            maxTokens ?? turn.generated_token_ids.count,
            turn.generated_token_ids.count)
        guard targetCount >= 1 else {
            throw DeepSeekV41Error.configuration(
                "trace '\(traceName)' has no expected generated tokens")
        }

        let result = try session.generate(
            inputTokenIDs: turn.prompt_token_ids,
            maxNewTokens: targetCount,
            sampling: .greedy,
            repetitionPenalty: 1.0,
            stopTokenIDs: session.stopTokenIDs)

        let expected = Array(turn.generated_token_ids.prefix(targetCount))
        let actual = result.generatedTokenIDs
        let comparable = Swift.min(expected.count, actual.count)

        var mismatchIdx: Int?
        var mismatchExpected: Int?
        var mismatchActual: Int?
        var matchedPrefix = 0

        for i in 0..<comparable {
            if actual[i] == expected[i] {
                matchedPrefix += 1
            } else {
                mismatchIdx = i
                mismatchExpected = expected[i]
                mismatchActual = actual[i]
                break
            }
        }
        if mismatchIdx == nil && actual.count != expected.count {
            mismatchIdx = comparable
            mismatchExpected = comparable < expected.count ? expected[comparable] : nil
            mismatchActual = comparable < actual.count ? actual[comparable] : nil
        }

        let refMargin: Double? = mismatchIdx.flatMap { idx in
            turn.steps?.first(where: { $0.step == idx })?.margin_top1_top2
        }

        return DeepSeekV41GGMLTraceVerificationReport(
            traceName: traceName,
            turnIndex: turn.turn,
            promptTokenCount: turn.prompt_token_ids.count,
            comparedTokens: expected.count,
            matchedPrefixTokens: matchedPrefix,
            firstMismatchIndex: mismatchIdx,
            firstMismatchExpected: mismatchExpected,
            firstMismatchActual: mismatchActual,
            firstMismatchReferenceMargin: refMargin,
            prefillSeconds: result.prefillSeconds,
            decodeSeconds: result.totalDecodeSeconds,
            prefillTokensPerSecond: result.prefillTokensPerSecond,
            decodeTokensPerSecond: result.decodeTokensPerSecond,
            expertHits: result.expertPoolDelta.expertHits,
            expertMisses: result.expertPoolDelta.bundleReads,
            expertHitRate: result.expertPoolDelta.hitRate,
            residentMetalBytes: result.memoryAccounting.totalResidentBytes,
            planRung: session.plan.rung,
            residentDenseStreams: session.plan.residentDenseStreams,
            expertSlabWidth: session.plan.expertSlabWidth,
            headMode: session.plan.headMode,
            logitsDigest: result.lastLogitsDigest)
    }
}

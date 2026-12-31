import Foundation
import Metal
import MinirunKit
import ModelAdapters
import StorageCore

// MARK: - Held Conversation Store (Zero MLX)

/// Holds the single warm ``Qwen4GGMLSession`` for the most recent conversation
/// so subsequent turns continue its KV / GDN / PLE state without re-prefilling
/// or reloading weights.
///
/// Evicting, replacing, or releasing a held session always calls
/// ``Qwen4GGMLSession/shutdown()`` immediately so two GPU models are never
/// resident at the same time. Zero MLX dependency.
public enum Qwen4GGMLHeldSessions {
    final class Held {
        let conversationID: String
        let artifactKey: String
        let session: Qwen4GGMLSession
        let historyKey: String
        let entryFootprintBytes: UInt64
        let entryGPUAllocatedBytes: UInt64

        init(
            conversationID: String,
            artifactKey: String,
            session: Qwen4GGMLSession,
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
    /// Also releases any non-GGML held model so strictly one GPU model stays resident.
    static func take(conversationID: String, artifactKey: String) -> Held? {
        ActiveHeldModelStore.releaseOtherHeldModels(except: .qwen4GGML)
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
        ActiveHeldModelStore.releaseOtherHeldModels(except: .qwen4GGML)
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

    /// Shuts down and releases any held GGML session without recursing into
    /// ``ActiveHeldModelStore``.
    static func releaseGGMLOnly() {
        lock.lock()
        let dropped = held
        held = nil
        lock.unlock()
        dropped?.session.shutdown()
    }

    /// Shuts down and releases every held session (GGML and non-GGML).
    public static func releaseAll() {
        release(except: nil)
    }

    /// Shuts down and releases any held session unless it belongs to `conversationID`,
    /// and evicts any non-GGML held model.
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
        ActiveHeldModelStore.releaseOtherHeldModels(except: .qwen4GGML)
    }
}

// MARK: - Direct Container Session API (Zero MLX)

/// Direct stateful session over a `format_version: 3` (`layout: "gguf"`)
/// ``Qwen4GGMLContainer`` and ``Qwen4GGMLPass``.
///
/// Supports chunked prefill bounded by ``Qwen4GGMLMemoryPlan/prefillPassTokens``,
/// deterministic greedy and seeded temperature/`top_p`/repetition-penalty
/// decoding, multi-turn state continuation, stop-token termination, thread-safe
/// cancellation, and deterministic ``shutdown()``. Zero MLX dependency.
public final class Qwen4GGMLSession: @unchecked Sendable {
    /// Cumulative delta of ``GGMLExpertSlabPool`` counters over one turn.
    public struct ExpertPoolDelta: Sendable, Equatable {
        public let bundleReads: Int
        public let expertHits: Int
        public let expertEvictions: Int
        public let bytesRead: UInt64

        public var totalRequests: Int { bundleReads + expertHits }

        public var hitRate: Double {
            let total = totalRequests
            return total > 0 ? Double(expertHits) / Double(total) : 1.0
        }

        public init(bundleReads: Int, expertHits: Int, expertEvictions: Int, bytesRead: UInt64) {
            self.bundleReads = bundleReads
            self.expertHits = expertHits
            self.expertEvictions = expertEvictions
            self.bytesRead = bytesRead
        }
    }

    /// Speculative MTP cycle telemetry accumulated over one turn.
    public struct MTPTurnStats: Codable, Sendable, Equatable {
        public struct Cycle: Codable, Sendable, Equatable {
            public let drafted: Int
            public let accepted: Int
            public let emitted: Int
            public let draftSeconds: Double
            public let verifySeconds: Double
            public let rollbackSeconds: Double
            public let meanUnionExperts: Double
            public let margins: [Float]
            /// Longest suffix match length when this cycle's drafts came from
            /// ``SAMDrafter``; `nil` when the neural MTP head drafted.
            public let samMatchLength: Int?

            public var totalSeconds: Double { draftSeconds + verifySeconds + rollbackSeconds }

            public init(
                drafted: Int,
                accepted: Int,
                emitted: Int,
                draftSeconds: Double,
                verifySeconds: Double,
                rollbackSeconds: Double,
                meanUnionExperts: Double,
                margins: [Float],
                samMatchLength: Int? = nil
            ) {
                self.drafted = drafted
                self.accepted = accepted
                self.emitted = emitted
                self.draftSeconds = draftSeconds
                self.verifySeconds = verifySeconds
                self.rollbackSeconds = rollbackSeconds
                self.meanUnionExperts = meanUnionExperts
                self.margins = margins
                self.samMatchLength = samMatchLength
            }
        }

        public let enabled: Bool
        public let maxDepth: Int
        public let gate: Qwen4MTPGate?
        public let cycles: [Cycle]

        public var totalDrafted: Int { cycles.reduce(0) { $0 + $1.drafted } }
        public var totalAccepted: Int { cycles.reduce(0) { $0 + $1.accepted } }
        public var totalEmitted: Int { cycles.reduce(0) { $0 + $1.emitted } }
        public var totalDraftSeconds: Double { cycles.reduce(0) { $0 + $1.draftSeconds } }
        public var totalVerifySeconds: Double { cycles.reduce(0) { $0 + $1.verifySeconds } }
        public var totalRollbackSeconds: Double { cycles.reduce(0) { $0 + $1.rollbackSeconds } }
        public var samCycles: Int { cycles.filter { $0.samMatchLength != nil }.count }
        public var samAccepted: Int {
            cycles.filter { $0.samMatchLength != nil }.reduce(0) { $0 + $1.accepted }
        }

        public var tokensPerPass: Double? {
            cycles.isEmpty ? nil : Double(totalEmitted) / Double(cycles.count)
        }

        public var acceptedShare: Double? {
            let drafted = totalDrafted
            return drafted == 0 ? nil : Double(totalAccepted) / Double(drafted)
        }

        public init(enabled: Bool, maxDepth: Int, gate: Qwen4MTPGate?, cycles: [Cycle]) {
            self.enabled = enabled
            self.maxDepth = maxDepth
            self.gate = gate
            self.cycles = cycles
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
        public let memoryAccounting: Qwen4GGMLPass.MemoryAccounting
        /// MTP speculative decoding telemetry when MTP was active for this turn.
        public let mtpStats: MTPTurnStats?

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

    public let container: Qwen4GGMLContainer
    public let plan: Qwen4GGMLMemoryPlan
    public let pass: Qwen4GGMLPass
    public let tokenizer: Qwen4Tokenizer?
    public let stopTokenIDs: [Int]
    public var closingTokenID: Int { stopTokenIDs[0] }

    private let lifecycleLock = NSLock()
    private var _isShutDown = false

    /// Every token ID consumed into ``pass`` since init or last ``reset()``.
    public private(set) var consumedTokenIDs: [Int] = []
    /// Zero-MLX suffix automaton drafter fed with prompt and committed tokens.
    public private(set) var samDrafter = SAMDrafter()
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
        container: Qwen4GGMLContainer,
        plan: Qwen4GGMLMemoryPlan,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        tokenizer: Qwen4Tokenizer? = nil,
        stopTokenIDs: [Int]? = nil,
        pipelineCacheDirectory: URL? = nil,
        expertSlabLockCalls: MemoryLockCalls = .system,
        backgroundNotificationCenter: NotificationCenter = .default,
        backgroundNotificationName: Notification.Name? = Qwen4GGMLPass.defaultBackgroundNotificationName
    ) throws {
        let resolvedStops = Self.resolveStopTokenIDs(
            override: stopTokenIDs, config: container.config)
        let pass = try Qwen4GGMLPass(
            container: container,
            configuration: plan.passConfiguration(pipelineCacheDirectory: pipelineCacheDirectory),
            device: device,
            expertSlabLockCalls: expertSlabLockCalls,
            backgroundNotificationCenter: backgroundNotificationCenter,
            backgroundNotificationName: backgroundNotificationName)
        self.container = container
        self.plan = plan
        self.pass = pass
        self.tokenizer = tokenizer
        self.stopTokenIDs = resolvedStops
    }

    /// Opens a v3 container directory, plans memory for `(budgetBytes, plannedPositions)`,
    /// and initializes ``Qwen4GGMLPass``.
    public convenience init(
        directory: URL,
        budgetBytes: UInt64,
        plannedPositions: Int = 4_096,
        policy: Qwen4GGMLMemoryPolicy = .current,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        loadTokenizer: Bool = false,
        allowTokenizerSlice: Bool = false,
        stopTokenIDs: [Int]? = nil,
        pipelineCacheDirectory: URL? = nil,
        expertSlabLockCalls: MemoryLockCalls = .system
    ) throws {
        let container = try Qwen4GGMLContainer(directory: directory)
        let clampedPositions = Swift.min(plannedPositions, container.config.maximumPositionCount)
        let plan = try Qwen4GGMLMemoryPlan.plan(
            container: container,
            budgetBytes: budgetBytes,
            plannedPositions: clampedPositions,
            policy: policy)
        let tokenizer = loadTokenizer
            ? try container.loadTokenizer(allowSlice: allowTokenizerSlice)
            : nil
        try self.init(
            container: container,
            plan: plan,
            device: device,
            tokenizer: tokenizer,
            stopTokenIDs: stopTokenIDs,
            pipelineCacheDirectory: pipelineCacheDirectory,
            expertSlabLockCalls: expertSlabLockCalls)
    }

    deinit {
        shutdown()
    }

    /// Resolves the ordered stop-token list (closing end-of-turn token first).
    public static func resolveStopTokenIDs(
        override: [Int]?,
        config: Qwen4Config
    ) -> [Int] {
        if let override, !override.isEmpty {
            return override
        }
        var stops = config.generationEOSTokenIDs
        if stops.isEmpty {
            stops = [config.eosTokenID]
        } else if !stops.contains(config.eosTokenID) {
            stops.append(config.eosTokenID)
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
        samDrafter.reset()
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
        samDrafter.reset()
        pass.shutdown()
    }

    /// Evaluates ``SAMDrafter`` under the hybrid match-length gate while honoring
    /// `gate` depth constraints (matching ``Qwen4MTPDecoding``).
    private static func samDraft(
        sam: SAMDrafter,
        gate: Qwen4MTPGate?,
        pending: Int,
        depth: Int
    ) -> SAMDrafter.Match? {
        var samDepth = Swift.min(depth, gate?.deepest ?? depth)
        if let gate {
            var allowed = 1
            while allowed < samDepth,
                allowed - 1 < gate.thresholds.count,
                gate.thresholds[allowed - 1] < Float.greatestFiniteMagnitude / 2
            {
                allowed += 1
            }
            samDepth = Swift.min(samDepth, allowed)
        }
        guard samDepth >= 1 else { return nil }
        return sam.draft(
            after: pending,
            maxDrafts: samDepth,
            minMatchLength: SAMDrafter.defaultHybridMinMatchLength,
            minDraftLength: samDepth)
    }

    /// Runs one complete prefill + autoregressive (or lossless hybrid SAM+MTP) decode turn on ``pass``.
    public func generate(
        inputTokenIDs: [Int],
        maxNewTokens: Int,
        sampling: SamplingParameters = .greedy,
        repetitionPenalty: Float = 1.0,
        stopTokenIDs overrideStops: [Int]? = nil,
        prefillChunkTokens: Int? = nil,
        mtpDepth: Int? = nil,
        useSAM: Bool = true,
        feedContinuationDirectly: Bool = false,
        cancellation: RunCancellationLatch? = nil,
        checkpoint: (() throws -> Void)? = nil,
        onPrefillPass: ((_ passIndex: Int, _ totalPasses: Int) -> Void)? = nil,
        onToken: ((_ index: Int, _ tokenID: Int, _ seconds: Double) -> Void)? = nil
    ) throws -> TurnResult {
        guard !isShutDown else {
            throw Qwen4GGMLPassError.shutDown
        }
        guard isUsable else {
            throw Qwen4Error.configuration(
                "Qwen4GGMLSession state was left unusable after an incomplete prefill")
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
        let needsFullLogits = !sampling.isGreedy || usesRepetitionPenalty
        let requestedMTPDepth = mtpDepth ?? (plan.enableMTP ? Swift.max(0, plan.maxVerifyTokens - 1) : 0)
        let effectiveMTPDepth = Swift.max(0, Swift.min(requestedMTPDepth, Swift.max(0, pass.maxVerifyTokens - 1)))
        let usesMTP = pass.hasMTP && !usesRepetitionPenalty && effectiveMTPDepth > 0

        // Wire streamed expert slabs for the active foreground session (kept wired across
        // back-to-back foreground replies; unwired immediately on failure/cancellation here,
        // on `didEnterBackground` / OS memory pressure inside `Qwen4GGMLPass`, or on session
        // eviction / shutdown / non-held completion).
        // LIFO defer order drains gap-filler segments before any error-path unwire.
        _ = try pass.beginReplySlabLock()
        var completedNormally = false
        defer {
            if !completedNormally {
                pass.endReplySlabLock()
            }
        }
        defer { pass.endDecodeTurn() }

        // 1. Chunked prefill bounded by `prefillChunkTokens ?? plan.prefillPassTokens`.
        let chunkWidth = Swift.max(1, prefillChunkTokens ?? plan.prefillPassTokens)
        let chunks: [Range<Int>] = stride(from: 0, to: fed.count, by: chunkWidth).map {
            $0..<Swift.min(fed.count, $0 + chunkWidth)
        }
        let totalChunks = chunks.count
        var chunkSizes: [Int] = []
        chunkSizes.reserveCapacity(totalChunks)

        var lastStep: Qwen4GGMLPass.ForwardOutput?
        var prefillSeconds: Double = 0

        do {
            for (chunkIndex, range) in chunks.enumerated() {
                try cancellation?.check()
                try checkpoint?()
                onPrefillPass?(chunkIndex + 1, totalChunks)
                let slice = Array(fed[range])
                let isLastChunk = (chunkIndex + 1 == totalChunks)
                isUsable = false
                let t0 = MonotonicClock.now()
                let output = try pass.forward(
                    tokens: slice,
                    allTokenLogits: false,
                    includeLogits: isLastChunk && needsFullLogits)
                if pass.hasMTP {
                    try pass.mtpRecordFromLastForward(consumed: slice)
                    try pass.mtpCatchUp(seeding: false)
                }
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

        if samDrafter.totalExtended != startPosition {
            samDrafter.reset()
            samDrafter.extend(contentsOf: consumedTokenIDs)
        } else {
            samDrafter.extend(contentsOf: fed)
        }

        guard var current = lastStep else {
            throw Qwen4Error.configuration("Qwen4GGMLSession prefill produced no logits")
        }
        pendingTokenID = nil

        // 2. Emit first token (from prefill) and run either lossless hybrid SAM+MTP or autoregressive decode.
        var generated: [Int] = []
        generated.reserveCapacity(Swift.min(maxNewTokens, 1024))
        var decodeSeconds: [Double] = []
        var finishReason = "length"
        let sampler = HostTokenSampler(parameters: sampling)
        var seenTokens: Set<Int> = usesRepetitionPenalty ? Set(consumedTokenIDs) : []
        var finalLogits: [Float] = needsFullLogits ? current.lastTokenLogits : []
        var lastLogitsRow = 0
        var mtpTurnStats: MTPTurnStats?

        let firstToken: Int
        if !needsFullLogits {
            firstToken = current.lastTokenArgmax
        } else {
            var logits = current.lastTokenLogits
            if usesRepetitionPenalty {
                Self.applyRepetitionPenalty(
                    &logits, seenTokens: seenTokens, penalty: repetitionPenalty)
            }
            if sampling.isGreedy {
                firstToken = Self.argmax(logits)
            } else {
                firstToken = sampler.sample(
                    atPosition: 0, logits: logits, greedyFallback: current.lastTokenArgmax)
            }
        }

        generated.append(firstToken)
        if usesRepetitionPenalty {
            seenTokens.insert(firstToken)
        }
        onToken?(0, firstToken, prefillSeconds)

        var done = false
        if effectiveStopSet.contains(firstToken) {
            finishReason = "eos"
            done = true
        } else if generated.count >= maxNewTokens || pass.position >= maxPos {
            finishReason = "length"
            done = true
        }

        if !done && usesMTP {
            var mtpCycles: [MTPTurnStats.Cycle] = []
            var pendingToken = firstToken

            while true {
                do {
                    try cancellation?.check()
                    try checkpoint?()
                } catch {
                    if finalLogits.isEmpty {
                        finalLogits = pass.readLastLogitsRow(lastLogitsRow)
                    }
                    pendingTokenID = pendingToken
                    turnCount += 1
                    throw Stopped(
                        underlying: error,
                        generatedTokenIDs: generated,
                        lastTokenLogits: finalLogits,
                        prefillSeconds: prefillSeconds,
                        decodeSeconds: decodeSeconds,
                        prefillCompleted: true)
                }

                let remainingTokens = maxNewTokens - generated.count
                let remainingPos = maxPos - pass.position
                let cycleDepth = Swift.min(
                    effectiveMTPDepth,
                    Swift.min(remainingTokens - 1, remainingPos - 1))

                let cycleStart = MonotonicClock.now()
                pass.beginDecodeRound()
                defer { pass.endDecodeRound() }  // For a round that throws.
                let tDraft0 = MonotonicClock.now()
                var drafts: [Int] = []
                var margins: [Float] = []
                var samMatchLength: Int? = nil
                if cycleDepth > 0 {
                    if useSAM,
                        let samMatch = Self.samDraft(
                            sam: samDrafter,
                            gate: pass.mtpGate,
                            pending: pendingToken,
                            depth: cycleDepth)
                    {
                        drafts = samMatch.drafts
                        samMatchLength = samMatch.matchLength
                    } else {
                        pass.mtpResolve(next: pendingToken)
                        do {
                            let chain = try pass.mtpDraftChain(depth: cycleDepth)
                            drafts = chain.drafts
                            margins = chain.margins
                        } catch {
                            isUsable = false
                            throw error
                        }
                    }
                }
                let draftSecs = MonotonicClock.seconds(since: tDraft0)

                let verifyTokens = [pendingToken] + drafts
                let verifyStartPos = pass.position
                let tVerify0 = MonotonicClock.now()
                let verifyOut: Qwen4GGMLPass.VerifyOutput
                do {
                    verifyOut = try pass.verify(tokens: verifyTokens, includeLogits: false)
                } catch {
                    isUsable = false
                    throw error
                }
                let verifySecs = MonotonicClock.seconds(since: tVerify0)

                let verification = sampler.verifyDrafts(
                    startPosition: generated.count,
                    drafts: drafts,
                    greedyTokenIDs: verifyOut.greedyTokenIDs,
                    rowLogits: { row in pass.readLastLogitsRow(row) })
                let accepted = verification.accepted
                let candidates = verification.candidates

                var kept = 0
                var cycleStopped = false
                for tok in candidates {
                    kept += 1
                    if effectiveStopSet.contains(tok) {
                        finishReason = "eos"
                        cycleStopped = true
                        break
                    }
                    if generated.count + kept >= maxNewTokens {
                        finishReason = "length"
                        cycleStopped = true
                        break
                    }
                    if verifyStartPos + kept >= maxPos {
                        finishReason = "length"
                        cycleStopped = true
                        break
                    }
                }

                if !sampling.isGreedy {
                    if kept == candidates.count, let lastRow = verification.lastRowLogits {
                        finalLogits = lastRow
                    } else {
                        finalLogits = pass.readLastLogitsRow(kept - 1)
                    }
                }

                let tRollback0 = MonotonicClock.now()
                do {
                    try pass.rollback(keeping: kept, verifyTokens: verifyTokens)
                    pass.mtpTrim()
                    let consumedSlice = Array(verifyTokens[0..<kept])
                    try pass.mtpRecordFromLastVerify(kept: kept, consumed: consumedSlice)
                    if !cycleStopped && pass.mtpPendingCount >= pass.maxVerifyTokens {
                        try pass.mtpCatchUp(seeding: false)
                    }
                    consumedTokenIDs.append(contentsOf: consumedSlice)
                    samDrafter.extend(contentsOf: consumedSlice)
                } catch {
                    isUsable = false
                    throw error
                }
                let rollbackSecs = MonotonicClock.seconds(since: tRollback0)
                lastLogitsRow = kept - 1

                pass.endDecodeRound()
                let cycleSecs = MonotonicClock.seconds(since: cycleStart)
                let perTokenSec = cycleSecs / Double(kept)
                let unions = verifyOut.unionExpertCounts
                let meanUnion = unions.isEmpty
                    ? 0.0 : Double(unions.reduce(0, +)) / Double(unions.count)
                let keptAccepted = Swift.min(accepted, Swift.max(0, kept - 1))
                mtpCycles.append(
                    MTPTurnStats.Cycle(
                        drafted: drafts.count,
                        accepted: keptAccepted,
                        emitted: kept,
                        draftSeconds: draftSecs,
                        verifySeconds: verifySecs,
                        rollbackSeconds: rollbackSecs,
                        meanUnionExperts: meanUnion,
                        margins: margins,
                        samMatchLength: samMatchLength))

                for i in 0..<kept {
                    let tok = candidates[i]
                    generated.append(tok)
                    decodeSeconds.append(perTokenSec)
                    onToken?(generated.count - 1, tok, perTokenSec)
                }

                if cycleStopped {
                    if finalLogits.isEmpty {
                        finalLogits = pass.readLastLogitsRow(kept - 1)
                    }
                    break
                }
                pendingToken = candidates[kept - 1]
            }

            mtpTurnStats = MTPTurnStats(
                enabled: true,
                maxDepth: effectiveMTPDepth,
                gate: pass.mtpGate,
                cycles: mtpCycles)
        } else if !done {
            var token = firstToken
            while true {
                do {
                    try cancellation?.check()
                    try checkpoint?()
                } catch {
                    if finalLogits.isEmpty {
                        finalLogits = pass.readLastLogitsRow(lastLogitsRow)
                    }
                    pendingTokenID = token
                    turnCount += 1
                    throw Stopped(
                        underlying: error,
                        generatedTokenIDs: generated,
                        lastTokenLogits: finalLogits,
                        prefillSeconds: prefillSeconds,
                        decodeSeconds: decodeSeconds,
                        prefillCompleted: true)
                }

                let t0 = MonotonicClock.now()
                pass.beginDecodeRound()
                defer { pass.endDecodeRound() }  // For a round that throws.
                let nextToken: Int
                do {
                    if !needsFullLogits {
                        nextToken = try pass.decodeGreedy(token: token)
                    } else {
                        current = try pass.decode(token: token, includeLogits: true)
                        finalLogits = current.lastTokenLogits
                        var logits = current.lastTokenLogits
                        if usesRepetitionPenalty {
                            Self.applyRepetitionPenalty(
                                &logits, seenTokens: seenTokens, penalty: repetitionPenalty)
                        }
                        if sampling.isGreedy {
                            nextToken = Self.argmax(logits)
                        } else {
                            nextToken = sampler.sample(
                                atPosition: generated.count,
                                logits: logits,
                                greedyFallback: current.lastTokenArgmax)
                        }
                    }
                    if pass.hasMTP {
                        try pass.mtpRecordFromLastForward(consumed: [token])
                        try pass.mtpCatchUp(seeding: false)
                    }
                } catch {
                    isUsable = false
                    throw error
                }
                pass.endDecodeRound()
                let stepSeconds = MonotonicClock.seconds(since: t0)
                consumedTokenIDs.append(token)
                samDrafter.extend(token)
                decodeSeconds.append(stepSeconds)
                lastLogitsRow = 0
                token = nextToken

                generated.append(token)
                if usesRepetitionPenalty {
                    seenTokens.insert(token)
                }
                onToken?(generated.count - 1, token, stepSeconds)

                if effectiveStopSet.contains(token) {
                    finishReason = "eos"
                    break
                }
                if generated.count >= maxNewTokens || pass.position >= maxPos {
                    finishReason = "length"
                    break
                }
            }
            if finalLogits.isEmpty {
                finalLogits = pass.readLastLogitsRow(0)
            }
        } else {
            if finalLogits.isEmpty {
                finalLogits = pass.readLastLogitsRow(0)
            }
            if usesMTP {
                mtpTurnStats = MTPTurnStats(
                    enabled: true,
                    maxDepth: effectiveMTPDepth,
                    gate: pass.mtpGate,
                    cycles: [])
            }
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
                ? poolAfter.bytesRead - poolBefore.bytesRead : 0)

        let decodedText = tokenizer?.decode(generated)
        let digest = Self.logitsDigest(finalLogits)
        completedNormally = true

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
            memoryAccounting: pass.memoryAccounting,
            mtpStats: mtpTurnStats)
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

/// Zero-MLX `RunnerFacade` implementation for `format_version: 3` (`layout: "gguf"`)
/// Qwen4 GSQ-RCO containers backed by ``Qwen4GGMLContainer``, ``Qwen4GGMLPass``,
/// and ``Qwen4GGMLMemoryPlan``.
public struct Qwen4GGMLDecodeRunner: RunnerFacade {
    public static let modelPositionLimit = 1_048_576
    public static let defaultNewTokens = 4_096

    public let model: ModelID
    public let layout: ArtifactLayout
    public let hasDraftHead: Bool
    public let chat: Qwen4ChatContext?
    public let policy: Qwen4GGMLMemoryPolicy
    public let sampling: SamplingParameters
    public let repetitionPenalty: Float
    public let stopTokenIDs: [Int]?
    public let decodesTokenText: Bool
    public let allowTokenizerSlice: Bool
    public let pipelineCacheDirectory: URL?
    public let device: MTLDevice?
    public let expertSlabLockCalls: MemoryLockCalls
    public let backgroundNotificationCenter: NotificationCenter
    public let backgroundNotificationName: Notification.Name?

    public init(
        model: ModelID = .qwen4_35BA3B,
        layout: ArtifactLayout = .qwen4Container,
        hasDraftHead: Bool? = nil,
        chat: Qwen4ChatContext? = nil,
        policy: Qwen4GGMLMemoryPolicy = .current,
        sampling: SamplingParameters = .greedy,
        repetitionPenalty: Float = 1.0,
        stopTokenIDs: [Int]? = nil,
        decodesTokenText: Bool = false,
        allowTokenizerSlice: Bool = false,
        pipelineCacheDirectory: URL? = nil,
        device: MTLDevice? = nil,
        expertSlabLockCalls: MemoryLockCalls = .system,
        backgroundNotificationCenter: NotificationCenter = .default,
        backgroundNotificationName: Notification.Name? = Qwen4GGMLPass.defaultBackgroundNotificationName
    ) {
        self.model = model
        self.layout = layout
        self.hasDraftHead = hasDraftHead ?? (policy.enableMTP != false)
        self.chat = chat
        self.policy = policy
        self.sampling = sampling
        self.repetitionPenalty = repetitionPenalty
        self.stopTokenIDs = stopTokenIDs
        self.decodesTokenText = decodesTokenText
        self.allowTokenizerSlice = allowTokenizerSlice
        self.pipelineCacheDirectory = pipelineCacheDirectory
        self.device = device
        self.expertSlabLockCalls = expertSlabLockCalls
        self.backgroundNotificationCenter = backgroundNotificationCenter
        self.backgroundNotificationName = backgroundNotificationName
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
            thinkingLevels: ["off", "low", "high", "xhigh"],
            thinkingMarkers: ThinkingMarkers(open: "<think>", close: "</think>"),
            hasDraftHead: hasDraftHead,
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
                    "the rooted runtime authority does not name the requested Qwen4 GGML artifact")
            }
            if capabilities.model == .qwen4_35BA3B_GSQRCO {
                try Qwen4GGMLProductArtifact.validateExecutionEvidence(authority)
            }
            try authority.validateCurrentBinding()
        } else {
            guard capabilities.model != .qwen4_35BA3B_GSQRCO else {
                throw RunError.artifactNotReady(
                    "Qwen4 GSQ-RCO execution requires complete rooted verification authority")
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
        let runReads = Qwen4GGMLRunReads()
        let payloadFlow = RunPayloadFlowMeter(cumulative: { runReads.cumulative })

        let engine = Qwen4GGMLRunEngine(
            model: model,
            request: request,
            handle: handle,
            chat: chat,
            policy: policy,
            sampling: sampling,
            repetitionPenalty: repetitionPenalty,
            stopTokenIDs: stopTokenIDs,
            decodesTokenText: decodesTokenText,
            allowTokenizerSlice: allowTokenizerSlice,
            pipelineCacheDirectory: pipelineCacheDirectory,
            device: device,
            expertSlabLockCalls: expertSlabLockCalls,
            backgroundNotificationCenter: backgroundNotificationCenter,
            backgroundNotificationName: backgroundNotificationName,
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
        thread.name = "minirun.qwen4-ggml-decode"
        thread.qualityOfService = .userInteractive
        thread.stackSize = 8 << 20
        thread.start()

        return RunSession(
            handle: handle,
            events: events,
            payloadFlow: payloadFlow.stream,
            cancel: { latch.cancel() })
    }

    /// Whether an already-loaded warm held session's plan and live (or projected grown)
    /// buffer accounting fit strictly within a new turn's `candidate` plan without
    /// rebuilding the session.
    static func canReuseHeldPlan(
        _ held: Qwen4GGMLMemoryPlan,
        for candidate: Qwen4GGMLMemoryPlan,
        liveStateBufferBytes: UInt64,
        liveMTPStateBufferBytes: UInt64? = nil
    ) -> Bool {
        held.expertSlabWidth == candidate.expertSlabWidth
            && held.headMode == candidate.headMode
            && held.enableMTP == candidate.enableMTP
            && held.maxVerifyTokens == candidate.maxVerifyTokens
            && held.locksExpertSlabs == candidate.locksExpertSlabs
            && held.residentWorkspaceBytes <= candidate.residentWorkspaceBytes
            && liveStateBufferBytes <= candidate.stateBufferBytes
            && (liveMTPStateBufferBytes ?? 0) <= candidate.mtpStateBytes
    }
}

// MARK: - Internal Run Engine (Zero MLX)

private final class Qwen4GGMLRunReads: @unchecked Sendable {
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

private final class Qwen4GGMLRunEngine: @unchecked Sendable {
    let model: ModelID
    let request: RunRequest
    let handle: RunHandleID
    let chat: Qwen4ChatContext?
    let policy: Qwen4GGMLMemoryPolicy
    let sampling: SamplingParameters
    let repetitionPenalty: Float
    let stopTokenIDs: [Int]?
    let decodesTokenText: Bool
    let allowTokenizerSlice: Bool
    let pipelineCacheDirectory: URL?
    let device: MTLDevice?
    let expertSlabLockCalls: MemoryLockCalls
    let backgroundNotificationCenter: NotificationCenter
    let backgroundNotificationName: Notification.Name?
    let latch: RunCancellationLatch
    let runReads: Qwen4GGMLRunReads
    let payloadFlow: RunPayloadFlowMeter
    let continuation: AsyncThrowingStream<RunEvent, Error>.Continuation

    private let started = MonotonicClock.now()
    private let startedAt = Date()
    private var generated: [Int] = []
    private var generatedTextPieces: [String] = []
    private var streamingDecoder: Qwen4StreamingDecoder?
    private var prefillSeconds: Double?
    private var decodeSeconds: Double = 0
    private var reads: (() -> ByteAccounting)?
    private var prefillBytes: ByteAccounting?
    private var activeSession: Qwen4GGMLSession?
    private var activePlan: Qwen4GGMLMemoryPlan?
    private var poolStart: GGMLExpertSlabPool.Telemetry?
    private var sentry: Qwen4BudgetSentry?
    private var thermalTrail: [ThermalTransition] = []
    private var lines: [String] = []
    private var lastLogits: [Float] = []
    private var finishReason: String?
    private var lastMTPStats: Qwen4GGMLSession.MTPTurnStats?

    init(
        model: ModelID,
        request: RunRequest,
        handle: RunHandleID,
        chat: Qwen4ChatContext?,
        policy: Qwen4GGMLMemoryPolicy,
        sampling: SamplingParameters,
        repetitionPenalty: Float,
        stopTokenIDs: [Int]?,
        decodesTokenText: Bool,
        allowTokenizerSlice: Bool,
        pipelineCacheDirectory: URL?,
        device: MTLDevice?,
        expertSlabLockCalls: MemoryLockCalls,
        backgroundNotificationCenter: NotificationCenter,
        backgroundNotificationName: Notification.Name?,
        latch: RunCancellationLatch,
        runReads: Qwen4GGMLRunReads,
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
        self.allowTokenizerSlice = allowTokenizerSlice
        self.pipelineCacheDirectory = pipelineCacheDirectory
        self.device = device
        self.expertSlabLockCalls = expertSlabLockCalls
        self.backgroundNotificationCenter = backgroundNotificationCenter
        self.backgroundNotificationName = backgroundNotificationName
        self.latch = latch
        self.runReads = runReads
        self.payloadFlow = payloadFlow
        self.continuation = continuation
    }

    private var elapsed: Double { MonotonicClock.seconds(since: started) }

    func run() {
        var sessionToHold: Qwen4GGMLHeldSessions.Held?
        var ownedSession: Qwen4GGMLSession?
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
                Qwen4GGMLHeldSessions.hold(sessionToHold)
            }
            payloadFlow.finish()
            continuation.yield(.finished(summary(cancelled: false)))
            continuation.finish()
        } catch let stopped as Qwen4GGMLSession.Stopped where stopped.underlying is RunError && (stopped.underlying as? RunError) == .cancelled {
            if let held = maybeHoldAfterCancel(stopped: stopped, ownedSession: ownedSession) {
                sessionToHold = held
                Qwen4GGMLHeldSessions.hold(held)
            }
            payloadFlow.finish()
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch RunError.cancelled {
            payloadFlow.finish()
            continuation.yield(.cancelled(summary(cancelled: true)))
            continuation.finish()
        } catch let stopped as Qwen4GGMLSession.Stopped {
            payloadFlow.finish()
            continuation.finish(throwing: mapError(stopped.underlying))
        } catch {
            payloadFlow.finish()
            continuation.finish(throwing: mapError(error))
        }
    }

    private var pendingHoldContext: (
        chat: Qwen4ChatContext,
        artifactKey: String,
        entryFootprint: UInt64,
        entryGPUAllocated: UInt64
    )?

    private func maybeHoldAfterCancel(
        stopped: Qwen4GGMLSession.Stopped,
        ownedSession: Qwen4GGMLSession?
    ) -> Qwen4GGMLHeldSessions.Held? {
        guard stopped.prefillCompleted,
            let session = ownedSession,
            session.isUsable,
            let ctx = pendingHoldContext
        else { return nil }
        let answerText = ctx.chat.decodeAnswer(stopped.generatedTokenIDs)
        let nextHistoryKey = Qwen4ChatHistory.adding(
            role: "assistant", text: answerText, to: ctx.chat.historyKeyThroughUser)
        return Qwen4GGMLHeldSessions.Held(
            conversationID: ctx.chat.conversationID,
            artifactKey: ctx.artifactKey,
            session: session,
            historyKey: nextHistoryKey,
            entryFootprintBytes: ctx.entryFootprint,
            entryGPUAllocatedBytes: ctx.entryGPUAllocated)
    }

    private func runTurn(
        ownedSession: inout Qwen4GGMLSession?
    ) throws -> Qwen4GGMLHeldSessions.Held? {
        _ = ProcessFileLimit.raiseIfNeeded()
        emitPhase("preparing", stage: .preparing, detail: "opening v3 GGML container")
        try latch.check()

        let artifactKey = Self.artifactKey(for: request.artifact)
        var held = chat.flatMap {
            Qwen4GGMLHeldSessions.take(conversationID: $0.conversationID, artifactKey: artifactKey)
        }
        if chat == nil {
            Qwen4GGMLHeldSessions.releaseAll()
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
                lines.append("held GGML session does not continue this history; shutting down and re-prefilling")
                current.session.shutdown()
                held = nil
            }
        }

        let entryFootprint = held?.entryFootprintBytes ?? (ProcessFootprint.current()?.footprintBytes ?? 0)
        let entryGPUAllocated =
            held?.entryGPUAllocatedBytes
            ?? NativeGPUResidencyAccounting.currentGPUAllocatedBytes(device: device)

        // Open container (or reuse held session's container).
        let container: Qwen4GGMLContainer
        if let current = held {
            container = current.session.container
        } else {
            container = try Self.openContainer(request.artifact, model: model)
        }

        // Load tokenizer when prompt is `.text` or text decoding is requested.
        let needsTokenizer: Bool
        if case .text = request.prompt {
            needsTokenizer = true
        } else {
            needsTokenizer = decodesTokenText
        }
        let tokenizer: Qwen4Tokenizer?
        if let existingTok = held?.session.tokenizer {
            tokenizer = existingTok
        } else if needsTokenizer {
            if model == .qwen4_35BA3B_GSQRCO {
                guard let authority = request.artifact.runtimeAuthority else {
                    throw RunError.artifactNotReady(
                        "Qwen4 GSQ-RCO execution requires complete rooted verification authority")
                }
                tokenizer = try Qwen4GGMLProductArtifact.loadTokenizer(authority)
            } else {
                tokenizer = try container.loadTokenizer(allowSlice: allowTokenizerSlice)
            }
        } else {
            tokenizer = nil
        }

        // Resolve prompt token IDs.
        let fullPromptIDs: [Int]
        switch request.prompt {
        case .tokenIDs(let ids):
            fullPromptIDs = ids
        case .text(let text):
            guard let tokenizer else {
                throw RunError.promptNotSupported(reason: "tokenizer unavailable for text prompt")
            }
            let encoded = try tokenizer.encode(text)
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

        // Compute effective policy: pass live `entryFootprintBytes` for the `3/4`
        // process-limit working-set margin, and deduct live entry baseline from
        // `residencyCeilingBytes` only (`nonWeightReserveBytes: 0`), since
        // `Qwen4GGMLMemoryPlan.plan` prices `policy.nonWeightGPUReserveBytes` once.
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

        // Plan memory strictly from container.byteBudget(...) + KV/workspace accounting.
        // When continuing a held session:
        // - If `plannedPositions` already fits inside live QSA capacity, price the candidate
        //   at the live capacity so resident KV buffers are charged honestly.
        // - If `plannedPositions` exceeds live QSA capacity, check whether growing QSA KV
        //   buffers in place (preferring geometric doubling, falling back to exact
        //   `plannedPositions` under tight budgets) keeps `grownStateBytes <= candidate.stateBufferBytes`,
        //   `grownMTPStateBytes <= candidate.mtpStateBytes`, and total plan within
        //   `request.memoryBudgetBytes` without changing slab/head/MTP layout.
        let canTryReuse =
            continuingHeld && held != nil && plannedPositions <= container.config.maximumPositionCount
        var matchedReusePlan: Qwen4GGMLMemoryPlan?
        var reuseGrowTarget: (capacity: Int, exact: Bool)?
        if canTryReuse, let current = held {
            let liveCapacity = Swift.max(
                current.session.plan.initialKVCapacity,
                Swift.max(
                    current.session.pass.qsaKVCapacity ?? 0,
                    current.session.pass.mtpQSAKVCapacity ?? 0))
            let needsAlignUp =
                (current.session.pass.qsaKVCapacity.map { $0 < liveCapacity } ?? false)
                || (current.session.pass.mtpQSAKVCapacity.map { $0 < liveCapacity } ?? false)
            let targets: [(capacity: Int, needsGrow: Bool)]
            if plannedPositions <= liveCapacity {
                targets = [(capacity: liveCapacity, needsGrow: needsAlignUp)]
            } else {
                let doubledCap = current.session.pass.projectedQSACapacity(
                    forRequiredTokens: plannedPositions, exact: false)
                let exactCap = current.session.pass.projectedQSACapacity(
                    forRequiredTokens: plannedPositions, exact: true)
                if doubledCap == exactCap {
                    targets = [(capacity: doubledCap, needsGrow: true)]
                } else {
                    targets = [
                        (capacity: doubledCap, needsGrow: true),
                        (capacity: exactCap, needsGrow: true),
                    ]
                }
            }
            for target in targets {
                guard let candidate = try? Qwen4GGMLMemoryPlan.plan(
                    container: container,
                    budgetBytes: request.memoryBudgetBytes,
                    plannedPositions: target.capacity,
                    policy: effectivePolicy),
                    candidate.requiredBytes <= request.memoryBudgetBytes
                else {
                    continue
                }
                let grownStateBytes: UInt64
                let grownMTPStateBytes: UInt64
                if target.needsGrow {
                    grownStateBytes = current.session.pass.projectedStateBufferBytes(
                        forQSACapacity: target.capacity)
                    grownMTPStateBytes = current.session.pass.projectedMTPStateBufferBytes(
                        forQSACapacity: target.capacity)
                } else {
                    let accounting = current.session.pass.memoryAccounting
                    grownStateBytes = UInt64(accounting.stateBufferBytes)
                    grownMTPStateBytes = UInt64(accounting.mtpStateBytes)
                }
                if Qwen4GGMLDecodeRunner.canReuseHeldPlan(
                    current.session.plan,
                    for: candidate,
                    liveStateBufferBytes: grownStateBytes,
                    liveMTPStateBufferBytes: grownMTPStateBytes)
                {
                    matchedReusePlan = candidate
                    if target.needsGrow {
                        reuseGrowTarget = (capacity: target.capacity, exact: true)
                    }
                    break
                }
            }
        }
        let plan: Qwen4GGMLMemoryPlan
        let reuseHeld: Bool
        if let candidate = matchedReusePlan {
            plan = candidate
            reuseHeld = true
        } else {
            reuseHeld = false
            // Cannot reuse held session (KV growth would exceed budget or change
            // residency/workspace/state layout, or tighter budget): plan fresh for
            // `fullPromptIDs` first, and only drop `held` if the fresh plan succeeds
            // (otherwise preserve `held` on refusal).
            do {
                plan = try Qwen4GGMLMemoryPlan.plan(
                    container: container,
                    budgetBytes: request.memoryBudgetBytes,
                    plannedPositions: freshPositions,
                    policy: effectivePolicy)
            } catch {
                if let current = held {
                    Qwen4GGMLHeldSessions.hold(current)
                }
                throw error
            }
        }

        let session: Qwen4GGMLSession
        if reuseHeld, let current = held {
            session = current.session
            ownedSession = session
            if let grow = reuseGrowTarget {
                try session.pass.reserveQSACapacity(requiredTokens: grow.capacity, exact: grow.exact)
            }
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
            session = try Qwen4GGMLSession(
                container: container,
                plan: plan,
                device: device,
                tokenizer: tokenizer,
                stopTokenIDs: stopTokenIDs,
                pipelineCacheDirectory: pipelineCacheDirectory,
                expertSlabLockCalls: expertSlabLockCalls,
                backgroundNotificationCenter: backgroundNotificationCenter,
                backgroundNotificationName: backgroundNotificationName)
            ownedSession = session
        }

        let effectiveInputIDs = continuingHeld ? inputIDs : fullPromptIDs
        activeSession = session
        activePlan = plan
        poolStart = session.pass.expertPool.telemetry
        streamingDecoder = decodesTokenText ? tokenizer?.streamingDecoder() : nil

        let headLabel: String
        switch plan.headMode {
        case .resident:
            headLabel = "resident"
        case .streamed(let rows):
            headLabel = "streamed(\(rows) rows)"
        }
        let slabLockLabel = plan.locksExpertSlabs ? "wired-foreground" : "not wired"
        let planLine =
            "plan: \(plan.rung.rawValue), slab \(plan.expertSlabWidth)/\(plan.routedExpertCount) "
            + "(fullResidency=\(plan.isFullResidency)), head \(headLabel), "
            + "kvCap \(plan.initialKVCapacity), prefillChunk \(plan.prefillPassTokens), "
            + "requires \(plan.requiredBytes) B of \(request.memoryBudgetBytes) B, "
            + "slabs \(slabLockLabel); "
            + (continuingHeld ? "continued from held GGML state" : "prefilled from scratch")
        lines.append(planLine)
        continuation.yield(.log(planLine))

        // Wire cumulative byte accounting (deterministic streams/head/embed/ngram + expert slabs).
        let readCounter = container.reads
        let readsAtStart = readCounter.snapshot
        let poolBytesAtStart = session.pass.expertPool.bytesRead
        let accountingClosure: () -> ByteAccounting = { [weak session] in
            let dense = readCounter.snapshot.since(readsAtStart).totalBytes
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
                        detail: "native GGML Metal decode")
                }
            })

        lastLogits = turnResult.lastTokenLogits
        finishReason = turnResult.finishReason
        lastMTPStats = turnResult.mtpStats

        let hitPct = String(format: "%.1f%%", turnResult.expertPoolDelta.hitRate * 100.0)
        let prefillTps = turnResult.prefillTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        let decodeTps = turnResult.decodeTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        lines.append(
            "turn \(turnResult.turnIndex + 1): fed \(turnResult.fedTokenIDs.count) tokens "
            + "(chunks \(turnResult.prefillChunkSizes)), generated \(turnResult.generatedTokenIDs.count) "
            + "(\(turnResult.finishReason)), positions \(turnResult.startPosition)..\(turnResult.endPosition)")
        var ggmlLine =
            "ggml: prefill \(prefillTps) tok/s, decode \(decodeTps) tok/s, "
            + "expert hit rate \(hitPct) (\(turnResult.expertPoolDelta.expertHits)/\(turnResult.expertPoolDelta.totalRequests)), "
            + "resident Metal \(turnResult.memoryAccounting.totalResidentBytes) B"
        if let mtp = turnResult.mtpStats, mtp.enabled {
            let tpp = mtp.tokensPerPass.map { String(format: "%.2f", $0) } ?? "n/a"
            let accPct = mtp.acceptedShare.map { String(format: "%.1f%%", $0 * 100.0) } ?? "n/a"
            ggmlLine += ", mtp tok/pass=\(tpp) acc=\(accPct) (\(mtp.totalAccepted)/\(mtp.totalDrafted))"
            if mtp.samCycles > 0 {
                ggmlLine += " samCycles=\(mtp.samCycles)"
            }
        }
        lines.append(ggmlLine)

        guard let chat else { return nil }
        let answerText = chat.decodeAnswer(turnResult.generatedTokenIDs)
        let nextHistoryKey = Qwen4ChatHistory.adding(
            role: "assistant", text: answerText, to: chat.historyKeyThroughUser)
        return Qwen4GGMLHeldSessions.Held(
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
    ) throws -> Qwen4GGMLContainer {
        if model == .qwen4_35BA3B_GSQRCO {
            guard let authority = artifact.runtimeAuthority else {
                throw RunError.artifactNotReady(
                    "Qwen4 GSQ-RCO execution requires complete rooted verification authority")
            }
            return try Qwen4GGMLProductArtifact.openContainer(authority)
        }
        if let authority = artifact.runtimeAuthority {
            let configData = try authority.openFile("config.json").readAll(maximumBytes: 4 << 20)
            let manifestData = try authority.openFile("manifest.json").readAll(maximumBytes: 64 << 20)
            let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) { (path: String) throws -> Int32 in
                try authority.openFileDescriptor(path)
            }
            let container = try Qwen4GGMLContainer(
                config: configData,
                manifest: manifestData,
                fileAccess: access,
                referencePrefix: "",
                storageDirectory: authority.rootURL)
            try authority.validateCurrentBinding()
            return container
        }
        return try Qwen4GGMLContainer(directory: artifact.root)
    }

    private static func artifactKey(for artifact: ArtifactReference) -> String {
        if let authority = artifact.runtimeAuthority {
            return Qwen4GGMLProductArtifact.artifactKey(authority)
        }
        return artifact.root.standardizedFileURL.path
    }

    private static func residency(
        plan: Qwen4GGMLMemoryPlan,
        accounting: Qwen4GGMLPass.MemoryAccounting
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
        if accounting.mtpDenseStreamBytes > 0 {
            resident["mtpDense"] = UInt64(accounting.mtpDenseStreamBytes)
        }
        if accounting.mtpStateBytes > 0 {
            resident["mtpState"] = UInt64(accounting.mtpStateBytes)
        }
        if accounting.mtpWorkspaceBytes > 0 {
            resident["mtpWorkspace"] = UInt64(accounting.mtpWorkspaceBytes)
        }
        if accounting.rollbackBufferBytes > 0 {
            resident["rollback"] = UInt64(accounting.rollbackBufferBytes)
        }
        var streams = ["embedding", "engram"]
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
            let misses = Swift.max(0, now.bundleReads - start.bundleReads)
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
                hex: Qwen4GGMLSession.logitsDigest(lastLogits))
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
                ? "Qwen4 GGML stopped after \(generated.count) token(s)"
                : "Qwen4 GGML generated \(generated.count) token(s)",
            lines: lines,
            gitRevision: BuildInfo.gitRevision,
            finishReason: cancelled ? nil : finishReason)
        summary.decodePass = RunDecodePass(
            pass: .native,
            nativeSteps: decodeTokens,
            fallbackSteps: 0,
            verifyPasses: lastMTPStats?.cycles.count ?? 0,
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

/// Decodable schema matching the reference `traces_<QUANT>.json` trace suite
/// (`traces.<name>.turns[i].prompt_token_ids` + `generated_token_ids` + `steps`).
public struct Qwen4GGMLTraceSuite: Decodable, Sendable {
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

    public static func load(from url: URL) throws -> Qwen4GGMLTraceSuite {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(Qwen4GGMLTraceSuite.self, from: data)
    }
}

/// Token-by-token parity & throughput report produced by ``Qwen4GGMLTraceVerifier``.
public struct Qwen4GGMLTraceVerificationReport: Sendable, Equatable {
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
    public let planRung: Qwen4GGMLMemoryRung
    public let expertSlabWidth: Int
    public let headMode: Qwen4GGMLPass.HeadMode
    public let logitsDigest: String
    public let mtpStats: Qwen4GGMLSession.MTPTurnStats?

    public var isExactMatch: Bool { firstMismatchIndex == nil }

    public var summaryLine: String {
        let pTps = prefillTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        let dTps = decodeTokensPerSecond.map { String(format: "%.2f", $0) } ?? "n/a"
        let hitPct = String(format: "%.1f%%", expertHitRate * 100.0)
        let matchText: String
        if isExactMatch {
            matchText = "EXACT \(matchedPrefixTokens)/\(comparedTokens)"
        } else {
            let marginStr = firstMismatchReferenceMargin.map { String(format: " (ref margin=%.4f)", $0) } ?? ""
            matchText =
                "MISMATCH at step \(firstMismatchIndex ?? -1): expected \(firstMismatchExpected ?? -1), "
                + "got \(firstMismatchActual ?? -1)\(marginStr)"
        }
        var line =
            "[\(traceName)#\(turnIndex)] \(matchText) | prefill=\(pTps) tok/s | decode=\(dTps) tok/s | "
            + "expertHit=\(hitPct) (\(expertHits)/\(expertHits + expertMisses)) | "
            + "residentMetal=\(residentMetalBytes) B | rung=\(planRung.rawValue) slab=\(expertSlabWidth)"
        if let mtp = mtpStats, mtp.enabled {
            let tpp = mtp.tokensPerPass.map { String(format: "%.2f", $0) } ?? "n/a"
            let accPct = mtp.acceptedShare.map { String(format: "%.1f%%", $0 * 100.0) } ?? "n/a"
            let gateStr = mtp.gate?.description ?? "none"
            let dSec = String(format: "%.3f", mtp.totalDraftSeconds)
            let vSec = String(format: "%.3f", mtp.totalVerifySeconds)
            let rSec = String(format: "%.3f", mtp.totalRollbackSeconds)
            line +=
                " | mtp=on(depth=\(mtp.maxDepth),gate=\(gateStr)) tok/pass=\(tpp) "
                + "acc=\(accPct) (\(mtp.totalAccepted)/\(mtp.totalDrafted)) "
                + "draft=\(dSec)s verify=\(vSec)s rollback=\(rSec)s"
        } else {
            line += " | mtp=off"
        }
        return line
    }
}

/// Executes a ``Qwen4GGMLTraceSuite`` turn on a ``Qwen4GGMLSession`` and
/// verifies token-by-token parity while reporting speed, expert hit rate, and
/// resident Metal bytes.
public enum Qwen4GGMLTraceVerifier {
    public static func verify(
        session: Qwen4GGMLSession,
        traceName: String,
        turn: Qwen4GGMLTraceSuite.Turn,
        maxTokens: Int? = nil,
        resetSessionBeforeTurn: Bool = true
    ) throws -> Qwen4GGMLTraceVerificationReport {
        if resetSessionBeforeTurn {
            session.reset()
        }
        let targetCount = Swift.min(
            maxTokens ?? turn.generated_token_ids.count,
            turn.generated_token_ids.count)
        guard targetCount >= 1 else {
            throw Qwen4Error.operatorInput("trace '\(traceName)' has no expected generated tokens")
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

        return Qwen4GGMLTraceVerificationReport(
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
            expertSlabWidth: session.plan.expertSlabWidth,
            headMode: session.plan.headMode,
            logitsDigest: result.lastLogitsDigest,
            mtpStats: result.mtpStats)
    }
}

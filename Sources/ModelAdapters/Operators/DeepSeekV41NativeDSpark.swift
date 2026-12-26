import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Complete resident weight bundle for `DeepSeekV41NativeDSpark` (`mtp00..02`
/// plus shared references to `global00`'s pinned `lm_head` and embedding lookup).
public struct DeepSeekV41DSparkWeights {
    /// Draft block weights in stage order (`mtp00`, `mtp01`, `mtp02`).
    public let stages: [DeepSeekV41BlockWeights]
    /// `mtp.0.main_proj.weight` (`[dim, targetCount * dim]` Block-FP8).
    public let mainProjection: BlockFP8Weights
    /// `mtp.0.main_norm.weight` (`[dim]` BF16).
    public let mainNorm: MLXArray
    /// `mtp.<last>.norm.weight` (`[dim]` BF16).
    public let finalNorm: MLXArray
    /// `mtp.<last>.markov_head.embed.weight` (`[vocab, markovRank]` BF16).
    public let markovEmbed: MLXArray
    /// `mtp.<last>.markov_head.head.weight` (`[vocab, markovRank]` BF16).
    public let markovHead: MLXArray
    /// `mtp.<last>.confidence_head.proj.weight` (`[1, dim + markovRank]` BF16).
    public let confidenceProj: MLXArray
    /// Shared reference to `global00`'s pinned `[vocab, dim]` BF16 output head
    /// (zero extra copy when backbone already pins `lm_head`).
    public let pinnedHead: MLXArray
    /// Cached `[dim]` BF16 row of `embed[config.draftNoiseTokenID]`.
    public let noiseEmbeddingBF16: [UInt16]
    /// Reads one `[dim]` BF16 row of `embed[tokenID]` on demand (`10 KiB`).
    public let embeddingRowBF16: (_ tokenID: Int) throws -> [UInt16]

    public init(
        stages: [DeepSeekV41BlockWeights],
        mainProjection: BlockFP8Weights,
        mainNorm: MLXArray,
        finalNorm: MLXArray,
        markovEmbed: MLXArray,
        markovHead: MLXArray,
        confidenceProj: MLXArray,
        pinnedHead: MLXArray,
        noiseEmbeddingBF16: [UInt16],
        embeddingRowBF16: @escaping (_ tokenID: Int) throws -> [UInt16]
    ) {
        self.stages = stages
        self.mainProjection = mainProjection
        self.mainNorm = mainNorm
        self.finalNorm = finalNorm
        self.markovEmbed = markovEmbed
        self.markovHead = markovHead
        self.confidenceProj = confidenceProj
        self.pinnedHead = pinnedHead
        self.noiseEmbeddingBF16 = noiseEmbeddingBF16
        self.embeddingRowBF16 = embeddingRowBF16
    }
}

/// Single-CB native Metal implementation of DeepSeek V4.1 `DSpark` speculative
/// drafting (`mtp00 -> mtp01 -> mtp02`, `1` Metal command buffer and `1` host
/// wait per draft step), matching upstream `inference/model.py@314113f8`
/// (`DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`, `DSparkConfidenceHead`,
/// and `Transformer.forward_spec`).
///
/// Allocated strictly lazily on qualifying full-residency runs with post-backbone
/// surplus `>= max(10 GB, dsparkRequiredBytes)` (or in the standalone offline
/// M1 Max replay harness). Streamed runs never instantiate this class (`0 B`
/// allocated, `0` Metal libraries compiled).
public final class DeepSeekV41NativeDSpark: @unchecked Sendable {
    public struct Stats: Equatable, Sendable {
        public var seedPasses = 0
        public var draftPasses = 0
        public var commandBuffers = 0
        public var hostWaits = 0
        public var draftTokensProposed = 0
        public var windowRollbacks = 0
        public var draftSeconds = 0.0
    }

    public struct DraftResult: Equatable, Sendable {
        /// `[inputTokenID, draft_0, ..., draft_{B-1}]` (`block_size + 1` tokens).
        public let outputIDs: [Int]
        /// `[draft_0, ..., draft_{B-1}]` (`block_size` drafted tokens).
        public let drafts: [Int]
        /// Per-draft float32 confidence scores from `DSparkConfidenceHead`.
        public let confidence: [Float]
        /// Optional `[block_size][vocab]` float32 logits after Markov bias
        /// (populated only when `returnLogits: true`, e.g. for float64 checks).
        public let logits: [[Float]]?
    }

    /// Exact snapshot of all `DSpark` sliding-window packed FP8 KV rings and
    /// pending committed hidden-state cursor for lossless rollback.
    public struct WindowKVSnapshot: Sendable, Equatable {
        let windows: [[UInt8]]
        public let lastCommittedPosition: Int?
        let pendingMainHiddens: [(position: Int, mainHiddenBF16: [UInt16])]

        public static func == (lhs: WindowKVSnapshot, rhs: WindowKVSnapshot) -> Bool {
            guard lhs.windows == rhs.windows,
                lhs.lastCommittedPosition == rhs.lastCommittedPosition,
                lhs.pendingMainHiddens.count == rhs.pendingMainHiddens.count
            else { return false }
            for (a, b) in zip(lhs.pendingMainHiddens, rhs.pendingMainHiddens) {
                if a.position != b.position || a.mainHiddenBF16 != b.mainHiddenBF16 {
                    return false
                }
            }
            return true
        }
    }

    /// `MINIRUN_V41_DSPARK`: `1`/`true`/`yes` on (default on qualifying surplus
    /// full residency), `0`/`false`/`no` opt-out.
    public static func statedSetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        guard let raw = environment["MINIRUN_V41_DSPARK"] else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "on", "true", "yes": return true
        case "0", "off", "false", "no": return false
        default: return nil
        }
    }

    /// Allowance for the 7 Metal libraries/pipelines owned by `DeepSeekV41NativeDSpark`
    /// (`chainRuntime`, `verifyRuntime`, `dsparkRuntime`, `fp8Single`, `fp8Multi`,
    /// `routed`, `routedVerify`), 4 MiB each, matching `DeepSeekV41NativeChain`.
    public static let runtimeAllowanceBytes: UInt64 = 7 * 4 * 1_048_576

    /// Page-aligned bytes held by `DSpark`'s per-stage packed FP8 sliding-window
    /// KV rings (`numberOfDraftLayers * slidingWindow * windowRowBytes`).
    public static func windowKVBytes(config: DeepSeekV41Config) -> UInt64 {
        guard config.numberOfDraftLayers > 0 else { return 0 }
        let rowBytes = DeepSeekV41PackedKV.windowRowBytes(
            headDimension: config.attentionHeadDimension)
        let perStage = DeepSeekV41NativeChainStorage.allocatedBytes(
            for: config.slidingWindow * rowBytes)
        return UInt64(config.numberOfDraftLayers * perStage)
    }

    /// Exact buffer bytes allocated by `DeepSeekV41NativeDSpark`'s scratch and
    /// routed multi-row buffers (`0` when `numberOfDraftLayers == 0`).
    public static func scratchBytes(config: DeepSeekV41Config) -> UInt64 {
        guard config.numberOfDraftLayers > 0, config.draftBlockSize > 0 else { return 0 }
        let b = Swift.min(Swift.max(1, config.draftBlockSize), DeepSeekV41NativeChain.maxVerifyRows)
        let maxCommit = DeepSeekV41NativeChain.maxVerifyRows
        let core = Scratch.sizes(config: config, blockSize: b, maxCommitBatch: maxCommit)
            .reduce(UInt64(0)) { $0 + UInt64(Swift.max(16, $1)) }
        let routedBase = DeepSeekV41NativePass.scratchBytes(
            hidden: config.hiddenSize,
            intermediate: config.expertIntermediateSize,
            slots: Swift.max(1, config.draftExpertsPerToken))
        let routedVerify: UInt64
        if b >= 2 {
            let totalSlots = b * Swift.max(1, config.draftExpertsPerToken)
            let d = config.hiddenSize
            let inter = config.expertIntermediateSize
            routedVerify = UInt64(
                b * d * 2 * 2
                    + totalSlots * inter * 2 * 3
                    + totalSlots * d * 2
                    + b * d * 4)
        } else {
            routedVerify = 0
        }
        return core + routedBase + routedVerify
    }

    /// Total non-weight resident bytes held by `DeepSeekV41NativeDSpark`
    /// (window KV + scratch + Metal runtime allowance).
    public static func overheadBytes(config: DeepSeekV41Config) -> UInt64 {
        windowKVBytes(config: config) + scratchBytes(config: config) + runtimeAllowanceBytes
    }

    // MARK: - Internal buffers & runtimes

    private struct Scratch {
        let streams: [MTLBuffer]
        let projected, attentionPre, attentionPost, attentionComb: MTLBuffer
        let feedForwardPre, feedForwardPost, feedForwardComb: MTLBuffer
        let mainHidden, mainHiddenRounded, mainProjOut, mainX, mainXRounded: MTLBuffer
        let mainKVRaw, mainKVNormed: MTLBuffer
        let attentionInput, rounded: MTLBuffer
        let queryRaw, queryLatent, queryRounded, draftKVRaw, draftKVNormed, draftKVRounded: MTLBuffer
        let queries, keysAndValues, attentionOut, attentionBF16, groupedRounded: MTLBuffer
        let latent, latentRounded, attended: MTLBuffer
        let sharedGate, sharedUp, sharedActivation, sharedOut, feedForwardRounded: MTLBuffer
        let routerLogits, routerScores, routerRanked, moeOut: MTLBuffer
        let selectedExperts, selectedWeights, routerStatus: MTLBuffer
        let collapsed, normalized: MTLBuffer
        let headLogits, markovEmbeds, outputIDs, confidence, dsparkStatus: MTLBuffer
        let argmaxPartialVal, argmaxPartialIdx, argmaxPartialNF: MTLBuffer
        let dummySplitML: MTLBuffer

        static func sizes(config c: DeepSeekV41Config, blockSize b: Int, maxCommitBatch cm: Int) -> [Int] {
            let m = c.hyperConnectionMultiplicity
            let d = c.hiddenSize
            let hd = c.attentionHeadDimension
            let heads = c.numberOfAttentionHeads
            let q = c.queryLowRank
            let grouped = c.outputGroups * c.outputLowRank
            let shared = c.expertIntermediateSize * Swift.max(1, c.sharedExpertCount)
            let mixed = m * (m + 2)
            let targets = Swift.max(1, c.draftTargetLayerIDs.count)
            let mainIn = targets * d
            let experts = Swift.max(1, c.draftRoutedExpertCount)
            let slots = Swift.max(1, c.draftExpertsPerToken)
            let kvCap = c.slidingWindow + b
            let vocab = Swift.max(1, c.vocabularySize)
            let rank = Swift.max(1, c.draftMarkovRank)
            let argmaxPartials = DeepSeekV41NativeChain.argmaxMaxThreadgroups * 4
            return [
                b * m * d * 2,                  // streams[0]
                b * m * d * 2,                  // streams[1]
                b * mixed * 4,                  // projected
                b * m * 4,                      // attentionPre
                b * m * 4,                      // attentionPost
                b * m * m * 4,                  // attentionComb
                b * m * 4,                      // feedForwardPre
                b * m * 4,                      // feedForwardPost
                b * m * m * 4,                  // feedForwardComb
                cm * mainIn * 2,                // mainHidden
                cm * mainIn * 2,                // mainHiddenRounded
                cm * d * 2,                     // mainProjOut
                cm * d * 2,                     // mainX
                cm * d * 2,                     // mainXRounded
                cm * hd * 2,                    // mainKVRaw
                cm * hd * 2,                    // mainKVNormed
                b * d * 2,                      // attentionInput
                b * d * 2,                      // rounded
                b * q * 2,                      // queryRaw
                b * q * 2,                      // queryLatent
                b * q * 2,                      // queryRounded
                b * hd * 2,                     // draftKVRaw
                b * hd * 2,                     // draftKVNormed
                b * hd * 2,                     // draftKVRounded
                b * heads * hd * 2,             // queries
                kvCap * hd * 2,                 // keysAndValues (shared across all B rows!)
                b * heads * hd * 4,             // attentionOut
                b * heads * hd * 2,             // attentionBF16
                b * heads * hd * 2,             // groupedRounded
                b * grouped * 2,                // latent
                b * grouped * 2,                // latentRounded
                b * d * 2,                      // attended
                b * shared * 2,                 // sharedGate
                b * shared * 2,                 // sharedUp
                b * shared * 2,                 // sharedActivation
                b * d * 2,                      // sharedOut
                b * d * 2,                      // feedForwardRounded
                b * experts * 4,                // routerLogits
                b * experts * 4,                // routerScores
                b * experts * 4,                // routerRanked
                b * d * 2,                      // moeOut
                b * slots * 4,                  // selectedExperts
                b * slots * 4,                  // selectedWeights
                b * 4,                          // routerStatus
                b * d * 2,                      // collapsed (pre-norm hc_pre)
                b * d * 2,                      // normalized (post-norm for lm_head)
                b * vocab * 4,                  // headLogits
                b * rank * 2,                   // markovEmbeds
                (b + 1) * 4,                    // outputIDs
                b * 4,                          // confidence
                16,                             // dsparkStatus
                argmaxPartials,                 // argmaxPartialVal
                argmaxPartials,                 // argmaxPartialIdx
                argmaxPartials,                 // argmaxPartialNF
                64,                             // dummySplitML
            ]
        }

        init(config: DeepSeekV41Config, blockSize: Int, maxCommitBatch: Int, runtime: NativeMetalRuntime) throws {
            var made = try Self.sizes(
                config: config, blockSize: blockSize, maxCommitBatch: maxCommitBatch
            ).enumerated().map {
                try runtime.makeResidentBuffer(length: $0.element, label: "v41d.\($0.offset)")
            }
            func next() -> MTLBuffer { made.removeFirst() }
            streams = [next(), next()]
            projected = next(); attentionPre = next(); attentionPost = next()
            attentionComb = next(); feedForwardPre = next(); feedForwardPost = next()
            feedForwardComb = next()
            mainHidden = next(); mainHiddenRounded = next(); mainProjOut = next()
            mainX = next(); mainXRounded = next()
            mainKVRaw = next(); mainKVNormed = next()
            attentionInput = next(); rounded = next()
            queryRaw = next(); queryLatent = next(); queryRounded = next()
            draftKVRaw = next(); draftKVNormed = next(); draftKVRounded = next()
            queries = next(); keysAndValues = next(); attentionOut = next()
            attentionBF16 = next(); groupedRounded = next()
            latent = next(); latentRounded = next(); attended = next()
            sharedGate = next(); sharedUp = next(); sharedActivation = next()
            sharedOut = next(); feedForwardRounded = next()
            routerLogits = next(); routerScores = next(); routerRanked = next(); moeOut = next()
            selectedExperts = next(); selectedWeights = next(); routerStatus = next()
            collapsed = next(); normalized = next()
            headLogits = next(); markovEmbeds = next(); outputIDs = next()
            confidence = next(); dsparkStatus = next()
            argmaxPartialVal = next(); argmaxPartialIdx = next(); argmaxPartialNF = next()
            dummySplitML = next()
        }
    }

    private struct Slot {
        let buffer: MTLBuffer
        let offset: Int
    }

    private struct Wrapped {
        weak var owner: MLXArray?
        let buffer: MTLBuffer
        let offset: Int
    }

    private enum Argument {
        case buffer(MTLBuffer, Int)
        case uint(UInt32)
        case int(Int32)
        case float(Float)
        case ints([Int32])
        case floats([Float])
    }

    public let config: DeepSeekV41Config
    public let blockSize: Int
    private let weights: DeepSeekV41DSparkWeights
    private let hyperGeometry: DeepSeekV41DenseBlock.HyperGeometry
    private let rotaryTable: DeepSeekV41RotaryTable
    private let runtime: NativeMetalRuntime
    private let verifyRuntime: NativeMetalRuntime
    private let dsparkRuntime: NativeMetalRuntime
    private let blockFP8: DeepSeekV41NativeBlockFP8
    private let verifyBlockFP8: DeepSeekV41NativeBlockFP8
    private let routed: DeepSeekV41NativePass
    private let routedInput: MTLBuffer
    private let routedOutput: MTLBuffer
    private let scratch: Scratch
    private let windows: [DeepSeekV41NativeChainStorage]
    private let windowRowBytes: Int
    private let matrixMLAEnabled: Bool
    private var wrapped = [ObjectIdentifier: Wrapped]()
    private let lock = NSLock()
    private var counters = Stats()
    private var lastCommittedPos: Int?
    private var pendingMainHiddens: [(position: Int, mainHiddenBF16: [UInt16])] = []

    public var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    public var lastCommittedPosition: Int? {
        lock.lock()
        defer { lock.unlock() }
        return lastCommittedPos
    }

    public var pendingCommittedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return pendingMainHiddens.count
    }

    public var allocatedBufferBytes: Int {
        let winBytes = windows.reduce(0) { $0 + $1.length }
        return winBytes + dsparkRuntime.residentBufferBytes
            + Int(DeepSeekV41NativePass.scratchBytes(
                hidden: config.hiddenSize,
                intermediate: config.expertIntermediateSize,
                slots: Swift.max(1, config.draftExpertsPerToken)))
            + routed.verifyScratchAllocatedBytes
    }

    public init(
        config: DeepSeekV41Config,
        weights: DeepSeekV41DSparkWeights,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws {
        guard config.numberOfDraftLayers > 0,
            weights.stages.count == config.numberOfDraftLayers,
            config.draftBlockSize >= 1,
            config.draftBlockSize <= DeepSeekV41NativeChain.maxVerifyRows,
            !config.draftTargetLayerIDs.isEmpty
        else {
            throw DeepSeekV41Error.configuration(
                "invalid DSpark configuration: stages=\(weights.stages.count), "
                    + "n_mtp=\(config.numberOfDraftLayers), block_size=\(config.draftBlockSize)")
        }
        guard weights.noiseEmbeddingBF16.count == config.hiddenSize else {
            throw DeepSeekV41Error.configuration("DSpark noise embedding dimension mismatch")
        }
        guard let device,
            let chainRuntime = NativeMetalRuntime(
                label: "minirun.v41-dspark-chain",
                source: DeepSeekV41NativeChainKernels.source(
                    multiplicity: config.hyperConnectionMultiplicity,
                    headDimension: config.attentionHeadDimension,
                    hidden: config.hiddenSize),
                device: device),
            let verifyRuntime = NativeMetalRuntime(
                label: "minirun.v41-dspark-verify",
                source: DeepSeekV41NativeChainKernels.verifySource,
                device: device),
            let dsparkRuntime = NativeMetalRuntime(
                label: "minirun.v41-dspark-own",
                source: DeepSeekV41NativeDSparkKernels.source,
                device: device),
            let fp8Single = DeepSeekV41NativeBlockFP8.makeRuntime(
                label: "minirun.v41-dspark-fp8", device: device),
            let fp8Multi = DeepSeekV41NativeBlockFP8.makeMultiRowRuntime(
                label: "minirun.v41-dspark-fp8-multi", device: device),
            let routed = DeepSeekV41NativePass(
                hidden: config.hiddenSize,
                intermediate: config.expertIntermediateSize,
                slots: Swift.max(1, config.draftExpertsPerToken),
                schedule: .afterReads,
                device: device,
                environment: environment)
        else {
            throw NativeMetalRuntimeError.commandBuffer("DSpark Metal runtimes unavailable")
        }
        guard routed.prepareIndirectRouted() else {
            throw NativeMetalRuntimeError.commandBuffer("DSpark indirect MXFP4 pipelines unavailable")
        }
        let b = config.draftBlockSize
        let rIn: MTLBuffer
        let rOut: MTLBuffer
        if b >= 2 {
            (rIn, rOut) = try routed.prepareVerifyRouted(maxRows: b)
        } else {
            rIn = routed.chainInput
            rOut = routed.chainRoutedSum
        }
        let rowBytes = DeepSeekV41PackedKV.windowRowBytes(
            headDimension: config.attentionHeadDimension)
        var winStorages = [DeepSeekV41NativeChainStorage]()
        winStorages.reserveCapacity(config.numberOfDraftLayers)
        for s in 0..<config.numberOfDraftLayers {
            winStorages.append(
                try DeepSeekV41NativeChainStorage(
                    device: device,
                    bytes: config.slidingWindow * rowBytes,
                    label: "v41d.window.\(s)"))
        }
        self.config = config
        self.blockSize = b
        self.weights = weights
        self.hyperGeometry = DeepSeekV41DenseBlock.HyperGeometry(config: config)
        self.rotaryTable = try DeepSeekV41RotaryTable.forBlock(
            config.numberOfLayers, config: config,
            positionCount: config.maximumPositionCount, onDemand: true)
        self.runtime = chainRuntime
        self.verifyRuntime = verifyRuntime
        self.dsparkRuntime = dsparkRuntime
        self.blockFP8 = DeepSeekV41NativeBlockFP8(runtime: fp8Single)
        self.verifyBlockFP8 = DeepSeekV41NativeBlockFP8(runtime: fp8Multi)
        self.routed = routed
        self.routedInput = rIn
        self.routedOutput = rOut
        self.scratch = try Scratch(
            config: config, blockSize: b,
            maxCommitBatch: DeepSeekV41NativeChain.maxVerifyRows,
            runtime: dsparkRuntime)
        self.windows = winStorages
        self.windowRowBytes = rowBytes
        self.matrixMLAEnabled = DeepSeekV41NativeChain.matrixMLASetting(environment) ?? true
    }

    // MARK: - Window KV Snapshot / Rollback / History Buffering

    public func snapshotWindowKV() -> WindowKVSnapshot {
        lock.lock()
        let lastPos = lastCommittedPos
        let pending = pendingMainHiddens
        lock.unlock()
        let byteLen = config.slidingWindow * windowRowBytes
        let copies = windows.map { storage -> [UInt8] in
            var copy = [UInt8](repeating: 0, count: byteLen)
            copy.withUnsafeMutableBytes { dst in
                dst.baseAddress!.copyMemory(from: storage.pointer, byteCount: byteLen)
            }
            return copy
        }
        return WindowKVSnapshot(
            windows: copies, lastCommittedPosition: lastPos, pendingMainHiddens: pending)
    }

    public func restoreWindowKV(_ snapshot: WindowKVSnapshot) {
        guard snapshot.windows.count == windows.count else { return }
        let byteLen = config.slidingWindow * windowRowBytes
        for (idx, copy) in snapshot.windows.enumerated() where copy.count == byteLen {
            copy.withUnsafeBytes { src in
                windows[idx].pointer.copyMemory(from: src.baseAddress!, byteCount: byteLen)
            }
        }
        lock.lock()
        lastCommittedPos = snapshot.lastCommittedPosition
        pendingMainHiddens = snapshot.pendingMainHiddens
        counters.windowRollbacks += 1
        lock.unlock()
    }

    public func resetWindowKV() {
        let byteLen = config.slidingWindow * windowRowBytes
        for storage in windows {
            memset(storage.pointer, 0, byteLen)
        }
        lock.lock()
        lastCommittedPos = nil
        pendingMainHiddens.removeAll(keepingCapacity: false)
        lock.unlock()
    }

    /// Buffers newly committed backbone `main_hidden` rows (`[targetCount * dim]`
    /// BF16 per position) produced by prefill, extend, `K = 1` decode, or
    /// `K`-row verify. Kept bounded to the most recent `slidingWindow` entries
    /// and ingested inside the next single-CB `draft(...)` call with zero extra
    /// command buffers.
    public func recordCommittedMainHiddens(
        startPosition: Int, mainHiddensBF16: [[UInt16]]
    ) {
        guard !mainHiddensBF16.isEmpty else { return }
        lock.lock()
        for (offset, row) in mainHiddensBF16.enumerated() {
            pendingMainHiddens.append((position: startPosition + offset, mainHiddenBF16: row))
        }
        if pendingMainHiddens.count > config.slidingWindow {
            pendingMainHiddens.removeFirst(pendingMainHiddens.count - config.slidingWindow)
        }
        lock.unlock()
    }

    // MARK: - Prefill Seeding (`start_pos == 0`)

    /// Seeds `DSpark`'s sliding-window packed FP8 KV caches for prefill
    /// positions `startPosition ..< startPosition + mainHiddensBF16.count`
    /// in ONE single Metal command buffer (matching upstream `DSparkBlock.forward`
    /// at `start_pos == 0`, keeping the last `min(count, window_size)` rows at
    /// `pos % window_size`).
    public func seedPrefill(
        mainHiddensBF16: [[UInt16]], startPosition: Int = 0
    ) throws {
        guard !mainHiddensBF16.isEmpty else { return }
        let mainIn = config.draftTargetLayerIDs.count * config.hiddenSize
        let keepCount = Swift.min(mainHiddensBF16.count, config.slidingWindow)
        let dropCount = mainHiddensBF16.count - keepCount
        let keptSlice = Array(mainHiddensBF16.dropFirst(dropCount))
        let firstPos = startPosition + dropCount
        for row in keptSlice where row.count != mainIn {
            throw DeepSeekV41Error.configuration(
                "DSpark seed mainHidden has \(row.count) elements, expected \(mainIn)")
        }

        // Pre-bind `mainNorm` and each stage's `kv_norm` / `wkv` before opening CB.
        _ = try bind(weights.mainNorm)
        for stage in weights.stages {
            _ = try bind(stage.attention.keyValueNorm)
            _ = try bind(stage.attention.keyValue.packed)
            _ = try bind(stage.attention.keyValue.expandedScales)
        }
        _ = try bind(weights.mainProjection.packed)
        _ = try bind(weights.mainProjection.expandedScales)

        let maxBatch = DeepSeekV41NativeChain.maxVerifyRows
        var cursor = 0
        while cursor < keptSlice.count {
            let chunkCount = Swift.min(maxBatch, keptSlice.count - cursor)
            let chunkPos = firstPos + cursor
            copyMainHiddensToScratch(
                Array(keptSlice[cursor..<(cursor + chunkCount)]), mainIn: mainIn)
            guard let cb = runtime.queue.makeCommandBuffer(),
                let enc = cb.makeComputeCommandEncoder()
            else {
                throw NativeMetalRuntimeError.commandBuffer("DSpark seed command buffer unavailable")
            }
            var encoderOpen = true
            defer { if encoderOpen { enc.endEncoding() } }
            try encodeMainKVUpdate(
                enc, count: chunkCount, startPosition: chunkPos)
            enc.endEncoding()
            encoderOpen = false
            try commitAndWait(cb)
            cursor += chunkCount
        }
        purgeWrapped()
        lock.lock()
        lastCommittedPos = startPosition + mainHiddensBF16.count - 1
        counters.seedPasses += 1
        lock.unlock()
    }

    // MARK: - Single-CB Draft (`mtp00 -> mtp01 -> mtp02 -> forward_head`)

    /// Executes one full `DSpark` draft step (`mtp00 -> mtp01 -> mtp02` +
    /// `lm_head` + `block_size` sequential GPU Markov steps + `confidence_head`)
    /// inside ONE single Metal command buffer (`1` CB, `1` host wait).
    ///
    /// - Parameters:
    ///   - inputTokenID: the verified pending token (`t_{p+1}`) emitted by the
    ///     backbone at position `p`.
    ///   - committedMainHiddens: newly committed `(position, mainHiddenBF16)`
    ///     pairs up through `p`. When `nil`, drains the entries recorded by
    ///     ``recordCommittedMainHiddens(startPosition:mainHiddensBF16:)``.
    ///   - returnLogits: if `true`, copies out `[blockSize][vocab]` post-Markov
    ///     float32 logits for verification tests.
    public func draft(
        inputTokenID: Int,
        committedMainHiddens: [(position: Int, mainHiddenBF16: [UInt16])]? = nil,
        returnLogits: Bool = false
    ) throws -> DraftResult {
        guard inputTokenID >= 0, inputTokenID < config.vocabularySize else {
            throw DeepSeekV41Error.configuration("DSpark input token \(inputTokenID) out of range")
        }
        // Snapshot window KV AND `pendingMainHiddens` BEFORE draining so any
        // error (validation, embedding read, full-bank, Metal CB, or status)
        // restores both window KV and all buffered committed hidden states.
        let backupSnapshot = snapshotWindowKV()
        do {
            let committed: [(position: Int, mainHiddenBF16: [UInt16])]
            if let explicit = committedMainHiddens {
                committed = explicit
            } else {
                lock.lock()
                committed = pendingMainHiddens
                pendingMainHiddens.removeAll(keepingCapacity: true)
                lock.unlock()
            }
            guard !committed.isEmpty else {
                throw DeepSeekV41Error.configuration(
                    "DSpark draft requires at least one committed mainHidden")
            }
            // Keep at most `slidingWindow` most recent committed positions.
            let activeCommitted =
                committed.count > config.slidingWindow
                ? Array(committed.suffix(config.slidingWindow)) : committed
            let startPos = activeCommitted.last!.position
            let d = config.hiddenSize
            let m = config.hyperConnectionMultiplicity
            let b = blockSize
            let mainIn = config.draftTargetLayerIDs.count * d
            for item in activeCommitted where item.mainHiddenBF16.count != mainIn {
                throw DeepSeekV41Error.configuration(
                    "DSpark committed mainHidden at pos \(item.position) has "
                        + "\(item.mainHiddenBF16.count) elements, expected \(mainIn)")
            }

            func seedContiguousRuns(
                _ slice: ArraySlice<(position: Int, mainHiddenBF16: [UInt16])>
            ) throws {
                var idx = slice.startIndex
                while idx < slice.endIndex {
                    let runStart = idx
                    var runEnd = slice.index(after: idx)
                    while runEnd < slice.endIndex
                        && slice[slice.index(before: runEnd)].position + 1
                            == slice[runEnd].position
                    {
                        runEnd = slice.index(after: runEnd)
                    }
                    try seedPrefill(
                        mainHiddensBF16: slice[runStart..<runEnd].map(\.mainHiddenBF16),
                        startPosition: slice[runStart].position)
                    idx = runEnd
                }
            }

            // If more than `maxVerifyRows` committed rows accumulated (e.g. after a
            // long SAM streak or prefill), seed each contiguous position run of the
            // prefix into windowKV first so the actual draft step processes the final
            // contiguous `1...maxVerifyRows` rows in ONE single CB!
            let maxCommit = DeepSeekV41NativeChain.maxVerifyRows
            let tailCommitted: [(position: Int, mainHiddenBF16: [UInt16])]
            if activeCommitted.count > maxCommit {
                let prefixCount = activeCommitted.count - maxCommit
                try seedContiguousRuns(activeCommitted.prefix(prefixCount))
                tailCommitted = Array(activeCommitted.suffix(maxCommit))
            } else {
                tailCommitted = activeCommitted
            }
            // Verify tail positions are strictly contiguous (otherwise seed prefix runs).
            var contiguousStart = tailCommitted.count - 1
            while contiguousStart > 0
                && tailCommitted[contiguousStart - 1].position + 1
                    == tailCommitted[contiguousStart].position
            {
                contiguousStart -= 1
            }
            if contiguousStart > 0 {
                try seedContiguousRuns(tailCommitted.prefix(contiguousStart))
            }
            let cbCommitted = Array(tailCommitted[contiguousStart...])

            let started = MonotonicClock.now()

            // 1. Acquire full-bank leases for all draft stages (`mtp00..02`).
            var fullBanks = [DeepSeekV41NativeFullBank]()
            fullBanks.reserveCapacity(weights.stages.count)
            defer { for bank in fullBanks { bank.release() } }
            for (stageIdx, stage) in weights.stages.enumerated() {
                guard let nativeSource = stage.experts as? DeepSeekV41NativeExpertSource,
                    let bank = try nativeSource.nativeFullBank(wrap: routed.nativeWrap),
                    routed.supportsFullBank(bank)
                else {
                    throw DeepSeekV41Error.experts(
                        "DSpark stage \(stageIdx) does not expose a supported full-bank expert slab")
                }
                fullBanks.append(bank)
            }

            // 2. Host prep: fill `streams[0]` with `[embed(inputTokenID), noise, ..., noise]`,
            //    identity `feedForwardPre`, `mainHidden`, `outputIDs[0]`, and zero status flags.
            let inputEmbed = try weights.embeddingRowBF16(inputTokenID)
            guard inputEmbed.count == d else {
                throw DeepSeekV41Error.configuration("DSpark embedding row width mismatch")
            }
            let rowBytes = d * 2
            let stream0Base = scratch.streams[0].contents()
            inputEmbed.withUnsafeBytes { inRaw in
                weights.noiseEmbeddingBF16.withUnsafeBytes { noiseRaw in
                    for r in 0..<b {
                        let src = (r == 0) ? inRaw.baseAddress! : noiseRaw.baseAddress!
                        for copyIdx in 0..<m {
                            (stream0Base + (r * m + copyIdx) * rowBytes).copyMemory(
                                from: src, byteCount: rowBytes)
                        }
                    }
                }
            }
            let identity = scratch.feedForwardPre.contents().bindMemory(
                to: Float.self, capacity: b * m)
            for r in 0..<b {
                for copyIdx in 0..<m {
                    identity[r * m + copyIdx] = copyIdx == 0 ? 1 : 0
                }
            }
            copyMainHiddensToScratch(cbCommitted.map(\.mainHiddenBF16), mainIn: mainIn)

            let outIDPtr = scratch.outputIDs.contents().bindMemory(to: UInt32.self, capacity: b + 1)
            outIDPtr[0] = UInt32(inputTokenID)
            let routerStatusPtr = scratch.routerStatus.contents().bindMemory(
                to: UInt32.self, capacity: b)
            for r in 0..<b { routerStatusPtr[r] = 0 }
            scratch.dsparkStatus.contents().storeBytes(of: UInt32(0), as: UInt32.self)

            // Pre-bind head / Markov / confidence weights before opening the single CB.
            let boundHead = try bind(weights.pinnedHead)
            let boundMarkovEmbed = try bind(weights.markovEmbed)
            let boundMarkovHead = try bind(weights.markovHead)
            let boundConfidence = try bind(weights.confidenceProj)
            _ = try bind(weights.mainNorm)
            _ = try bind(weights.finalNorm)
            for stage in weights.stages {
                if stage.attention.outputDownSource == nil,
                    let explicit = stage.attention.outputDown,
                    !isBound(explicit)
                {
                    _ = try bind(explicit)
                }
            }

            // 3. Encode ENTIRE DSpark pass in ONE single Metal command buffer!
            guard let cb = runtime.queue.makeCommandBuffer(),
                let enc = cb.makeComputeCommandEncoder()
            else {
                throw NativeMetalRuntimeError.commandBuffer("DSpark draft command buffer unavailable")
            }
            var encoderOpen = true
            defer { if encoderOpen { enc.endEncoding() } }

            // 3a. `main_x = main_norm(main_proj(act_quant(main_hidden)))` + per-stage `main_kv` update.
            try encodeMainKVUpdate(
                enc, count: cbCommitted.count, startPosition: cbCommitted[0].position)

            // 3b. Run all `L` `DSparkBlock` stages (`mtp00 -> mtp01 -> mtp02`).
            var streamSlot = 0
            let experts = config.draftRoutedExpertCount
            let perToken = config.draftExpertsPerToken
            let draftStartPos = startPos + 1
            let validWindow = Swift.min(config.slidingWindow, startPos + 1)
            let hd = config.attentionHeadDimension
            let heads = config.numberOfAttentionHeads
            let useMatrixMLA = matrixMLAEnabled && runtime.device.supportsFamily(.apple7)
            let matrixNSG = useMatrixMLA
                ? DeepSeekV41NativeChainKernels.matrixMLASimdgroups(headDimension: hd) : nil

            var flatIndices = [Int32]()
            flatIndices.reserveCapacity(validWindow + b)
            for idx in 0..<validWindow { flatIndices.append(Int32(idx)) }
            for idx in 0..<b { flatIndices.append(Int32(config.slidingWindow + idx)) }

            for (stageIdx, stage) in weights.stages.enumerated() {
                let hyper = stage.hyper
                var current = streamSlot

                try encodeMixes(
                    enc, stream: scratch.streams[current],
                    function: hyper.attentionFunction, scale: hyper.attentionScale,
                    base: hyper.attentionBase, pre: scratch.attentionPre,
                    post: scratch.attentionPost, comb: scratch.attentionComb, rows: b)
                try encodeContract(
                    enc, stream: scratch.streams[current],
                    preMix: scratch.feedForwardPre, weight: hyper.attentionNorm,
                    output: Slot(buffer: scratch.attentionInput, offset: 0), rows: b)
                try encodeDSparkAttention(
                    enc, stageIndex: stageIdx, weights: stage.attention,
                    draftStartPosition: draftStartPos, flatIndices: flatIndices,
                    heads: heads, headDimension: hd, matrixNSG: matrixNSG)
                try encodeExpand(
                    enc, branch: scratch.attended, residual: scratch.streams[current],
                    post: scratch.attentionPost, comb: scratch.attentionComb,
                    output: scratch.streams[1 - current], rows: b)
                current = 1 - current

                try encodeMixes(
                    enc, stream: scratch.streams[current],
                    function: hyper.feedForwardFunction, scale: hyper.feedForwardScale,
                    base: hyper.feedForwardBase, pre: scratch.feedForwardPre,
                    post: scratch.feedForwardPost, comb: scratch.feedForwardComb, rows: b)
                try encodeContract(
                    enc, stream: scratch.streams[current],
                    preMix: scratch.attentionPre, weight: hyper.feedForwardNorm,
                    output: Slot(buffer: routedInput, offset: 0), rows: b)

                // Router logits + scores + GPU Top-K (`128` experts, `top-3`).
                try encodeMatvecF32(
                    enc, input: Slot(buffer: routedInput, offset: 0), inputType: "bfloat",
                    weight: stage.gateWeight,
                    output: Slot(buffer: scratch.routerLogits, offset: 0), rows: b)
                let bias = try bind(stage.gateBias)
                let biasType = try Self.metalType(stage.gateBias)
                if b == 1 {
                    try dispatch(
                        enc, runtime,
                        DeepSeekV41NativeChainKernels.routerName(biasType),
                        [
                            .buffer(scratch.routerLogits, 0), .buffer(bias.buffer, bias.offset),
                            .buffer(scratch.routerScores, 0), .buffer(scratch.routerRanked, 0),
                            .uint(UInt32(experts)), .float(DeepSeekV41Router.softplusThreshold),
                        ], threads: (experts, 1, 1), group: Swift.min(256, experts))
                    try dispatch(
                        enc, runtime, "v41c_router_topk_select",
                        [
                            .buffer(scratch.routerScores, 0), .buffer(scratch.routerRanked, 0),
                            .buffer(scratch.selectedExperts, 0),
                            .buffer(scratch.selectedWeights, 0),
                            .buffer(scratch.routerStatus, 0),
                            .uint(UInt32(experts)), .uint(UInt32(perToken)),
                            .uint((config.normalizedTopK && perToken > 1) ? 1 : 0),
                            .float(config.routingScale),
                            .float(DeepSeekV41Router.normalizationEpsilon),
                        ], threads: (1, 1, 1), group: 32, threadgroups: true)
                } else {
                    try dispatch(
                        enc, verifyRuntime,
                        DeepSeekV41NativeChainKernels.verifyRouterScoresName(biasType),
                        [
                            .buffer(scratch.routerLogits, 0), .buffer(bias.buffer, bias.offset),
                            .buffer(scratch.routerScores, 0), .buffer(scratch.routerRanked, 0),
                            .uint(UInt32(experts)), .float(DeepSeekV41Router.softplusThreshold),
                        ], threads: (experts, b, 1), group: Swift.min(256, experts))
                    try dispatch(
                        enc, verifyRuntime,
                        DeepSeekV41NativeChainKernels.verifyRouterTopKName,
                        [
                            .buffer(scratch.routerScores, 0), .buffer(scratch.routerRanked, 0),
                            .buffer(scratch.selectedExperts, 0),
                            .buffer(scratch.selectedWeights, 0),
                            .buffer(scratch.routerStatus, 0),
                            .uint(UInt32(experts)), .uint(UInt32(perToken)),
                            .uint((config.normalizedTopK && perToken > 1) ? 1 : 0),
                            .float(config.routingScale),
                            .float(DeepSeekV41Router.normalizationEpsilon),
                        ], threads: (b, 1, 1), group: 32, threadgroups: true)
                }

                // Shared expert + GPU-indirect 128-expert top-3 MXFP4 MoE + combine + expand.
                try encodeShared(enc, weights: stage, input: routedInput, batch: b)
                if b == 1 {
                    try routed.encodeIndirectChainRouted(
                        on: enc, bank: fullBanks[stageIdx],
                        selectedExperts: scratch.selectedExperts,
                        selectedWeights: scratch.selectedWeights,
                        slots: perToken, swiGLULimit: config.swiGLULimit, isConcurrent: false)
                } else {
                    try routed.encodeIndirectChainRoutedMultiRow(
                        on: enc, bank: fullBanks[stageIdx],
                        selectedExperts: scratch.selectedExperts,
                        selectedWeights: scratch.selectedWeights,
                        rows: b, slotsPerRow: perToken, swiGLULimit: config.swiGLULimit,
                        isConcurrent: false)
                }
                try dispatch(
                    enc, runtime, "v41c_moe_combine",
                    [
                        .buffer(routedOutput, 0), .buffer(scratch.sharedOut, 0),
                        .buffer(scratch.moeOut, 0), .uint(UInt32(b * d)),
                    ], threads: (b * d, 1, 1), group: Swift.min(256, b * d))
                try encodeExpand(
                    enc, branch: scratch.moeOut, residual: scratch.streams[current],
                    post: scratch.feedForwardPost, comb: scratch.feedForwardComb,
                    output: scratch.streams[1 - current], rows: b)
                streamSlot = 1 - current
            }

            // 3c. `DSparkBlock.forward_head`:
            //     `x = hc_pre(h, pre_mix)` (saved pre-norm for `confidence_head`)
            //     `logits = head(norm(x))` (`pinnedHead` read ONCE across all `B` rows!)
            try dispatch(
                enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.hcPreName,
                [
                    .buffer(scratch.streams[streamSlot], 0),
                    .buffer(scratch.feedForwardPre, 0),
                    .buffer(scratch.collapsed, 0),
                    .uint(UInt32(d)), .uint(UInt32(m)),
                ], threads: (d, b, 1), group: Swift.min(256, d))
            try encodeRMSNorm(
                enc, input: Slot(buffer: scratch.collapsed, offset: 0), inputType: "bfloat",
                weight: weights.finalNorm,
                output: Slot(buffer: scratch.normalized, offset: 0),
                count: d, epsilon: config.rmsNormEpsilon, rows: b)

            let vocab = config.vocabularySize
            let rank = config.draftMarkovRank
            let headType = try Self.metalType(weights.pinnedHead)
            if b == 1 {
                try dispatch(
                    enc, runtime,
                    DeepSeekV41NativeChainKernels.matvecName("bfloat", headType),
                    [
                        .buffer(scratch.normalized, 0),
                        .buffer(boundHead.buffer, boundHead.offset),
                        .ints([Int32(vocab), Int32(d)]),
                        .buffer(scratch.headLogits, 0),
                    ], threads: (128, (vocab + 7) / 8, 1), group: 128)
            } else {
                try dispatch(
                    enc, verifyRuntime,
                    DeepSeekV41NativeChainKernels.verifyMatvecName("bfloat", headType, rows: b),
                    [
                        .buffer(scratch.normalized, 0),
                        .buffer(boundHead.buffer, boundHead.offset),
                        .ints([Int32(vocab), Int32(d)]),
                        .buffer(scratch.headLogits, 0),
                    ], threads: (128, (vocab + 7) / 8, 1), group: 128)
            }

            // 3d. Sequential GPU-resident `markov_head` + greedy argmax (`for i in 0..<B`).
            let argmaxTGs = Swift.min(
                DeepSeekV41NativeChain.argmaxMaxThreadgroups, Swift.max(1, (vocab + 255) / 256))
            for stepIdx in 0..<b {
                try dispatch(
                    enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.markovEmbedGatherName,
                    [
                        .buffer(scratch.outputIDs, 0),
                        .buffer(boundMarkovEmbed.buffer, boundMarkovEmbed.offset),
                        .buffer(scratch.markovEmbeds, 0),
                        .buffer(scratch.dsparkStatus, 0),
                        .uint(UInt32(stepIdx)), .uint(UInt32(rank)), .uint(UInt32(vocab)),
                    ], threads: (rank, 1, 1), group: Swift.min(256, rank))
                try dispatch(
                    enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.markovBiasAddName,
                    [
                        .buffer(scratch.markovEmbeds, 0),
                        .buffer(boundMarkovHead.buffer, boundMarkovHead.offset),
                        .buffer(scratch.headLogits, 0),
                        .uint(UInt32(stepIdx)), .uint(UInt32(vocab)), .uint(UInt32(rank)),
                    ], threads: (128, (vocab + 7) / 8, 1), group: 128)
                try dispatch(
                    enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.argmaxStepStage1Name,
                    [
                        .buffer(scratch.headLogits, 0),
                        .buffer(scratch.argmaxPartialVal, 0),
                        .buffer(scratch.argmaxPartialIdx, 0),
                        .buffer(scratch.argmaxPartialNF, 0),
                        .uint(UInt32(stepIdx)), .uint(UInt32(vocab)), .uint(UInt32(argmaxTGs)),
                    ], threads: (argmaxTGs, 1, 1), group: 256, threadgroups: true)
                try dispatch(
                    enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.argmaxStepStage2Name,
                    [
                        .buffer(scratch.argmaxPartialVal, 0),
                        .buffer(scratch.argmaxPartialIdx, 0),
                        .buffer(scratch.argmaxPartialNF, 0),
                        .buffer(scratch.outputIDs, 0),
                        .buffer(scratch.dsparkStatus, 0),
                        .uint(UInt32(stepIdx)), .uint(UInt32(argmaxTGs)),
                    ], threads: (1, 1, 1), group: 256, threadgroups: true)
            }

            // 3e. `DSparkConfidenceHead.forward(collapsed, markov_embeds)`.
            try dispatch(
                enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.confidenceProjName,
                [
                    .buffer(scratch.collapsed, 0),
                    .buffer(scratch.markovEmbeds, 0),
                    .buffer(boundConfidence.buffer, boundConfidence.offset),
                    .buffer(scratch.confidence, 0),
                    .uint(UInt32(d)), .uint(UInt32(rank)),
                ], threads: (1, b, 1), group: 256, threadgroups: true)

            enc.endEncoding()
            encoderOpen = false
            try commitAndWait(cb)

            // 4. Validate status flags (fail closed on non-finite or out-of-range).
            for r in 0..<b {
                let st = routerStatusPtr[r]
                if (st & 1) != 0 {
                    throw DeepSeekV41Error.experts("DSpark router: produced a non-finite score")
                }
                if (st & 2) != 0 {
                    throw DeepSeekV41Error.experts("DSpark router: selected scores cannot be normalized")
                }
            }
            let dStatus = scratch.dsparkStatus.contents().load(as: UInt32.self)
            if (dStatus & 4) != 0 {
                throw DeepSeekV41Error.configuration("DSpark Markov head received out-of-range token ID")
            }
            if (dStatus & 8) != 0 {
                throw DeepSeekV41Error.configuration("DSpark produced a non-finite draft logit")
            }

            let outIDs = (0..<(b + 1)).map { Int(outIDPtr[$0]) }
            let confPtr = scratch.confidence.contents().bindMemory(to: Float.self, capacity: b)
            let conf = (0..<b).map { confPtr[$0] }
            let logitsOut: [[Float]]?
            if returnLogits {
                let lPtr = scratch.headLogits.contents().bindMemory(
                    to: Float.self, capacity: b * vocab)
                logitsOut = (0..<b).map { r in
                    Array(UnsafeBufferPointer(start: lPtr + r * vocab, count: vocab))
                }
            } else {
                logitsOut = nil
            }
            purgeWrapped()

            let elapsed = MonotonicClock.seconds(since: started)
            lock.lock()
            lastCommittedPos = startPos
            counters.draftPasses += 1
            counters.draftTokensProposed += b
            counters.draftSeconds += elapsed
            lock.unlock()

            return DraftResult(
                outputIDs: outIDs,
                drafts: Array(outIDs.dropFirst()),
                confidence: conf,
                logits: logitsOut)
        } catch {
            restoreWindowKV(backupSnapshot)
            throw error
        }
    }

    // MARK: - Sub-encoders

    private func copyMainHiddensToScratch(_ rows: [[UInt16]], mainIn: Int) {
        let dst = scratch.mainHidden.contents().bindMemory(
            to: UInt16.self, capacity: rows.count * mainIn)
        for (idx, row) in rows.enumerated() {
            row.withUnsafeBufferPointer { src in
                (dst + idx * mainIn).update(from: src.baseAddress!, count: mainIn)
            }
        }
    }

    /// Computes `main_x = main_norm(main_proj(act_quant(main_hidden)))` once
    /// and updates `windowKV[stage]` at `(startPosition + c) % windowSize` for
    /// all `c in 0..<count` across every draft stage.
    private func encodeMainKVUpdate(
        _ enc: MTLComputeCommandEncoder, count: Int, startPosition: Int
    ) throws {
        let d = config.hiddenSize
        let hd = config.attentionHeadDimension
        let mainIn = config.draftTargetLayerIDs.count * d

        try encodeActQuant(
            enc, input: Slot(buffer: scratch.mainHidden, offset: 0),
            output: Slot(buffer: scratch.mainHiddenRounded, offset: 0),
            count: count * mainIn)
        try encodeBlockFP8(
            enc, weights.mainProjection,
            input: Slot(buffer: scratch.mainHiddenRounded, offset: 0),
            output: Slot(buffer: scratch.mainProjOut, offset: 0),
            batch: count)
        try encodeRMSNorm(
            enc, input: Slot(buffer: scratch.mainProjOut, offset: 0), inputType: "bfloat",
            weight: weights.mainNorm,
            output: Slot(buffer: scratch.mainX, offset: 0),
            count: d, epsilon: config.rmsNormEpsilon, rows: count)
        try encodeActQuant(
            enc, input: Slot(buffer: scratch.mainX, offset: 0),
            output: Slot(buffer: scratch.mainXRounded, offset: 0),
            count: count * d)

        for (stageIdx, stage) in weights.stages.enumerated() {
            let attn = stage.attention
            try encodeBlockFP8(
                enc, attn.keyValue,
                input: Slot(buffer: scratch.mainXRounded, offset: 0),
                output: Slot(buffer: scratch.mainKVRaw, offset: 0),
                batch: count)
            try encodeRMSNorm(
                enc, input: Slot(buffer: scratch.mainKVRaw, offset: 0), inputType: "bfloat",
                weight: attn.keyValueNorm,
                output: Slot(buffer: scratch.mainKVNormed, offset: 0),
                count: hd, epsilon: config.rmsNormEpsilon, rows: count)
            try encodeRoPE(
                enc, Slot(buffer: scratch.mainKVNormed, offset: 0),
                rows: count, vectors: 1, width: hd, startPosition: startPosition)
            let winBuf = windows[stageIdx].buffer
            for c in 0..<count {
                try encodePackWindowRow(
                    enc, input: Slot(buffer: scratch.mainKVNormed, offset: c * hd * 2),
                    output: Slot(buffer: winBuf, offset: 0),
                    row: (startPosition + c) % config.slidingWindow, headDimension: hd)
            }
        }
    }

    private func encodeDSparkAttention(
        _ enc: MTLComputeCommandEncoder,
        stageIndex: Int,
        weights w: DeepSeekV41AttentionWeights,
        draftStartPosition: Int,
        flatIndices: [Int32],
        heads: Int,
        headDimension hd: Int,
        matrixNSG: Int?
    ) throws {
        let b = blockSize
        let d = config.hiddenSize
        let qRank = config.queryLowRank
        let win = config.slidingWindow
        let scale = Float(1.0 / Foundation.sqrt(Double(hd)))

        // 1. Draft Q and draft KV projections across all `B` rows.
        try encodeActQuant(
            enc, input: Slot(buffer: scratch.attentionInput, offset: 0),
            output: Slot(buffer: scratch.rounded, offset: 0), count: b * d)
        try encodeBlockFP8Pair(
            enc, w.queryDown, w.keyValue,
            input: Slot(buffer: scratch.rounded, offset: 0),
            firstOutput: Slot(buffer: scratch.queryRaw, offset: 0),
            secondOutput: Slot(buffer: scratch.draftKVRaw, offset: 0),
            batch: b)
        try encodeRMSNorm(
            enc, input: Slot(buffer: scratch.queryRaw, offset: 0), inputType: "bfloat",
            weight: w.queryNorm, output: Slot(buffer: scratch.queryLatent, offset: 0),
            count: qRank, epsilon: config.rmsNormEpsilon, rows: b)
        try encodeActQuant(
            enc, input: Slot(buffer: scratch.queryLatent, offset: 0),
            output: Slot(buffer: scratch.queryRounded, offset: 0), count: b * qRank)
        try encodeBlockFP8(
            enc, w.queryUp, input: Slot(buffer: scratch.queryRounded, offset: 0),
            output: Slot(buffer: scratch.queries, offset: 0), batch: b)
        try encodeRoPE(
            enc, Slot(buffer: scratch.queries, offset: 0),
            rows: b, vectors: heads, width: hd, startPosition: draftStartPosition)

        try encodeRMSNorm(
            enc, input: Slot(buffer: scratch.draftKVRaw, offset: 0), inputType: "bfloat",
            weight: w.keyValueNorm, output: Slot(buffer: scratch.draftKVNormed, offset: 0),
            count: hd, epsilon: config.rmsNormEpsilon, rows: b)
        try encodeRoPE(
            enc, Slot(buffer: scratch.draftKVNormed, offset: 0),
            rows: b, vectors: 1, width: hd, startPosition: draftStartPosition)
        try encodeActQuant(
            enc, input: Slot(buffer: scratch.draftKVNormed, offset: 0),
            output: Slot(buffer: scratch.draftKVRounded, offset: 0), count: b * hd)

        // 2. Assemble shared KV table ONCE: `[window_kv_cache[0..<win], draft_kv[0..<B]]`.
        try encodeUnpackWindow(
            enc, input: Slot(buffer: windows[stageIndex].buffer, offset: 0),
            output: Slot(buffer: scratch.keysAndValues, offset: 0),
            rows: win, headDimension: hd)
        try dispatch(
            enc, dsparkRuntime, DeepSeekV41NativeDSparkKernels.copyBF16Name,
            [
                .buffer(scratch.draftKVRounded, 0),
                .buffer(scratch.keysAndValues, win * hd * 2),
                .uint(UInt32(b * hd)),
            ], threads: (b * hd, 1, 1), group: Swift.min(256, b * hd))

        // 3. Bidirectional attention for each of the `B` draft queries.
        let sinks = try Self.hostFloats(w.sink)
        var offsets: [Int32] = [0]
        if matrixNSG == nil {
            var pos = 0
            while pos < flatIndices.count {
                pos = Swift.min(flatIndices.count, pos + DeepSeekV41SparseAttention.tileWidth)
                offsets.append(Int32(pos))
            }
        }
        for r in 0..<b {
            let qOffset = r * heads * hd * 2
            let outOffset = r * heads * hd * 4
            if let nsg = matrixNSG {
                let name = DeepSeekV41NativeChainKernels.matrixMLAName(
                    input: "bfloat", headBlocks: 1, headDimension: hd, simdgroups: nsg)
                try dispatch(
                    enc, runtime, name,
                    [
                        .buffer(scratch.queries, qOffset),
                        .buffer(scratch.keysAndValues, 0),
                        .floats(sinks),
                        .ints(flatIndices),
                        .buffer(scratch.attentionOut, outOffset),
                        .buffer(scratch.dummySplitML, 0),
                        .uint(UInt32(heads)),
                        .uint(UInt32(flatIndices.count)),
                        .uint(1),
                        .float(scale),
                    ],
                    threads: (1, (heads + 7) / 8, 1),
                    group: nsg * 32,
                    threadgroups: true)
            } else {
                let shape = DeepSeekV41NativeChainKernels.sparseShape(dimension: hd)
                try dispatch(
                    enc, runtime, DeepSeekV41NativeChainKernels.sparseName(shape.group, shape.slots),
                    [
                        .buffer(scratch.queries, qOffset),
                        .ints([Int32(heads), Int32(hd)]),
                        .buffer(scratch.keysAndValues, 0),
                        .floats(sinks),
                        .ints(flatIndices),
                        .ints(offsets),
                        .int(Int32(offsets.count - 1)),
                        .float(scale),
                        .buffer(scratch.attentionOut, outOffset),
                    ], threads: (shape.group, heads, 1), group: shape.group)
            }
        }

        // 4. Cast F32 -> BF16, inverse RoPE, grouped `wo_a`, and `wo_b`.
        let countPerToken = heads * hd
        let totalCount = b * countPerToken
        try dispatch(
            enc, runtime, "v41c_cast_f32_bf16",
            [
                .buffer(scratch.attentionOut, 0), .buffer(scratch.attentionBF16, 0),
                .uint(UInt32(totalCount)),
            ], threads: (totalCount, 1, 1), group: 256)
        try encodeRoPE(
            enc, Slot(buffer: scratch.attentionBF16, offset: 0),
            rows: b, vectors: heads, width: hd, startPosition: draftStartPosition, inverse: true)
        try encodeActQuant(
            enc, input: Slot(buffer: scratch.attentionBF16, offset: 0),
            output: Slot(buffer: scratch.groupedRounded, offset: 0), count: totalCount)

        let groups = config.outputGroups
        let outRows: Int
        if let source = w.outputDownSource {
            outRows = w.outputDown?.shape[0] ?? (groups * config.outputLowRank)
            let columns = source.inFeatures
            let codes = try bind(source.packed)
            let scales = try bind(source.expandedScales)
            if b == 1 {
                try dispatch(
                    enc, runtime, DeepSeekV41NativeChainKernels.groupedBlockFP8Name,
                    [
                        .buffer(scratch.groupedRounded, 0),
                        .ints([1, Int32(groups), Int32(columns)]),
                        .buffer(codes.buffer, codes.offset),
                        .buffer(scales.buffer, scales.offset),
                        .ints([Int32(outRows), Int32(columns)]),
                        .int(Int32(outRows / groups)),
                        .buffer(scratch.latent, 0),
                    ], threads: (128, (outRows + 7) / 8, 1), group: 128)
            } else {
                try dispatch(
                    enc, verifyRuntime,
                    DeepSeekV41NativeChainKernels.verifyGroupedBlockFP8Name(rows: b),
                    [
                        .buffer(scratch.groupedRounded, 0),
                        .ints([Int32(b), Int32(groups), Int32(columns)]),
                        .buffer(codes.buffer, codes.offset),
                        .buffer(scales.buffer, scales.offset),
                        .ints([Int32(outRows), Int32(columns)]),
                        .int(Int32(outRows / groups)),
                        .buffer(scratch.latent, 0),
                    ], threads: (128, (outRows + 7) / 8, 1), group: 128)
            }
        } else {
            guard let explicit = w.outputDown, explicit.shape.count == 2 else {
                throw DeepSeekV41Error.configuration(
                    "DSpark stage \(stageIndex) lacks both outputDown and outputDownSource")
            }
            outRows = explicit.shape[0]
            let outputDown = try bind(explicit)
            try dispatch(
                enc, runtime,
                DeepSeekV41NativeChainKernels.groupedName(try Self.metalType(explicit)),
                [
                    .buffer(scratch.groupedRounded, 0),
                    .ints([Int32(b), Int32(groups), Int32(countPerToken / groups)]),
                    .buffer(outputDown.buffer, outputDown.offset),
                    .ints([Int32(explicit.shape[0]), Int32(explicit.shape[1])]),
                    .int(Int32(outRows / groups)),
                    .buffer(scratch.latent, 0),
                ], threads: (128, (outRows + 7) / 8, b), group: 128)
        }
        try encodeActQuant(
            enc, input: Slot(buffer: scratch.latent, offset: 0),
            output: Slot(buffer: scratch.latentRounded, offset: 0), count: b * outRows)
        try encodeBlockFP8(
            enc, w.outputUp, input: Slot(buffer: scratch.latentRounded, offset: 0),
            output: Slot(buffer: scratch.attended, offset: 0), batch: b)
    }

    private func encodeShared(
        _ enc: MTLComputeCommandEncoder, weights: DeepSeekV41BlockWeights,
        input: MTLBuffer, batch b: Int
    ) throws {
        let d = config.hiddenSize
        try encodeActQuant(
            enc, input: Slot(buffer: input, offset: 0),
            output: Slot(buffer: scratch.feedForwardRounded, offset: 0), count: b * d)
        try encodeBlockFP8Pair(
            enc, weights.sharedGate, weights.sharedUp,
            input: Slot(buffer: scratch.feedForwardRounded, offset: 0),
            firstOutput: Slot(buffer: scratch.sharedGate, offset: 0),
            secondOutput: Slot(buffer: scratch.sharedUp, offset: 0),
            batch: b)
        let width = weights.sharedGate.outFeatures
        try dispatch(
            enc, runtime, DeepSeekV41NativeChainKernels.swiGLUName,
            [
                .buffer(scratch.sharedGate, 0), .ints([Int32(b), Int32(width)]),
                .buffer(scratch.sharedUp, 0), .floats([1]),
                .float(config.swiGLULimit), .buffer(scratch.sharedActivation, 0),
            ], threads: (128, (b * (width / 32) + 3) / 4, 1), group: 128)
        try encodeBlockFP8(
            enc, weights.sharedDown, input: Slot(buffer: scratch.sharedActivation, offset: 0),
            output: Slot(buffer: scratch.sharedOut, offset: 0), batch: b)
    }

    // MARK: - Primitive dispatch helpers

    private func encodeBlockFP8(
        _ enc: MTLComputeCommandEncoder, _ weights: BlockFP8Weights,
        input: Slot, output: Slot, batch: Int
    ) throws {
        let packed = try bind(weights.packed)
        let scales = try bind(weights.expandedScales)
        if batch == 1 {
            try blockFP8.encode(
                enc, rows: weights.outFeatures, columns: weights.inFeatures,
                packed: packed.buffer, packedOffset: packed.offset,
                scales: scales.buffer, scaleOffset: scales.offset,
                scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
                inputElement: .bfloat16, output: output.buffer, outputOffset: output.offset,
                outputElement: .bfloat16)
        } else {
            try verifyBlockFP8.encodeMultiRow(
                enc, rows: weights.outFeatures, columns: weights.inFeatures, batch: batch,
                packed: packed.buffer, packedOffset: packed.offset,
                scales: scales.buffer, scaleOffset: scales.offset,
                scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
                inputElement: .bfloat16, output: output.buffer, outputOffset: output.offset,
                outputElement: .bfloat16)
        }
    }

    private func encodeBlockFP8Pair(
        _ enc: MTLComputeCommandEncoder, _ first: BlockFP8Weights, _ second: BlockFP8Weights,
        input: Slot, firstOutput: Slot, secondOutput: Slot, batch: Int
    ) throws {
        func paired(_ w: BlockFP8Weights, _ out: Slot) throws -> DeepSeekV41NativeBlockFP8.PairedWeight {
            let p = try bind(w.packed)
            let s = try bind(w.expandedScales)
            return DeepSeekV41NativeBlockFP8.PairedWeight(
                rows: w.outFeatures, packed: p.buffer, packedOffset: p.offset,
                scales: s.buffer, scaleOffset: s.offset,
                output: out.buffer, outputOffset: out.offset)
        }
        if batch == 1 {
            try blockFP8.encodePair(
                enc, columns: first.inFeatures,
                first: try paired(first, firstOutput), second: try paired(second, secondOutput),
                scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
                inputElement: .bfloat16, outputElement: .bfloat16)
        } else {
            try verifyBlockFP8.encodePairMultiRow(
                enc, columns: first.inFeatures, batch: batch,
                first: try paired(first, firstOutput), second: try paired(second, secondOutput),
                scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
                inputElement: .bfloat16, outputElement: .bfloat16)
        }
    }

    private func encodeMatvecF32(
        _ enc: MTLComputeCommandEncoder, input: Slot, inputType: String,
        weight: MLXArray, output: Slot, rows batch: Int
    ) throws {
        let bound = try bind(weight)
        let outRows = weight.shape[0]
        let wType = try Self.metalType(weight)
        if batch == 1 {
            try dispatch(
                enc, runtime, DeepSeekV41NativeChainKernels.matvecName(inputType, wType),
                [
                    .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                    .ints([Int32(outRows), Int32(weight.shape[1])]),
                    .buffer(output.buffer, output.offset),
                ], threads: (128, (outRows + 7) / 8, 1), group: 128)
        } else {
            try dispatch(
                enc, verifyRuntime,
                DeepSeekV41NativeChainKernels.verifyMatvecName(inputType, wType, rows: batch),
                [
                    .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                    .ints([Int32(outRows), Int32(weight.shape[1])]),
                    .buffer(output.buffer, output.offset),
                ], threads: (128, (outRows + 7) / 8, 1), group: 128)
        }
    }

    private func encodeMixes(
        _ enc: MTLComputeCommandEncoder, stream: MTLBuffer,
        function: MLXArray, scale: MLXArray, base: MLXArray,
        pre: MTLBuffer, post: MTLBuffer, comb: MTLBuffer, rows: Int
    ) throws {
        let m = hyperGeometry.multiplicity
        let mixed = m * (m + 2)
        let fn = try bind(function)
        try dispatch(
            enc, runtime, DeepSeekV41NativeChainKernels.projectName(try Self.metalType(function)),
            [
                .buffer(stream, 0), .buffer(fn.buffer, fn.offset),
                .ints([Int32(function.shape[0]), Int32(function.shape[1])]),
                .float(hyperGeometry.normEpsilon), .buffer(scratch.projected, 0),
            ], threads: (256, mixed, rows), group: 256)
        let boundScale = try bind(scale)
        let boundBase = try bind(base)
        try dispatch(
            enc, runtime,
            DeepSeekV41NativeChainKernels.sinkhornName(
                try Self.metalType(scale), try Self.metalType(base), m),
            [
                .buffer(scratch.projected, 0),
                .buffer(boundScale.buffer, boundScale.offset),
                .buffer(boundBase.buffer, boundBase.offset),
                .float(hyperGeometry.epsilon),
                .int(Int32(hyperGeometry.sinkhornIterations)),
                .buffer(pre, 0), .buffer(post, 0), .buffer(comb, 0),
            ], threads: (32, rows, 1), group: 32)
    }

    private func encodeContract(
        _ enc: MTLComputeCommandEncoder, stream: MTLBuffer, preMix: MTLBuffer,
        weight: MLXArray, output: Slot, rows: Int
    ) throws {
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let bound = try bind(weight)
        let type = try Self.metalType(weight)
        try dispatch(
            enc, runtime, DeepSeekV41NativeChainKernels.contractName(type, m, d <= 256 * 24),
            [
                .buffer(stream, 0), .ints([Int32(rows), Int32(m), Int32(d)]),
                .buffer(preMix, 0), .buffer(bound.buffer, bound.offset),
                .float(config.rmsNormEpsilon), .buffer(output.buffer, output.offset),
            ], threads: (256, rows, 1), group: 256)
    }

    private func encodeExpand(
        _ enc: MTLComputeCommandEncoder, branch: MTLBuffer, residual: MTLBuffer,
        post: MTLBuffer, comb: MTLBuffer, output: MTLBuffer, rows: Int
    ) throws {
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let group = Swift.min(256, Swift.max(32, ((d + 31) / 32) * 32))
        try dispatch(
            enc, runtime, DeepSeekV41NativeChainKernels.expandName(m),
            [
                .buffer(branch, 0), .ints([Int32(rows), Int32(d)]),
                .buffer(residual, 0), .buffer(post, 0), .buffer(comb, 0),
                .buffer(output, 0),
            ], threads: (((d + group - 1) / group) * group, rows, 1), group: group)
    }

    private func encodeRMSNorm(
        _ enc: MTLComputeCommandEncoder, input: Slot, inputType: String,
        weight: MLXArray, output: Slot, count: Int, epsilon: Float, rows: Int
    ) throws {
        let bound = try bind(weight)
        try dispatch(
            enc, runtime,
            DeepSeekV41NativeChainKernels.rmsNormName(inputType, try Self.metalType(weight)),
            [
                .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                .buffer(output.buffer, output.offset),
                .uint(UInt32(count)), .float(Float(1.0 / Double(count))), .float(epsilon),
            ], threads: (rows, 1, 1),
            group: DeepSeekV41NativeChainKernels.reductionThreads, threadgroups: true)
    }

    private func encodeActQuant(
        _ enc: MTLComputeCommandEncoder, input: Slot, output: Slot, count: Int
    ) throws {
        try dispatch(
            enc, runtime, DeepSeekV41NativeChainKernels.actQuantName("bfloat"),
            [
                .buffer(input.buffer, input.offset),
                .ints([Int32(count)]),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (count / 32 + 3) / 4, 1), group: 128)
    }

    private func encodeRoPE(
        _ enc: MTLComputeCommandEncoder, _ data: Slot, rows: Int,
        vectors: Int, width: Int, startPosition: Int, inverse: Bool = false
    ) throws {
        let half = rotaryTable.dimension / 2
        var cosines = [Float]()
        var sines = [Float]()
        cosines.reserveCapacity(rows * half)
        sines.reserveCapacity(rows * half)
        for r in 0..<rows {
            let pair = try rotaryTable.row(position: startPosition + r)
            cosines.append(contentsOf: pair.cosines)
            if inverse {
                sines.append(contentsOf: pair.sines.map(-))
            } else {
                sines.append(contentsOf: pair.sines)
            }
        }
        let headWidth = width - rotaryTable.dimension
        let work = headWidth + half
        let group = Swift.min(256, Swift.max(32, ((work + 31) / 32) * 32))
        try dispatch(
            enc, runtime, DeepSeekV41NativeChainKernels.ropeName,
            [
                .buffer(data.buffer, data.offset),
                .ints([Int32(rows), Int32(vectors), Int32(width)]),
                .floats(cosines), .ints([Int32(rows), Int32(half)]),
                .floats(sines), .int(Int32(headWidth)),
                .buffer(data.buffer, data.offset),
            ], threads: (((work + group - 1) / group) * group, vectors, rows), group: group)
    }

    private func encodePackWindowRow(
        _ enc: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, headDimension hd: Int
    ) throws {
        let blocks = hd / DeepSeekV41PackedKV.windowBlockSize
        try dispatch(
            enc, runtime, "v41c_pack_window_row",
            [
                .buffer(input.buffer, input.offset),
                .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(hd)),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    private func encodeUnpackWindow(
        _ enc: MTLComputeCommandEncoder, input: Slot, output: Slot, rows: Int, headDimension hd: Int
    ) throws {
        try dispatch(
            enc, runtime, "v41c_unpack_window_fp8_32",
            [
                .buffer(input.buffer, input.offset),
                .buffer(output.buffer, output.offset),
                .uint(UInt32(hd)), .uint(UInt32(rows)),
            ], threads: (hd, rows, 1), group: Swift.min(256, hd))
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder,
        _ targetRuntime: NativeMetalRuntime,
        _ name: String,
        _ arguments: [Argument],
        threads grid: (Int, Int, Int),
        group: Int,
        threadgroups: Bool = false
    ) throws {
        encoder.setComputePipelineState(try targetRuntime.pipeline(name))
        for (index, argument) in arguments.enumerated() {
            switch argument {
            case .buffer(let buffer, let offset):
                encoder.setBuffer(buffer, offset: offset, index: index)
            case .uint(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .int(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .float(var value):
                encoder.setBytes(&value, length: 4, index: index)
            case .ints(let values):
                values.withUnsafeBytes {
                    encoder.setBytes($0.baseAddress!, length: Swift.max(4, $0.count), index: index)
                }
            case .floats(let values):
                values.withUnsafeBytes {
                    encoder.setBytes($0.baseAddress!, length: Swift.max(4, $0.count), index: index)
                }
            }
        }
        let size = MTLSize(width: grid.0, height: grid.1, depth: grid.2)
        let threads = MTLSize(width: group, height: 1, depth: 1)
        if threadgroups {
            encoder.dispatchThreadgroups(size, threadsPerThreadgroup: threads)
        } else {
            encoder.dispatchThreads(size, threadsPerThreadgroup: threads)
        }
    }

    private func commitAndWait(_ cb: MTLCommandBuffer) throws {
        let done = DispatchSemaphore(value: 0)
        cb.addCompletedHandler { _ in done.signal() }
        cb.commit()
        lock.lock()
        counters.commandBuffers += 1
        lock.unlock()
        while cb.status != .completed, cb.status != .error {
            _ = done.wait(timeout: .now() + .milliseconds(100))
        }
        lock.lock()
        counters.hostWaits += 1
        lock.unlock()
        guard cb.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "DSpark command buffer ended \(cb.status.rawValue): "
                    + "\(cb.error.map { "\($0)" } ?? "no error")")
        }
    }

    private func isBound(_ array: MLXArray) -> Bool {
        wrapped[ObjectIdentifier(array)]?.owner === array
    }

    private func bind(_ array: MLXArray) throws -> Slot {
        let key = ObjectIdentifier(array)
        if let entry = wrapped[key], entry.owner === array {
            return Slot(buffer: entry.buffer, offset: entry.offset)
        }
        array.eval()
        if array.nbytes <= 4096 {
            // Small vectors (e.g. `hc_*_scale` `[3]` F32 = 12 B) fit in `Data`'s
            // inline storage; copy into a resident Metal buffer just like
            // `DeepSeekV41NativeChain.bind` so `wrapNoCopy` never aliases a temporary.
            let data = array.asData(access: .copy).data
            guard let made = data.withUnsafeBytes({ raw -> MTLBuffer? in
                guard let base = raw.baseAddress, raw.count > 0 else { return nil }
                return runtime.device.makeBuffer(
                    bytes: base, length: Swift.max(16, raw.count), options: .storageModeShared)
            }) else {
                throw NativeMetalRuntimeError.wrap(
                    "DSpark could not copy small vector \(array.shape) \(array.dtype)")
            }
            wrapped[key] = Wrapped(owner: array, buffer: made, offset: 0)
            return Slot(buffer: made, offset: 0)
        }
        let data = array.asData(access: .noCopy)
        var expected = 1
        for (dimension, stride) in zip(data.shape, data.strides).reversed() {
            guard dimension == 1 || stride == expected else {
                throw NativeMetalRuntimeError.wrap(
                    "DSpark weight \(array.shape) \(array.dtype) is not row-contiguous")
            }
            expected *= dimension
        }
        guard let found = data.data.withUnsafeBytes({ raw -> (MTLBuffer, Int)? in
            guard let base = raw.baseAddress, raw.count > 0 else { return nil }
            return runtime.wrapNoCopy(base, count: raw.count)
        }) else {
            throw NativeMetalRuntimeError.wrap(
                "DSpark could not wrap \(array.shape) \(array.dtype)")
        }
        wrapped[key] = Wrapped(owner: array, buffer: found.0, offset: found.1)
        return Slot(buffer: found.0, offset: found.1)
    }

    private func purgeWrapped() {
        wrapped = wrapped.filter { $0.value.owner != nil }
    }

    private static func metalType(_ array: MLXArray) throws -> String {
        switch array.dtype {
        case .bfloat16: return "bfloat"
        case .float32: return "float"
        default: throw NativeMetalRuntimeError.wrap("DSpark unsupported weight dtype \(array.dtype)")
        }
    }

    private static func hostFloats(_ array: MLXArray) throws -> [Float] {
        switch array.dtype {
        case .float32: return array.asArray(Float.self)
        case .bfloat16: return array.asType(.float32).asArray(Float.self)
        default: throw NativeMetalRuntimeError.wrap("DSpark unsupported sink dtype \(array.dtype)")
        }
    }
}

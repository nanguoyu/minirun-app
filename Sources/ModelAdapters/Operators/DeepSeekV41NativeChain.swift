import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Thread-safe lazy host-readable view of one native-head step's float32
/// logits, backed by one of ``DeepSeekV41NativeChain``'s ping-pong Metal
/// buffers until either read on the host or detached before slot reuse.
final class DeepSeekV41NativeLogitsBuffer: DeepSeekV41LazyLogitsSource, @unchecked Sendable {
    private let lock = NSLock()
    private var mtlBuffer: MTLBuffer?
    private let offsetBytes: Int
    private var ownedValues: [Float]?
    let count: Int

    init(buffer: MTLBuffer, count: Int, offsetBytes: Int = 0) {
        self.mtlBuffer = buffer
        self.offsetBytes = offsetBytes
        self.count = count
    }

    /// Copies the live float32 slice out of the Metal buffer before the chain
    /// reuses that ping-pong slot for a later step.
    func detach() {
        lock.lock()
        defer { lock.unlock() }
        guard ownedValues == nil, let buffer = mtlBuffer else { return }
        let pointer = (buffer.contents() + offsetBytes).bindMemory(to: Float.self, capacity: count)
        ownedValues = Array(UnsafeBufferPointer(start: pointer, count: count))
        mtlBuffer = nil
    }

    func values() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        if let owned = ownedValues { return owned }
        guard let buffer = mtlBuffer else { return [] }
        let pointer = (buffer.contents() + offsetBytes).bindMemory(to: Float.self, capacity: count)
        let copy = Array(UnsafeBufferPointer(start: pointer, count: count))
        ownedValues = copy
        mtlBuffer = nil
        return copy
    }
}

/// DeepSeek V4.1 Flash decode on one native Metal chain.
///
/// Each block's Engram, mHC mixes and contractions, attention (compressor,
/// indexer and sparse attention included), shared expert and router logits
/// are encoded on the chain's queue as one command buffer, and the pass waits
/// once a block, for the router's scores, whose top-k it takes on the host
/// exactly as ``DeepSeekV41Router`` does. The routed experts
/// (``DeepSeekV41NativePass/encodeChainRouted(ids:weights:swiGLULimit:source:queue:overlapHits:onHitsCommitted:)``),
/// their sum with the shared expert and the FFN's expand follow in a second
/// buffer that nothing waits for: the next block's buffer runs after it on the
/// same queue. A selecting block whose compressed rows outnumber `index_topk`
/// scores them on the GPU and waits a second time for the host's top-k; at or
/// under `index_topk` every reachable row is selected and no score is read.
///
/// The caches live in ``DeepSeekV41NativeChainStorage``; the generation state
/// carries MLX views of them, so whatever reads the state after a chained pass
/// reads the chain's bytes. A state the chain did not leave is copied in first.
///
/// The ported kernels write MLX's fused kernels' bits; so does `wo_a`'s grouped
/// product when it reads a streamed block's Block-FP8 weight in place of the
/// bfloat16 copy, decoding each weight to the copy's value. The Block-FP8
/// products (``DeepSeekV41NativeBlockFP8``), the RMS norms, the float32 linears
/// of the compressor and indexer, and Engram's pieces compute in another order.
/// The chain is judged by the four checks and is off unless a run states it on.
public final class DeepSeekV41NativeChain: @unchecked Sendable {
    public struct Stats: Equatable, Sendable {
        /// Decode passes the chain ran, and ones it left to MLX.
        public var passes = 0
        public var fallbackPasses = 0
        /// Blocks of those passes.
        public var nativeBlocks = 0
        public var fallbackBlocks = 0
        /// Host waits on the chain's command buffers: one a block, one for
        /// the head, and the index waits.
        public var hostWaits = 0
        /// Of `hostWaits`, the ones a selecting block past `index_topk` takes
        /// for the host's top-k, and their seconds.
        public var indexWaits = 0
        public var indexWaitSeconds = 0.0
        /// Seconds the host spent in the block waits (the GPU's work and any
        /// expert buffer queued before it), in taking the routed experts
        /// (their reads included), and in the head after its wait.
        public var blockWaitSeconds = 0.0
        public var expertTakeSeconds = 0.0
        public var headSeconds = 0.0
        /// Shared-expert buffers still running when their block's experts
        /// were taken, and seconds spent wrapping streamed weights.
        public var sharedLateWaits = 0
        public var wrapSeconds = 0.0
        /// Of `wrapSeconds`, the seconds MLX took to evaluate an array before
        /// it could be wrapped; and the blocks whose `wo_a` copy, which MLX
        /// builds lazily from the Block-FP8 weights, was not yet evaluated
        /// when its product was reached, and the seconds waited for it.
        public var evalSeconds = 0.0
        public var outputDownWaits = 0
        public var outputDownWaitSeconds = 0.0
        /// Blocks whose `wo_a` was read from its Block-FP8 weight, the copy
        /// left unevaluated.
        public var outputDownBlockFP8 = 0
        /// Decode passes whose pinned `lm_head` + GPU argmax ran natively inside
        /// the final command buffer.
        public var nativeHeads = 0
        /// Decode passes executed end-to-end inside a single Metal command
        /// buffer using GPU Top-K routing and GPU-indirect full-bank MXFP4 MoE
        /// (`1` CB and `1` host wait per pass).
        public var singleCBPasses = 0
        /// Multi-row (`K in 2...4`) single-CB verify passes executed on full
        /// residency (`1` CB and `1` host wait per verify pass).
        public var singleCBVerifyPasses = 0
        /// Total candidate rows proposed across `singleCBVerifyPasses`.
        public var singleCBVerifyProposed = 0
        /// Total rows kept (accepted drafts + verified bonus token) across
        /// `singleCBVerifyPasses`.
        public var singleCBVerifyKept = 0
        /// Verify passes that rolled back one or more rejected drafts (`kept < K`).
        public var singleCBVerifyRollbacks = 0
        /// `.reuse` blocks whose redundant compressed FP4 gather was skipped
        /// because `scratch.keysAndValues` already held the exact unpacked rows.
        public var reuseGatherSkips = 0
        /// Selecting blocks past `index_topk` solved on the GPU with the bounded
        /// two-pass 16-bit radix Top-K selector (`indexWaits == 0`).
        public var gpuIndexSelections = 0
        /// Blocks where partial-hit routed experts were submitted ahead of SSD
        /// miss waits.
        public var hitOverlapBlocks = 0
        /// Intermediate command buffers committed for early-arriving streamed
        /// routed-expert misses before the block's final straggler + tail CB.
        public var streamedMissBatches = 0
        /// Attention blocks that ran the head-tiled `simdgroup_matrix` MLA kernel.
        public var matrixMLABlocks = 0
        /// Host waits on pre-attention guess command buffers and their seconds.
        public var guessWaits = 0
        public var guessWaitSeconds = 0.0
        /// Blocks whose pre-attention router guesses were submitted for
        /// speculative staging, and of them those whose main attention+router
        /// command buffer had not finished on the GPU when `stage(...)` ran.
        public var stagedBlocks = 0
        public var guessLedBlocks = 0
        public var commandBuffers = 0
        /// States copied in from MLX arrays.
        public var imports = 0
        /// MLX arrays wrapped as Metal buffers.
        public var wraps = 0
        /// In-place KV cache capacity tier growths (`Caches.grow(to:)`).
        public var kvTierGrowths = 0
        /// Pre-growth expert slab/staging sheds triggered before crossing a KV
        /// capacity tier.
        public var slabWidthSheds = 0
        /// Currently allocated KV cache capacity in positions (`0` before first
        /// import).
        public var currentKVCapacity = 0
    }

    /// Opt-in diagnostic summary for `MINIRUN_V41_PREATTN_RECALL_PROBE=1`
    /// (default off; zero overhead when unset).
    public struct PreAttnRecallStats: Equatable, Sendable {
        public var blocksObserved = 0
        public var totalActualExperts = 0
        public var overallTopKHits = 0
        public var blocksWithResidency = 0
        public var totalActualMisses = 0
        public var missRecallHitsTop2 = 0
        public var missStagedTop2 = 0
        public var missWastedTop2 = 0
        public var missRecallHitsTop3 = 0
        public var missStagedTop3 = 0
        public var missWastedTop3 = 0
        public var missRecallHitsTop6 = 0
        public var missStagedTop6 = 0
        public var missWastedTop6 = 0
    }

    struct WeakLogitsOwner {
        weak var value: DeepSeekV41NativeLogitsBuffer?
    }

    static let argmaxMaxThreadgroups = 256
    /// Maximum Split-K partitions for head-tiled matrix-unit decode MLA.
    static let mlaMaxSplits = 8
    /// Maximum candidate rows verified in one single-CB multi-row verify pass
    /// (`dspark_block_size = 5` produces `5` draft tokens + `1` pending = `6` rows).
    public static let maxVerifyRows = 6

    /// Default number of predicted non-resident experts staged per block during
    /// the per-block GPU `attention + router` window when the expert source has
    /// an active staging area.
    ///
    /// Locked to `1` (`2` staging slots = 37.60 MB) after the M1 Max sweep over
    /// `0, 1, 2, 3` (`top=1` achieved 93.4% staging precision, the lowest
    /// `expertTake` and steady decode `s/tok`, and the smallest extra physical
    /// NAND footprint).
    public static let defaultPreAttnStageTopK = 1
    /// Maximum supported value of `MINIRUN_V41_PREATTN_STAGE_TOP`.
    public static let maximumPreAttnStageTopK = 3

    /// `MINIRUN_V41_PREATTN_STAGE_TOP`: `0` (off), `1`, `2`, or `3`; `nil` when unset.
    public static func preAttnStageTopSetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int? {
        guard let raw = environment["MINIRUN_V41_PREATTN_STAGE_TOP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty,
            let parsed = Int(raw),
            (0...maximumPreAttnStageTopK).contains(parsed)
        else { return nil }
        return parsed
    }

    /// `MINIRUN_V41_NATIVE_CHAIN`: `1` on, `0` off, unset on.
    public static func statedSetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        switch environment["MINIRUN_V41_NATIVE_CHAIN"] {
        case "1", "on", "true": return true
        case "0", "off", "false": return false
        default: return nil
        }
    }

    /// `MINIRUN_V41_MATRIX_MLA`: `1` on, `0` off, unset on (owner approved
    /// 2026-12-25 after the four float64 checks and M1 Max `forced-983` A/B;
    /// `DECISIONS.md` entry 5). Set `MINIRUN_V41_MATRIX_MLA=0` to fall back to
    /// `v41p_sparse_attn_decode`.
    public static func matrixMLASetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        guard let raw = environment["MINIRUN_V41_MATRIX_MLA"] else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "on", "true", "yes": return true
        case "0", "off", "false", "no": return false
        default: return nil
        }
    }

    /// `MINIRUN_V41_SINGLE_CB_MOE`: `1` on (default), `0` off (for A/B
    /// measurement). Runtime-triggered automatically whenever every layer's
    /// full routed-expert bank (`width == expertCount`), dense blocks, and
    /// `lm_head` are resident and `trace == nil`.
    public static func singleCBMoESetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        guard let raw = environment["MINIRUN_V41_SINGLE_CB_MOE"] else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "on", "true", "yes": return true
        case "0", "off", "false", "no": return false
        default: return nil
        }
    }

    /// `MINIRUN_V41_SINGLE_CB_VERIFY`: `1` on (default), `0` off (opt-out for
    /// A/B measurement). Runtime-triggered automatically on full residency when
    /// `singleCBMoEEnabled` is also true.
    public static func singleCBVerifySetting(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        guard let raw = environment["MINIRUN_V41_SINGLE_CB_VERIFY"] else { return nil }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "on", "true", "yes": return true
        case "0", "off", "false", "no": return false
        default: return nil
        }
    }

    /// Default stepped KV capacity tiers (`8K -> 32K -> 128K -> 256K -> 512K -> 1M`).
    /// Requests whose `positionLimit <= 8_192` allocate exact `positionLimit`
    /// with zero overhead.
    public static let defaultCapacityTiers: [Int] = [
        8_192, 32_768, 131_072, 262_144, 524_288, 1_048_576,
    ]

    /// Computes the stepped KV cache capacity for `neededPositions` inside
    /// `positionLimit`.
    ///
    /// Short-run exact invariance: whenever `positionLimit <= firstTier`
    /// (`8_192` for ``defaultCapacityTiers``), returns `positionLimit` directly
    /// so short requests never over-allocate. Otherwise returns the smallest
    /// tier `>= max(1, neededPositions)` clamped to `positionLimit`.
    public static func steppedCapacity(
        forNeededPositions neededPositions: Int,
        positionLimit: Int,
        tiers: [Int] = defaultCapacityTiers
    ) -> Int {
        let limit = Swift.max(1, positionLimit)
        let needed = Swift.max(1, Swift.min(neededPositions, limit))
        guard let firstTier = tiers.first, limit > firstTier else {
            return limit
        }
        for tier in tiers where tier >= needed {
            return Swift.min(tier, limit)
        }
        return limit
    }

    /// On by default (owner approved 2026-12-17 after the four float64 checks
    /// and M1 Max A/Bs on both 15 GB Balanced and the 3.41 GB floor). Set
    /// `MINIRUN_V41_NATIVE_CHAIN=0` to fall back to the MLX decode path.
    public static func isEnabled(stated: Bool?) -> Bool { stated ?? true }

    let config: DeepSeekV41Config
    let runtime: NativeMetalRuntime
    let blockFP8: DeepSeekV41NativeBlockFP8
    let routed: DeepSeekV41NativePass
    let scratch: Scratch
    private let chainEvent: MTLSharedEvent
    private let eventQueue: DispatchQueue
    private let eventListener: MTLSharedEventListener
    private var nextEventValue: UInt64 = 0
    private var singleCBScratch: SingleCBScratch?
    var singleCBVerifyScratch: SingleCBVerifyScratch?
    private var dsparkTraceBuffers: DSparkTraceBuffers?
    let preAttnRecallProbeEnabled: Bool
    /// How many predicted non-resident experts to stage per block (`0` disables
    /// pre-attention speculative staging even if the source has staging slots).
    public var preAttnStageTopK: Int
    private let lock = NSLock()
    private var counters = Stats()
    private var recallCounters = PreAttnRecallStats()
    var caches: Caches?
    private var wrapped = [ObjectIdentifier: Wrapped]()
    private var headLogitsOwners = [WeakLogitsOwner(), WeakLogitsOwner()]
    private var lastHeadLogitsSlot = 1
    var verifyHeadLogitsOwners: [[WeakLogitsOwner]] = [[], []]
    var lastVerifyHeadLogitsSlot = 1

    /// Whether partial-hit routed experts (`1 <= hits < slots`) on `F_NOCACHE`
    /// sources are encoded and committed ahead of SSD miss waits.
    public var overlapsHitExperts: Bool = true

    /// Whether missed routed experts on streaming-capable `F_NOCACHE` slab
    /// sources are dispatched incrementally as each arrives before stragglers.
    public var streamsMisses: Bool = true

    /// Whether decode sparse attention uses the head-tiled `simdgroup_matrix`
    /// MLA kernel (`MINIRUN_V41_MATRIX_MLA=0|1`, default ON after owner
    /// approval 2026-12-25, `DECISIONS.md` entry 5).
    public var matrixMLAEnabled: Bool

    /// Whether the runtime-triggered full-residency single-CB GPU-indirect MoE
    /// fast path is enabled (`MINIRUN_V41_SINGLE_CB_MOE=0|1`, default ON).
    public var singleCBMoEEnabled: Bool

    /// Whether the runtime-triggered full-residency multi-row (`K = 2..4`)
    /// single-CB verify fast path is enabled (`MINIRUN_V41_SINGLE_CB_VERIFY=0|1`,
    /// default ON).
    public var singleCBVerifyEnabled: Bool

    internal var hasAllocatedSingleCBScratch: Bool { singleCBScratch != nil }
    internal var hasAllocatedVerifyScratch: Bool { singleCBVerifyScratch != nil }
    internal var verifyScratchAllocatedBytes: Int {
        guard let v = singleCBVerifyScratch else { return 0 }
        return v.allocatedBufferBytes + routed.verifyScratchAllocatedBytes
    }

    /// Configurable KV capacity tier ladder (defaults to
    /// ``defaultCapacityTiers``; tests may set smaller tiers to exercise
    /// tier-boundary growth on the mini fixture).
    internal var capacityTiers: [Int] = DeepSeekV41NativeChain.defaultCapacityTiers

    /// Invoked strictly BEFORE `Caches` grows context-dependent KV buffers to
    /// `targetPositions`. Callers may shrink staging / resize `ExpertSlabPool`
    /// here, or throw to refuse cleanly before any KV growth allocation occurs.
    public var willGrowKVCache: ((_ targetPositions: Int) throws -> Void)?

    /// Records one pre-growth slab/staging shed triggered by ``willGrowKVCache``.
    public func recordSlabWidthShed() {
        record { $0.slabWidthSheds += 1 }
    }

    /// Head blocks per threadgroup for matrix MLA (`1` = 8 heads/TG, fits in
    /// registers without spilling on Apple Silicon).
    static let matrixMLAHeadBlocks = 1

    /// Sees a block's values at its router wait, by name: `input` (the
    /// block's input stream, where no Engram ran), `attended`, `feedForward`
    /// and `scores`. For the checks; nil in every run.
    var probe: ((_ block: Int, _ name: String, _ values: [Float]) -> Void)?

    /// Throws at a named point of a block's encoding, with an encoder open:
    /// `block` (the block's first buffer), `shared` (the router's buffer
    /// committed, the shared expert's open) and `tail` (the routed experts
    /// encoded, the combine's encoder open). For the tests; nil in every run.
    var fault: ((_ block: Int, _ point: String) throws -> Void)?

    public var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    /// Pre-attention router recall counters when
    /// `MINIRUN_V41_PREATTN_RECALL_PROBE=1` is enabled; `nil` otherwise.
    public var preAttnRecallStats: PreAttnRecallStats? {
        guard preAttnRecallProbeEnabled else { return nil }
        lock.lock()
        defer { lock.unlock() }
        return recallCounters
    }

    func record(_ change: (inout Stats) -> Void) {
        lock.lock()
        change(&counters)
        lock.unlock()
    }

    public init?(
        config: DeepSeekV41Config,
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        preAttnStageTopK: Int? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        guard let device,
            let chainEvent = device.makeSharedEvent(),
            let runtime = NativeMetalRuntime(
                label: "minirun.v41-chain",
                source: DeepSeekV41NativeChainKernels.source(
                    multiplicity: config.hyperConnectionMultiplicity,
                    headDimension: config.attentionHeadDimension, hidden: config.hiddenSize),
                device: device),
            let fp8Runtime = DeepSeekV41NativeBlockFP8.makeRuntime(device: device),
            let routed = DeepSeekV41NativePass(
                config: config, schedule: .afterReads, device: device, environment: environment),
            let scratch = try? Scratch(config: config, runtime: runtime)
        else { return nil }
        self.config = config
        self.runtime = runtime
        self.blockFP8 = DeepSeekV41NativeBlockFP8(runtime: fp8Runtime)
        self.routed = routed
        self.scratch = scratch
        self.chainEvent = chainEvent
        let eventQueue = DispatchQueue(label: "minirun.v41-chain.event", qos: .userInteractive)
        self.eventQueue = eventQueue
        self.eventListener = MTLSharedEventListener(dispatchQueue: eventQueue)
        self.preAttnRecallProbeEnabled = environment["MINIRUN_V41_PREATTN_RECALL_PROBE"] == "1"
        let resolvedStageTopK =
            preAttnStageTopK ?? Self.preAttnStageTopSetting(environment)
            ?? Self.defaultPreAttnStageTopK
        self.preAttnStageTopK = Swift.max(0, Swift.min(Self.maximumPreAttnStageTopK, resolvedStageTopK))
        self.matrixMLAEnabled = Self.matrixMLASetting(environment) ?? true
        self.singleCBMoEEnabled = Self.singleCBMoESetting(environment) ?? true
        self.singleCBVerifyEnabled = Self.singleCBVerifySetting(environment) ?? true
    }

    // MARK: - Memory

    /// What the chain holds beside the plan for a run of `positions`: its
    /// scratch, the caches it keeps for that many positions, its routed
    /// sublayer's buffers, and a 4 MiB allowance for each of its two
    /// libraries, pipelines and queue.
    public static func heldBytes(config: DeepSeekV41Config, positions: Int) -> UInt64 {
        UInt64(Scratch.bytes(config: config)) + UInt64(Caches.bytes(config: config, positions: positions))
            + DeepSeekV41NativePass.heldBytes(config: config) + 2 * 4 * 1_048_576
    }

    /// The page-aligned bytes ``Caches/bytes(config:positions:)`` reserves for
    /// `positions` (used by ``heldBytes(config:positions:)`` and tests).
    internal static func cacheBytes(config: DeepSeekV41Config, positions: Int) -> Int {
        Caches.bytes(config: config, positions: positions)
    }

    /// Allocates a temporary ``Caches`` instance for `positionLimit` and returns
    /// the sum of actual page-aligned buffer lengths across all storages.
    internal func allocatedCacheBytes(positionLimit: Int) throws -> Int {
        let geometries = try (0..<config.numberOfLayers).map {
            try DeepSeekV41AttentionGeometry(block: $0, config: config)
        }
        let temp = try Caches(chain: self, geometries: geometries, capacity: positionLimit)
        return temp.actualAllocatedBytes
    }

    /// Bytes currently allocated across the live `Caches` storages (`0` before
    /// first import), for tests.
    internal var currentAllocatedCacheBytes: Int {
        caches?.actualAllocatedBytes ?? 0
    }

    /// Release any cached GPU KV/window buffers held by the chain immediately.
    /// Called on a prefix miss before starting a fresh prefill so old and new
    /// KV buffers are never resident simultaneously.
    public func releaseCaches() {
        guard caches != nil else { return }
        caches = nil
        record { $0.currentKVCapacity = 0 }
        MLX.Memory.clearCache()
    }

    /// Snapshot of backing freed checks and fixed-storage object identities on
    /// the live `Caches` instance (for verifying per-layer old-backing release
    /// and untouched fixed buffers across `grow(to:)`).
    internal struct BackingSnapshot {
        let capacity: Int
        let windowIDs: [ObjectIdentifier]
        let compressorStateIDs: [Int: ObjectIdentifier]
        let windowsFreed: [() -> Bool]
        let compressorStateFreed: [Int: () -> Bool]
        let compressedFreed: [Int: () -> Bool]
        let indexKeysFreed: [Int: () -> Bool]
        let indexScoresFreed: () -> Bool
        let candidateMaskFreed: () -> Bool
        let candidateBlockScoresFreed: () -> Bool
    }

    internal func currentBackingSnapshot() -> BackingSnapshot? {
        guard let caches else { return nil }
        return BackingSnapshot(
            capacity: caches.capacity,
            windowIDs: caches.windows.map(ObjectIdentifier.init),
            compressorStateIDs: caches.compressorState.mapValues(ObjectIdentifier.init),
            windowsFreed: caches.windows.map(\.backingIsFreed),
            compressorStateFreed: caches.compressorState.mapValues(\.backingIsFreed),
            compressedFreed: caches.compressed.mapValues(\.backingIsFreed),
            indexKeysFreed: caches.indexKeys.mapValues(\.backingIsFreed),
            indexScoresFreed: caches.indexScores.backingIsFreed,
            candidateMaskFreed: caches.candidateMask.backingIsFreed,
            candidateBlockScoresFreed: caches.candidateBlockScores.backingIsFreed)
    }

    // MARK: - Scratch

    struct Scratch {
        let streams: [MTLBuffer]
        let projected, attentionPre, attentionPost, attentionComb: MTLBuffer
        let feedForwardPre, feedForwardPost, feedForwardComb: MTLBuffer
        let attentionInput, rounded: MTLBuffer
        let queryRaw, queryLatent, queryRounded, keyValueRaw, keyValueNormed: MTLBuffer
        let queries, keysAndValues, attentionOut, attentionBF16, groupedRounded: MTLBuffer
        let latent, latentRounded, attended: MTLBuffer
        let compressorValues, compressorScores, compressorLatent, compressorPooled: MTLBuffer
        let indexKeyF32, indexKey, indexQueries, indexQueriesRounded, indexHeadLogits: MTLBuffer
        let sharedGate, sharedUp, sharedActivation, sharedOut, feedForwardRounded: MTLBuffer
        let routerLogits, routerScores, routerRanked, moeOut, normalized: MTLBuffer
        let preAttnNormed, preAttnLogits, preAttnScores, preAttnRanked: MTLBuffer
        let engramCodes, engramScales, engramActivation, engramRounded: MTLBuffer
        let engramKeyValue, engramKeyValueBF16, engramWeight: MTLBuffer
        /// Ping-pong float32 logits buffers for native single-CB pinned `lm_head`.
        let headLogits: [MTLBuffer]
        let argmaxPartialVal, argmaxPartialIdx, argmaxPartialNF, argmaxOut: MTLBuffer
        /// Bounded two-pass 16-bit radix Top-K histogram (`65536 * 4 = 256 KiB`),
        /// pivot state (`64 B`), and output indices (`max(indexTopK, candidateTopKBlocks) * 4`).
        /// `radixHist` (`256 KiB`) and `attentionBF16` (`heads * hd * 2`) are
        /// disjoint in lifetime from sparse attention and are reused as Split-K
        /// scratch (`mlaSplitO` / `mlaSplitML`) with zero extra bytes held.
        let radixHist, radixState, selectedIndices: MTLBuffer

        static func sizes(config c: DeepSeekV41Config) -> [Int] {
            let m = c.hyperConnectionMultiplicity
            let d = c.hiddenSize
            let hd = c.attentionHeadDimension
            let heads = c.numberOfAttentionHeads
            let q = c.queryLowRank
            let grouped = c.outputGroups * c.outputLowRank
            let shared = c.expertIntermediateSize * Swift.max(1, c.sharedExpertCount)
            let index = c.indexHeadCount * c.indexHeadDimension
            let mixed = m * (m + 2)
            let rows = Self.engramRows(c)
            let vocabBytes = Swift.max(1, c.vocabularySize) * 4
            let argmaxPartials = DeepSeekV41NativeChain.argmaxMaxThreadgroups * 4
            let selectCapacity = Swift.max(1, Swift.max(c.indexTopK, c.candidateTopKBlocks)) * 4
            let expertsBytes = Swift.max(1, c.routedExpertCount) * 4
            return [
                m * d * 2, m * d * 2, mixed * 4, m * 4, m * 4, m * m * 4, m * 4, m * 4,
                m * m * 4, d * 2, d * 2, q * 2, q * 2, q * 2, hd * 2, hd * 2, heads * hd * 2,
                (c.slidingWindow + c.indexTopK) * hd * 2, heads * hd * 4, heads * hd * 2,
                heads * hd * 2, grouped * 2, grouped * 2, d * 2, hd * 4, hd * 4, hd * 2, hd * 2,
                c.indexHeadDimension * 4, c.indexHeadDimension * 2, index * 2, index * 2,
                c.indexHeadCount * 4, shared * 2, shared * 2, shared * 2, d * 2, d * 2,
                c.routedExpertCount * 4, c.routedExpertCount * 4, c.routedExpertCount * 4, d * 2,
                d * 2,
                d * 2, expertsBytes, expertsBytes, expertsBytes,
                rows * c.engramHeadDimension, rows * c.engramHeadDimension / 32,
                rows * c.engramHeadDimension * 4, rows * c.engramHeadDimension * 4,
                (m + 1) * d * 4, (m + 1) * d * 2, m * d * 4,
                vocabBytes, vocabBytes, argmaxPartials, argmaxPartials, argmaxPartials, 16,
                65536 * 4, 64, selectCapacity,
            ]
        }

        /// Engram rows a token reads, at most: one a head and n-gram order.
        static func engramRows(_ c: DeepSeekV41Config) -> Int {
            c.engramLayerIDs.isEmpty
                ? 1 : c.engramHeadCount * Swift.max(1, c.engramMaximumNGramSize - 1)
        }

        static func bytes(config: DeepSeekV41Config) -> Int {
            sizes(config: config).reduce(0) { $0 + Swift.max(16, $1) }
        }

        init(config: DeepSeekV41Config, runtime: NativeMetalRuntime) throws {
            var made = try Self.sizes(config: config).enumerated().map {
                try runtime.makeResidentBuffer(length: $0.element, label: "v41c.\($0.offset)")
            }
            func next() -> MTLBuffer { made.removeFirst() }
            streams = [next(), next()]
            projected = next(); attentionPre = next(); attentionPost = next()
            attentionComb = next(); feedForwardPre = next(); feedForwardPost = next()
            feedForwardComb = next(); attentionInput = next(); rounded = next()
            queryRaw = next(); queryLatent = next(); queryRounded = next()
            keyValueRaw = next(); keyValueNormed = next(); queries = next()
            keysAndValues = next(); attentionOut = next(); attentionBF16 = next()
            groupedRounded = next(); latent = next(); latentRounded = next(); attended = next()
            compressorValues = next(); compressorScores = next(); compressorLatent = next()
            compressorPooled = next(); indexKeyF32 = next(); indexKey = next()
            indexQueries = next(); indexQueriesRounded = next(); indexHeadLogits = next()
            sharedGate = next(); sharedUp = next(); sharedActivation = next(); sharedOut = next()
            feedForwardRounded = next(); routerLogits = next(); routerScores = next()
            routerRanked = next(); moeOut = next(); normalized = next()
            preAttnNormed = next(); preAttnLogits = next(); preAttnScores = next()
            preAttnRanked = next()
            engramCodes = next()
            engramScales = next(); engramActivation = next(); engramRounded = next()
            engramKeyValue = next(); engramKeyValueBF16 = next(); engramWeight = next()
            headLogits = [next(), next()]
            argmaxPartialVal = next(); argmaxPartialIdx = next(); argmaxPartialNF = next()
            argmaxOut = next()
            radixHist = next(); radixState = next(); selectedIndices = next()
        }
    }

    /// Lazily allocated scratch buffers used ONLY when the runtime-triggered
    /// full-residency single-CB MoE fast path activates (`0` bytes allocated on
    /// streamed `width < expertCount` runs).
    private struct SingleCBScratch {
        let selectedExperts: MTLBuffer
        let selectedWeights: MTLBuffer
        let routerStatus: MTLBuffer
        let engramStaging: [(codes: MTLBuffer, scales: MTLBuffer)]

        init(config: DeepSeekV41Config, runtime: NativeMetalRuntime) throws {
            let slotBytes = DeepSeekV41NativePass.maximumSlots * 4
            selectedExperts = try runtime.makeResidentBuffer(
                length: slotBytes, label: "v41c.scb.experts")
            selectedWeights = try runtime.makeResidentBuffer(
                length: slotBytes, label: "v41c.scb.weights")
            routerStatus = try runtime.makeResidentBuffer(
                length: 16, label: "v41c.scb.routerStatus")
            let rows = Scratch.engramRows(config)
            let codeBytes = rows * config.engramHeadDimension
            let scaleBytes = codeBytes / 32
            var staging = [(codes: MTLBuffer, scales: MTLBuffer)]()
            staging.reserveCapacity(config.engramLayerIDs.count)
            for ordinal in config.engramLayerIDs.indices {
                let codes = try runtime.makeResidentBuffer(
                    length: codeBytes, label: "v41c.scb.engramCodes.\(ordinal)")
                let scales = try runtime.makeResidentBuffer(
                    length: scaleBytes, label: "v41c.scb.engramScales.\(ordinal)")
                staging.append((codes: codes, scales: scales))
            }
            engramStaging = staging
        }
    }

    private func resolveSingleCBScratch() throws -> SingleCBScratch {
        if let existing = singleCBScratch { return existing }
        let made = try SingleCBScratch(config: config, runtime: runtime)
        singleCBScratch = made
        return made
    }

    /// Lazily allocated tiny buffers used ONLY when opt-in
    /// `MINIRUN_V41_DSPARK_TRACE` runs on the full-residency single-CB path
    /// (`0 B` allocated when unset).
    private struct DSparkTraceBuffers {
        let expertsPerToken: Int
        let targetCount: Int
        let routedExperts: MTLBuffer
        let targetMeans: MTLBuffer

        init(config: DeepSeekV41Config, runtime: NativeMetalRuntime) throws {
            self.expertsPerToken = config.expertsPerToken
            self.targetCount = config.draftTargetLayerIDs.count
            let expertBytes = Swift.max(16, config.numberOfLayers * expertsPerToken * 4)
            let meanBytes = Swift.max(16, Swift.max(1, targetCount) * config.hiddenSize * 2)
            self.routedExperts = try runtime.makeResidentBuffer(
                length: expertBytes, label: "v41c.dspark.experts")
            self.targetMeans = try runtime.makeResidentBuffer(
                length: meanBytes, label: "v41c.dspark.means")
        }
    }

    private func resolveDSparkTraceBuffers() throws -> DSparkTraceBuffers {
        if let existing = dsparkTraceBuffers { return existing }
        let made = try DSparkTraceBuffers(config: config, runtime: runtime)
        dsparkTraceBuffers = made
        return made
    }

    // MARK: - Caches

    /// One generation's caches, stepped up to `capacity` positions.
    final class Caches {
        var capacity: Int
        var windows = [DeepSeekV41NativeChainStorage]()
        var compressed = [Int: DeepSeekV41NativeChainStorage]()
        var compressedCount = [Int: Int]()
        var indexKeys = [Int: DeepSeekV41NativeChainStorage]()
        var indexKeyCount = [Int: Int]()
        var compressorState = [Int: DeepSeekV41NativeChainStorage]()
        private var _indexScores: DeepSeekV41NativeChainStorage?
        private var _candidateMask: DeepSeekV41NativeChainStorage?
        private var _candidateBlockScores: DeepSeekV41NativeChainStorage?
        var indexScores: DeepSeekV41NativeChainStorage { _indexScores! }
        var candidateMask: DeepSeekV41NativeChainStorage { _candidateMask! }
        var candidateBlockScores: DeepSeekV41NativeChainStorage { _candidateBlockScores! }
        /// The window views the state was last given: a state that still
        /// holds every one of them holds the chain's caches.
        var exportedWindows = [MLXArray]()

        static func compressedRows(_ geometry: DeepSeekV41AttentionGeometry, _ positions: Int) -> Int {
            geometry.compressionRatio > 0 ? positions / geometry.compressionRatio + 1 : 0
        }

        static func candidateBlockScoreBytes(config c: DeepSeekV41Config, positions: Int) -> Int {
            let blockSize = Swift.max(1, c.candidateBlockSize)
            return ((positions + blockSize - 1) / blockSize + 2) * 4
        }

        static func bytes(config c: DeepSeekV41Config, positions: Int) -> Int {
            let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
                headDimension: c.attentionHeadDimension)
            let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
                headDimension: c.attentionHeadDimension)
            let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
                indexHeadDimension: c.indexHeadDimension)
            var total =
                c.numberOfLayers
                * DeepSeekV41NativeChainStorage.allocatedBytes(for: c.slidingWindow * windowRowBytes)
            total += DeepSeekV41NativeChainStorage.allocatedBytes(for: (positions + 1) * 4)
            total += DeepSeekV41NativeChainStorage.allocatedBytes(for: positions + 1)
            total += DeepSeekV41NativeChainStorage.allocatedBytes(
                for: candidateBlockScoreBytes(config: c, positions: positions))
            for block in 0..<c.numberOfLayers {
                guard let geometry = try? DeepSeekV41AttentionGeometry(block: block, config: c),
                    geometry.mode == .full, geometry.compressionRatio > 0
                else { continue }
                let rows = compressedRows(geometry, positions)
                total += DeepSeekV41NativeChainStorage.allocatedBytes(for: rows * compressedRowBytes)
                total += DeepSeekV41NativeChainStorage.allocatedBytes(for: rows * indexKeyRowBytes)
                if geometry.compressionRatio > 1 {
                    total += DeepSeekV41NativeChainStorage.allocatedBytes(
                        for: 2 * geometry.compressionRatio * c.attentionHeadDimension * 4)
                }
            }
            return total
        }

        var actualAllocatedBytes: Int {
            var total =
                (_indexScores?.length ?? 0)
                + (_candidateMask?.length ?? 0)
                + (_candidateBlockScores?.length ?? 0)
            for s in windows { total += s.length }
            for s in compressed.values { total += s.length }
            for s in indexKeys.values { total += s.length }
            for s in compressorState.values { total += s.length }
            return total
        }

        init(chain: DeepSeekV41NativeChain, geometries: [DeepSeekV41AttentionGeometry], capacity: Int) throws {
            self.capacity = capacity
            let device = chain.runtime.device
            let c = chain.config
            let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
                headDimension: c.attentionHeadDimension)
            let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
                headDimension: c.attentionHeadDimension)
            let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
                indexHeadDimension: c.indexHeadDimension)
            for block in geometries.indices {
                windows.append(
                    try DeepSeekV41NativeChainStorage(
                        device: device, bytes: c.slidingWindow * windowRowBytes,
                        label: "v41c.window.\(block)"))
                let geometry = geometries[block]
                guard geometry.mode == .full, geometry.compressionRatio > 0 else { continue }
                let rows = Self.compressedRows(geometry, capacity)
                compressed[block] = try DeepSeekV41NativeChainStorage(
                    device: device, bytes: rows * compressedRowBytes,
                    label: "v41c.compressed.\(block)")
                indexKeys[block] = try DeepSeekV41NativeChainStorage(
                    device: device, bytes: rows * indexKeyRowBytes,
                    label: "v41c.indexKeys.\(block)")
                compressedCount[block] = 0
                indexKeyCount[block] = 0
                if geometry.compressionRatio > 1 {
                    let state = try DeepSeekV41NativeChainStorage(
                        device: device,
                        bytes: 2 * geometry.compressionRatio * c.attentionHeadDimension * 4,
                        label: "v41c.compressor.\(block)")
                    compressorState[block] = state
                }
            }
            _indexScores = try DeepSeekV41NativeChainStorage(
                device: device, bytes: (capacity + 1) * 4, label: "v41c.indexScores")
            _candidateMask = try DeepSeekV41NativeChainStorage(
                device: device, bytes: capacity + 1, label: "v41c.candidateMask")
            _candidateBlockScores = try DeepSeekV41NativeChainStorage(
                device: device,
                bytes: Self.candidateBlockScoreBytes(config: c, positions: capacity),
                label: "v41c.candidateBlockScores")
        }

        /// Grows ONLY context-dependent buffers (`compressed`, `indexKeys`,
        /// `indexScores`, `candidateMask`, `candidateBlockScores`) to
        /// `newCapacity`, releasing each layer's old backing and MLX views
        /// immediately before allocating the next so peak memory never doubles.
        /// Fixed `windows` and `compressorState` are never touched or copied.
        func grow(
            to newCapacity: Int,
            chain: DeepSeekV41NativeChain,
            geometries: [DeepSeekV41AttentionGeometry],
            state: inout DeepSeekV41GenerationState
        ) throws {
            guard newCapacity > capacity else { return }
            let device = chain.runtime.device
            let c = chain.config
            let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
                headDimension: c.attentionHeadDimension)
            let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
                indexHeadDimension: c.indexHeadDimension)

            // Drop shared runtime views pointing at old KV backings before
            // replacing per-layer storages so each old Backing frees promptly.
            state.shared.publishedCompressed = nil
            state.shared.publishedIndexKeys = nil

            for block in compressed.keys.sorted() {
                let geometry = geometries[block]
                let rows = Self.compressedRows(geometry, newCapacity)
                if compressed[block] != nil {
                    try autoreleasepool {
                        let oldCompressed = compressed[block]!
                        let count = compressedCount[block] ?? 0
                        let grown = try DeepSeekV41NativeChainStorage(
                            device: device, bytes: rows * compressedRowBytes,
                            label: "v41c.compressed.\(block)")
                        let copyBytes = count * compressedRowBytes
                        if copyBytes > 0 {
                            guard copyBytes <= oldCompressed.length, copyBytes <= grown.length
                            else {
                                throw NativeMetalRuntimeError.wrap(
                                    "block \(block)'s compressed KV copy (\(copyBytes) B) "
                                        + "exceeds storage")
                            }
                            grown.pointer.copyMemory(
                                from: oldCompressed.pointer, byteCount: copyBytes)
                        }
                        state.caches[block].compressedRows = nil
                        compressed[block] = grown
                    }
                    MLX.Memory.clearCache()
                }
                if indexKeys[block] != nil {
                    try autoreleasepool {
                        let oldKeys = indexKeys[block]!
                        let keyCount = indexKeyCount[block] ?? 0
                        let grown = try DeepSeekV41NativeChainStorage(
                            device: device, bytes: rows * indexKeyRowBytes,
                            label: "v41c.indexKeys.\(block)")
                        let copyBytes = keyCount * indexKeyRowBytes
                        if copyBytes > 0 {
                            guard copyBytes <= oldKeys.length, copyBytes <= grown.length else {
                                throw NativeMetalRuntimeError.wrap(
                                    "block \(block)'s index keys copy (\(copyBytes) B) "
                                        + "exceeds storage")
                            }
                            grown.pointer.copyMemory(from: oldKeys.pointer, byteCount: copyBytes)
                        }
                        state.caches[block].indexKeyRows = nil
                        indexKeys[block] = grown
                    }
                    MLX.Memory.clearCache()
                }
            }

            // Scoring scratch buffers carry no cross-pass state; release old
            // allocations strictly before allocating the larger ones.
            _indexScores = nil
            _candidateMask = nil
            _candidateBlockScores = nil
            _indexScores = try DeepSeekV41NativeChainStorage(
                device: device, bytes: (newCapacity + 1) * 4, label: "v41c.indexScores")
            _candidateMask = try DeepSeekV41NativeChainStorage(
                device: device, bytes: newCapacity + 1, label: "v41c.candidateMask")
            _candidateBlockScores = try DeepSeekV41NativeChainStorage(
                device: device,
                bytes: Self.candidateBlockScoreBytes(config: c, positions: newCapacity),
                label: "v41c.candidateBlockScores")
            capacity = newCapacity
            // Re-attach zero-copy views on the grown storages so `state` stays
            // consistent even if a caller falls back before `exportState`.
            for block in compressed.keys.sorted() {
                if let rows = compressed[block] {
                    let count = compressedCount[block] ?? 0
                    state.caches[block].compressedRows =
                        count > 0
                        ? DeepSeekV41CompressedRows(
                            rows.view([count, compressedRowBytes], dtype: .uint8)) : nil
                }
                if let keys = indexKeys[block] {
                    let keyCount = indexKeyCount[block] ?? 0
                    state.caches[block].indexKeyRows =
                        keyCount > 0
                        ? DeepSeekV41CompressedRows(
                            keys.view([keyCount, indexKeyRowBytes], dtype: .uint8)) : nil
                }
            }
        }
    }

    // MARK: - Binding MLX arrays

    private struct Wrapped {
        weak var owner: MLXArray?
        let buffer: MTLBuffer
        let offset: Int
    }

    /// Whether `array` is wrapped already.
    func isBound(_ array: MLXArray) -> Bool {
        wrapped[ObjectIdentifier(array)]?.owner === array
    }

    /// A Metal buffer over an evaluated, row-contiguous MLX array's bytes,
    /// wrapped once for as long as the array lives.
    func bind(_ array: MLXArray) throws -> (buffer: MTLBuffer, offset: Int) {
        let key = ObjectIdentifier(array)
        if let hit = wrapped[key], hit.owner === array { return (hit.buffer, hit.offset) }
        if array.nbytes <= 4096 {
            // A small vector (the mixes' scales, a norm's weight) is copied:
            // `Data` keeps up to 14 bytes inline, so a no-copy view of one
            // would point at a temporary.
            let data = array.asData(access: .copy).data
            guard
                let made = data.withUnsafeBytes({ raw in
                    runtime.device.makeBuffer(
                        bytes: raw.baseAddress!, length: Swift.max(16, raw.count),
                        options: .storageModeShared)
                })
            else { throw NativeMetalRuntimeError.wrap("a \(array.shape) vector could not be copied") }
            wrapped[key] = Wrapped(owner: array, buffer: made, offset: 0)
            return (made, 0)
        }
        let wrapStarted = MonotonicClock.now()
        defer {
            let seconds = MonotonicClock.seconds(since: wrapStarted)
            record { $0.wrapSeconds += seconds }
        }
        let evalStarted = MonotonicClock.now()
        let data = array.asData(access: .noCopy)
        let evalSeconds = MonotonicClock.seconds(since: evalStarted)
        record { $0.evalSeconds += evalSeconds }
        var expected = 1
        for (dimension, stride) in zip(data.shape, data.strides).reversed() {
            guard dimension == 1 || stride == expected else {
                throw NativeMetalRuntimeError.wrap("a \(array.shape) weight is not row-contiguous")
            }
            expected *= dimension
        }
        guard
            let made = data.data.withUnsafeBytes({ raw -> (buffer: MTLBuffer, offset: Int)? in
                guard let base = raw.baseAddress else { return nil }
                return runtime.wrapNoCopy(base, count: Swift.max(1, array.nbytes))
            })
        else { throw NativeMetalRuntimeError.wrap("a \(array.shape) weight could not be wrapped") }
        wrapped[key] = Wrapped(owner: array, buffer: made.buffer, offset: made.offset)
        record { $0.wraps += 1 }
        return made
    }

    static func metalType(_ array: MLXArray) throws -> String {
        switch array.dtype {
        case .bfloat16: return "bfloat"
        case .float32: return "float"
        default:
            throw NativeMetalRuntimeError.wrap("the chain takes no \(array.dtype) weight")
        }
    }

    /// An evaluated array's values as float32 on the host, without a GPU op.
    static func hostFloats(_ array: MLXArray) throws -> [Float] {
        switch array.dtype {
        case .float32:
            return array.asArray(Float.self)
        case .bfloat16:
            let data = array.asData(access: .copy).data
            return data.withUnsafeBytes { raw in
                raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
            }
        default:
            throw NativeMetalRuntimeError.wrap("the chain reads no \(array.dtype) vector")
        }
    }

    // MARK: - Encoding

    enum Argument {
        case buffer(MTLBuffer, Int)
        case uint(UInt32)
        case int(Int32)
        case float(Float)
        case ints([Int32])
        case floats([Float])
    }

    func dispatch(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ arguments: [Argument],
        threads grid: (Int, Int, Int), group: Int, threadgroups: Bool = false
    ) throws {
        encoder.setComputePipelineState(try runtime.pipeline(name))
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

    typealias Slot = (buffer: MTLBuffer, offset: Int)

    func slot(_ buffer: MTLBuffer, _ offset: Int = 0) -> Slot { (buffer, offset) }

    func actQuant(
        _ e: MTLComputeCommandEncoder, _ type: String, _ input: Slot, _ output: Slot, count: Int
    ) throws {
        let blocks = count / 32
        try dispatch(
            e, DeepSeekV41NativeChainKernels.actQuantName(type),
            [
                .buffer(input.buffer, input.offset), .ints([Int32(blocks), 32]),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    func fp4(
        _ e: MTLComputeCommandEncoder, compressed: Bool, _ input: Slot, _ output: Slot, count: Int
    ) throws {
        let width = compressed ? 16 : 32
        let blocks = count / width
        try dispatch(
            e,
            compressed
                ? DeepSeekV41NativeChainKernels.fp4CompressedName
                : DeepSeekV41NativeChainKernels.fp4IndexName,
            [
                .buffer(input.buffer, input.offset), .ints([Int32(blocks), Int32(width)]),
                .buffer(output.buffer, output.offset),
            ],
            threads: (128, compressed ? (blocks + 7) / 8 : (blocks + 3) / 4, 1), group: 128)
    }

    func matvecF32(
        _ e: MTLComputeCommandEncoder, input: Slot, inputType: String, weight: MLXArray,
        output: Slot
    ) throws {
        let bound = try bind(weight)
        let rows = weight.shape[0]
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.matvecName(inputType, try Self.metalType(weight)),
            [
                .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                .ints([Int32(rows), Int32(weight.shape[1])]),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (rows + 7) / 8, 1), group: 128)
    }

    func rmsNorm(
        _ e: MTLComputeCommandEncoder, input: Slot, inputType: String, weight: MLXArray,
        output: Slot, count: Int, epsilon: Float, rows: Int = 1
    ) throws {
        let bound = try bind(weight)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.rmsNormName(inputType, try Self.metalType(weight)),
            [
                .buffer(input.buffer, input.offset), .buffer(bound.buffer, bound.offset),
                .buffer(output.buffer, output.offset), .uint(UInt32(count)),
                .float(Float(1.0 / Double(count))), .float(epsilon),
            ],
            threads: (rows, 1, 1), group: DeepSeekV41NativeChainKernels.reductionThreads,
            threadgroups: true)
    }

    func rope(
        _ e: MTLComputeCommandEncoder, _ data: Slot, vectors: Int, width: Int,
        table: DeepSeekV41RotaryTable, position: Int, inverse: Bool = false
    ) throws {
        let row = try table.row(position: position)
        let half = table.dimension / 2
        let headWidth = width - table.dimension
        let work = headWidth + half
        let group = Swift.min(256, Swift.max(32, ((work + 31) / 32) * 32))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.ropeName,
            [
                .buffer(data.buffer, data.offset), .ints([1, Int32(vectors), Int32(width)]),
                .floats(row.cosines), .ints([1, Int32(half)]),
                .floats(inverse ? row.sines.map(-) : row.sines), .int(Int32(headWidth)),
                .buffer(data.buffer, data.offset),
            ], threads: (((work + group - 1) / group) * group, vectors, 1), group: group)
    }

    func ropeMultiRow(
        _ e: MTLComputeCommandEncoder, _ data: Slot, rows: Int, vectors: Int, width: Int,
        table: DeepSeekV41RotaryTable, startPosition: Int, inverse: Bool = false
    ) throws {
        let half = table.dimension / 2
        var cosines = [Float]()
        var sines = [Float]()
        cosines.reserveCapacity(rows * half)
        sines.reserveCapacity(rows * half)
        for r in 0..<rows {
            let row = try table.row(position: startPosition + r)
            cosines.append(contentsOf: row.cosines)
            if inverse {
                sines.append(contentsOf: row.sines.map(-))
            } else {
                sines.append(contentsOf: row.sines)
            }
        }
        let headWidth = width - table.dimension
        let work = headWidth + half
        let group = Swift.min(256, Swift.max(32, ((work + 31) / 32) * 32))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.ropeName,
            [
                .buffer(data.buffer, data.offset),
                .ints([Int32(rows), Int32(vectors), Int32(width)]),
                .floats(cosines), .ints([Int32(rows), Int32(half)]),
                .floats(sines), .int(Int32(headWidth)),
                .buffer(data.buffer, data.offset),
            ], threads: (((work + group - 1) / group) * group, vectors, rows), group: group)
    }

    func packWindowRow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, headDimension: Int
    ) throws {
        let blocks = headDimension / DeepSeekV41PackedKV.windowBlockSize
        try dispatch(
            e, "v41c_pack_window_row",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(headDimension)),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    func unpackWindow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, rows: Int, headDimension: Int
    ) throws {
        guard rows > 0 else { return }
        try dispatch(
            e, "v41c_unpack_window_fp8_32",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(headDimension)), .uint(UInt32(rows)),
            ], threads: (headDimension, rows, 1), group: Swift.min(256, headDimension))
    }

    func packCompressedRow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, headDimension: Int
    ) throws {
        let blocks = headDimension / DeepSeekV41PackedKV.compressedBlockSize
        try dispatch(
            e, "v41c_pack_compressed_row",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(headDimension)),
            ], threads: (128, (blocks + 7) / 8, 1), group: 128)
    }

    func packIndexKeyRow(
        _ e: MTLComputeCommandEncoder, input: Slot, output: Slot, row: Int, indexHeadDimension: Int
    ) throws {
        let blocks = indexHeadDimension / DeepSeekV41PackedKV.indexKeyBlockSize
        try dispatch(
            e, "v41c_pack_index_key_row",
            [
                .buffer(input.buffer, input.offset), .buffer(output.buffer, output.offset),
                .uint(UInt32(row)), .uint(UInt32(indexHeadDimension)),
            ], threads: (128, (blocks + 3) / 4, 1), group: 128)
    }

    func blockFP8(
        _ e: MTLComputeCommandEncoder, _ weights: BlockFP8Weights, input: Slot, output: Slot,
        inputElement: DeepSeekV41NativeBlockFP8.Element = .bfloat16,
        outputElement: DeepSeekV41NativeBlockFP8.Element = .bfloat16
    ) throws {
        let packed = try bind(weights.packed)
        let scales = try bind(weights.expandedScales)
        try blockFP8.encode(
            e, rows: weights.outFeatures, columns: weights.inFeatures, packed: packed.buffer,
            packedOffset: packed.offset, scales: scales.buffer, scaleOffset: scales.offset,
            scaleLayout: .expanded, input: input.buffer, inputOffset: input.offset,
            inputElement: inputElement, output: output.buffer, outputOffset: output.offset,
            outputElement: outputElement)
    }

    private func blockFP8Pair(
        _ e: MTLComputeCommandEncoder, _ first: BlockFP8Weights, _ second: BlockFP8Weights,
        input: Slot, firstOutput: Slot, secondOutput: Slot
    ) throws {
        func paired(_ weights: BlockFP8Weights, _ output: Slot) throws
            -> DeepSeekV41NativeBlockFP8.PairedWeight
        {
            let packed = try bind(weights.packed)
            let scales = try bind(weights.expandedScales)
            return DeepSeekV41NativeBlockFP8.PairedWeight(
                rows: weights.outFeatures, packed: packed.buffer, packedOffset: packed.offset,
                scales: scales.buffer, scaleOffset: scales.offset, output: output.buffer,
                outputOffset: output.offset)
        }
        guard first.inFeatures == second.inFeatures else {
            throw NativeMetalRuntimeError.wrap("a paired product needs one input width")
        }
        try blockFP8.encodePair(
            e, columns: first.inFeatures, first: try paired(first, firstOutput),
            second: try paired(second, secondOutput), scaleLayout: .expanded,
            input: input.buffer, inputOffset: input.offset, inputElement: .bfloat16,
            outputElement: .bfloat16)
    }

    /// `DeepSeekV41HyperConnections.mixes` as its fused path computes it.
    func mixes(
        _ e: MTLComputeCommandEncoder, stream: MTLBuffer, function: MLXArray, scale: MLXArray,
        base: MLXArray, pre: MTLBuffer, post: MTLBuffer, comb: MTLBuffer,
        geometry: DeepSeekV41DenseBlock.HyperGeometry,
        projectedBuffer: MTLBuffer? = nil, rows: Int = 1
    ) throws {
        let m = geometry.multiplicity
        let mixed = m * (m + 2)
        let proj = projectedBuffer ?? scratch.projected
        let fn = try bind(function)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.projectName(try Self.metalType(function)),
            [
                .buffer(stream, 0), .buffer(fn.buffer, fn.offset),
                .ints([Int32(function.shape[0]), Int32(function.shape[1])]),
                .float(geometry.normEpsilon), .buffer(proj, 0),
            ], threads: (256, mixed, rows), group: 256)
        let scaleBound = try bind(scale)
        let baseBound = try bind(base)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.sinkhornName(
                try Self.metalType(scale), try Self.metalType(base), m),
            [
                .buffer(proj, 0), .buffer(scaleBound.buffer, scaleBound.offset),
                .buffer(baseBound.buffer, baseBound.offset), .float(geometry.epsilon),
                .int(Int32(geometry.sinkhornIterations)), .buffer(pre, 0), .buffer(post, 0),
                .buffer(comb, 0),
            ], threads: (32, rows, 1), group: 32)
    }

    /// `DeepSeekV41HyperConnections.contractAndRMSNorm`, fused.
    func contract(
        _ e: MTLComputeCommandEncoder, stream: MTLBuffer, preMix: MTLBuffer, weight: MLXArray,
        output: Slot, rows: Int = 1
    ) throws {
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let bound = try bind(weight)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.contractName(
                try Self.metalType(weight), m, d <= 256 * 24),
            [
                .buffer(stream, 0), .ints([Int32(rows), Int32(m), Int32(d)]), .buffer(preMix, 0),
                .buffer(bound.buffer, bound.offset), .float(config.rmsNormEpsilon),
                .buffer(output.buffer, output.offset),
            ], threads: (256, rows, 1), group: 256)
    }

    /// `DeepSeekV41HyperConnections.expand`, fused.
    func expand(
        _ e: MTLComputeCommandEncoder, branch: MTLBuffer, residual: MTLBuffer, post: MTLBuffer,
        comb: MTLBuffer, output: MTLBuffer, rows: Int = 1
    ) throws {
        let d = config.hiddenSize
        let group = Swift.min(256, Swift.max(32, ((d + 31) / 32) * 32))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.expandName(config.hyperConnectionMultiplicity),
            [
                .buffer(branch, 0), .ints([Int32(rows), Int32(d)]), .buffer(residual, 0),
                .buffer(post, 0), .buffer(comb, 0), .buffer(output, 0),
            ], threads: (((d + group - 1) / group) * group, rows, 1), group: group)
    }

    // MARK: - Command buffers

    /// A command buffer and its open compute encoder. Metal aborts the
    /// process when an encoder is released before `endEncoding`, so one an
    /// error leaves open is ended when its segment goes; nothing is committed
    /// then.
    final class Segment {
        let buffer: MTLCommandBuffer
        let encoder: MTLComputeCommandEncoder
        private var open = true

        init(_ chain: DeepSeekV41NativeChain) throws {
            guard let buffer = chain.runtime.queue.makeCommandBuffer(),
                let encoder = buffer.makeComputeCommandEncoder()
            else { throw NativeMetalRuntimeError.commandBuffer("the chain's queue gave no buffer") }
            self.buffer = buffer
            self.encoder = encoder
            chain.record { $0.commandBuffers += 1 }
        }

        /// A compute encoder on `buffer`, which already holds other work.
        init(encoding buffer: MTLCommandBuffer) throws {
            guard let encoder = buffer.makeComputeCommandEncoder() else {
                throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
            }
            self.buffer = buffer
            self.encoder = encoder
        }

        func endEncoding() {
            guard open else { return }
            open = false
            encoder.endEncoding()
        }

        deinit { endEncoding() }
    }

    /// Commits `segment` and waits for it, and for everything queued before it.
    @discardableResult
    private func commitAndWait(_ segment: Segment, pass: inout Pass) throws -> Double {
        try wait(for: segment, commitForWait(segment), pass: &pass)
    }

    /// Ends and commits `segment`, with a signal for ``wait(for:_:pass:)``.
    func commitForWait(_ segment: Segment) -> DispatchSemaphore {
        segment.endEncoding()
        let done = DispatchSemaphore(value: 0)
        segment.buffer.addCompletedHandler { _ in done.signal() }
        segment.buffer.commit()
        return done
    }

    /// Waits for a committed single-CB `segment` (no prior queued buffers).
    @discardableResult
    func waitSingleCB(for segment: Segment, _ done: DispatchSemaphore) throws -> Double {
        let started = MonotonicClock.now()
        let buffer = segment.buffer
        while buffer.status != .completed, buffer.status != .error {
            _ = done.wait(timeout: .now() + .milliseconds(100))
        }
        guard buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "a chained command buffer ended \(buffer.status.rawValue): "
                    + "\(buffer.error.map { "\($0)" } ?? "no error")")
        }
        let seconds = MonotonicClock.seconds(since: started)
        record { $0.hostWaits += 1 }
        return seconds
    }

    /// Waits for a committed `segment`, and so for everything queued before
    /// it, looking at its status every 100 ms so a failed buffer is reported
    /// rather than waited on forever; then releases the previous tail's pins.
    @discardableResult
    private func wait(for segment: Segment, _ done: DispatchSemaphore, pass: inout Pass) throws
        -> Double
    {
        let started = MonotonicClock.now()
        let buffer = segment.buffer
        while buffer.status != .completed, buffer.status != .error {
            _ = done.wait(timeout: .now() + .milliseconds(100))
        }
        guard buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "a chained command buffer ended \(buffer.status.rawValue): "
                    + "\(buffer.error.map { "\($0)" } ?? "no error")")
        }
        let seconds = MonotonicClock.seconds(since: started)
        record { $0.hostWaits += 1 }
        if let tail = pass.tail {
            pass.tail = nil
            if tail.status != .completed {
                tail.waitUntilCompleted()
            }
            guard tail.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "a chained expert buffer ended \(tail.status.rawValue): "
                        + "\(tail.error.map { "\($0)" } ?? "no error")")
            }
        }
        for earlier in pass.committed {
            if earlier.status != .completed {
                earlier.waitUntilCompleted()
            }
            guard earlier.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "a chained command buffer ended \(earlier.status.rawValue): "
                        + "\(earlier.error.map { "\($0)" } ?? "no error")")
            }
        }
        pass.committed.removeAll()
        for bytes in pass.pins { bytes.release() }
        pass.pins.removeAll()
        pass.retained.removeAll()
        return seconds
    }

    /// Waits for a mid-CB `MTLSharedEvent` router signal on `frontBuffer`
    /// (allowing the fused `shared` encoder after it in the same CB to keep
    /// running on GPU), verifies all earlier command buffers completed, and
    /// releases the previous block's pins.
    @discardableResult
    private func waitForRouterEvent(
        value: UInt64, semaphore: DispatchSemaphore, buffer: MTLCommandBuffer,
        pass: inout Pass
    ) throws -> Double {
        let started = MonotonicClock.now()
        while chainEvent.signaledValue < value,
            buffer.status != .completed, buffer.status != .error
        {
            _ = semaphore.wait(timeout: .now() + .milliseconds(100))
        }
        guard buffer.status != .error else {
            throw NativeMetalRuntimeError.commandBuffer(
                "a chained command buffer ended \(buffer.status.rawValue): "
                    + "\(buffer.error.map { "\($0)" } ?? "no error")")
        }
        let seconds = MonotonicClock.seconds(since: started)
        record { $0.hostWaits += 1 }
        if let tail = pass.tail {
            pass.tail = nil
            if tail.status != .completed {
                tail.waitUntilCompleted()
            }
            guard tail.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "a chained expert buffer ended \(tail.status.rawValue): "
                        + "\(tail.error.map { "\($0)" } ?? "no error")")
            }
        }
        for earlier in pass.committed {
            if earlier.status != .completed {
                earlier.waitUntilCompleted()
            }
            guard earlier.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "a chained command buffer ended \(earlier.status.rawValue): "
                        + "\(earlier.error.map { "\($0)" } ?? "no error")")
            }
        }
        pass.committed.removeAll()
        for bytes in pass.pins { bytes.release() }
        pass.pins.removeAll()
        pass.retained.removeAll()
        return seconds
    }

    /// Waits for a mid-CB `MTLSharedEvent` pre-attention guess signal without
    /// touching `pass.committed`.
    @discardableResult
    private func waitForGuessEvent(
        value: UInt64, semaphore: DispatchSemaphore, buffer: MTLCommandBuffer
    ) throws -> Double {
        let started = MonotonicClock.now()
        while chainEvent.signaledValue < value,
            buffer.status != .completed, buffer.status != .error
        {
            _ = semaphore.wait(timeout: .now() + .milliseconds(100))
        }
        guard buffer.status != .error else {
            throw NativeMetalRuntimeError.commandBuffer(
                "a chained guess command buffer ended \(buffer.status.rawValue): "
                    + "\(buffer.error.map { "\($0)" } ?? "no error")")
        }
        let seconds = MonotonicClock.seconds(since: started)
        record {
            $0.hostWaits += 1
            $0.guessWaits += 1
        }
        return seconds
    }

    /// Encodes the pre-attention router prediction into `scratch.preAttn*`.
    private func encodePreAttnRouter(
        _ encoder: MTLComputeCommandEncoder, stream: MTLBuffer,
        hyper: DeepSeekV41DenseBlock.HyperWeights, weights: DeepSeekV41BlockWeights,
        experts: Int
    ) throws {
        let s = scratch
        try contract(
            encoder, stream: stream, preMix: s.attentionPre,
            weight: hyper.feedForwardNorm, output: slot(s.preAttnNormed))
        try matvecF32(
            encoder, input: slot(s.preAttnNormed), inputType: "bfloat",
            weight: weights.gateWeight, output: slot(s.preAttnLogits))
        let bias = try bind(weights.gateBias)
        try dispatch(
            encoder,
            DeepSeekV41NativeChainKernels.routerName(try Self.metalType(weights.gateBias)),
            [
                .buffer(s.preAttnLogits, 0), .buffer(bias.buffer, bias.offset),
                .buffer(s.preAttnScores, 0), .buffer(s.preAttnRanked, 0),
                .uint(UInt32(experts)), .float(DeepSeekV41Router.softplusThreshold),
            ], threads: (experts, 1, 1), group: Swift.min(256, experts))
    }

    // MARK: - A pass

    struct UnpackedCompressedKey: Equatable {
        let sourceBlock: Int
        let selectionBlock: Int
        let headDimension: Int
        let windowSize: Int
        let selectedCount: Int
        let compressionRatio: Int
    }

    private struct Pass {
        let position: Int
        let windowRow: [Int]
        var stream = 0
        var publishedCompressed: Int?
        var publishedKeys: Int?
        /// Metadata describing the selection currently residing in
        /// `scratch.selectedIndices` (selected on GPU with zero host waits).
        var hasSelection = false
        var selectionBlock: Int?
        var selectionCount = 0
        /// Metadata describing the candidate mask currently residing in
        /// `caches.candidateMask`.
        var hasCandidateMask = false
        var candidateMaskLength = 0
        /// Exact identity of the unpacked compressed rows currently sitting in
        /// `scratch.keysAndValues[windowSize * hd * 2 ...]` so consecutive
        /// `.reuse` blocks sharing the same compressed table and selection skip
        /// redundant `v41c_gather_fp4_e4m3_16` dispatches.
        var unpackedCompressed: UnpackedCompressedKey?
        var tail: MTLCommandBuffer?
        var pins = [DeepSeekV41NativeExpertBytes]()
        var retained = [AnyObject]()
        /// Buffers committed ahead of the one the next wait is for.
        var committed = [MTLCommandBuffer]()
    }

    /// Whether `model` can decode on the chain now. A forward trace is
    /// written from the chain's own buffers (``traceStream(_:block:pass:)``
    /// and the calls beside it), so a traced arm compares the chain itself.
    public func serves(_ model: DeepSeekV41Model) -> Bool {
        model.indexObserver == nil && model.profile == nil
            && model.expertActivation == .referenceFP8
    }

    /// One decode pass on the chain, or nil when it is left to MLX (nothing
    /// in `state` has moved then).
    func decode(
        model: DeepSeekV41Model, tokenID: Int, state: inout DeepSeekV41GenerationState,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41Step? {
        let blocks = config.numberOfLayers
        let embedded = try model.source.embeddingRows([tokenID])
        guard serves(model), embedded.dtype == .bfloat16,
            embedded.shape == [1, config.hiddenSize]
        else {
            record {
                $0.fallbackPasses += 1
                $0.fallbackBlocks += blocks
            }
            return nil
        }
        let position = state.nextPosition
        try importIfNeeded(&state, model: model)
        guard let caches else { throw NativeMetalRuntimeError.wrap("the chain holds no caches") }

        var engramRows: [[[Int]]] = []
        if !config.engramLayerIDs.isEmpty {
            guard let indices = state.engramIndices else {
                throw DeepSeekV41Error.engram("this generation carries no Engram row-address source")
            }
            let hashed = try indices.rows(forTokens: [tokenID])
            guard hashed.count == 1, hashed[0].count == config.engramLayerIDs.count else {
                throw DeepSeekV41Error.engram("the row-address source returned the wrong shape")
            }
            engramRows = (0..<config.engramLayerIDs.count).map { [hashed[0][$0]] }
            try model.source.prefetchEngramRows(engramRows)
        }

        // The embedding in every stream, and the identity pre-mix.
        let rowBytes = config.hiddenSize * 2
        let embeddedBytes = embedded.asData(access: .copy).data
        embeddedBytes.withUnsafeBytes { raw in
            for stream in 0..<config.hyperConnectionMultiplicity {
                (scratch.streams[0].contents() + stream * rowBytes).copyMemory(
                    from: raw.baseAddress!, byteCount: rowBytes)
            }
        }
        let identity = scratch.feedForwardPre.contents().bindMemory(
            to: Float.self, capacity: config.hyperConnectionMultiplicity)
        for index in 0..<config.hyperConnectionMultiplicity { identity[index] = index == 0 ? 1 : 0 }

        if let singleCBStep = try trySingleCBDecode(
            model: model, tokenID: tokenID, position: position, caches: caches,
            engramRows: engramRows, state: &state, cancellationCheck: cancellationCheck,
            onBlockCompleted: onBlockCompleted)
        {
            return singleCBStep
        }

        var pass = Pass(
            position: position,
            windowRow: try DeepSeekV41WindowIndices.rows(
                windowSize: config.slidingWindow, sequenceLength: 1, startPosition: position)[0])
        model.trace?.beginPass(startPosition: position, tokenIDs: [tokenID])
        let dsparkTrace = model.dsparkTrace
        let capturesDSparkHiddens =
            (dsparkTrace != nil || model.onDSparkMainHiddens != nil)
            && !config.draftTargetLayerIDs.isEmpty
        var targetLayerOrdinals = [Int: Int](minimumCapacity: config.draftTargetLayerIDs.count)
        if capturesDSparkHiddens {
            for (ord, layerID) in config.draftTargetLayerIDs.enumerated() {
                targetLayerOrdinals[layerID] = ord
            }
        }
        let dsparkBufs = try capturesDSparkHiddens ? resolveDSparkTraceBuffers() : nil
        var dsparkExperts: [[Int]] = dsparkTrace != nil
            ? Array(repeating: [], count: blocks) : []
        defer {
            // An error leaves buffers in flight: let them finish before any pin goes.
            for buffer in pass.committed { buffer.waitUntilCompleted() }
            pass.tail?.waitUntilCompleted()
            for bytes in pass.pins { bytes.release() }
        }
        for block in 0..<blocks {
            try cancellationCheck()
            let ordinal = config.engramLayerIDs.firstIndex(of: block)
            let dsparkTargetSlot: (buffer: MTLBuffer, offsetBytes: Int)? =
                if let dsparkBufs, let targetOrd = targetLayerOrdinals[block] {
                    (dsparkBufs.targetMeans, targetOrd * config.hiddenSize * 2)
                } else {
                    nil
                }
            try autoreleasepool {
                try model.source.withBlock(block, outputDownSource: true) { weights in
                    try runBlock(
                        block, weights: weights, model: model, caches: caches, pass: &pass,
                        engramRows: ordinal.map { engramRows[$0][0] },
                        dsparkTargetMeanSlot: dsparkTargetSlot,
                        onRoutedIDs: dsparkTrace != nil
                            ? { ids in dsparkExperts[block] = ids } : nil)
                }
            }
            onBlockCompleted(block + 1, blocks)
        }

        if let trace = model.trace { traceStream(trace, block: blocks, pass: pass) }
        // The head's contraction and norm, fused with pinned `lm_head` + GPU
        // argmax in a single command buffer when `pinnedHead` is resident, or
        // followed by MLX's streamed `WindowReadAhead` on Floor budgets.
        let finalNorm = try model.source.finalNormWeight()
        let segment = try Segment(self)
        try contract(
            segment.encoder, stream: scratch.streams[pass.stream],
            preMix: scratch.feedForwardPre, weight: finalNorm, output: slot(scratch.normalized))

        let step: DeepSeekV41Step
        let headSeconds: Double
        if let pinnedHead = model.source.pinnedHeadWeight(),
            pinnedHead.shape == [config.vocabularySize, config.hiddenSize],
            pinnedHead.dtype == .bfloat16 || pinnedHead.dtype == .float32,
            let boundHead = try? bind(pinnedHead)
        {
            let headStarted = MonotonicClock.now()
            let slotIndex = 1 - lastHeadLogitsSlot
            headLogitsOwners[slotIndex].value?.detach()
            let logitsBuf = scratch.headLogits[slotIndex]
            let vocab = config.vocabularySize
            let hidden = config.hiddenSize
            try dispatch(
                segment.encoder,
                DeepSeekV41NativeChainKernels.matvecName("bfloat", try Self.metalType(pinnedHead)),
                [
                    .buffer(scratch.normalized, 0), .buffer(boundHead.buffer, boundHead.offset),
                    .ints([Int32(vocab), Int32(hidden)]),
                    .buffer(logitsBuf, 0),
                ], threads: (128, (vocab + 7) / 8, 1), group: 128)
            let argmaxTGs = Swift.min(
                Self.argmaxMaxThreadgroups, Swift.max(1, (vocab + 255) / 256))
            try dispatch(
                segment.encoder, "v41c_argmax_stage1",
                [
                    .buffer(logitsBuf, 0), .buffer(scratch.argmaxPartialVal, 0),
                    .buffer(scratch.argmaxPartialIdx, 0), .buffer(scratch.argmaxPartialNF, 0),
                    .uint(UInt32(vocab)), .uint(UInt32(argmaxTGs)),
                ], threads: (argmaxTGs, 1, 1), group: 256, threadgroups: true)
            try dispatch(
                segment.encoder, "v41c_argmax_stage2",
                [
                    .buffer(scratch.argmaxPartialVal, 0), .buffer(scratch.argmaxPartialIdx, 0),
                    .buffer(scratch.argmaxPartialNF, 0), .buffer(scratch.argmaxOut, 0),
                    .uint(UInt32(argmaxTGs)),
                ], threads: (1, 1, 1), group: 256, threadgroups: true)
            try commitAndWait(segment, pass: &pass)
            let argmaxOut = scratch.argmaxOut.contents().bindMemory(to: UInt32.self, capacity: 2)
            let greedy = Int(argmaxOut[0])
            let nonFinite = argmaxOut[1]
            if nonFinite != 0 {
                let ptr = logitsBuf.contents().bindMemory(to: Float.self, capacity: vocab)
                for index in 0..<vocab where !ptr[index].isFinite {
                    throw DeepSeekV41Error.configuration(
                        "logit \(index) is not finite; refusing to choose a token")
                }
                throw DeepSeekV41Error.configuration(
                    "logit is not finite; refusing to choose a token")
            }
            model.source.recordPinnedHeadServed()
            let box = DeepSeekV41NativeLogitsBuffer(buffer: logitsBuf, count: vocab)
            headLogitsOwners[slotIndex] = WeakLogitsOwner(value: box)
            lastHeadLogitsSlot = slotIndex
            headSeconds = MonotonicClock.seconds(since: headStarted)
            model.trace?.endPass(greedyTokenID: greedy)
            record { $0.nativeHeads += 1 }
            step = DeepSeekV41Step(lazyLogits: box, greedyTokenID: greedy, completedBlocks: blocks)
        } else {
            try commitAndWait(segment, pass: &pass)
            let headStarted = MonotonicClock.now()
            let normalized = MLXArray(
                UnsafeBufferPointer(
                    start: scratch.normalized.contents().bindMemory(
                        to: UInt16.self, capacity: config.hiddenSize),
                    count: config.hiddenSize),
                [1, config.hiddenSize]
            ).view(dtype: .bfloat16)
            let logits = try model.source.logits(normalized: normalized)
            guard logits.shape == [1, config.vocabularySize] else {
                throw DeepSeekV41Error.configuration("the head returned \(logits.shape)")
            }
            let values = logits.asType(.float32).asArray(Float.self)
            headSeconds = MonotonicClock.seconds(since: headStarted)
            let greedy = try DeepSeekV41Model.greedyToken(in: values)
            model.trace?.endPass(greedyTokenID: greedy)
            step = DeepSeekV41Step(logits: values, greedyTokenID: greedy, completedBlocks: blocks)
        }

        exportState(&state, model: model, pass: pass)
        purgeWrapped()
        state.nextPosition = position + 1
        state.consumedTokenIDs.append(tokenID)
        if let dsparkBufs {
            let d = config.hiddenSize
            let targetCount = dsparkBufs.targetCount
            let meanPtr = dsparkBufs.targetMeans.contents().bindMemory(
                to: UInt16.self, capacity: Swift.max(1, targetCount) * d)
            if let dsparkTrace {
                let means = (0..<targetCount).map { ord in
                    Array(UnsafeBufferPointer(start: meanPtr + ord * d, count: d))
                }
                try dsparkTrace.append(
                    position: position, tokenID: tokenID, greedyTokenID: step.greedyTokenID,
                    routedExperts: dsparkExperts, targetHiddenMeansBF16: means)
            }
            if let onDSparkMainHiddens = model.onDSparkMainHiddens {
                let flat = Array(UnsafeBufferPointer(start: meanPtr, count: targetCount * d))
                onDSparkMainHiddens(position, [flat])
            }
        }
        record {
            $0.passes += 1
            $0.nativeBlocks += blocks
            $0.headSeconds += headSeconds
        }
        return step
    }

    /// Runtime-triggered single-CB GPU-indirect MoE decode fast path.
    ///
    /// Activates automatically when every layer has a pinned dense block and a
    /// full-bank resident routed-expert slab (`width == expertCount`), `lm_head`
    /// is pinned, and `trace == nil` (no CPU probe). Encodes all `0..<blocks` +
    /// final RMSNorm + pinned `lm_head` + GPU argmax inside a single Metal
    /// command buffer (`commandBuffers == 1`, `hostWaits == 1`, `0` bit diffs).
    /// Returns `nil` without side effects whenever any residency precondition is
    /// unmet (e.g. streamed runs or after Wave 3C-1 slab shedding).
    private func trySingleCBDecode(
        model: DeepSeekV41Model,
        tokenID: Int,
        position: Int,
        caches: Caches,
        engramRows: [[[Int]]],
        state: inout DeepSeekV41GenerationState,
        cancellationCheck: () throws -> Void,
        onBlockCompleted: (_ completed: Int, _ total: Int) -> Void
    ) throws -> DeepSeekV41Step? {
        guard singleCBMoEEnabled,
            model.trace == nil,
            probe == nil,
            !preAttnRecallProbeEnabled
        else { return nil }
        guard let pinnedHead = model.source.pinnedHeadWeight(),
            pinnedHead.shape == [config.vocabularySize, config.hiddenSize],
            pinnedHead.dtype == .bfloat16 || pinnedHead.dtype == .float32
        else { return nil }

        let blocks = config.numberOfLayers
        let d = config.hiddenSize
        var pinnedBlocks = [DeepSeekV41BlockWeights]()
        pinnedBlocks.reserveCapacity(blocks)
        var blockExpertCounts = [Int]()
        var blockPerToken = [Int]()
        blockExpertCounts.reserveCapacity(blocks)
        blockPerToken.reserveCapacity(blocks)

        for block in 0..<blocks {
            guard let weights = model.source.pinnedBlockWeights(block),
                let nativeSource = weights.experts as? DeepSeekV41NativeExpertSource,
                nativeSource.isFullBankResident
            else { return nil }
            let experts = try config.routedExpertCount(block: block)
            let perToken = try config.expertsPerToken(block: block)
            guard perToken >= 1, perToken <= routed.slotCapacity,
                perToken <= DeepSeekV41NativePass.maximumSlots,
                experts > perToken,
                weights.gateWeight.shape == [experts, d]
            else { return nil }
            pinnedBlocks.append(weights)
            blockExpertCounts.append(experts)
            blockPerToken.append(perToken)
        }

        guard let boundHead = try? bind(pinnedHead),
            routed.prepareIndirectRouted()
        else { return nil }

        var fullBanks = [DeepSeekV41NativeFullBank]()
        fullBanks.reserveCapacity(blocks)
        defer { for bank in fullBanks { bank.release() } }
        for block in 0..<blocks {
            try cancellationCheck()
            let nativeSource = pinnedBlocks[block].experts as! DeepSeekV41NativeExpertSource
            guard let bank = try nativeSource.nativeFullBank(wrap: routed.nativeWrap),
                routed.supportsFullBank(bank)
            else { return nil }
            fullBanks.append(bank)
        }

        let scb = try resolveSingleCBScratch()
        let dsparkTrace = model.dsparkTrace
        let capturesDSparkHiddens =
            (dsparkTrace != nil || model.onDSparkMainHiddens != nil)
            && !config.draftTargetLayerIDs.isEmpty
        var targetLayerOrdinals = [Int: Int](minimumCapacity: config.draftTargetLayerIDs.count)
        if capturesDSparkHiddens {
            for (ord, layerID) in config.draftTargetLayerIDs.enumerated() {
                targetLayerOrdinals[layerID] = ord
            }
        }
        let dsparkBufs = try (dsparkTrace != nil || capturesDSparkHiddens)
            ? resolveDSparkTraceBuffers() : nil
        var engramInfo = [Int: (ordinal: Int, queryWidth: Int)]()
        engramInfo.reserveCapacity(config.engramLayerIDs.count)
        for (ordinal, blockID) in config.engramLayerIDs.enumerated() {
            try cancellationCheck()
            guard let engramWeights = pinnedBlocks[blockID].engram else {
                throw DeepSeekV41Error.engram("block \(blockID) has Engram rows and no weights")
            }
            let staging = scb.engramStaging[ordinal]
            let queryWidth = try prepareEngram(
                engramWeights, rows: engramRows[ordinal][0],
                intoCodes: staging.codes, intoScales: staging.scales)
            engramInfo[blockID] = (ordinal: ordinal, queryWidth: queryWidth)
        }

        // Pre-bind final norm and any explicit bfloat16 `outputDown` before
        // opening the single CB so `encodeAttention` never splits the buffer.
        let finalNorm = try model.source.finalNormWeight()
        _ = try bind(finalNorm)
        for block in 0..<blocks {
            if pinnedBlocks[block].attention.outputDownSource == nil,
                let explicit = pinnedBlocks[block].attention.outputDown,
                !isBound(explicit)
            {
                _ = try bind(explicit)
            }
        }

        let statusPtr = scb.routerStatus.contents().bindMemory(to: UInt32.self, capacity: 1)
        statusPtr[0] = 0

        let savedCompressedCount = caches.compressedCount
        let savedIndexKeyCount = caches.indexKeyCount

        var pass = Pass(
            position: position,
            windowRow: try DeepSeekV41WindowIndices.rows(
                windowSize: config.slidingWindow, sequenceLength: 1, startPosition: position)[0])
        var segment = try Segment(self)
        var committed = false
        defer {
            segment.endEncoding()
            if committed { segment.buffer.waitUntilCompleted() }
        }

        let s = scratch
        let geometry = model.hyperGeometry
        let slotIndex: Int
        let logitsBuf: MTLBuffer
        let vocab = config.vocabularySize

        do {
            for block in 0..<blocks {
                try cancellationCheck()
                try fault?(block, "block")
                let weights = pinnedBlocks[block]
                let hyper = weights.hyper
                let experts = blockExpertCounts[block]
                let perToken = blockPerToken[block]
                var current = pass.stream

                if let info = engramInfo[block], let engramWeights = weights.engram {
                    let staging = scb.engramStaging[info.ordinal]
                    try encodeEngram(
                        segment.encoder, engramWeights, rows: engramRows[info.ordinal][0],
                        queryWidth: info.queryWidth, input: s.streams[current],
                        output: s.streams[1 - current],
                        codesBuffer: staging.codes, scalesBuffer: staging.scales)
                    current = 1 - current
                }
                // Upstream `inference/model.py@314113f8` L1257: DSpark reads
                // `h.mean(dim=2)` after Engram and BEFORE `layer(h, ...)`.
                if let dsparkBufs, let targetOrd = targetLayerOrdinals[block] {
                    try dispatch(
                        segment.encoder, "v41c_stream_mean_bf16",
                        [
                            .buffer(s.streams[current], 0),
                            .buffer(dsparkBufs.targetMeans, targetOrd * d * 2),
                            .uint(UInt32(d)),
                            .uint(UInt32(config.hyperConnectionMultiplicity)),
                        ], threads: (d, 1, 1), group: Swift.min(256, d))
                }
                try mixes(
                    segment.encoder, stream: s.streams[current],
                    function: hyper.attentionFunction, scale: hyper.attentionScale,
                    base: hyper.attentionBase, pre: s.attentionPre, post: s.attentionPost,
                    comb: s.attentionComb, geometry: geometry)
                try contract(
                    segment.encoder, stream: s.streams[current], preMix: s.feedForwardPre,
                    weight: hyper.attentionNorm, output: slot(s.attentionInput))
                try encodeAttention(
                    &segment, block: block, weights: weights.attention, model: model,
                    caches: caches, pass: &pass)
                try expand(
                    segment.encoder, branch: s.attended, residual: s.streams[current],
                    post: s.attentionPost, comb: s.attentionComb, output: s.streams[1 - current])
                current = 1 - current
                try mixes(
                    segment.encoder, stream: s.streams[current],
                    function: hyper.feedForwardFunction, scale: hyper.feedForwardScale,
                    base: hyper.feedForwardBase, pre: s.feedForwardPre,
                    post: s.feedForwardPost, comb: s.feedForwardComb, geometry: geometry)
                let input = routed.chainInput
                try contract(
                    segment.encoder, stream: s.streams[current], preMix: s.attentionPre,
                    weight: hyper.feedForwardNorm, output: slot(input))

                // Router logits + scores/ranked + GPU Top-K selection.
                try matvecF32(
                    segment.encoder, input: slot(input), inputType: "bfloat",
                    weight: weights.gateWeight, output: slot(s.routerLogits))
                let bias = try bind(weights.gateBias)
                try dispatch(
                    segment.encoder,
                    DeepSeekV41NativeChainKernels.routerName(try Self.metalType(weights.gateBias)),
                    [
                        .buffer(s.routerLogits, 0), .buffer(bias.buffer, bias.offset),
                        .buffer(s.routerScores, 0), .buffer(s.routerRanked, 0),
                        .uint(UInt32(experts)), .float(DeepSeekV41Router.softplusThreshold),
                    ], threads: (experts, 1, 1), group: Swift.min(256, experts))
                try dispatch(
                    segment.encoder, "v41c_router_topk_select",
                    [
                        .buffer(s.routerScores, 0), .buffer(s.routerRanked, 0),
                        .buffer(scb.selectedExperts, 0), .buffer(scb.selectedWeights, 0),
                        .buffer(scb.routerStatus, 0),
                        .uint(UInt32(experts)), .uint(UInt32(perToken)),
                        .uint((config.normalizedTopK && perToken > 1) ? 1 : 0),
                        .float(config.routingScale),
                        .float(DeepSeekV41Router.normalizationEpsilon),
                    ], threads: (1, 1, 1), group: 32, threadgroups: true)
                if dsparkTrace != nil, let dsparkBufs {
                    try dispatch(
                        segment.encoder, "v41c_copy_u32",
                        [
                            .buffer(scb.selectedExperts, 0),
                            .buffer(dsparkBufs.routedExperts, block * dsparkBufs.expertsPerToken * 4),
                            .uint(UInt32(perToken)),
                        ], threads: (perToken, 1, 1), group: Swift.min(32, perToken))
                }

                // Shared expert + GPU-indirect full-bank routed experts + combine + expand.
                try encodeShared(segment.encoder, weights: weights, input: input)
                try fault?(block, "shared")
                try routed.encodeIndirectChainRouted(
                    on: segment.encoder, bank: fullBanks[block],
                    selectedExperts: scb.selectedExperts, selectedWeights: scb.selectedWeights,
                    slots: perToken, swiGLULimit: config.swiGLULimit, isConcurrent: false)
                try fault?(block, "tail")
                try dispatch(
                    segment.encoder, "v41c_moe_combine",
                    [
                        .buffer(routed.chainRoutedSum, 0), .buffer(s.sharedOut, 0),
                        .buffer(s.moeOut, 0), .uint(UInt32(d)),
                    ], threads: (d, 1, 1), group: 256)
                try expand(
                    segment.encoder, branch: s.moeOut, residual: s.streams[current],
                    post: s.feedForwardPost, comb: s.feedForwardComb,
                    output: s.streams[1 - current])
                pass.stream = 1 - current
            }

            // Final RMSNorm + pinned `lm_head` + GPU argmax inside the SAME CB.
            try contract(
                segment.encoder, stream: s.streams[pass.stream], preMix: s.feedForwardPre,
                weight: finalNorm, output: slot(s.normalized))
            slotIndex = 1 - lastHeadLogitsSlot
            headLogitsOwners[slotIndex].value?.detach()
            logitsBuf = s.headLogits[slotIndex]
            try dispatch(
                segment.encoder,
                DeepSeekV41NativeChainKernels.matvecName("bfloat", try Self.metalType(pinnedHead)),
                [
                    .buffer(s.normalized, 0), .buffer(boundHead.buffer, boundHead.offset),
                    .ints([Int32(vocab), Int32(d)]),
                    .buffer(logitsBuf, 0),
                ], threads: (128, (vocab + 7) / 8, 1), group: 128)
            let argmaxTGs = Swift.min(
                Self.argmaxMaxThreadgroups, Swift.max(1, (vocab + 255) / 256))
            try dispatch(
                segment.encoder, "v41c_argmax_stage1",
                [
                    .buffer(logitsBuf, 0), .buffer(s.argmaxPartialVal, 0),
                    .buffer(s.argmaxPartialIdx, 0), .buffer(s.argmaxPartialNF, 0),
                    .uint(UInt32(vocab)), .uint(UInt32(argmaxTGs)),
                ], threads: (argmaxTGs, 1, 1), group: 256, threadgroups: true)
            try dispatch(
                segment.encoder, "v41c_argmax_stage2",
                [
                    .buffer(s.argmaxPartialVal, 0), .buffer(s.argmaxPartialIdx, 0),
                    .buffer(s.argmaxPartialNF, 0), .buffer(s.argmaxOut, 0),
                    .uint(UInt32(argmaxTGs)),
                ], threads: (1, 1, 1), group: 256, threadgroups: true)

            let done = commitForWait(segment)
            committed = true
            let waited = try wait(for: segment, done, pass: &pass)
            record { $0.blockWaitSeconds += waited }
        } catch {
            caches.compressedCount = savedCompressedCount
            caches.indexKeyCount = savedIndexKeyCount
            throw error
        }

        let routerStatus = statusPtr[0]
        if (routerStatus & 1) != 0 {
            caches.compressedCount = savedCompressedCount
            caches.indexKeyCount = savedIndexKeyCount
            throw DeepSeekV41Error.experts("router: produced a non-finite score")
        }
        if (routerStatus & 2) != 0 {
            caches.compressedCount = savedCompressedCount
            caches.indexKeyCount = savedIndexKeyCount
            throw DeepSeekV41Error.experts("router: selected scores cannot be normalized")
        }

        let headStarted = MonotonicClock.now()
        let argmaxOut = s.argmaxOut.contents().bindMemory(to: UInt32.self, capacity: 2)
        let greedy = Int(argmaxOut[0])
        let nonFinite = argmaxOut[1]
        if nonFinite != 0 {
            caches.compressedCount = savedCompressedCount
            caches.indexKeyCount = savedIndexKeyCount
            let ptr = logitsBuf.contents().bindMemory(to: Float.self, capacity: vocab)
            for index in 0..<vocab where !ptr[index].isFinite {
                throw DeepSeekV41Error.configuration(
                    "logit \(index) is not finite; refusing to choose a token")
            }
            throw DeepSeekV41Error.configuration(
                "logit is not finite; refusing to choose a token")
        }

        for block in 0..<blocks {
            model.source.recordPinnedBlockServed(block)
            fullBanks[block].recordRoutedPass(expertsPerToken: blockPerToken[block])
            onBlockCompleted(block + 1, blocks)
        }
        model.source.recordPinnedHeadServed()
        let box = DeepSeekV41NativeLogitsBuffer(buffer: logitsBuf, count: vocab)
        headLogitsOwners[slotIndex] = WeakLogitsOwner(value: box)
        lastHeadLogitsSlot = slotIndex
        let headSeconds = MonotonicClock.seconds(since: headStarted)

        exportState(&state, model: model, pass: pass)
        purgeWrapped()
        state.nextPosition = position + 1
        state.consumedTokenIDs.append(tokenID)
        if let dsparkBufs {
            let meanPtr = dsparkBufs.targetMeans.contents().bindMemory(
                to: UInt16.self, capacity: Swift.max(1, dsparkBufs.targetCount) * d)
            if let dsparkTrace {
                let k = dsparkBufs.expertsPerToken
                let expPtr = dsparkBufs.routedExperts.contents().bindMemory(
                    to: UInt32.self, capacity: blocks * k)
                let routed = (0..<blocks).map { b in
                    (0..<k).map { Int(expPtr[b * k + $0]) }
                }
                let means = (0..<dsparkBufs.targetCount).map { ord in
                    Array(UnsafeBufferPointer(start: meanPtr + ord * d, count: d))
                }
                try dsparkTrace.append(
                    position: position, tokenID: tokenID, greedyTokenID: greedy,
                    routedExperts: routed, targetHiddenMeansBF16: means)
            }
            if let onDSparkMainHiddens = model.onDSparkMainHiddens, capturesDSparkHiddens {
                let flat = Array(UnsafeBufferPointer(start: meanPtr, count: dsparkBufs.targetCount * d))
                onDSparkMainHiddens(position, [flat])
            }
        }
        record {
            $0.passes += 1
            $0.singleCBPasses += 1
            $0.nativeBlocks += blocks
            $0.nativeHeads += 1
            $0.headSeconds += headSeconds
        }
        return DeepSeekV41Step(lazyLogits: box, greedyTokenID: greedy, completedBlocks: blocks)
    }

    func purgeWrapped() {
        wrapped = wrapped.filter { $0.value.owner != nil }
    }

    // MARK: - The forward trace

    /// `count` values of `buffer`, bfloat16 or float32, widened to float32.
    private func values(_ buffer: MTLBuffer, _ count: Int, bf16: Bool) -> [Float] {
        bf16
            ? (0..<count).map {
                Float(bitPattern: UInt32(buffer.contents().load(
                    fromByteOffset: $0 * 2, as: UInt16.self)) << 16)
            }
            : (0..<count).map { buffer.contents().load(fromByteOffset: $0 * 4, as: Float.self) }
    }

    /// A buffer's values as an array of `shape` in the type the MLX path
    /// holds them in, for the trace.
    private func traced(_ buffer: MTLBuffer, _ shape: [Int], bf16: Bool) -> MLXArray {
        let array = MLXArray(values(buffer, shape.reduce(1, *), bf16: bf16), shape)
        return bf16 ? array.asType(.bfloat16) : array
    }

    /// The stream entering `block` and the collapse it is handed, once the
    /// previous block's tail has finished: what the MLX path records there.
    private func traceStream(_ trace: DeepSeekV41ForwardTrace, block: Int, pass: Pass) {
        pass.tail?.waitUntilCompleted()
        let m = config.hyperConnectionMultiplicity
        let stream = traced(scratch.streams[pass.stream], [1, m, config.hiddenSize], bf16: true)
        trace.recordStream(block: block, stream: stream[0])
        trace.recordStreamState(
            block: block, stream: stream, preMix: traced(scratch.feedForwardPre, [1, m], bf16: false))
    }

    // MARK: - A block

    private func runBlock(
        _ block: Int, weights: DeepSeekV41BlockWeights, model: DeepSeekV41Model,
        caches: Caches, pass: inout Pass, engramRows: [Int]?,
        dsparkTargetMeanSlot: (buffer: MTLBuffer, offsetBytes: Int)? = nil,
        onRoutedIDs: (([Int]) -> Void)? = nil
    ) throws {
        let s = scratch
        let hyper = weights.hyper
        let geometry = model.hyperGeometry
        // When `wo_a`'s Block-FP8 weight is present, `wo_a` is read directly
        // from that and no bfloat16 copy is evaluated; when only an explicit
        // bfloat16 copy is supplied, MLX starts evaluating it now beside the
        // attention encoded below.
        if weights.attention.outputDownSource == nil,
            let outputDown = weights.attention.outputDown,
            !isBound(outputDown)
        {
            asyncEval(outputDown)
        }
        if let trace = model.trace { traceStream(trace, block: block, pass: pass) }
        // Engram's rows are read before any buffer is open: the read can fail.
        var engram: (weights: DeepSeekV41BlockWeights.Engram, queryWidth: Int)?
        if let engramRows {
            guard let engramWeights = weights.engram else {
                throw DeepSeekV41Error.engram("block \(block) has Engram rows and no weights")
            }
            engram = (engramWeights, try prepareEngram(engramWeights, rows: engramRows))
        }
        // On error, wait for any committed buffers (which may reference this
        // block's weights on streamed blocks) before `withBlock` unwinds. On
        // normal exit, `pass.committed` holds only buffers safe across blocks
        // (routed hit/miss batches and pinned-block `frontCB`s), checked at
        // the next block's wait or pass end.
        let isPinnedBlock = model.source.pinnedBlockWeights(block) != nil
        var blockSucceeded = false
        defer {
            if !blockSucceeded {
                for buffer in pass.committed { buffer.waitUntilCompleted() }
            }
        }
        let d = config.hiddenSize
        let experts = try config.routedExpertCount(block: block)
        let perToken = try config.expertsPerToken(block: block)
        guard weights.gateWeight.shape == [experts, d] else {
            throw DeepSeekV41Error.experts("router: gate weight \(weights.gateWeight.shape)")
        }
        let stagesBlock = preAttnStageTopK > 0 && weights.experts.supportsSpeculativeStaging
        var current = pass.stream
        var guessEventValue: UInt64?
        var guessDone: DispatchSemaphore?
        var guessBuffer: MTLCommandBuffer?
        // Coalesced `frontCB`: `[engram + attnMixes + preAttnRouter]` ->
        // signal `guessVal` -> `[attention + ffMix + realRouter]` ->
        // signal `routerVal` -> `[shared expert]`, all in one Metal command
        // buffer (unless `encodeAttention` splits for lazy `outputDown`).
        var segment = try Segment(self)
        try fault?(block, "block")
        if let engram, let engramRows {
            try encodeEngram(
                segment.encoder, engram.weights, rows: engramRows,
                queryWidth: engram.queryWidth,
                input: s.streams[current], output: s.streams[1 - current])
            current = 1 - current
        }
        if let dsparkTargetMeanSlot {
            try dispatch(
                segment.encoder, "v41c_stream_mean_bf16",
                [
                    .buffer(s.streams[current], 0),
                    .buffer(dsparkTargetMeanSlot.buffer, dsparkTargetMeanSlot.offsetBytes),
                    .uint(UInt32(d)),
                    .uint(UInt32(config.hyperConnectionMultiplicity)),
                ], threads: (d, 1, 1), group: Swift.min(256, d))
        }
        try mixes(
            segment.encoder, stream: s.streams[current], function: hyper.attentionFunction,
            scale: hyper.attentionScale, base: hyper.attentionBase, pre: s.attentionPre,
            post: s.attentionPost, comb: s.attentionComb, geometry: geometry)
        if stagesBlock {
            try encodePreAttnRouter(
                segment.encoder, stream: s.streams[current], hyper: hyper,
                weights: weights, experts: experts)
            try fault?(block, "guess")
            segment.endEncoding()
            nextEventValue &+= 1
            let gVal = nextEventValue
            let gSem = DispatchSemaphore(value: 0)
            chainEvent.notify(eventListener, atValue: gVal) { _, _ in gSem.signal() }
            segment.buffer.encodeSignalEvent(chainEvent, value: gVal)
            guessEventValue = gVal
            guessDone = gSem
            guessBuffer = segment.buffer
            segment = try Segment(encoding: segment.buffer)
        } else if preAttnRecallProbeEnabled {
            try encodePreAttnRouter(
                segment.encoder, stream: s.streams[current], hyper: hyper,
                weights: weights, experts: experts)
        }
        try contract(
            segment.encoder, stream: s.streams[current], preMix: s.feedForwardPre,
            weight: hyper.attentionNorm, output: slot(s.attentionInput))
        try encodeAttention(
            &segment, block: block, weights: weights.attention, model: model, caches: caches,
            pass: &pass)
        try expand(
            segment.encoder, branch: s.attended, residual: s.streams[current],
            post: s.attentionPost, comb: s.attentionComb, output: s.streams[1 - current])
        current = 1 - current
        try mixes(
            segment.encoder, stream: s.streams[current], function: hyper.feedForwardFunction,
            scale: hyper.feedForwardScale, base: hyper.feedForwardBase,
            pre: s.feedForwardPre, post: s.feedForwardPost, comb: s.feedForwardComb,
            geometry: geometry)
        let input = routed.chainInput
        try contract(
            segment.encoder, stream: s.streams[current], preMix: s.attentionPre,
            weight: hyper.feedForwardNorm, output: slot(input))

        // The router's logits and scores, followed by a mid-CB event signal
        // and the shared expert in the SAME command buffer so the host starts
        // expert reads immediately while the GPU executes the shared expert.
        try matvecF32(
            segment.encoder, input: slot(input), inputType: "bfloat", weight: weights.gateWeight,
            output: slot(s.routerLogits))
        let bias = try bind(weights.gateBias)
        try dispatch(
            segment.encoder,
            DeepSeekV41NativeChainKernels.routerName(try Self.metalType(weights.gateBias)),
            [
                .buffer(s.routerLogits, 0), .buffer(bias.buffer, bias.offset),
                .buffer(s.routerScores, 0), .buffer(s.routerRanked, 0), .uint(UInt32(experts)),
                .float(DeepSeekV41Router.softplusThreshold),
            ], threads: (experts, 1, 1), group: Swift.min(256, experts))
        segment.endEncoding()
        nextEventValue &+= 1
        let routerEventValue = nextEventValue
        segment.buffer.encodeSignalEvent(chainEvent, value: routerEventValue)
        let sharedEnc = try Segment(encoding: segment.buffer)
        try encodeShared(sharedEnc.encoder, weights: weights, input: input)
        try fault?(block, "shared")
        sharedEnc.endEncoding()
        let routerDone = DispatchSemaphore(value: 0)
        chainEvent.notify(eventListener, atValue: routerEventValue) { _, _ in routerDone.signal() }
        let frontBuffer = segment.buffer
        var frontDeferredToPass = false
        defer { if !frontDeferredToPass { frontBuffer.waitUntilCompleted() } }
        frontBuffer.commit()
        if let guessEventValue, let guessDone, let guessBuffer {
            let guessWaited = try waitForGuessEvent(
                value: guessEventValue, semaphore: guessDone, buffer: guessBuffer)
            record { $0.guessWaitSeconds += guessWaited }
            let pScores = UnsafeBufferPointer(
                start: s.preAttnScores.contents().bindMemory(to: Float.self, capacity: experts),
                count: experts)
            let pRanked = UnsafeBufferPointer(
                start: s.preAttnRanked.contents().bindMemory(to: Float.self, capacity: experts),
                count: experts)
            if pScores.allSatisfy(\.isFinite), pRanked.allSatisfy(\.isFinite),
                let predicted = try? DeepSeekV41Router.selectToken(
                    scoreValues: pScores, rankedValues: pRanked, start: 0, expertCount: experts,
                    expertsPerToken: perToken, normalizeSelectedWeights: config.normalizedTopK,
                    routingScale: config.routingScale, token: 0)
            {
                let held = model.source.heldRoutedExperts(block: block) ?? []
                let predictedMisses = Array(
                    predicted.ids.filter { !held.contains($0) }.prefix(preAttnStageTopK))
                let led = chainEvent.signaledValue < routerEventValue
                try weights.experts.stage(predictedMisses)
                record {
                    $0.stagedBlocks += 1
                    if led { $0.guessLedBlocks += 1 }
                }
            }
        }
        let waited = try waitForRouterEvent(
            value: routerEventValue, semaphore: routerDone, buffer: frontBuffer, pass: &pass)
        record { $0.blockWaitSeconds += waited }
        let trace = model.trace
        if let trace {
            let m = config.hyperConnectionMultiplicity
            if let engramRows {
                trace.recordEngram(
                    block: block, rows: [engramRows],
                    output: traced(s.streams[1 - pass.stream], [1, m, d], bf16: true))
            }
            let attended = traced(s.attended, [1, d], bf16: true)
            trace.recordAttention(block: block, output: attended[0])
            trace.recordAttentionBranch(block: block, output: attended)
            let g = model.geometries[block]
            if g.compressionRatio > 0, g.mode == .full || g.mode == .reindex {
                let selPtr = s.selectedIndices.contents().bindMemory(
                    to: Int32.self, capacity: Swift.max(1, pass.selectionCount))
                let indices = (0..<pass.selectionCount).map {
                    config.slidingWindow + Int(selPtr[$0])
                }
                let mask: [[Bool]]?
                if g.isCandidateSource, pass.hasCandidateMask {
                    let maskPtr = caches.candidateMask.pointer.bindMemory(
                        to: UInt8.self, capacity: Swift.max(1, pass.candidateMaskLength))
                    mask = [(0..<pass.candidateMaskLength).map { maskPtr[$0] != 0 }]
                } else {
                    mask = nil
                }
                trace.recordIndexSelection(
                    block: block, indices: [indices], offset: config.slidingWindow,
                    candidateMask: mask)
            }
        }

        if let probe {
            if engramRows == nil {
                probe(block, "input", values(s.streams[pass.stream], config.hyperConnectionMultiplicity * d, bf16: true))
            }
            probe(block, "attentionOut", values(s.attentionOut, config.numberOfAttentionHeads * config.attentionHeadDimension, bf16: false))
            probe(block, "attended", values(s.attended, d, bf16: true))
            probe(block, "feedForward", values(input, d, bf16: true))
            probe(block, "scores", values(s.routerScores, experts, bf16: false))
        }
        // The top-k on the host, as the MLX path takes it.
        let scores = UnsafeBufferPointer(
            start: s.routerScores.contents().bindMemory(to: Float.self, capacity: experts),
            count: experts)
        let ranked = UnsafeBufferPointer(
            start: s.routerRanked.contents().bindMemory(to: Float.self, capacity: experts),
            count: experts)
        guard scores.allSatisfy(\.isFinite), ranked.allSatisfy(\.isFinite) else {
            throw DeepSeekV41Error.experts("router: block \(block) produced a non-finite score")
        }
        let chosen = try DeepSeekV41Router.selectToken(
            scoreValues: scores, rankedValues: ranked, start: 0, expertCount: experts,
            expertsPerToken: perToken, normalizeSelectedWeights: config.normalizedTopK,
            routingScale: config.routingScale, token: 0)
        onRoutedIDs?(chosen.ids)
        if preAttnRecallProbeEnabled {
            try recordPreAttnRecall(
                block: block, experts: experts, perToken: perToken,
                actualIDs: chosen.ids, held: model.source.heldRoutedExperts(block: block))
        }
        try weights.experts.prefetch(Array(Set(chosen.ids)).sorted())
        trace?.recordRouting(
            block: block,
            selection: DeepSeekV41Router.Selection(
                ids: [chosen.ids], weights: MLXArray(chosen.weights, [1, perToken]),
                weightValues: [chosen.weights], gathered: [chosen.gathered],
                denominators: [chosen.denominator],
                scores: MLXArray(Array(scores), [1, experts]),
                ranked: MLXArray(Array(ranked), [1, experts]),
                relativeMargins: [chosen.margin], boundaryGapULPs: [chosen.gap]))
        guard let source = weights.experts as? DeepSeekV41NativeExpertSource else {
            throw DeepSeekV41Error.experts("the chain needs a native expert source")
        }

        // The routed experts, their sum with the shared expert, and the expand
        // fused inside `tail`'s existing `.concurrent` compute encoder.
        let takeStarted = MonotonicClock.now()
        defer {
            let seconds = MonotonicClock.seconds(since: takeStarted)
            record { $0.expertTakeSeconds += seconds }
        }
        guard
            let encoded = try routed.encodeChainRouted(
                ids: chosen.ids, weights: chosen.weights, swiGLULimit: config.swiGLULimit,
                source: source, queue: runtime.queue, overlapHits: overlapsHitExperts,
                streamMisses: streamsMisses,
                onHitsCommitted: { hitsBuffer, hitPins in
                    pass.committed.append(hitsBuffer)
                    pass.pins.append(contentsOf: hitPins)
                    record {
                        $0.commandBuffers += 1
                        $0.hitOverlapBlocks += 1
                    }
                },
                onMissBatchCommitted: { missBuffer, missPins in
                    pass.committed.append(missBuffer)
                    pass.pins.append(contentsOf: missPins)
                    record {
                        $0.commandBuffers += 1
                        $0.streamedMissBatches += 1
                    }
                },
                finalTailOps: { tailEncoder in
                    try fault?(block, "tail")
                    tailEncoder.memoryBarrier(scope: .buffers)
                    try dispatch(
                        tailEncoder, "v41c_moe_combine",
                        [
                            .buffer(routed.chainRoutedSum, 0), .buffer(s.sharedOut, 0),
                            .buffer(s.moeOut, 0), .uint(UInt32(d)),
                        ], threads: (d, 1, 1), group: 256)
                    tailEncoder.memoryBarrier(scope: .buffers)
                    try expand(
                        tailEncoder, branch: s.moeOut, residual: s.streams[current],
                        post: s.feedForwardPost, comb: s.feedForwardComb,
                        output: s.streams[1 - current])
                })
        else {
            throw DeepSeekV41Error.experts(
                "the chain's expert source cannot pin block \(block)'s experts at once")
        }
        pass.pins.append(contentsOf: encoded.pins)
        let tail = encoded.tail
        tail.commit()
        record { $0.commandBuffers += 1 }
        pass.tail = tail
        pass.stream = 1 - current
        if let trace {
            tail.waitUntilCompleted()
            let combined = traced(s.moeOut, [1, d], bf16: true)
            trace.recordFeedForward(block: block, output: combined[0])
            trace.recordFeedForwardBranch(block: block, output: combined)
        }
        if isPinnedBlock {
            // Dense weights stay pinned for the entire pass; verify `frontBuffer`
            // (including its fused shared expert encoder) at the next block's
            // wait or pass end without stalling the host here.
            pass.committed.append(frontBuffer)
            frontDeferredToPass = true
        } else {
            if frontBuffer.status != .completed {
                record { $0.sharedLateWaits += 1 }
                frontBuffer.waitUntilCompleted()
            }
            guard frontBuffer.status == .completed else {
                throw NativeMetalRuntimeError.commandBuffer(
                    "block \(block)'s shared expert ended \(frontBuffer.status.rawValue)")
            }
        }
        blockSucceeded = true
    }

    /// The shared expert, as `DeepSeekV41SharedExpert.forward` with the fused
    /// SwiGLU: bfloat16 products, the FP8 round trip, `w2` to bfloat16.
    private func encodeShared(
        _ encoder: MTLComputeCommandEncoder, weights: DeepSeekV41BlockWeights, input: MTLBuffer
    ) throws {
        let s = scratch
        let d = config.hiddenSize
        try actQuant(encoder, "bfloat", slot(input), slot(s.feedForwardRounded), count: d)
        try blockFP8Pair(
            encoder, weights.sharedGate, weights.sharedUp,
            input: slot(s.feedForwardRounded), firstOutput: slot(s.sharedGate),
            secondOutput: slot(s.sharedUp))
        let width = weights.sharedGate.outFeatures
        try dispatch(
            encoder, DeepSeekV41NativeChainKernels.swiGLUName,
            [
                .buffer(s.sharedGate, 0), .ints([1, Int32(width)]), .buffer(s.sharedUp, 0),
                .floats([1]), .float(config.swiGLULimit), .buffer(s.sharedActivation, 0),
            ], threads: (128, (width / 32 + 3) / 4, 1), group: 128)
        try blockFP8(
            encoder, weights.sharedDown, input: slot(s.sharedActivation),
            output: slot(s.sharedOut))
    }

    // MARK: - Attention

    private func encodeAttention(
        _ segment: inout Segment, block: Int, weights w: DeepSeekV41AttentionWeights,
        model: DeepSeekV41Model, caches: Caches, pass: inout Pass
    ) throws {
        let s = scratch
        let g = model.geometries[block]
        let table = model.tables[block]
        let p = pass.position
        let d = config.hiddenSize
        let hd = g.headDimension
        var e = segment.encoder

        try actQuant(e, "bfloat", slot(s.attentionInput), slot(s.rounded), count: d)
        try blockFP8Pair(
            e, w.queryDown, w.keyValue, input: slot(s.rounded), firstOutput: slot(s.queryRaw),
            secondOutput: slot(s.keyValueRaw))
        try rmsNorm(
            e, input: slot(s.queryRaw), inputType: "bfloat", weight: w.queryNorm,
            output: slot(s.queryLatent), count: g.queryLowRank, epsilon: g.normEpsilon)
        try actQuant(e, "bfloat", slot(s.queryLatent), slot(s.queryRounded), count: g.queryLowRank)
        try blockFP8(e, w.queryUp, input: slot(s.queryRounded), output: slot(s.queries))
        try rope(e, slot(s.queries), vectors: g.heads, width: hd, table: table, position: p)
        try rmsNorm(
            e, input: slot(s.keyValueRaw), inputType: "bfloat", weight: w.keyValueNorm,
            output: slot(s.keyValueNormed), count: hd, epsilon: g.normEpsilon)
        try rope(e, slot(s.keyValueNormed), vectors: 1, width: hd, table: table, position: p)
        let window = caches.windows[block]
        try packWindowRow(
            e, input: slot(s.keyValueNormed), output: slot(window.buffer),
            row: p % g.windowSize, headDimension: hd)

        var selectedCount = 0
        if g.compressionRatio > 0 {
            let ratio = g.compressionRatio
            let compressedLength = (p + 1) / ratio
            if g.mode == .full {
                try encodeCompressor(
                    e, block: block, geometry: g, weights: w, table: table, caches: caches,
                    position: p)
                pass.publishedCompressed = block
                pass.publishedKeys = block
                pass.unpackedCompressed = nil
            }
            if g.mode == .full || g.mode == .reindex {
                selectedCount = Swift.min(g.indexTopK, compressedLength)
                pass.hasSelection = true
                pass.selectionBlock = block
                pass.selectionCount = selectedCount
                pass.unpackedCompressed = nil
                if compressedLength <= g.indexTopK {
                    // Every reachable row, in order: the selection
                    // `DeepSeekV41Indexer.select` makes whatever the scores.
                    if selectedCount > 0 {
                        try dispatch(
                            e, "v41c_iota",
                            [.buffer(s.selectedIndices, 0), .uint(UInt32(selectedCount))],
                            threads: (selectedCount, 1, 1), group: Swift.min(256, selectedCount))
                    }
                    if g.isCandidateSource {
                        pass.hasCandidateMask = false
                        pass.candidateMaskLength = 0
                    }
                } else {
                    try encodeScoreAndSelect(
                        e, block: block, geometry: g, weights: w, table: table, caches: caches,
                        pass: &pass, compressedLength: compressedLength)
                }
            } else {
                guard pass.hasSelection, pass.selectionBlock != nil else {
                    throw DeepSeekV41Error.configuration(
                        "block \(block) reuses a Top-K nobody published")
                }
                selectedCount = pass.selectionCount
            }
        }
        // Always unpack the packed FP8+E8M0 window ring into `s.keysAndValues`
        // (`windowSize * hd * 2` B), then gather + unpack any selected FP4+E4M3
        // compressed rows right behind it (skipping on `.reuse` blocks whose
        // compressed source and selection match what is already unpacked).
        try unpackWindow(
            e, input: slot(window.buffer), output: slot(s.keysAndValues),
            rows: g.windowSize, headDimension: hd)
        if selectedCount > 0 {
            let compressedLength = (p + 1) / g.compressionRatio
            guard let source = pass.publishedCompressed,
                let rows = caches.compressed[source],
                (caches.compressedCount[source] ?? 0) >= compressedLength
            else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) needs \(compressedLength) compressed rows and nobody "
                        + "published them")
            }
            let unpackedKey = pass.selectionBlock.map {
                UnpackedCompressedKey(
                    sourceBlock: source, selectionBlock: $0, headDimension: hd,
                    windowSize: g.windowSize, selectedCount: selectedCount,
                    compressionRatio: g.compressionRatio)
            }
            if g.mode == .reuse, let unpackedKey, pass.unpackedCompressed == unpackedKey {
                record { $0.reuseGatherSkips += 1 }
            } else {
                try dispatch(
                    e, "v41c_gather_fp4_e4m3_16",
                    [
                        .buffer(rows.buffer, 0), .buffer(s.keysAndValues, g.windowSize * hd * 2),
                        .buffer(s.selectedIndices, 0), .uint(UInt32(hd)),
                        .uint(UInt32(selectedCount)),
                    ], threads: (hd, selectedCount, 1), group: Swift.min(256, hd))
                pass.unpackedCompressed = unpackedKey
            }
        }
        let keysAndValues = s.keysAndValues
        // The indices `decodeKeysAndValues` renumbers: the ring, then the
        // selected rows in ascending order after it. Single-token decode has
        // `reachable == compressedLength`, so every selected entry is valid.
        var indices = pass.windowRow
        if selectedCount > 0 {
            indices.reserveCapacity(indices.count + selectedCount)
            for rank in 0..<selectedCount {
                indices.append(g.windowSize + rank)
            }
        }
        var flat = [Int32]()
        var offsets: [Int32] = [0]
        var currentTile = -1
        for (position, index) in indices.enumerated() where index != -1 {
            if position / DeepSeekV41SparseAttention.tileWidth != currentTile {
                currentTile = position / DeepSeekV41SparseAttention.tileWidth
                if !flat.isEmpty { offsets.append(Int32(flat.count)) }
            }
            flat.append(Int32(index))
        }
        guard !flat.isEmpty else {
            throw DeepSeekV41Error.configuration("block \(block) attends to no row")
        }
        offsets.append(Int32(flat.count))
        let sinks = try Self.hostFloats(w.sink)
        if matrixMLAEnabled, runtime.device.supportsFamily(.apple7),
            let nsg = DeepSeekV41NativeChainKernels.matrixMLASimdgroups(headDimension: hd)
        {
            try encodeMatrixMLA(
                e, queries: s.queries, kv: keysAndValues, sinks: sinks, flatIndices: flat,
                heads: g.heads, headDimension: hd, simdgroups: nsg,
                headBlocks: Self.matrixMLAHeadBlocks, scale: g.softmaxScale, output: s.attentionOut)
            record { $0.matrixMLABlocks += 1 }
        } else {
            let shape = DeepSeekV41NativeChainKernels.sparseShape(dimension: hd)
            try dispatch(
                e, DeepSeekV41NativeChainKernels.sparseName(shape.group, shape.slots),
                [
                    .buffer(s.queries, 0), .ints([Int32(g.heads), Int32(hd)]),
                    .buffer(keysAndValues, 0), .floats(sinks), .ints(flat), .ints(offsets),
                    .int(Int32(offsets.count - 1)), .float(g.softmaxScale),
                    .buffer(s.attentionOut, 0),
                ], threads: (shape.group, g.heads, 1), group: shape.group)
        }
        let count = g.heads * hd
        try dispatch(
            e, "v41c_cast_f32_bf16",
            [.buffer(s.attentionOut, 0), .buffer(s.attentionBF16, 0), .uint(UInt32(count))],
            threads: (count, 1, 1), group: 256)
        try rope(
            e, slot(s.attentionBF16), vectors: g.heads, width: hd, table: table, position: p,
            inverse: true)
        try actQuant(e, "bfloat", slot(s.attentionBF16), slot(s.groupedRounded), count: count)
        let groups = g.outputGroups
        let rows: Int
        if let source = w.outputDownSource {
            rows = w.outputDown?.shape[0] ?? (groups * g.outputLowRank)
            try groupedBlockFP8(
                e, source, rows: rows, groups: groups, count: count,
                output: slot(s.latent))
        } else {
            guard let explicit = w.outputDown else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) attention weights carry neither outputDown nor outputDownSource"
                )
            }
            guard explicit.shape.count == 2 else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) outputDown must be 2-D, got \(explicit.shape)")
            }
            rows = explicit.shape[0]
            let rankRows = rows / groups
            if !isBound(explicit) {
                // Commit what is encoded, then take the copy once MLX has it.
                segment.endEncoding()
                segment.buffer.commit()
                pass.committed.append(segment.buffer)
                let started = MonotonicClock.now()
                _ = try bind(explicit)
                let seconds = MonotonicClock.seconds(since: started)
                record {
                    $0.outputDownWaits += 1
                    $0.outputDownWaitSeconds += seconds
                }
                segment = try Segment(self)
                e = segment.encoder
            }
            let outputDown = try bind(explicit)
            try dispatch(
                e, DeepSeekV41NativeChainKernels.groupedName(try Self.metalType(explicit)),
                [
                    .buffer(s.groupedRounded, 0),
                    .ints([1, Int32(groups), Int32(count / groups)]),
                    .buffer(outputDown.buffer, outputDown.offset),
                    .ints([Int32(explicit.shape[0]), Int32(explicit.shape[1])]),
                    .int(Int32(rankRows)), .buffer(s.latent, 0),
                ], threads: (128, (rows + 7) / 8, 1), group: 128)
        }
        try actQuant(
            e, "bfloat", slot(s.latent), slot(s.latentRounded), count: rows)
        try blockFP8(e, w.outputUp, input: slot(s.latentRounded), output: slot(s.attended))
    }

    /// Chooses Split-K partition count for head-tiled matrix MLA: single-pass
    /// for short tables (`kvCount < 128`) and Split-K for longer tables so wide
    /// GPUs stay saturated without Split-K overhead on short contexts.
    static func matrixMLASplitCount(heads: Int, kvCount: Int, headBlocks: Int) -> Int {
        guard kvCount >= 128 else { return 1 }
        let headTile = headBlocks * 8
        let headTiles = (heads + headTile - 1) / headTile
        let totalChunks = (kvCount + 7) / 8
        let desired = Swift.max(1, (32 + headTiles - 1) / headTiles)
        let maxUseful = Swift.max(1, totalChunks / 4)
        return Swift.min(mlaMaxSplits, Swift.min(desired, maxUseful))
    }

    /// Encodes the head-tiled `simdgroup_matrix<float, 8, 8>` decode MLA
    /// kernel, adding `v41c_mla_splitk_reduce` when Split-K is active.
    func encodeMatrixMLA(
        _ e: MTLComputeCommandEncoder,
        queries: MTLBuffer,
        queriesOffset: Int = 0,
        kv: MTLBuffer,
        kvOffset: Int = 0,
        sinks: [Float],
        flatIndices: [Int32],
        heads: Int,
        headDimension hd: Int,
        simdgroups nsg: Int,
        headBlocks: Int,
        scale: Float,
        output: MTLBuffer,
        outputOffset: Int = 0,
        inputType: String = "bfloat",
        overrideSplits: Int? = nil,
        indicesBuffer: MTLBuffer? = nil,
        splitOBuffer: MTLBuffer? = nil,
        splitMLBuffer: MTLBuffer? = nil
    ) throws {
        let s = scratch
        let kvCount = flatIndices.count
        var numSplits = overrideSplits
            ?? Self.matrixMLASplitCount(heads: heads, kvCount: kvCount, headBlocks: headBlocks)
        numSplits = Swift.max(1, Swift.min(numSplits, Swift.max(1, (kvCount + 7) / 8)))
        // Reuse `radixHist` (`256 KiB`) and `attentionBF16` (`heads * hd * 2`),
        // both strictly disjoint in lifetime from sparse attention on the serial
        // encoder, adding 0 bytes to `DeepSeekV41NativeChain.heldBytes`.
        let splitO = splitOBuffer ?? s.radixHist
        let splitML = splitMLBuffer ?? s.attentionBF16
        let neededOBytes = numSplits * heads * hd * 4
        let neededMLBytes = numSplits * heads * 2 * 4
        if numSplits > 1 && (neededOBytes > splitO.length || neededMLBytes > splitML.length) {
            let maxByO = splitO.length / Swift.max(1, heads * hd * 4)
            let maxByML = splitML.length / Swift.max(1, heads * 2 * 4)
            numSplits = Swift.max(1, Swift.min(numSplits, Swift.min(maxByO, maxByML)))
        }
        let headTile = headBlocks * 8
        let headTiles = (heads + headTile - 1) / headTile
        let kernelName = DeepSeekV41NativeChainKernels.matrixMLAName(
            input: inputType, headBlocks: headBlocks, headDimension: hd, simdgroups: nsg)
        let indicesArg: Argument
        if let indicesBuffer {
            indicesArg = .buffer(indicesBuffer, 0)
        } else if kvCount <= 1024 {
            indicesArg = .ints(flatIndices)
        } else {
            guard
                let buf = runtime.device.makeBuffer(
                    length: kvCount * 4, options: .storageModeShared)
            else {
                throw NativeMetalRuntimeError.allocation("v41c.mla.indices", kvCount * 4)
            }
            flatIndices.withUnsafeBytes { raw in
                buf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
            indicesArg = .buffer(buf, 0)
        }
        let targetOut = numSplits == 1 ? output : splitO
        let targetOutOffset = numSplits == 1 ? outputOffset : 0
        try dispatch(
            e, kernelName,
            [
                .buffer(queries, queriesOffset), .buffer(kv, kvOffset), .floats(sinks), indicesArg,
                .buffer(targetOut, targetOutOffset), .buffer(splitML, 0),
                .uint(UInt32(heads)), .uint(UInt32(kvCount)), .uint(UInt32(numSplits)),
                .float(scale),
            ],
            threads: (numSplits, headTiles, 1),
            group: nsg * 32,
            threadgroups: true)
        if numSplits > 1 {
            try dispatch(
                e, DeepSeekV41NativeChainKernels.matrixMLASplitReduceName,
                [
                    .buffer(splitO, 0), .buffer(splitML, 0), .floats(sinks),
                    .buffer(output, outputOffset), .uint(UInt32(heads)), .uint(UInt32(hd)),
                    .uint(UInt32(numSplits)),
                ],
                threads: (hd, heads, 1),
                group: Swift.min(256, hd))
        }
    }

    /// Direct test & micro-benchmark entry point for `v41c_mla_matrix_decode`
    /// and `v41p_sparse_attn_decode` at arbitrary `[heads, headDimension]`
    /// and KV row counts (`float32` or `bfloat16` inputs).
    internal func runDecodeMLA(
        queries: [Float],
        kv: [Float],
        sinks: [Float],
        flatIndices: [Int32],
        tileOffsets: [Int32],
        heads: Int,
        headDimension hd: Int,
        scale: Float,
        useMatrixMLA: Bool,
        float32Input: Bool = false,
        headBlocks: Int = 1,
        overrideSplits: Int? = nil,
        iterations: Int = 1
    ) throws -> (output: [Float], gpuSeconds: Double) {
        func makeBuf(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard
                let buf = runtime.device.makeBuffer(
                    length: Swift.max(16, length), options: .storageModeShared)
            else { throw NativeMetalRuntimeError.allocation(label, length) }
            return buf
        }
        let qBuf: MTLBuffer
        let kvBuf: MTLBuffer
        if float32Input {
            qBuf = try makeBuf(queries.count * 4, "v41c.test.q32")
            kvBuf = try makeBuf(kv.count * 4, "v41c.test.kv32")
            queries.withUnsafeBytes {
                qBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            kv.withUnsafeBytes {
                kvBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
        } else {
            let qBF16 = queries.map { DeepSeekV41NativeBlockFP8.bfloat16Bits($0) }
            let kvBF16 = kv.map { DeepSeekV41NativeBlockFP8.bfloat16Bits($0) }
            qBuf = try makeBuf(qBF16.count * 2, "v41c.test.q16")
            kvBuf = try makeBuf(kvBF16.count * 2, "v41c.test.kv16")
            qBF16.withUnsafeBytes {
                qBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            kvBF16.withUnsafeBytes {
                kvBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
        }
        let outBuf = try makeBuf(heads * hd * 4, "v41c.test.out")
        let idxBuf = try makeBuf(flatIndices.count * 4, "v41c.test.idx")
        flatIndices.withUnsafeBytes {
            idxBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
        let offBuf = try makeBuf(tileOffsets.count * 4, "v41c.test.off")
        tileOffsets.withUnsafeBytes {
            offBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }

        let seg = try Segment(self)
        let e = seg.encoder
        if useMatrixMLA {
            guard let nsg = DeepSeekV41NativeChainKernels.matrixMLASimdgroups(headDimension: hd)
            else {
                throw DeepSeekV41Error.configuration("unsupported headDimension \(hd) for matrix MLA")
            }
            let maxSplitsForTest = Swift.max(1, overrideSplits ?? Self.mlaMaxSplits)
            let splitOBuf = try makeBuf(maxSplitsForTest * heads * hd * 4, "v41c.test.splitO")
            let splitMLBuf = try makeBuf(maxSplitsForTest * heads * 2 * 4, "v41c.test.splitML")
            for _ in 0..<iterations {
                try encodeMatrixMLA(
                    e, queries: qBuf, kv: kvBuf, sinks: sinks, flatIndices: flatIndices,
                    heads: heads, headDimension: hd, simdgroups: nsg, headBlocks: headBlocks,
                    scale: scale, output: outBuf,
                    inputType: float32Input ? "float" : "bfloat",
                    overrideSplits: overrideSplits, indicesBuffer: idxBuf,
                    splitOBuffer: splitOBuf, splitMLBuffer: splitMLBuf)
            }
        } else {
            precondition(!float32Input, "baseline v41p_sparse_attn_decode takes bfloat16 inputs")
            let shape = DeepSeekV41NativeChainKernels.sparseShape(dimension: hd)
            for _ in 0..<iterations {
                try dispatch(
                    e, DeepSeekV41NativeChainKernels.sparseName(shape.group, shape.slots),
                    [
                        .buffer(qBuf, 0), .ints([Int32(heads), Int32(hd)]),
                        .buffer(kvBuf, 0), .floats(sinks), .buffer(idxBuf, 0), .buffer(offBuf, 0),
                        .int(Int32(tileOffsets.count - 1)), .float(scale),
                        .buffer(outBuf, 0),
                    ], threads: (shape.group, heads, 1), group: shape.group)
            }
        }
        seg.endEncoding()
        let wallStart = MonotonicClock.now()
        seg.buffer.commit()
        seg.buffer.waitUntilCompleted()
        let wallSec = MonotonicClock.seconds(since: wallStart)
        guard seg.buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer(
                "test decode MLA failed: \(seg.buffer.error.map { "\($0)" } ?? "unknown")")
        }
        let gpuSec: Double
        if seg.buffer.gpuEndTime > seg.buffer.gpuStartTime {
            gpuSec = seg.buffer.gpuEndTime - seg.buffer.gpuStartTime
        } else {
            gpuSec = wallSec
        }
        let ptr = outBuf.contents().bindMemory(to: Float.self, capacity: heads * hd)
        return (Array(UnsafeBufferPointer(start: ptr, count: heads * hd)), gpuSec)
    }

    /// `wo_a`'s grouped product read from its Block-FP8 weight: MLX's grouped
    /// body over the codes and expanded scales, each weight decoded to the
    /// bfloat16 value MLX's copy holds, so the product writes the copy's bits.
    /// `rows` is the grouped latent width (`outputGroups * outputLowRank`), and
    /// `count` the grouped input's width, `groups` times a row of `wo_a`.
    private func groupedBlockFP8(
        _ e: MTLComputeCommandEncoder, _ weights: BlockFP8Weights, rows: Int, groups: Int,
        count: Int, output: Slot
    ) throws {
        let columns = weights.inFeatures
        guard groups > 0, weights.outFeatures == rows, columns * groups == count,
            rows % groups == 0, columns % BlockFP8Weights.mlxGroupSize == 0
        else {
            throw NativeMetalRuntimeError.wrap(
                "wo_a's Block-FP8 weight is \(weights.outFeatures) x \(columns); the grouped "
                    + "product takes \(rows) rows in \(groups) groups of "
                    + "\(count / Swift.max(1, groups)) columns")
        }
        let codes = try bind(weights.packed)
        let scales = try bind(weights.expandedScales)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.groupedBlockFP8Name,
            [
                .buffer(scratch.groupedRounded, 0), .ints([1, Int32(groups), Int32(columns)]),
                .buffer(codes.buffer, codes.offset), .buffer(scales.buffer, scales.offset),
                .ints([Int32(rows), Int32(columns)]), .int(Int32(rows / groups)),
                .buffer(output.buffer, output.offset),
            ], threads: (128, (rows + 7) / 8, 1), group: 128)
        record { $0.outputDownBlockFP8 += 1 }
    }

    /// A KV source's compressor step, and when it completes a group, the
    /// index key and the compressed row it appends.
    private func encodeCompressor(
        _ e: MTLComputeCommandEncoder, block: Int, geometry g: DeepSeekV41AttentionGeometry,
        weights w: DeepSeekV41AttentionWeights, table: DeepSeekV41RotaryTable, caches: Caches,
        position p: Int
    ) throws {
        let s = scratch
        let hd = g.headDimension
        let ratio = g.compressionRatio
        guard let keyValue = w.compressorKeyValue, let norm = w.compressorNorm,
            let keyWeight = w.indexerKey, let keyNorm = w.indexerKeyNorm,
            let rows = caches.compressed[block], let keys = caches.indexKeys[block]
        else {
            throw DeepSeekV41Error.configuration("block \(block) is a KV source with no compressor")
        }
        try matvecF32(
            e, input: slot(s.attentionInput), inputType: "bfloat", weight: keyValue,
            output: slot(s.compressorValues))
        let produced: Bool
        if ratio == 1 {
            try rmsNorm(
                e, input: slot(s.compressorValues), inputType: "float", weight: norm,
                output: slot(s.compressorLatent), count: hd, epsilon: g.normEpsilon)
            produced = true
        } else {
            guard let gate = w.compressorGate, let state = caches.compressorState[block] else {
                throw DeepSeekV41Error.configuration("block \(block)'s compressor has no gate")
            }
            try matvecF32(
                e, input: slot(s.attentionInput), inputType: "bfloat", weight: gate,
                output: slot(s.compressorScores))
            produced = (p + 1) % ratio == 0
            try dispatch(
                e, DeepSeekV41NativeChainKernels.compressorName(),
                [
                    .buffer(s.compressorValues, 0), .buffer(s.compressorScores, 0),
                    .buffer(state.buffer, 0), .buffer(state.buffer, ratio * hd * 4),
                    .buffer(s.compressorPooled, 0), .uint(UInt32(hd)), .uint(UInt32(ratio)),
                    .uint(UInt32(p % ratio)), .uint(produced ? 1 : 0),
                ], threads: (hd, 1, 1), group: Swift.min(256, hd))
            if produced {
                try rmsNorm(
                    e, input: slot(s.compressorPooled), inputType: "bfloat", weight: norm,
                    output: slot(s.compressorLatent), count: hd, epsilon: g.normEpsilon)
            }
        }
        guard produced else { return }
        let latentPosition = p + 1 - ratio
        let id = g.indexHeadDimension
        let keyRow = caches.indexKeyCount[block] ?? 0
        let row = caches.compressedCount[block] ?? 0
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(headDimension: hd)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(indexHeadDimension: id)
        guard (row + 1) * compressedRowBytes <= rows.length,
            (keyRow + 1) * indexKeyRowBytes <= keys.length
        else {
            throw DeepSeekV41Error.configuration("block \(block)'s compressed rows are full")
        }
        // The index key, from the latent before its rotation, packed directly.
        try matvecF32(
            e, input: slot(s.compressorLatent), inputType: "bfloat", weight: keyWeight,
            output: slot(s.indexKeyF32))
        try rmsNorm(
            e, input: slot(s.indexKeyF32), inputType: "float", weight: keyNorm,
            output: slot(s.indexKey), count: id, epsilon: g.normEpsilon)
        try rope(e, slot(s.indexKey), vectors: 1, width: id, table: table, position: latentPosition)
        try packIndexKeyRow(
            e, input: slot(s.indexKey), output: slot(keys.buffer), row: keyRow,
            indexHeadDimension: id)
        caches.indexKeyCount[block] = keyRow + 1
        // The compressed row, rotated and packed directly.
        try rope(
            e, slot(s.compressorLatent), vectors: 1, width: hd, table: table,
            position: latentPosition)
        try packCompressedRow(
            e, input: slot(s.compressorLatent), output: slot(rows.buffer), row: row,
            headDimension: hd)
        caches.compressedCount[block] = row + 1
    }

    /// A selecting block past `index_topk`: scores, optional candidate-block
    /// mask, and bounded two-pass 16-bit radix Top-K entirely on the GPU with
    /// zero host waits (`indexWaits == 0`).
    private func encodeScoreAndSelect(
        _ e: MTLComputeCommandEncoder, block: Int, geometry g: DeepSeekV41AttentionGeometry,
        weights w: DeepSeekV41AttentionWeights, table: DeepSeekV41RotaryTable, caches: Caches,
        pass: inout Pass, compressedLength n: Int
    ) throws {
        let s = scratch
        guard let queryUp = w.indexerQueryUp, let projection = w.indexerWeights,
            let owner = pass.publishedKeys, let keys = caches.indexKeys[owner],
            (caches.indexKeyCount[owner] ?? 0) >= n, (n + 1) * 4 <= caches.indexScores.length
        else {
            throw DeepSeekV41Error.configuration(
                "block \(block) needs \(n) index keys and nobody published them")
        }
        let heads = g.indexHeads
        let id = g.indexHeadDimension
        try blockFP8(e, queryUp, input: slot(s.queryRounded), output: slot(s.indexQueries))
        try rope(
            e, slot(s.indexQueries), vectors: heads, width: id, table: table,
            position: pass.position)
        try fp4(
            e, compressed: false, slot(s.indexQueries), slot(s.indexQueriesRounded),
            count: heads * id)
        try matvecF32(
            e, input: slot(s.attentionInput), inputType: "bfloat", weight: projection,
            output: slot(s.indexHeadLogits))
        let scale =
            Float(1 / Foundation.sqrt(Double(id))) * Float(1 / Foundation.sqrt(Double(heads)))
        try dispatch(
            e, DeepSeekV41NativeChainKernels.indexScoresName(),
            [
                .buffer(s.indexQueriesRounded, 0), .buffer(keys.buffer, 0),
                .buffer(s.indexHeadLogits, 0), .buffer(caches.indexScores.buffer, 0),
                .uint(UInt32(heads)), .uint(UInt32(id)), .uint(UInt32(n)), .float(scale),
            ], threads: (n, 1, 1), group: 32, threadgroups: true)

        var useMask = false
        if g.isCandidateSource {
            let blockSize = g.candidateBlockSize
            let topKBlocks = g.candidateTopKBlocks
            guard blockSize > 0, topKBlocks > 0,
                n <= caches.candidateMask.length
            else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) candidate parameters out of range")
            }
            let blockCount = (n + blockSize - 1) / blockSize
            guard blockCount * 4 <= caches.candidateBlockScores.length else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) candidate block scores exceed cache")
            }
            let newestBlock = (n - 1) / blockSize
            try dispatch(
                e, "v41c_candidate_block_scores",
                [
                    .buffer(caches.indexScores.buffer, 0),
                    .buffer(caches.candidateBlockScores.buffer, 0),
                    .uint(UInt32(n)), .uint(UInt32(blockSize)), .uint(UInt32(blockCount)),
                    .uint(UInt32(newestBlock)),
                ], threads: (blockCount, 1, 1), group: Swift.min(256, blockCount))
            if blockCount <= topKBlocks {
                try dispatch(
                    e, "v41c_candidate_mask_from_all",
                    [
                        .buffer(caches.candidateBlockScores.buffer, 0),
                        .buffer(caches.candidateMask.buffer, 0),
                        .uint(UInt32(n)), .uint(UInt32(blockSize)),
                    ], threads: (n, 1, 1), group: Swift.min(256, n))
            } else {
                try encodeRadixTopK(
                    e, scores: caches.candidateBlockScores.buffer,
                    mask: caches.candidateMask.buffer, useMask: false,
                    count: blockCount, topK: topKBlocks, outIndices: s.selectedIndices)
                try dispatch(
                    e, "v41c_zero_bytes",
                    [.buffer(caches.candidateMask.buffer, 0), .uint(UInt32(n))],
                    threads: (n, 1, 1), group: Swift.min(256, n))
                try dispatch(
                    e, "v41c_candidate_mask_scatter",
                    [
                        .buffer(s.selectedIndices, 0),
                        .buffer(caches.candidateBlockScores.buffer, 0),
                        .buffer(caches.candidateMask.buffer, 0),
                        .uint(UInt32(topKBlocks)), .uint(UInt32(blockSize)), .uint(UInt32(n)),
                    ], threads: (topKBlocks, 1, 1), group: Swift.min(256, topKBlocks))
            }
            pass.hasCandidateMask = true
            pass.candidateMaskLength = n
        } else if g.usesCandidates {
            guard pass.hasCandidateMask, pass.candidateMaskLength == n else {
                throw DeepSeekV41Error.configuration(
                    "block \(block) is after the candidate source and no pool was published")
            }
            useMask = true
        }

        let topK = Swift.min(g.indexTopK, n)
        try encodeRadixTopK(
            e, scores: caches.indexScores.buffer, mask: caches.candidateMask.buffer,
            useMask: useMask, count: n, topK: topK, outIndices: s.selectedIndices)
        record { $0.gpuIndexSelections += 1 }
    }

    /// Bounded two-pass 16-bit radix Top-K selection on the GPU: outputs the
    /// exact `topK` indices (`1 <= topK < count`) in strictly ascending index
    /// order with deterministic lower-index tie-breaking matching
    /// ``DeepSeekV41Indexer/select(scoreRows:reachableCounts:candidateMask:topK:offset:)``.
    func encodeRadixTopK(
        _ e: MTLComputeCommandEncoder,
        scores: MTLBuffer,
        mask: MTLBuffer,
        useMask: Bool,
        count n: Int,
        topK k: Int,
        outIndices: MTLBuffer,
        outIndicesOffset: Int = 0
    ) throws {
        guard k >= 1, k < n else {
            throw DeepSeekV41Error.configuration(
                "GPU radix Top-K requires 1 <= k < n; got k=\(k), n=\(n)")
        }
        let s = scratch
        let maskFlag: UInt32 = useMask ? 1 : 0
        let histTGs = (n + 255) / 256
        let numChunks = (n + 1023) / 1024
        guard numChunks <= 32768 else {
            throw DeepSeekV41Error.configuration(
                "GPU radix Top-K chunk count \(numChunks) exceeds 32,768")
        }

        // Pass 1: high 16-bit histogram & pivotHi.
        try dispatch(
            e, "v41c_radix_clear", [.buffer(s.radixHist, 0)],
            threads: (65536, 1, 1), group: 256)
        try dispatch(
            e, "v41c_radix_hist_hi",
            [
                .buffer(scores, 0), .buffer(mask, 0), .buffer(s.radixHist, 0),
                .uint(UInt32(n)), .uint(maskFlag),
            ], threads: (histTGs, 1, 1), group: 256, threadgroups: true)
        try dispatch(
            e, "v41c_radix_find_hi",
            [.buffer(s.radixHist, 0), .buffer(s.radixState, 0), .uint(UInt32(k))],
            threads: (1, 1, 1), group: 256, threadgroups: true)

        // Pass 2: low 16-bit histogram & pivotKey / eqQuota.
        try dispatch(
            e, "v41c_radix_clear", [.buffer(s.radixHist, 0)],
            threads: (65536, 1, 1), group: 256)
        try dispatch(
            e, "v41c_radix_hist_lo",
            [
                .buffer(scores, 0), .buffer(mask, 0), .buffer(s.radixState, 0),
                .buffer(s.radixHist, 0), .uint(UInt32(n)), .uint(maskFlag),
            ], threads: (histTGs, 1, 1), group: 256, threadgroups: true)
        try dispatch(
            e, "v41c_radix_find_lo",
            [.buffer(s.radixHist, 0), .buffer(s.radixState, 0)],
            threads: (1, 1, 1), group: 256, threadgroups: true)

        // Order-preserving compaction into `outIndices[0..<k]` in ascending order.
        try dispatch(
            e, "v41c_radix_count_chunks",
            [
                .buffer(scores, 0), .buffer(mask, 0), .buffer(s.radixState, 0),
                .buffer(s.radixHist, 0), .uint(UInt32(n)), .uint(maskFlag),
            ], threads: (numChunks, 1, 1), group: 256, threadgroups: true)
        try dispatch(
            e, "v41c_radix_scan_chunks",
            [.buffer(s.radixHist, 0), .uint(UInt32(numChunks))],
            threads: (1, 1, 1), group: 256, threadgroups: true)
        try dispatch(
            e, "v41c_radix_emit_chunks",
            [
                .buffer(scores, 0), .buffer(mask, 0), .buffer(s.radixState, 0),
                .buffer(s.radixHist, 0), .buffer(outIndices, outIndicesOffset),
                .uint(UInt32(n)), .uint(maskFlag),
            ], threads: (numChunks, 1, 1), group: 256, threadgroups: true)
    }

    /// Direct test entry point for the GPU two-pass 16-bit radix Top-K selector.
    internal func gpuRadixTopK(
        scores: [Float], mask: [Bool]? = nil, topK: Int
    ) throws -> [Int] {
        let n = scores.count
        guard n > 0 else { return [] }
        if topK >= n { return Array(0..<n) }
        guard topK > 0 else { return [] }
        func tempBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard
                let buf = runtime.device.makeBuffer(
                    length: Swift.max(16, length), options: .storageModeShared)
            else { throw NativeMetalRuntimeError.allocation(label, length) }
            return buf
        }
        let scoreBuf = try tempBuffer(n * 4, "v41c.test.scores")
        scores.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let base = raw.baseAddress, raw.count > 0 {
                scoreBuf.contents().copyMemory(from: base, byteCount: raw.count)
            }
        }
        let maskBuf = try tempBuffer(n, "v41c.test.mask")
        if let mask {
            let dst = maskBuf.contents().bindMemory(to: UInt8.self, capacity: n)
            for i in 0..<n { dst[i] = mask[i] ? 1 : 0 }
        }
        let outBuf = try tempBuffer(topK * 4, "v41c.test.out")
        let seg = try Segment(self)
        try encodeRadixTopK(
            seg.encoder, scores: scoreBuf, mask: maskBuf, useMask: mask != nil,
            count: n, topK: topK, outIndices: outBuf)
        seg.endEncoding()
        seg.buffer.commit()
        seg.buffer.waitUntilCompleted()
        guard seg.buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer("test radix Top-K failed")
        }
        let ptr = outBuf.contents().bindMemory(to: Int32.self, capacity: topK)
        return (0..<topK).map { Int(ptr[$0]) }
    }

    /// Direct test entry point for GPU candidate block selection.
    internal func gpuCandidateBlocks(
        scores: [Float], topKBlocks: Int, blockSize: Int
    ) throws -> [Bool] {
        let n = scores.count
        guard n > 0 else { return [] }
        let blockCount = (n + blockSize - 1) / blockSize
        func tempBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard
                let buf = runtime.device.makeBuffer(
                    length: Swift.max(16, length), options: .storageModeShared)
            else { throw NativeMetalRuntimeError.allocation(label, length) }
            return buf
        }
        let scoreBuf = try tempBuffer(n * 4, "v41c.test.cscores")
        scores.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let base = raw.baseAddress, raw.count > 0 {
                scoreBuf.contents().copyMemory(from: base, byteCount: raw.count)
            }
        }
        let blockScoreBuf = try tempBuffer(blockCount * 4, "v41c.test.cbscores")
        let maskBuf = try tempBuffer(n, "v41c.test.cmask")
        let outBlocksBuf = try tempBuffer(topKBlocks * 4, "v41c.test.cblocks")
        let seg = try Segment(self)
        let e = seg.encoder
        let newestBlock = (n - 1) / blockSize
        try dispatch(
            e, "v41c_candidate_block_scores",
            [
                .buffer(scoreBuf, 0), .buffer(blockScoreBuf, 0),
                .uint(UInt32(n)), .uint(UInt32(blockSize)), .uint(UInt32(blockCount)),
                .uint(UInt32(newestBlock)),
            ], threads: (blockCount, 1, 1), group: Swift.min(256, blockCount))
        if blockCount <= topKBlocks {
            try dispatch(
                e, "v41c_candidate_mask_from_all",
                [
                    .buffer(blockScoreBuf, 0), .buffer(maskBuf, 0),
                    .uint(UInt32(n)), .uint(UInt32(blockSize)),
                ], threads: (n, 1, 1), group: Swift.min(256, n))
        } else {
            try encodeRadixTopK(
                e, scores: blockScoreBuf, mask: maskBuf, useMask: false,
                count: blockCount, topK: topKBlocks, outIndices: outBlocksBuf)
            try dispatch(
                e, "v41c_zero_bytes", [.buffer(maskBuf, 0), .uint(UInt32(n))],
                threads: (n, 1, 1), group: Swift.min(256, n))
            try dispatch(
                e, "v41c_candidate_mask_scatter",
                [
                    .buffer(outBlocksBuf, 0), .buffer(blockScoreBuf, 0), .buffer(maskBuf, 0),
                    .uint(UInt32(topKBlocks)), .uint(UInt32(blockSize)), .uint(UInt32(n)),
                ], threads: (topKBlocks, 1, 1), group: Swift.min(256, topKBlocks))
        }
        seg.endEncoding()
        seg.buffer.commit()
        seg.buffer.waitUntilCompleted()
        guard seg.buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer("test candidate blocks failed")
        }
        let ptr = maskBuf.contents().bindMemory(to: UInt8.self, capacity: n)
        return (0..<n).map { ptr[$0] != 0 }
    }

    /// Compares pre-attention router predictions against the real post-attention
    /// top-k and slab residency (opt-in probe only).
    private func recordPreAttnRecall(
        block: Int, experts: Int, perToken: Int,
        actualIDs: [Int], held: Set<Int>?
    ) throws {
        let pScores = UnsafeBufferPointer(
            start: scratch.preAttnScores.contents().bindMemory(to: Float.self, capacity: experts),
            count: experts)
        let pRanked = UnsafeBufferPointer(
            start: scratch.preAttnRanked.contents().bindMemory(to: Float.self, capacity: experts),
            count: experts)
        guard pScores.allSatisfy(\.isFinite), pRanked.allSatisfy(\.isFinite) else { return }
        let predicted = try DeepSeekV41Router.selectToken(
            scoreValues: pScores, rankedValues: pRanked, start: 0, expertCount: experts,
            expertsPerToken: perToken, normalizeSelectedWeights: config.normalizedTopK,
            routingScale: config.routingScale, token: 0)
        let actualSet = Set(actualIDs)
        let overallHits = actualSet.intersection(predicted.ids).count
        let actualMisses: Set<Int>?
        let nonResidentPreds: [Int]
        if let held {
            actualMisses = actualSet.subtracting(held)
            nonResidentPreds = predicted.ids.filter { !held.contains($0) }
        } else {
            actualMisses = nil
            nonResidentPreds = []
        }
        lock.lock()
        recallCounters.blocksObserved += 1
        recallCounters.totalActualExperts += actualSet.count
        recallCounters.overallTopKHits += overallHits
        if let actualMisses {
            recallCounters.blocksWithResidency += 1
            recallCounters.totalActualMisses += actualMisses.count
            let g2 = Array(nonResidentPreds.prefix(2))
            let h2 = g2.filter { actualMisses.contains($0) }.count
            recallCounters.missRecallHitsTop2 += h2
            recallCounters.missStagedTop2 += g2.count
            recallCounters.missWastedTop2 += g2.count - h2

            let g3 = Array(nonResidentPreds.prefix(3))
            let h3 = g3.filter { actualMisses.contains($0) }.count
            recallCounters.missRecallHitsTop3 += h3
            recallCounters.missStagedTop3 += g3.count
            recallCounters.missWastedTop3 += g3.count - h3

            let g6 = Array(nonResidentPreds.prefix(6))
            let h6 = g6.filter { actualMisses.contains($0) }.count
            recallCounters.missRecallHitsTop6 += h6
            recallCounters.missStagedTop6 += g6.count
            recallCounters.missWastedTop6 += g6.count - h6
        }
        lock.unlock()
    }

    /// Direct test entry point for `v41c_router_topk_select` (GPU Top-K router).
    internal func gpuRouterTopK(
        scores: [Float], ranked: [Float], expertsPerToken k: Int,
        normalizeSelectedWeights: Bool, routingScale: Float
    ) throws -> (ids: [Int], weights: [Float], status: UInt32) {
        precondition(scores.count == ranked.count && !scores.isEmpty)
        let n = scores.count
        func tempBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard
                let buf = runtime.device.makeBuffer(
                    length: Swift.max(16, length), options: .storageModeShared)
            else { throw NativeMetalRuntimeError.allocation(label, length) }
            return buf
        }
        let sBuf = try tempBuffer(n * 4, "v41c.test.rscores")
        let rBuf = try tempBuffer(n * 4, "v41c.test.rranked")
        let idBuf = try tempBuffer(Swift.max(1, k) * 4, "v41c.test.rids")
        let wBuf = try tempBuffer(Swift.max(1, k) * 4, "v41c.test.rw")
        let stBuf = try tempBuffer(16, "v41c.test.rstatus")
        scores.withUnsafeBytes { sBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        ranked.withUnsafeBytes { rBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        stBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        let seg = try Segment(self)
        try dispatch(
            seg.encoder, "v41c_router_topk_select",
            [
                .buffer(sBuf, 0), .buffer(rBuf, 0),
                .buffer(idBuf, 0), .buffer(wBuf, 0), .buffer(stBuf, 0),
                .uint(UInt32(n)), .uint(UInt32(k)),
                .uint((normalizeSelectedWeights && k > 1) ? 1 : 0),
                .float(routingScale),
                .float(DeepSeekV41Router.normalizationEpsilon),
            ], threads: (1, 1, 1), group: 32, threadgroups: true)
        seg.endEncoding()
        seg.buffer.commit()
        seg.buffer.waitUntilCompleted()
        guard seg.buffer.status == .completed else {
            throw NativeMetalRuntimeError.commandBuffer("test router Top-K failed")
        }
        let status = stBuf.contents().load(as: UInt32.self)
        let idsPtr = idBuf.contents().bindMemory(to: UInt32.self, capacity: k)
        let wPtr = wBuf.contents().bindMemory(to: Float.self, capacity: k)
        return (
            ids: (0..<k).map { Int(idsPtr[$0]) },
            weights: (0..<k).map { wPtr[$0] },
            status: status
        )
    }

    // MARK: - Engram

    /// Reads Engram's rows into scratch (or into explicit staging buffers for
    /// single-CB mode); returns the gate weight width.
    func prepareEngram(
        _ engram: DeepSeekV41BlockWeights.Engram, rows: [Int],
        intoCodes codesBuffer: MTLBuffer? = nil, codesOffset: Int = 0,
        intoScales scalesBuffer: MTLBuffer? = nil, scalesOffset: Int = 0
    ) throws -> Int {
        let codesDst = codesBuffer ?? scratch.engramCodes
        let scalesDst = scalesBuffer ?? scratch.engramScales
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let headDimension = config.engramHeadDimension
        let count = rows.count * headDimension
        let scaleCount = count / 32
        guard codesOffset + count <= codesDst.length,
            scalesOffset + scaleCount <= scalesDst.length,
            engram.keyValue.inFeatures == count,
            engram.keyValue.outFeatures == (m + 1) * d
        else {
            throw DeepSeekV41Error.engram("the chain cannot take these Engram rows")
        }
        if let copied = try engram.rowProvider.copyRowBytes(
            rows,
            valuesInto: codesDst.contents() + codesOffset,
            valuesCapacity: codesDst.length - codesOffset,
            scalesInto: scalesDst.contents() + scalesOffset,
            scalesCapacity: scalesDst.length - scalesOffset)
        {
            guard copied.valueCount == count, copied.scaleCount == scaleCount else {
                throw DeepSeekV41Error.engram("the chain cannot take these Engram rows")
            }
        } else {
            let fetched = try engram.rowProvider.rows(rows)
            guard fetched.values.dtype == .uint8, fetched.scales.dtype == .uint8,
                fetched.values.size == count, fetched.scales.size == scaleCount
            else {
                throw DeepSeekV41Error.engram("the chain cannot take these Engram rows")
            }
            for (array, buffer, offset) in [
                (fetched.values, codesDst, codesOffset),
                (fetched.scales, scalesDst, scalesOffset),
            ] {
                let data = array.asData(access: .copy).data
                data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let base = raw.baseAddress, raw.count > 0 {
                        (buffer.contents() + offset).copyMemory(from: base, byteCount: raw.count)
                    }
                }
            }
        }
        let queryCount = engram.queryWeight.size
        let keyCount = engram.keyWeight.size
        guard queryCount == keyCount, queryCount == d || queryCount == m * d else {
            throw DeepSeekV41Error.engram("the chain cannot take Engram weights of these shapes")
        }
        return queryCount
    }

    /// Engram on every stream, from the rows ``prepareEngram(_:rows:intoCodes:intoScales:)`` read.
    private func encodeEngram(
        _ e: MTLComputeCommandEncoder, _ engram: DeepSeekV41BlockWeights.Engram, rows: [Int],
        queryWidth: Int, input: MTLBuffer, output: MTLBuffer,
        codesBuffer: MTLBuffer? = nil, scalesBuffer: MTLBuffer? = nil
    ) throws {
        let s = scratch
        let codesSrc = codesBuffer ?? s.engramCodes
        let scalesSrc = scalesBuffer ?? s.engramScales
        let m = config.hyperConnectionMultiplicity
        let d = config.hiddenSize
        let count = rows.count * config.engramHeadDimension
        let qBound = try bind(engram.queryWeight)
        let kBound = try bind(engram.keyWeight)
        try dispatch(
            e,
            DeepSeekV41NativeChainKernels.engramMulWeightsName(
                try Self.metalType(engram.queryWeight), try Self.metalType(engram.keyWeight)),
            [
                .buffer(qBound.buffer, qBound.offset), .buffer(kBound.buffer, kBound.offset),
                .buffer(s.engramWeight, 0), .uint(UInt32(queryWidth)),
            ], threads: (queryWidth, 1, 1), group: 256)
        try dispatch(
            e, "v41c_engram_dequant",
            [
                .buffer(codesSrc, 0), .buffer(scalesSrc, 0),
                .buffer(s.engramActivation, 0), .uint(UInt32(count)),
            ], threads: (count, 1, 1), group: 256)
        try actQuant(e, "float", slot(s.engramActivation), slot(s.engramRounded), count: count)
        try blockFP8(
            e, engram.keyValue, input: slot(s.engramRounded), output: slot(s.engramKeyValue),
            inputElement: .float32, outputElement: .float32)
        let width = (m + 1) * d
        try dispatch(
            e, "v41c_cast_f32_bf16",
            [.buffer(s.engramKeyValue, 0), .buffer(s.engramKeyValueBF16, 0), .uint(UInt32(width))],
            threads: (width, 1, 1), group: 256)
        try dispatch(
            e, DeepSeekV41NativeChainKernels.engramGateName("float"),
            [
                .buffer(input, 0), .buffer(s.engramKeyValueBF16, 0), .buffer(s.engramWeight, 0),
                .buffer(output, 0), .uint(UInt32(d)), .uint(UInt32(queryWidth == d ? 0 : d)),
                .float(config.rmsNormEpsilon), .float(Float(1.0 / Double(d))),
                .float(Float(1.0 / Double(d).squareRoot())), .uint(UInt32(m * d)),
            ], threads: (m, 1, 1), group: DeepSeekV41NativeChainKernels.reductionThreads,
            threadgroups: true)
    }

    // MARK: - The state

    /// Copies `state`'s packed caches in unless it still holds the chain's
    /// views, growing context-dependent buffers in place when crossing a
    /// stepped KV capacity tier.
    func importIfNeeded(
        _ state: inout DeepSeekV41GenerationState, model: DeepSeekV41Model,
        additionalPositions: Int = 1
    ) throws {
        let needed = state.nextPosition + Swift.max(1, additionalPositions)
        if let caches,
            caches.exportedWindows.count == state.caches.count,
            zip(caches.exportedWindows, state.caches).allSatisfy({ $0.0 === $0.1.packedWindow })
        {
            if caches.capacity >= needed {
                return
            }
            let target = Self.steppedCapacity(
                forNeededPositions: needed, positionLimit: state.positionLimit,
                tiers: capacityTiers)
            try willGrowKVCache?(target)
            do {
                try caches.grow(
                    to: target, chain: self, geometries: model.geometries, state: &state)
            } catch {
                self.caches = nil
                record { $0.currentKVCapacity = 0 }
                throw error
            }
            record {
                $0.kvTierGrowths += 1
                $0.currentKVCapacity = target
            }
            return
        }
        let target = Self.steppedCapacity(
            forNeededPositions: needed, positionLimit: state.positionLimit,
            tiers: capacityTiers)
        // When `caches == nil`, `prefill` already budgeted the initial `K = 1`
        // tier (`state.nextPosition + 1`). If multi-row `verify()` (`k in 2...4`)
        // crosses into a larger tier on decode token 1, invoke `willGrowKVCache`
        // strictly before allocating `Caches`.
        let baselineCapacity =
            caches?.capacity
            ?? Self.steppedCapacity(
                forNeededPositions: state.nextPosition + 1, positionLimit: state.positionLimit,
                tiers: capacityTiers)
        if target > baselineCapacity {
            try willGrowKVCache?(target)
        }
        if caches != nil {
            caches = nil
            record { $0.currentKVCapacity = 0 }
            MLX.Memory.clearCache()
        }
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(
            headDimension: config.attentionHeadDimension)
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(
            headDimension: config.attentionHeadDimension)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
            indexHeadDimension: config.indexHeadDimension)
        let made = try Caches(
            chain: self, geometries: model.geometries, capacity: target)
        for (block, cache) in state.caches.enumerated() {
            guard cache.packedWindow.dtype == .uint8,
                cache.packedWindow.shape == [config.slidingWindow, windowRowBytes]
            else {
                throw NativeMetalRuntimeError.wrap(
                    "block \(block)'s packed window is \(cache.packedWindow.shape) "
                        + "\(cache.packedWindow.dtype)")
            }
            try made.windows[block].copy(from: cache.packedWindow)
            if let rows = made.compressed[block] {
                if let held = cache.compressedRows, held.count > 0 {
                    var rowOffset = 0
                    for chunk in held.blocks where chunk.shape[0] > 0 {
                        guard chunk.ndim == 2, chunk.dtype == .uint8,
                            chunk.shape[1] == compressedRowBytes
                        else {
                            throw NativeMetalRuntimeError.wrap(
                                "block \(block)'s compressed chunk is \(chunk.shape) \(chunk.dtype)")
                        }
                        try rows.copy(from: chunk, offset: rowOffset * compressedRowBytes)
                        rowOffset += chunk.shape[0]
                    }
                    made.compressedCount[block] = held.count
                }
                if let keys = cache.indexKeyRows, keys.count > 0 {
                    let keyStorage = made.indexKeys[block]!
                    var rowOffset = 0
                    for chunk in keys.blocks where chunk.shape[0] > 0 {
                        guard chunk.ndim == 2, chunk.dtype == .uint8,
                            chunk.shape[1] == indexKeyRowBytes
                        else {
                            throw NativeMetalRuntimeError.wrap(
                                "block \(block)'s index key chunk is \(chunk.shape) \(chunk.dtype)")
                        }
                        try keyStorage.copy(from: chunk, offset: rowOffset * indexKeyRowBytes)
                        rowOffset += chunk.shape[0]
                    }
                    made.indexKeyCount[block] = keys.count
                }
            }
            if let storage = made.compressorState[block] {
                guard let state = cache.compressorState else {
                    throw NativeMetalRuntimeError.wrap("block \(block) has no compressor state")
                }
                let width = model.geometries[block].compressionRatio * config.attentionHeadDimension
                guard state.values.size == width, state.scores.size == width else {
                    throw NativeMetalRuntimeError.wrap(
                        "block \(block)'s compressor state is \(state.values.shape)")
                }
                try storage.copy(from: state.values.asType(.float32))
                try storage.copy(from: state.scores.asType(.float32), offset: width * 4)
            }
        }
        caches = made
        record {
            $0.imports += 1
            $0.currentKVCapacity = target
        }
    }

    /// Gives `state` zero-copy packed MLX views of the chain's caches.
    private func exportState(
        _ state: inout DeepSeekV41GenerationState, model: DeepSeekV41Model, pass: Pass
    ) {
        guard let caches else { return }
        let hd = config.attentionHeadDimension
        let windowRowBytes = DeepSeekV41PackedKV.windowRowBytes(headDimension: hd)
        let compressedRowBytes = DeepSeekV41PackedKV.compressedRowBytes(headDimension: hd)
        let indexKeyRowBytes = DeepSeekV41PackedKV.indexKeyRowBytes(
            indexHeadDimension: config.indexHeadDimension)
        var windows = [MLXArray]()
        for block in state.caches.indices {
            let window = caches.windows[block].view(
                [config.slidingWindow, windowRowBytes], dtype: .uint8)
            windows.append(window)
            state.caches[block].packedWindow = window
            if let rows = caches.compressed[block] {
                let count = caches.compressedCount[block] ?? 0
                state.caches[block].compressedRows =
                    count > 0
                    ? DeepSeekV41CompressedRows(
                        rows.view([count, compressedRowBytes], dtype: .uint8)) : nil
                let keyCount = caches.indexKeyCount[block] ?? 0
                state.caches[block].indexKeyRows =
                    keyCount > 0
                    ? DeepSeekV41CompressedRows(
                        caches.indexKeys[block]!.view([keyCount, indexKeyRowBytes], dtype: .uint8))
                    : nil
            }
            if let storage = caches.compressorState[block] {
                let ratio = model.geometries[block].compressionRatio
                let both = storage.view([2, ratio, hd], dtype: .float32)
                state.caches[block].compressorState = DeepSeekV41Compressor.State(
                    values: both[0], scores: both[1])
            }
        }
        caches.exportedWindows = windows
        // What the MLX path leaves in the shared runtime after a pass.
        let shared = state.shared
        if let source = pass.publishedCompressed {
            shared.publishedCompressed = state.caches[source].compressedRows
        }
        if let owner = pass.publishedKeys {
            shared.publishedIndexKeys = state.caches[owner].indexKeyRows
        }
        if pass.hasSelection {
            let selPtr = scratch.selectedIndices.contents().bindMemory(
                to: Int32.self, capacity: Swift.max(1, pass.selectionCount))
            shared.topKIndices = [
                (0..<pass.selectionCount).map { config.slidingWindow + Int(selPtr[$0]) }
            ]
        }
        if pass.hasCandidateMask {
            let maskPtr = caches.candidateMask.pointer.bindMemory(
                to: UInt8.self, capacity: Swift.max(1, pass.candidateMaskLength))
            shared.candidateMask = [(0..<pass.candidateMaskLength).map { maskPtr[$0] != 0 }]
        }
    }

    /// The line a run's record carries.
    public func recordLine() -> String {
        let s = stats
        let passes = Double(Swift.max(1, s.passes))
        let perPass = s.passes > 0 ? Double(s.hostWaits) / Double(s.passes) : 0
        var line = "V4.1 native chain: \(s.passes) passes, \(s.fallbackPasses) left to MLX, "
            + "\(s.nativeBlocks) blocks chained, fallback \(s.fallbackBlocks), "
            + String(format: "%.2f", perPass) + " host waits a pass (\(s.hostWaits)), "
            + "\(s.indexWaits) index waits "
            + String(format: "%.4f", s.indexWaitSeconds) + " s, "
            + "\(s.gpuIndexSelections) GPU index selects, "
            + "\(s.reuseGatherSkips) reuse gather skips, "
            + "\(s.nativeHeads) native heads, a pass "
            + String(format: "%.4f", s.blockWaitSeconds / passes) + " s in block waits, "
            + String(format: "%.4f", s.expertTakeSeconds / passes) + " s taking experts, "
            + String(format: "%.4f", s.headSeconds / passes) + " s in the head, "
            + "\(s.commandBuffers) command buffers, \(s.imports) state imports, "
            + "\(s.wraps) wraps " + String(format: "%.4f", s.wrapSeconds / passes)
            + " s a pass (" + String(format: "%.4f", s.evalSeconds / passes)
            + " s evaluating), \(s.sharedLateWaits) late shared experts, "
            + "\(s.outputDownWaits) wo_a waits "
            + String(format: "%.4f", s.outputDownWaitSeconds / passes) + " s a pass, "
            + "\(s.outputDownBlockFP8) wo_a read from Block-FP8, "
            + "\(s.hitOverlapBlocks) hit-overlap blocks, "
            + (s.streamedMissBatches > 0 ? "\(s.streamedMissBatches) streamed miss CBs, " : "")
            + "\(s.matrixMLABlocks) matrix MLA blocks, "
            + "\(s.singleCBPasses) single-CB passes"
        if s.singleCBVerifyPasses > 0 {
            let tokPerPass = Double(s.singleCBVerifyKept) / Double(s.singleCBVerifyPasses)
            line += String(
                format: ", %d verify passes (%d/%d kept, %.2f tok/pass, %d rollbacks)",
                s.singleCBVerifyPasses, s.singleCBVerifyKept, s.singleCBVerifyProposed,
                tokPerPass, s.singleCBVerifyRollbacks)
        }
        if s.stagedBlocks > 0 || s.guessWaits > 0 {
            line +=
                ", \(s.guessWaits) guess waits "
                + String(format: "%.4f", s.guessWaitSeconds / passes)
                + " s a pass, \(s.stagedBlocks) staged blocks (\(s.guessLedBlocks) led)"
        }
        if s.currentKVCapacity > 0 || s.kvTierGrowths > 0 || s.slabWidthSheds > 0 {
            line +=
                ", kvCapacity=\(s.currentKVCapacity) "
                + "(growths=\(s.kvTierGrowths), slabSheds=\(s.slabWidthSheds))"
        }
        if let recall = preAttnRecallStats, recall.blocksObserved > 0 {
            let overall = recall.totalActualExperts > 0
                ? Double(recall.overallTopKHits) / Double(recall.totalActualExperts) : 0
            line += String(
                format: " | preattn-recall: overall=%.3f (%d/%d)",
                overall, recall.overallTopKHits, recall.totalActualExperts)
            if recall.totalActualMisses > 0 {
                let misses = Double(recall.totalActualMisses)
                let r2 = Double(recall.missRecallHitsTop2) / misses
                let e2 = Double(recall.missWastedTop2) / misses
                let r3 = Double(recall.missRecallHitsTop3) / misses
                let e3 = Double(recall.missWastedTop3) / misses
                let r6 = Double(recall.missRecallHitsTop6) / misses
                let e6 = Double(recall.missWastedTop6) / misses
                line += String(
                    format:
                        " misses=%d top2(rec=%.3f,extra=%.3f) top3(rec=%.3f,extra=%.3f) top6(rec=%.3f,extra=%.3f)",
                    recall.totalActualMisses, r2, e2, r3, e3, r6, e6)
            }
        }
        return line
    }
}

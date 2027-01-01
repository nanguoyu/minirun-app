import Foundation
import MLX
import MLXBridge
import Metal
import MinirunKit
import StorageCore

/// What a Qwen4 run keeps resident, in the memory dial's order (ADR 0026
/// decision 4, design section 6). Nothing is pinned at the floor; then every
/// layer's dense weights and the final mixer; then the output head; then
/// every routed expert. The embedding and the n-gram table are never pinned.
/// (The MTP rung, A's MTP dense weights, belongs to the drafter and is not
/// part of this runner.)
public struct Qwen4Residency: Sendable, Equatable, Codable, CustomStringConvertible {
    public var pinsLayerDense: Bool
    public var pinsHead: Bool
    public var pinsExperts: Bool

    public init(pinsLayerDense: Bool, pinsHead: Bool, pinsExperts: Bool) {
        self.pinsLayerDense = pinsLayerDense
        self.pinsHead = pinsHead
        self.pinsExperts = pinsExperts
    }

    public static let floor = Qwen4Residency(pinsLayerDense: false, pinsHead: false, pinsExperts: false)
    public static let layerDense = Qwen4Residency(pinsLayerDense: true, pinsHead: false, pinsExperts: false)
    public static let layerDenseAndHead = Qwen4Residency(
        pinsLayerDense: true, pinsHead: true, pinsExperts: false)
    public static let everything = Qwen4Residency(pinsLayerDense: true, pinsHead: true, pinsExperts: true)

    /// The rungs in the dial's order.
    public static let rungs: [Qwen4Residency] = [.floor, .layerDense, .layerDenseAndHead, .everything]

    public var description: String {
        switch self {
        case .floor: return "floor"
        case .layerDense: return "layer-dense"
        case .layerDenseAndHead: return "layer-dense-and-head"
        case .everything: return "everything"
        default:
            return "dense \(pinsLayerDense), head \(pinsHead), experts \(pinsExperts)"
        }
    }
}

/// How a ``Qwen4Model`` runs. The defaults are the product's: BF16
/// activations and rows dequantised in the scales' dtype, as both references
/// compute; a check against a float64 reference sets `.float32` for both.
public struct Qwen4ModelOptions: Sendable {
    public var activationDType: DType = .bfloat16
    public var rowDequantization: Qwen4RowDequantization = .scaleDType
    public var residency: Qwen4Residency = .floor
    /// Tiles the expert pool holds; nil is three per routed expert of a
    /// token, `3 * num_experts_per_tok` (design section 6's eight expert
    /// slots).
    public var expertPoolSlots: Int?
    /// Routed experts each layer holds across tokens (``Qwen4ExpertSlabPool``),
    /// from `num_experts_per_tok` to every routed expert; 0, the default,
    /// streams them through the pool of ``expertPoolSlots`` instead. The
    /// memory plan states it (`Qwen4MemoryPlan.heldExpertsPerLayer`). Ignored
    /// when every expert is resident.
    public var heldExpertsPerLayer: Int = 0
    /// Optional explicit reader concurrency override for the expert store;
    /// `nil` uses the capability-scaled default (`4` on iOS/iPadOS,
    /// `min(16, max(8, activeProcessorCount))` on macOS for v2 `EXPB` bundles;
    /// `3 * expertsPerToken` for v1 held pools).
    public var expertQueueDepth: Int? = nil
    /// Read whole tiles and check each tile's SHA-256.
    public var verifiesTileDigests: Bool = true
    /// Positions behind the end a state can be truncated to.
    public var rollbackWindow: Int = 0
    /// How a multi-token pass walks a layer's routed experts. A one-token
    /// pass is the same either way.
    public var expertSchedule: DeepSeekV41ExpertSchedule = .expertMajor
    public var attentionScoreBytes: Int = Qwen4SparseAttention.defaultAttentionScoreBytes
    /// Profile one-token passes (``Qwen4DecodeProfile``); off in a product run.
    public var profile: Qwen4ProfileMode = .off
    /// How the weights a pass streams are read: ahead on a reader thread
    /// within a byte bound, and the head in windows. The memory plan states
    /// it (`Qwen4MemoryPlan.streamSchedule`); the default reads each item on
    /// the pass's thread when needed, one head tile at a time.
    public var streamSchedule: Qwen4StreamSchedule = .serial
    /// Keep every pass's routed experts (``Qwen4Model/routingLog``), so an
    /// expert residency can be replayed against a real run; off in a product
    /// run.
    public var recordsRouting = false
    /// The widest verify pass (``Qwen4Model/verify(_:state:mode:)``) the
    /// model's states take: their QSA caches keep the raw indexer keys a
    /// rollback of `verifyRows - 1` positions reopens. 0 or 1 adds nothing.
    public var verifyRows = 0
    /// Read the MTP head's dense weights (``Qwen4MTPHeadWeights``) and keep
    /// them resident, for drafting (`docs/design/qwen4-mtp.md`).
    public var loadsMTPHead = false
    /// Keep the resident dense weights, final mixer and head in physical
    /// memory (`mlock`), so the system neither pages them out nor
    /// compresses them. The bytes are the ones the residency already holds.
    /// A refusal leaves the run going unlocked
    /// (``Qwen4Model/weightLock`` says what was granted). Not the routed
    /// experts: ``locksHeldExperts`` asks for those.
    public var locksResidentWeights = false
    /// Keep the held pool's slabs in physical memory too
    /// (``Qwen4ExpertSlabPool/setLocksSlabs(_:calls:alongsideLockedBytes:)``):
    /// every layer's slab is made when the lock is asked for, and a resized
    /// pool's new slabs are kept as they are made. Each mapping is granted or
    /// refused on its own (``Qwen4Model/memoryLock``). Nothing without a held
    /// pool.
    public var locksHeldExperts = false
    /// The calls that lock: the system's in a product run.
    public var memoryLockCalls: Qwen4MemoryLockCalls = .system
    /// Open expert tile descriptors with `F_NOCACHE` so routed expert misses
    /// do not flood the OS file cache or drive VM compression.
    public var expertsBypassFileCache = false
    /// When `expertsBypassFileCache` is true on v2 `EXPB` bundles, route warm
    /// re-misses that hit a per-layer 32-slot ARC ghost list through a cached
    /// descriptor (`fd_cached`) with an automatic `compressedBytes > 256 MiB`
    /// circuit breaker. Zero impact when `expertsBypassFileCache` is false.
    public var expertsUseUBCVictimCache = true
    /// Eviction policy for held per-layer expert slabs (`.slru` or `.lru`).
    public var expertCachePolicy: Qwen4ExpertCachePolicy = .slru
    /// Pipeline pinned-layer single-token decode and verify passes with
    /// inter-layer `asyncEval` when experts are held or resident (`profile == nil`),
    /// keeping held slab leases fenced until the pass drains.
    public var interLayerAsyncEval = true
    /// Over a held pool, at a layer where some routed experts are held and
    /// some must be read: submit the held experts' products and the shared
    /// expert to the GPU (`asyncEval`) while the missing experts are read,
    /// then multiply those and combine. A layer whose experts are all held
    /// is one gather, as without it. No value changes: every (row, slot)
    /// product is the same one-row gather, and the slot sum keeps its order.
    /// Not under a decode profile, whose forcing points would serialise it.
    public var hitWhileMiss = true
    /// Use clean read-only file-backed `mmap` (`PROT_READ, MAP_SHARED`) for
    /// pinned 16 KiB-aligned whole-page stream tensors when the container is
    /// confirmed on local, internal, non-removable storage.
    public var mapsCleanResidentTensors = false
    /// Decode one-token passes through ``Qwen4NativePass``: the decoder
    /// layers as fused Metal kernels outside MLX's graph builder, the
    /// embedding, the PLE addition and the head through MLX. Off by default:
    /// the native kernels sum in another order than MLX's, so the ids are
    /// held to the reference, not to MLX's pass. Needs the dense weights
    /// resident, the routed experts resident or held, BF16 activations and
    /// no decode profile, and refuses a model without them by name; a
    /// position the native layers do not cover runs MLX's pass
    /// (``Qwen4Model/usesNativeDecode(state:)``).
    public var nativeDecode = false
    /// Over a held pool, in a native decode step and a native verify pass of
    /// one row: a layer's held experts and its shared expert's down go to
    /// the GPU while its missed experts are read
    /// (``Qwen4NativePass/overlapsMissedReads``). No value changes. Off by
    /// default, a measuring switch: on the M1 Max, GPU work during the reads
    /// slowed a token. Means nothing without ``nativeDecode``; not in a step
    /// that profiles its dispatches, nor in a verify pass of several rows.
    public var nativeHitWhileMiss = false
    /// Over a held pool, in a native decode step and a native verify pass of
    /// one row: each layer's experts are guessed once the layer before it
    /// has run (the layer's router on its MLP mixer of its input streams,
    /// top `k`), and the guesses the layer does not hold are read into the
    /// pool's staging slots while the layer's attention half runs
    /// (``Qwen4NativePass/prefetchesGuesses``,
    /// ``Qwen4ExpertSlabPool/stage(layer:experts:)``); a missed expert a
    /// guess read is copied into its slot instead of read. No value changes.
    /// Off by default, a measuring switch. Means nothing without
    /// ``nativeDecode``; not in a step that profiles its dispatches, nor in
    /// a verify pass of several rows.
    public var nativePrefetch = false
    /// Physical non-weight GPU working-set headroom kept unpinned inside
    /// `MTLDevice.recommendedMaxWorkingSetSize` by ``Qwen4NativePass``'s
    /// queue-level `MTLResidencySet`. Runners populate this with
    /// ``Qwen4GPUResidencyAccounting/totalReservedHeadroomBytes(entryFootprintBytes:entryGPUAllocatedBytes:nonWeightReserveBytes:)``
    /// so the residency set and planner share the same physical ceiling.
    public var residencyReservedHeadroomBytes: UInt64 =
        Qwen4GPUResidencyAccounting.nonWeightWorkingSetReserveBytes

    /// Runtime quantization mode for Qwen4 Sparse Attention K and V cache blocks
    /// (`.bf16` default; opt-in `.q8` or `.q4`). Group keys and raw indexer keys
    /// remain in `activationDType`.
    public var kvQuantMode: Qwen4KVQuantMode = .bf16

    public init() {}
}

/// The routed experts of one pass, for a replay of the expert residency.
public struct Qwen4PassRouting: Codable, Sendable, Equatable {
    /// `prefill` or `decode`.
    public let phase: String
    public let tokens: Int
    /// `[layer]`: a one-token pass's experts in the router's order; a longer
    /// pass's distinct experts, ascending, the set its expert-major walk reads.
    public let layers: [[Int]]

    public init(phase: String, tokens: Int, layers: [[Int]]) {
        self.phase = phase
        self.tokens = tokens
        self.layers = layers
    }
}

/// One layer's router inputs in a pass of MLX's, for ``Qwen4Model``'s test
/// seam `routerTrace`.
struct Qwen4RouterTraceEvent {
    let layer: Int
    /// `prefill` or `decode`, as ``Qwen4PassRouting/phase``.
    let phase: String
    /// `[T, S*D]`: the layer's input streams, after the PLE layer's addition.
    let layerInput: MLXArray
    /// `[T, D]`: the attention mixer's output, the attention branch's input.
    let attentionInput: MLXArray
    /// `[T, D]`: the MLP mixer's output, the router's input.
    let routerInput: MLXArray
    let selection: Qwen4Router.Selection
}

/// Thread-safe lazy host materialization for one row of float32 logits.
final class Qwen4LazyHostLogits: @unchecked Sendable {
    private let lock = NSLock()
    private var array: MLXArray?
    private var nativeBuffer: Qwen4NativeLogitsBuffer?
    private var cached: [Float]?

    init(values: [Float]) {
        self.cached = values
    }

    init(array: MLXArray) {
        self.array = array
    }

    init(nativeBuffer: Qwen4NativeLogitsBuffer) {
        self.nativeBuffer = nativeBuffer
    }

    func hostValues() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        if let cached { return cached }
        if let nativeBuffer {
            let values = nativeBuffer.row(0)
            cached = values
            self.nativeBuffer = nil
            return values
        }
        guard let array else { return [] }
        let values = array.asType(.float32).asArray(Float.self)
        cached = values
        self.array = nil
        return values
    }
}

/// One pass's answer.
public struct Qwen4Step {
    private let logitsStorage: Qwen4LazyHostLogits
    /// The last position's logits, float32. Materialized on the host on first
    /// access when computed on GPU without copying the vocabulary row eagerly.
    public var logits: [Float] { logitsStorage.hostValues() }
    /// Deferred host-logits accessor so callers that only need the last turn
    /// digest avoid copying intermediate passes' vocabulary rows to CPU.
    public var logitsProvider: @Sendable () -> [Float] {
        let storage = logitsStorage
        return { storage.hostValues() }
    }
    public let greedyTokenID: Int
    /// `[layer][token]` routed expert ids, descending score.
    public let routing: [[[Int]]]
    /// `[layer][token]` router boundary gaps, in steps of the compared dtype.
    public let routingBoundaryGapSteps: [[Int]]
    /// `[layer]` what each QSA position attended.
    public let attentionRows: [Int: [Qwen4SparseAttention.Row]]
    public let seconds: Double
    /// The passes a prefill took, in tokens; one entry for a decode step.
    public var passes: [Int] = []
    /// What the read-ahead threads did during this pass (summed over a
    /// prefill's passes); nil without them.
    public var streamReader: Qwen4StreamReaderPass?
    /// Where the pass's thread spent its time, from the brackets the pass
    /// has without profiling (``Qwen4PassTimings``); summed over a prefill's
    /// passes.
    public var timings = Qwen4PassTimings()
    /// Every row's pre-mixer streams `[T, S*D]`, when the pass was asked to
    /// keep them (the MTP head's input); nil otherwise.
    public var preMixerStreams: MLXArray? = nil

    init(
        logitsStorage: Qwen4LazyHostLogits, greedyTokenID: Int, routing: [[[Int]]],
        routingBoundaryGapSteps: [[Int]], attentionRows: [Int: [Qwen4SparseAttention.Row]],
        seconds: Double, passes: [Int] = [], timings: Qwen4PassTimings = Qwen4PassTimings()
    ) {
        self.logitsStorage = logitsStorage
        self.greedyTokenID = greedyTokenID
        self.routing = routing
        self.routingBoundaryGapSteps = routingBoundaryGapSteps
        self.attentionRows = attentionRows
        self.seconds = seconds
        self.passes = passes
        self.timings = timings
    }

    init(
        logits: [Float], greedyTokenID: Int, routing: [[[Int]]],
        routingBoundaryGapSteps: [[Int]], attentionRows: [Int: [Qwen4SparseAttention.Row]],
        seconds: Double, passes: [Int] = [], timings: Qwen4PassTimings = Qwen4PassTimings()
    ) {
        self.init(
            logitsStorage: Qwen4LazyHostLogits(values: logits), greedyTokenID: greedyTokenID,
            routing: routing, routingBoundaryGapSteps: routingBoundaryGapSteps,
            attentionRows: attentionRows, seconds: seconds, passes: passes, timings: timings)
    }

    /// `self` followed by `next`: the routing and attention rows of both,
    /// the logits of `next`, the seconds summed.
    func followed(by next: Qwen4Step) -> Qwen4Step {
        var rows = attentionRows
        for (layer, more) in next.attentionRows { rows[layer, default: []] += more }
        var result = Qwen4Step(
            logitsStorage: next.logitsStorage, greedyTokenID: next.greedyTokenID,
            routing: zip(routing, next.routing).map { $0 + $1 },
            routingBoundaryGapSteps: zip(routingBoundaryGapSteps, next.routingBoundaryGapSteps)
                .map { $0 + $1 },
            attentionRows: rows, seconds: seconds + next.seconds)
        result.passes = passes + next.passes
        result.streamReader = Self.sum(streamReader, next.streamReader)
        result.timings = timings.adding(next.timings)
        return result
    }

    static func sum(
        _ a: Qwen4StreamReaderPass?, _ b: Qwen4StreamReaderPass?
    ) -> Qwen4StreamReaderPass? {
        guard let a else { return b }
        guard let b else { return a }
        return Qwen4StreamReaderPass(
            busySeconds: a.busySeconds + b.busySeconds, bytes: a.bytes + b.bytes,
            waitSeconds: a.waitSeconds + b.waitSeconds, reads: a.reads + b.reads)
    }
}

/// One decoder layer's weights.
struct Qwen4LayerWeights {
    enum Mixer {
        case gatedDeltaNet(Qwen4GatedDeltaNet.Weights)
        case sparseAttention(Qwen4SparseAttentionWeights)
    }

    let attentionMixer: Qwen4GatedResidual.Weights
    let feedForwardMixer: Qwen4GatedResidual.Weights
    let mixer: Mixer
    let router: MLXArray
    let shared: Qwen4MoE.SharedExpert
    let ple: Qwen4PLE.Weights?
    /// Bytes the arrays hold.
    let bytes: Int
}

/// Qwen4-35B-A3B's forward pass over a container (design section 2), for a
/// prefill of `T` tokens and for one-token decode, without MTP.
///
/// ```text
/// H = repeat(embed(token), S)
/// for layer in 0..<L:
///     if layer is the PLE layer: H = H + PLE(H, token ids)
///     x, inj = GatedResidual_attn(H);  H = H + inj * (GDN or QSA)(x)
///     x, inj = GatedResidual_mlp(H);   H = H + inj * MoE(x)
/// logits = lm_head(FinalMixer(H))
/// ```
///
/// Every operator is the one the operator stages hold to their references;
/// what this adds is the assembly, the residency and the state. Weights the
/// residency does not pin are read per pass and released at the end of their
/// layer; routed experts go through ``Qwen4ExpertStore``. A multi-token pass
/// reads each layer's routed experts once, in runs of `num_experts_per_tok`
/// in file order, and computes every row routed to a run from that one read
/// (V4.1's expert-major prefill, `DeepSeekV41ExpertSchedule`); a decode step
/// stacks its own token's experts.
public final class Qwen4Model {
    public let container: Qwen4Container
    public var config: Qwen4Config { container.config }
    public private(set) var options: Qwen4ModelOptions
    public let experts: Qwen4ExpertStore
    let gatedDeltaNetGeometry: Qwen4GatedDeltaNet.Geometry
    let attentionGeometry: Qwen4SparseAttentionGeometry
    let hasher: Qwen4NGramHasher
    let plan: Qwen4LayerPlan
    /// The one-token passes' profile, when ``Qwen4ModelOptions/profile`` asks.
    public let profile: Qwen4DecodeProfile?
    private var readTimingsAtFirstToken: DeepSeekV41ExpertReadTimings.Snapshot?
    /// Every pass's routed experts, when ``Qwen4ModelOptions/recordsRouting``
    /// asks; empty otherwise.
    public private(set) var routingLog: [Qwen4PassRouting] = []
    var passPhase = "prefill"

    func appendRouting(_ routing: Qwen4PassRouting) { routingLog.append(routing) }
    /// Test seam: told, on the pass's thread, how each layer's held experts
    /// were gathered (``Qwen4HeldGatherEvent``).
    var heldGatherTrace: ((Qwen4HeldGatherEvent) -> Void)?
    /// Test seam: given each layer's input streams (after the PLE layer's
    /// addition, where it has one) and its output streams, unevaluated, on
    /// the pass's thread before the layer's evaluation. Evaluating them
    /// there adds a forcing point and changes no value.
    var layerTrace: ((_ layer: Int, _ input: MLXArray, _ output: MLXArray) -> Void)?
    /// Test seam: given each layer's router inputs (``Qwen4RouterTraceEvent``)
    /// on the pass's thread, once the layer's routing is on the host and
    /// before the layer's closing evaluation. The router's read-back has
    /// evaluated every array it carries; evaluating more from them adds a
    /// forcing point and changes no value of the pass.
    var routerTrace: ((Qwen4RouterTraceEvent) -> Void)?
    /// The MTP head, when ``Qwen4ModelOptions/loadsMTPHead`` asked for it.
    public internal(set) var mtpHead: Qwen4MTPHeadWeights?

    // Readable inside the module (and by the MTP verify arm of the stated-run
    // tests, `Qwen4VerifyPass`), written only here.
    private(set) var pinnedLayers: [Qwen4LayerWeights]?
    private(set) var pinnedFinalMixer: Qwen4GatedResidual.Weights?
    private(set) var pinnedHead: AffineWeights?
    private var finalMixerBytes = 0
    private var layerDenseMappedBytes = 0
    private var finalMixerMappedBytes = 0
    private var headMappedBytes = 0
    private(set) var mtpHeadMappedBytes = 0
    /// Total bytes of pinned resident tensors currently backed by clean
    /// read-only file `mmap` zero-copy adopted by MLX.
    public var mappedResidentBytes: Int {
        layerDenseMappedBytes + finalMixerMappedBytes + headMappedBytes + mtpHeadMappedBytes
    }
    /// The allocations the resident dense weights, final mixer, head and
    /// MTP head were adopted from, in that order
    /// (``Qwen4ModelOptions/locksResidentWeights``).
    private(set) var residentRegions = [Qwen4LockableRegion]()
    /// What the last request to keep the resident weights in memory asked
    /// and was granted; nil while none is in force.
    public private(set) var weightLock: Qwen4WeightLockOutcome?

    /// How the streamed weights are read now: the options' schedule, or
    /// the one ``setStreamSchedule(_:)`` set since.
    public private(set) var streamSchedule = Qwen4StreamSchedule.serial
    /// What a pass streams, in the order it uses it, and the index of each
    /// kind in that cycle (``Qwen4StreamSchedule``).
    private(set) var streamItems = [Qwen4StreamItem]()
    /// The native decode pass, made during preparation or at the first step
    /// that takes it.
    private(set) var nativePass: Qwen4NativePass?
    /// Fused native Metal finalMixer + pinned lm_head + argmax sharing
    /// `nativePass`'s command queue; nil when the head is streamed or uses an
    /// unsupported quantization.
    private(set) var nativeHead: Qwen4NativeHead?
    /// Native Metal MTP pass (`Qwen4NativeMTP`) sharing `nativePass`'s command
    /// queue and workspaces; nil until prepared for MTP or the first eligible
    /// native `mtpPass`.
    var nativeMTP: Qwen4NativeMTP?
    /// MTP passes run through `Qwen4NativeMTP`, and those left to MLX while
    /// `options.nativeDecode` is on (before `nativePass` is made, `n > 4`,
    /// `headRows != nil`, at/above `firstSelectingPosition`, or unsupported).
    public internal(set) var nativeMTPPasses = 0
    public internal(set) var nativeMTPFallbackPasses = 0
    /// Decode steps the native pass took, and those the option left to MLX's
    /// pass because the position selects.
    public private(set) var nativeDecodeSteps = 0
    public private(set) var nativeDecodeFallbackSteps = 0
    /// Layers whose held experts ran while their missed ones were read, over
    /// the native steps and verify passes
    /// (``Qwen4ModelOptions/nativeHitWhileMiss``).
    public internal(set) var nativeOverlappedLayers = 0
    /// Layers whose guesses were read ahead, and of them those whose own
    /// routing had not finished on the GPU when the reads were queued, over
    /// the native steps and one-row verify passes
    /// (``Qwen4ModelOptions/nativePrefetch``).
    public private(set) var nativeGuessedLayers = 0
    public private(set) var nativeLedLayers = 0
    /// Verify passes through the native pass, and those it left to MLX's
    /// (rows at or past the first selecting position).
    public internal(set) var nativeVerifyPasses = 0
    public internal(set) var nativeVerifyFallbackPasses = 0
    private let layerTensorNames: [[String]]
    private let finalMixerTensorNames: [String]
    private(set) var firstHeadItem = 0
    private var streamReader: Qwen4StreamReader?

    public init(container: Qwen4Container, options: Qwen4ModelOptions = Qwen4ModelOptions()) throws {
        self.container = container
        self.options = options
        let config = container.config
        guard options.rollbackWindow >= 0 else {
            throw Qwen4Error.configuration("rollback window \(options.rollbackWindow) is negative")
        }
        guard config.indexerKeyValueHeadCount == 1 else {
            throw Qwen4Error.unsupportedArchitecture(
                "indexer_kv_heads \(config.indexerKeyValueHeadCount); QSA's indexer has one key head")
        }
        plan = config.layerPlan(includingMTP: false)
        gatedDeltaNetGeometry = Qwen4GatedDeltaNet.Geometry(
            hidden: config.hiddenSize, keyHeads: config.linearKeyHeadCount,
            valueHeads: config.linearValueHeadCount, keyHeadDim: config.linearKeyHeadDimension,
            valueHeadDim: config.linearValueHeadDimension,
            convKernel: config.linearConvolutionKernel, eps: config.rmsNormEpsilon)
        attentionGeometry = try Qwen4SparseAttentionGeometry(
            hiddenSize: config.hiddenSize, heads: config.attentionHeadCount,
            keyValueHeads: config.keyValueHeadCount, headDimension: config.attentionHeadDimension,
            rotaryDimension: config.rotaryDimension, ropeTheta: config.ropeTheta,
            indexerHeads: config.indexerHeadCount, indexerHeadDimension: config.indexerHeadDimension,
            indexerBudget: config.indexerBudget, compressRatio: config.indexerCompressRatio,
            normEpsilon: config.rmsNormEpsilon,
            normConvention: container.behaviour.sparseAttentionNormConvention,
            tieRule: container.behaviour.tieRule)
        hasher = Qwen4NGramHasher(geometry: container.ngramGeometry)
        profile = options.profile == .off ? nil : Qwen4DecodeProfile(mode: options.profile)

        let defaultSlots = options.expertPoolSlots ?? 3 * config.expertsPerToken
        if options.residency.pinsExperts {
            experts = try Qwen4ExpertStore(
                residentFrom: container, includingMTP: options.loadsMTPHead)
        } else if options.heldExpertsPerLayer > 0 {
            experts = try Qwen4ExpertStore(
                container: container, heldExpertsPerLayer: options.heldExpertsPerLayer,
                streamingSlots: defaultSlots, queueDepth: options.expertQueueDepth,
                verifiesTileDigests: options.verifiesTileDigests,
                readTimings: profile == nil ? nil : DeepSeekV41ExpertReadTimings(),
                expertsBypassFileCache: options.expertsBypassFileCache,
                expertsUseUBCVictimCache: options.expertsUseUBCVictimCache,
                cachePolicy: options.expertCachePolicy)
        } else {
            experts = try Qwen4ExpertStore(
                container: container, slots: defaultSlots,
                queueDepth: options.expertQueueDepth,
                verifiesTileDigests: options.verifiesTileDigests,
                readTimings: profile == nil ? nil : DeepSeekV41ExpertReadTimings(),
                expertsBypassFileCache: options.expertsBypassFileCache,
                expertsUseUBCVictimCache: options.expertsUseUBCVictimCache,
                cachePolicy: options.expertCachePolicy)
        }
        let manifest = container.manifest
        layerTensorNames = plan.layers.map { spec in
            manifest.streamTensors(unit: Qwen4Manifest.layerUnit(spec.index))
                .filter { $0.family == "layer_dense" && !Qwen4Model.isUnreadConstant($0) }.map(\.name)
        }
        finalMixerTensorNames = manifest.streamTensors(unit: "global00")
            .filter { $0.family == "final_mixer" }.map(\.name)

        if options.residency.pinsLayerDense {
            let dense = Qwen4RegionCollector(kind: "layerDense")
            let mixer = Qwen4RegionCollector(kind: "finalMixer")
            var denseMapped = 0
            pinnedLayers = try plan.layers.map {
                let loaded = try loadLayer($0, regions: dense, mappedBytes: &denseMapped)
                return loaded
            }
            layerDenseMappedBytes = denseMapped
            var mixerMapped = 0
            pinnedFinalMixer = try loadFinalMixer(regions: mixer, mappedBytes: &mixerMapped)
            finalMixerMappedBytes = mixerMapped
            residentRegions += dense.regions + mixer.regions
        }
        if options.residency.pinsHead {
            let head = Qwen4RegionCollector(kind: "head")
            let loaded = try container.pinnedHead(
                regions: head, mapsCleanFiles: options.mapsCleanResidentTensors)
            let weights = loaded.weights
            eval(weights.packed, weights.scales, weights.biases)
            pinnedHead = weights
            headMappedBytes = loaded.mappedBytes
            residentRegions += head.regions
        }
        if options.loadsMTPHead {
            let mtp = Qwen4RegionCollector(kind: "mtpHead")
            var mtpMapped = 0
            mtpHead = try loadMTPHead(regions: mtp, mappedBytes: &mtpMapped)
            mtpHeadMappedBytes = mtpMapped
            residentRegions += mtp.regions
        }
        if options.locksResidentWeights { setLocksResidentWeights(true) }
        if options.locksHeldExperts { try setLocksHeldExperts(true) }
        try setStreamSchedule(options.streamSchedule)
    }

    /// Bytes the MTP head's resident dense weights hold; 0 without the head.
    public var mtpHeadBytes: Int { mtpHead?.bytes ?? 0 }

    /// Read the MTP head now, or release it: a held model whose next turn's
    /// plan drafts, or no longer does. Call between passes.
    public func setLoadsMTPHead(_ loads: Bool) throws {
        options.loadsMTPHead = loads
        if loads, mtpHead == nil {
            let mtp = Qwen4RegionCollector(kind: "mtpHead")
            var mtpMapped = 0
            let head = try loadMTPHead(regions: mtp, mappedBytes: &mtpMapped)
            try experts.makeResident(unit: head.unit)
            mtpHead = head
            mtpHeadMappedBytes = mtpMapped
            residentRegions += mtp.regions
            if options.locksResidentWeights { setLocksResidentWeights(true) }
        } else if !loads, mtpHead != nil {
            for region in residentRegions where region.kind == "mtpHead" { region.unlock() }
            residentRegions.removeAll { $0.kind == "mtpHead" }
            mtpHead = nil
            nativeMTP = nil
            mtpHeadMappedBytes = 0
            MLX.Memory.clearCache()
            if options.locksResidentWeights {
                let live = residentRegions.filter { !$0.isFreed }
                weightLock = live.isEmpty
                    ? nil
                    : Qwen4WeightLockOutcome.state(
                        of: live, error: weightLock?.error,
                        memlockLimitBytes: weightLock?.memlockLimitBytes)
            }
        }
    }

    // MARK: - Keeping the resident weights in memory

    /// Asks the system to keep the resident dense weights, final mixer and
    /// head in physical memory, or lets them go, from the next pass on.
    /// Nothing is read and no value changes; a refusal is recorded in
    /// ``weightLock`` and the model runs on unlocked. With nothing resident
    /// there is nothing to ask for, and ``weightLock`` stays nil.
    @discardableResult
    public func setLocksResidentWeights(_ locks: Bool) -> Qwen4WeightLockOutcome? {
        options.locksResidentWeights = locks
        guard locks else {
            for region in residentRegions { region.unlock() }
            weightLock = nil
            return nil
        }
        let live = residentRegions.filter { !$0.isFreed }
        guard !live.isEmpty else {
            weightLock = nil
            return nil
        }
        weightLock = Qwen4WeightLockOutcome.lock(
            live, calls: options.memoryLockCalls,
            alreadyLockedBytes: experts.heldExpertLock?.lockedBytes ?? 0,
            adviseRanges: residentAdviseRanges(),
            fileAccess: container.fileAccess)
        return weightLock
    }

    /// Clean-mapped file ranges for resident weights in lock priority order
    /// (`layerDense`, `finalMixer`, `head`, `mtpHead`), used to issue parallel
    /// `F_RDADVISE` ahead of `mlock`.
    private func residentAdviseRanges() -> [Qwen4FileAdviseRange] {
        guard options.mapsCleanResidentTensors, container.isOnInternalNonRemovableStorage,
            mappedResidentBytes > 0
        else { return [] }
        let page = Qwen4CleanMapping.pageSize
        let manifest = container.manifest
        var ranges = [Qwen4FileAdviseRange]()
        func appendStream(_ names: [String]) {
            for name in names {
                guard let tensor = try? manifest.tensor(name),
                    case .stream(let file, let offset) = tensor.placement
                else { continue }
                let seg = Qwen4CleanMapping.Segment(offset: offset, bytes: tensor.bytes)
                guard Qwen4CleanMapping.stitchable([seg], pageSize: page) else { continue }
                ranges.append(
                    Qwen4FileAdviseRange(
                        reference: container.reference(file), offset: offset,
                        byteCount: tensor.bytes))
            }
        }
        if pinnedLayers != nil {
            for names in layerTensorNames { appendStream(names) }
        }
        if pinnedFinalMixer != nil {
            appendStream(finalMixerTensorNames)
        }
        if pinnedHead != nil, let (file, parts) = try? container.pinnedHeadSegments() {
            let ref = container.reference(file)
            for segments in parts where Qwen4CleanMapping.stitchable(segments, pageSize: page) {
                for seg in segments {
                    ranges.append(
                        Qwen4FileAdviseRange(reference: ref, offset: seg.offset, byteCount: seg.bytes))
                }
            }
        }
        if let mtpHead {
            let mtpNames = manifest.streamTensors(unit: mtpHead.unit)
                .filter { $0.family == "mtp_dense" }.map(\.name)
            appendStream(mtpNames)
        }
        return ranges
    }

    /// Asks the system to keep the held pool's slabs in physical memory, or
    /// lets them go, from the next pass on; with nothing held it records the
    /// request for a pool made later. No value changes.
    @discardableResult
    public func setLocksHeldExperts(_ locks: Bool) throws -> Qwen4WeightLockOutcome? {
        options.locksHeldExperts = locks
        return try experts.setLocksHeldExperts(
            locks, calls: options.memoryLockCalls,
            alongsideLockedBytes: weightLock?.lockedBytes ?? 0)
    }

    /// Everything the model asked to keep in physical memory and what the
    /// system holds now: the resident weights' request and the held pool's,
    /// as one; nil when neither was asked for or there was nothing to ask.
    public var memoryLock: Qwen4WeightLockOutcome? {
        Qwen4WeightLockOutcome.merged(weightLock, experts.heldExpertLock)
    }

    deinit {
        streamReader?.stop()
    }

    // MARK: - Streaming

    /// Reads the streamed weights by `schedule` from the next pass on: a
    /// held model whose plan changed (a later turn's context leaves a
    /// different remainder) takes the new plan's schedule without reading
    /// its pinned weights again. What the previous reader held is freed.
    /// Call it between passes, never during one.
    public func setStreamSchedule(_ schedule: Qwen4StreamSchedule) throws {
        guard schedule.headWindowTiles >= 1 else {
            throw Qwen4Error.configuration("a head window of \(schedule.headWindowTiles) tiles")
        }
        let manifest = container.manifest
        var items = [Qwen4StreamItem]()
        var itemBytes = [Int]()
        func bytes(_ names: [String]) throws -> Int {
            try names.reduce(0) { $0 + (try manifest.tensor($1)).bytes }
        }
        if !options.residency.pinsLayerDense {
            for spec in plan.layers {
                items.append(.layer(spec.index))
                itemBytes.append(try bytes(layerTensorNames[spec.index]))
            }
            items.append(.finalMixer)
            itemBytes.append(try bytes(finalMixerTensorNames))
        }
        let firstHead = items.count
        if !options.residency.pinsHead {
            let tiles = container.headTileCount
            for first in stride(from: 0, to: tiles, by: schedule.headWindowTiles) {
                let count = Swift.min(schedule.headWindowTiles, tiles - first)
                items.append(.headWindow(first: first, count: count))
                itemBytes.append(count * container.headLayout.tileStride)
            }
        }
        streamReader?.stop()
        streamReader = nil
        if schedule.readAheadBytes > 0, !items.isEmpty {
            let layerNames = layerTensorNames
            let mixerNames = finalMixerTensorNames
            let uncached = schedule.bypassesFileCache
            streamReader = Qwen4StreamReader(
                items: items, itemBytes: itemBytes, aheadBytes: schedule.readAheadBytes,
                readsInFlight: Swift.max(1, schedule.readsInFlight)
            ) { [container] item in
                try Qwen4Model.read(
                    item, container: container, layerNames: layerNames, mixerNames: mixerNames,
                    uncached: uncached)
            }
        }
        streamItems = items
        firstHeadItem = firstHead
        streamSchedule = schedule
    }

    /// Reads one item of the cycle; touches no MLX, so a reader thread may
    /// call it.
    private static func read(
        _ item: Qwen4StreamItem, container: Qwen4Container, layerNames: [[String]],
        mixerNames: [String], uncached: Bool
    ) throws -> Qwen4ReadBytes {
        switch item {
        case .layer(let layer):
            return try container.readTensorBytes(
                layerNames[layer], category: .layerDense, uncached: uncached)
        case .finalMixer:
            return try container.readTensorBytes(
                mixerNames, category: .finalMixer, uncached: uncached)
        case .headWindow(let first, let count):
            return try container.readHeadWindow(first: first, count: count, uncached: uncached)
        }
    }

    /// Item `index` of the cycle, read on this thread whatever the reader
    /// does: for a read outside the pass's cycle (an MTP draft step's head),
    /// which must not take the reader's next item.
    func readOutsideCycle(_ index: Int) throws -> Qwen4ReadBytes {
        try Self.read(
            streamItems[index], container: container, layerNames: layerTensorNames,
            mixerNames: finalMixerTensorNames, uncached: streamSchedule.bypassesFileCache)
    }

    /// Item `index` of the cycle: from the reader thread, or read here.
    func streamed(_ index: Int) throws -> Qwen4ReadBytes {
        if let streamReader { return try streamReader.take(index) }
        return try Self.read(
            streamItems[index], container: container, layerNames: layerTensorNames,
            mixerNames: finalMixerTensorNames, uncached: streamSchedule.bypassesFileCache)
    }

    /// Item `index`, its seconds charged to `clock`: a read on this thread,
    /// or with read-ahead the wait for the reader's.
    func streamed(_ index: Int, clock: Qwen4PassClock, head: Bool) throws
        -> Qwen4ReadBytes
    {
        let bracket: WritableKeyPath<Qwen4PassTimings, Double> =
            streamReader != nil
            ? \.readAheadWaitSeconds : head ? \.headReadSeconds : \.denseReadSeconds
        return try clock.time(bracket) { try streamed(index) }
    }

    /// What the read-ahead thread did so far; nil without one.
    public var streamReadAhead: Qwen4StreamReadAhead? {
        streamReader.map {
            let statistics = $0.statistics
            return Qwen4StreamReadAhead(
                boundBytes: $0.aheadBytes, peakAheadBytes: statistics.peakAheadBytes,
                cycleItems: $0.items.count, cycleBytes: UInt64($0.itemBytes.reduce(0, +)),
                itemsRead: statistics.itemsRead, readSeconds: statistics.readSeconds,
                waitSeconds: statistics.waitSeconds, readsInFlight: $0.readsInFlight,
                peakReadsInFlight: statistics.peakInFlight, busySeconds: statistics.busySeconds,
                bytesRead: statistics.bytesRead)
        }
    }

    /// Switch or resize the routed-expert store between turns without touching
    /// pinned dense weights or the output head. Call between passes, never
    /// while a lease is outstanding.
    public func setHeldExpertsPerLayer(_ width: Int, streamingSlots: Int? = nil) throws {
        // The native pass binds the slabs; new ones are bound by a new pass.
        nativePass = nil
        nativeHead = nil
        nativeMTP = nil
        try experts.setHeldExpertsPerLayer(width, streamingSlots: streamingSlots)
        options.heldExpertsPerLayer = experts.heldExpertsPerLayer
    }

    // MARK: - Residency

    /// Bytes each resident term holds, from the arrays themselves.
    public struct ResidentBytes: Sendable, Equatable {
        public let layerDense: Int
        public let finalMixer: Int
        public let head: Int
        public let experts: Int
        public var total: Int { layerDense + finalMixer + head + experts }
    }

    public var residentBytes: ResidentBytes {
        ResidentBytes(
            layerDense: pinnedLayers?.reduce(0) { $0 + $1.bytes } ?? 0,
            finalMixer: pinnedFinalMixer == nil ? 0 : finalMixerBytes,
            head: pinnedHead.map { $0.packed.nbytes + $0.scales.nbytes + $0.biases.nbytes } ?? 0,
            experts: experts.residentBytes)
    }

    /// The decode profile so far, with the pool's reads since the first
    /// profiled token; nil when the model does not profile.
    public var profileSummary: Qwen4DecodeProfile.Summary? {
        guard let profile else { return nil }
        let reads = experts.readTimings.flatMap { timings in
            readTimingsAtFirstToken.map {
                timings.summary(since: $0, tokens: profile.tokenSeconds.count)
            }
        }
        return profile.summary(reads: reads)
    }

    // MARK: - State

    /// Positions a QSA cache of this model's states can truncate: the
    /// rollback window, or a verify pass's rejected rows when wider.
    var attentionRollbackWindow: Int {
        Swift.max(options.rollbackWindow, options.verifyRows - 1)
    }

    /// The state at the start of a sequence.
    public func makeState() throws -> Qwen4ModelState {
        let layers = try plan.layers.map { spec -> Qwen4ModelState.Layer in
            switch spec.kind {
            case .gatedDeltaNet: return .gatedDeltaNet(nil)
            case .sparseAttention:
                return .sparseAttention(
                    try Qwen4SparseAttentionCache(
                        geometry: attentionGeometry, rollbackWindow: attentionRollbackWindow,
                        quantMode: options.kvQuantMode))
            }
        }
        return Qwen4ModelState(
            position: 0, layers: layers,
            ple: Qwen4PLE.State(ngram: .start(container.ngramGeometry)),
            rollbackWindow: options.rollbackWindow)
    }

    // MARK: - Passes

    /// `tokens` at positions `state.position ..< state.position + T`, one pass.
    /// - Parameter passTokens: the longest pass; a longer prompt is
    ///   prefilled in passes of this many tokens, the last one shorter, each
    ///   continuing the state of the one before. Nil is one pass. The plan
    ///   chooses it from the budget (`Qwen4MemoryPlan.passTokens`). Passes of
    ///   different lengths give the same ids within float32 reassociation,
    ///   as a prefill and a decode loop do; the record states the length.
    /// - Parameter lastTokenAlone: feed every id but the last in those
    ///   passes, then the last in a pass of its own: the shape of mlx-lm's
    ///   and mlx-vlm's `generate_step`, which prefill all but the last id and
    ///   feed the last as the first step (16 then 1 for a 17-id turn).
    /// - Parameter onLayerCompleted: called on the pass's thread after each
    ///   layer's closing `eval`, with the layers this pass has completed and
    ///   the pass's layer count; a prefill in several passes counts each
    ///   pass from 1. It adds no forcing point: the layer was evaluated.
    /// - Parameter preMixer: called after each pass with the pass's
    ///   pre-mixer streams `[T, S*D]` (what the MTP head consumes, design
    ///   section 2) and the pass's tokens; nil keeps none.
    public func prefill(
        _ tokens: [Int], state: inout Qwen4ModelState, passTokens: Int? = nil,
        lastTokenAlone: Bool = false,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil,
        preMixer: ((_ streams: MLXArray, _ tokens: [Int]) throws -> Void)? = nil
    ) throws -> Qwen4Step {
        guard !tokens.isEmpty else { throw Qwen4Error.operatorInput("a prefill needs a token") }
        let body = lastTokenAlone ? tokens.count - 1 : tokens.count
        let length = passTokens ?? Swift.max(1, body)
        guard length >= 1 else {
            throw Qwen4Error.operatorInput("a prefill pass of \(length) tokens")
        }
        experts.countingPhase = .prefill
        passPhase = "prefill"
        var step: Qwen4Step?
        for first in stride(from: 0, to: body, by: length) {
            let pass = Array(tokens[first..<Swift.min(body, first + length)])
            var next = try self.pass(
                pass, state: &state, onLayerCompleted: onLayerCompleted,
                keepsStreams: preMixer != nil)
            if let preMixer, let streams = next.preMixerStreams {
                try preMixer(streams, pass)
                next.preMixerStreams = nil
            }
            step = step.map { $0.followed(by: next) } ?? next
        }
        if body < tokens.count {
            var next = try self.pass(
                [tokens[body]], state: &state, onLayerCompleted: onLayerCompleted,
                keepsStreams: preMixer != nil)
            if let preMixer, let streams = next.preMixerStreams {
                try preMixer(streams, [tokens[body]])
                next.preMixerStreams = nil
            }
            step = step.map { $0.followed(by: next) } ?? next
        }
        return step!
    }

    /// One token at `state.position`; `onLayerCompleted` as for ``prefill(_:state:passTokens:lastTokenAlone:onLayerCompleted:)``.
    /// When `writeLogits` is `false`, the native output head skips writing the
    /// full BF16 logits buffer to DRAM (materializing a row lazily only if
    /// `step.logits` is later requested).
    public func decode(
        _ token: Int, state: inout Qwen4ModelState,
        writeLogits: Bool = true,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Qwen4Step {
        experts.countingPhase = .decode
        passPhase = "decode"
        var native: Qwen4Step?
        if options.nativeDecode {
            if try usesNativeDecode(state: state) {
                native = try nativeDecode(
                    token, state: &state, writeLogits: writeLogits,
                    onLayerCompleted: onLayerCompleted)
            } else {
                nativeDecodeFallbackSteps += 1
            }
        }
        var step = try native ?? pass([token], state: &state, onLayerCompleted: onLayerCompleted)
        samplePassFMA(into: &step.timings)
        return step
    }

    /// After a decode step's or a verify pass's seconds were taken, once
    /// prepared: the GPU's rate on a short FMA chain, which follows its clock,
    /// and the host's wall seconds for it, also added to
    /// ``fmaSampleHostSeconds``.
    func samplePassFMA(into timings: inout Qwen4PassTimings) {
        guard let passFMASample else { return }
        let started = MonotonicClock.now()
        let sample = passFMASample.run()
        fmaSampleTrace?(sample)
        let host = MonotonicClock.seconds(since: started)
        fmaSampleHostSeconds += host
        timings.fmaSample = sample.map {
            RunFMASample(fmas: $0.fmas, gpuSeconds: $0.gpuSeconds, hostSeconds: host)
        }
    }

    /// The short FP32 FMA chain after each decode step, once prepared.
    private var passFMASample: Qwen4NativeReadProbe.PassSample?
    /// The host's wall seconds every FMA sample of this model took so far,
    /// from submitting it to having waited for it: a reply takes them out of
    /// its token seconds, which are wall time from one token to the next.
    public private(set) var fmaSampleHostSeconds: Double = 0
    /// Tests only: told each decode step's FMA sample right after it ran,
    /// inside the host's seconds it is charged. Nil in every other run.
    var fmaSampleTrace: ((RunFMASample?) -> Void)?

    /// Every decode step from here on, MLX's and the native pass's, and every
    /// verify pass of a drafting cycle, runs a short FP32 FMA chain after its
    /// seconds are taken and puts its rate in its timings
    /// (``Qwen4PassTimings/fmaSample``). Compiles the chain once
    /// a model; call it before a turn's decode loop, so no pass is charged
    /// for it.
    public func preparePassFMASample() throws {
        guard passFMASample == nil else { return }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw Qwen4Error.unsupportedArchitecture("FMA sample: no Metal device")
        }
        passFMASample = try Qwen4NativeReadProbe.PassSample(device: device)
    }

    /// Decode through ``Qwen4NativePass`` from here on, or through MLX's
    /// pass again, for an A/B on one model. Between passes.
    public func setNativeDecode(_ native: Bool) {
        options.nativeDecode = native
    }

    /// Native decode steps overlap a layer's held experts with its missed
    /// reads from here on, or not (``Qwen4ModelOptions/nativeHitWhileMiss``).
    /// Between passes.
    public func setNativeHitWhileMiss(_ overlaps: Bool) {
        options.nativeHitWhileMiss = overlaps
    }

    /// Native decode steps read each layer's guessed experts ahead from here
    /// on, or not (``Qwen4ModelOptions/nativePrefetch``); the held pool's
    /// staging slots are made with the native pass, or let go now. Between
    /// passes.
    public func setNativePrefetch(_ prefetches: Bool) throws {
        options.nativePrefetch = prefetches
        try experts.setStagesGuesses(prefetches && nativePass != nil)
    }

    /// Whether the next decode step through the native pass profiles one
    /// layer of each kind dispatch by dispatch
    /// (``Qwen4PassTimings/nativeDispatchProfiles``); that step clears it.
    public private(set) var nativeDispatchProfileRequested = false

    /// Tests only (the MTP arm's `MINIRUN_QWEN4_MTP_DISPATCH_PROFILE`):
    /// every pass through the native layers, a decode step and a verify
    /// pass of any rows, profiles its profiled layers dispatch by dispatch
    /// and is handed here. Nil in every product path.
    var nativePassProfileSink: ((NativePassProfile) -> Void)?

    /// A pass through the native layers as ``nativePassProfileSink`` gets it.
    struct NativePassProfile {
        let rows: Int
        let seconds: Double
        let timings: Qwen4PassTimings
        /// `[layer]`: the experts of the rows' union.
        let unions: [Int]
    }

    /// The next native decode step profiles one layer of each kind, as a
    /// reply asks once (``Qwen4NativePass/step(hidden:state:model:token:clock:profile:)``).
    /// A step through MLX's pass leaves the request for the next native one.
    public func requestNativeDispatchProfile(_ requested: Bool = true) {
        nativeDispatchProfileRequested = requested
    }

    /// The read probe's kernels, compiled at their first use.
    private var nativeReadProbeKernels: Qwen4NativeReadProbe.Kernels?

    /// A plain read of the resident projections the native pass's layers
    /// read, and FMAs in FP32, FP16 and both, timed on the GPU
    /// (``Qwen4NativeReadProbe``), as a reply asks once after its last decode
    /// step; nil while the native pass has not been made. Between passes: it
    /// changes no value a pass reads.
    public func probeNativeRead() throws -> RunReadProbe? {
        guard let native = nativePass, let layers = pinnedLayers else { return nil }
        if nativeReadProbeKernels == nil { nativeReadProbeKernels = passFMASample?.kernels }
        return try Qwen4NativeReadProbe.measure(layers: layers, pass: native, kernels: &nativeReadProbeKernels).probe
    }

    /// Let go of the native decode pass and its buffers, and decode through
    /// MLX's pass, for a turn that does not take the native pass on a model
    /// that made one. A later native step makes a new pass. Between passes.
    public func releaseNativeDecode() {
        options.nativeDecode = false
        nativePass = nil
        nativeHead = nil
        nativeMTP = nil
        // The staging slots go with the pass; a pool that cannot let them go
        // now (shut down) has none to keep.
        try? experts.setStagesGuesses(false)
        nativeReadProbeKernels = nil
        nativeDecodeBytesForTesting = 0
        nativeVerifyBytesForTesting = 0
    }

    /// Let go of the native pass's rows buffers (``nativeVerifyBytes``) and
    /// native MTP buffers, for a turn whose plan prices none: one that drafts
    /// nothing. The pass and its decode steps stay; a later verify or MTP pass
    /// makes the buffers again. Between passes.
    public func releaseNativeVerifyRows() {
        nativePass?.releaseRows()
        nativeMTP = nil
        nativeVerifyBytesForTesting = 0
    }

    private func pass(
        _ tokens: [Int], state: inout Qwen4ModelState,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil,
        keepsStreams: Bool = false
    ) throws -> Qwen4Step {
        let started = MonotonicClock.now()
        MetalCommandTimeline.mark("pass \(passPhase) \(tokens.count)")
        let readerAtStart = streamReader?.statistics
        let clock = Qwen4PassClock()
        let config = self.config
        let n = tokens.count
        let start = state.position
        guard start + n <= config.maximumPositionCount else {
            throw Qwen4Error.operatorInput(
                "positions \(start) ..< \(start + n) pass max_position_embeddings "
                    + "\(config.maximumPositionCount)")
        }
        guard state.layers.count == plan.layers.count,
            state.rollbackWindow == options.rollbackWindow
        else {
            throw Qwen4Error.operatorInput("the state was not made by this model")
        }
        for token in tokens where !(0..<config.vocabularySize).contains(token) {
            throw Qwen4Error.operatorInput("token \(token) is outside the vocabulary")
        }
        let dtype = options.activationDType
        let convention = container.behaviour.normConvention
        let eps = config.rmsNormEpsilon
        let streams = config.hyperConnectionCount
        // Only one-token passes are profiled; nil costs one test a phase.
        let profile = n == 1 ? self.profile : nil
        if let profile {
            if readTimingsAtFirstToken == nil {
                readTimingsAtFirstToken = experts.readTimings?.snapshot
            }
            profile.beginToken()
        }

        // Checkpoints this pass owes the rollback window: the states after
        // positions `firstCheckpoint ..< start + n`.
        let kept = Swift.min(n, options.rollbackWindow)
        let firstCheckpoint = start + n - kept
        var gatedDeltaNetCheckpoints = [Int: [Int: Qwen4GatedDeltaNet.State]]()
        var pleCheckpoints = [Int: Qwen4PLE.State]()

        let embedded = Qwen4AffineRows.dequantize(
            try container.embeddingRows(tokens), mode: options.rowDequantization
        ).asType(dtype)
        var hidden = try Qwen4Embedding.streams(embedded, count: streams)
        profile?.charge(.embedding, forcing: [hidden])

        var layers = state.layers
        var ple = state.ple
        var routing = [[[Int]]]()
        var gaps = [[Int]]()
        var attentionRows = [Int: [Qwen4SparseAttention.Row]]()
        let asyncInterLayer =
            n == 1 && profile == nil && options.interLayerAsyncEval && pinnedLayers != nil
            && pinnedFinalMixer != nil && (experts.isResident || experts.held != nil)
        var previousOperand: Qwen4ExpertOperand?
        var deferredStates = [MLXArray]()
        defer {
            previousOperand?.complete()
        }

        let layersStarted = MonotonicClock.now()
        for spec in plan.layers {
            let layer = spec.index
            try autoreleasepool {
                // A one-token pass evaluates the layer once, at its end; the
                // state it leaves is evaluated there with the output. A
                // longer pass evaluates each half, so the attention half's
                // transient is gone before the MoE's (Qwen4PassTransient).
                // Where the graph is cut changes no value.
                var layerState = [MLXArray]()
                let weights: Qwen4LayerWeights
                if let pinned = pinnedLayers?[layer] {
                    weights = pinned
                } else {
                    let bytes = try streamed(layer, clock: clock, head: false)
                    weights = try loadLayer(spec, arrays: container.adoptTensors(bytes))
                }
                profile?.charge(.layerLoad)
                if let pleWeights = weights.ple {
                    let before = ple
                    let result = try clock.time(\.ngramSeconds) {
                        try runPLE(hidden: hidden, tokens: tokens, weights: pleWeights, state: ple)
                    }
                    hidden = hidden + result.output
                    eval(hidden)
                    ple = result.state
                    for position in firstCheckpoint..<(start + n) {
                        if position == start {
                            pleCheckpoints[position] = before
                        } else {
                            let consumed = position - start
                            let history = before.ngram.previous + Array(tokens[0..<consumed])
                            let length = pleWeights.stateLength
                            pleCheckpoints[position] = Qwen4PLE.State(
                                ngram: Qwen4NGramContext(
                                    previous: Array(history.suffix(before.ngram.previous.count))),
                                convolution: contiguous(
                                    result.window[consumed..<(consumed + length)]))
                        }
                    }
                    profile?.countSync(2)
                    profile?.charge(.ple)
                }

                let layerInput = hidden
                let attention = try Qwen4GatedResidual.mix(
                    hidden, weights: weights.attentionMixer, convention: convention, eps: eps)
                profile?.charge(
                    .attentionMix, forcing: [attention.mixed] + (attention.inject.map { [$0] } ?? []))
                let branch: MLXArray
                switch (weights.mixer, layers[layer]) {
                case (.gatedDeltaNet(let w), .gatedDeltaNet(let previous)):
                    let g = gatedDeltaNetGeometry
                    let current = previous ?? .zero(geometry: g, dtype: dtype)
                    var checkpoints = [Int: Qwen4GatedDeltaNet.State]()
                    if n == 1 {
                        let step = try Qwen4GatedDeltaNet.decode(
                            attention.mixed, weights: w, geometry: g, state: current)
                        branch = step.output
                        layers[layer] = .gatedDeltaNet(step.state)
                        layerState += [step.state.convInputs, step.state.recurrent]
                    } else {
                        let output = try Qwen4GatedDeltaNet.prefill(
                            attention.mixed, weights: w, geometry: g, state: current,
                            keepingLastPositionStates: Swift.min(n, kept + 1))
                        branch = output.output
                        layers[layer] = .gatedDeltaNet(output.state.evaluated())
                        for positionState in output.positionStates.dropLast() {
                            checkpoints[positionState.positions] = positionState.evaluated()
                        }
                    }
                    if firstCheckpoint == start, let previous {
                        checkpoints[start] = previous
                    }
                    for (position, checkpoint) in checkpoints {
                        gatedDeltaNetCheckpoints[position, default: [:]][layer] = checkpoint
                    }
                    if n > 1 { profile?.countSync() }
                    profile?.charge(.gatedDeltaNet, forcing: [branch])
                case (.sparseAttention(let w), .sparseAttention(var cache)):
                    let result: Qwen4SparseAttention.Result
                    if n == 1 {
                        result = try Qwen4SparseAttention.decode(
                            hidden: attention.mixed, geometry: attentionGeometry, weights: w,
                            cache: &cache)
                    } else {
                        result = try Qwen4SparseAttention.prefill(
                            hidden: attention.mixed, geometry: attentionGeometry, weights: w,
                            cache: &cache, attentionScoreBytes: options.attentionScoreBytes)
                    }
                    branch = result.output
                    attentionRows[layer] = result.rows
                    if n == 1 {
                        layerState += cache.arrays
                    } else {
                        eval(cache.arrays)
                    }
                    layers[layer] = .sparseAttention(cache)
                    profile?.countSync(
                        (result.rows.contains { $0.selectedGroups != nil } ? 1 : 0) + (n > 1 ? 1 : 0))
                    profile?.charge(.sparseAttention, forcing: [branch])
                default:
                    throw Qwen4Error.operatorInput("layer \(layer)'s weights and state disagree")
                }
                guard let inject = attention.inject else {
                    throw Qwen4Error.operatorInput("layer \(layer)'s attention mixer has no inject")
                }
                hidden = try Qwen4GatedResidual.update(
                    residual: hidden, branch: branch, inject: inject)
                // The attention half ends here: what it allocated goes before
                // the feed-forward half allocates (Qwen4PassTransient).
                if n > 1 {
                    eval(hidden)
                    profile?.countSync()
                }
                profile?.charge(.attentionUpdate)

                let feedForward = try Qwen4GatedResidual.mix(
                    hidden, weights: weights.feedForwardMixer, convention: convention, eps: eps)
                profile?.charge(
                    .feedForwardMix,
                    forcing: [feedForward.mixed] + (feedForward.inject.map { [$0] } ?? []))
                let moe = try mixtureOfExperts(
                    feedForward.mixed, weights: weights, unit: Qwen4Manifest.layerUnit(layer),
                    profile: profile, clock: clock)
                // The router eval inside `mixtureOfExperts` depends on the
                // previous layer's `hidden`, so the previous layer's MoE
                // gather has finished and its held slab lease can be released
                // immediately (at most one layer's lease in flight at once).
                if let finished = previousOperand {
                    finished.complete()
                    previousOperand = nil
                }
                // Held slots stay leased until the gathers on them are
                // evaluated: at layer end in sync mode, or once the next
                // layer's router / pass drain evaluates `hidden`.
                var operandToRelease = moe.operand
                defer { operandToRelease?.complete() }
                profile?.recordRouting(layer: layer, experts: moe.selection.ids[0])
                routerTrace?(
                    Qwen4RouterTraceEvent(
                        layer: layer, phase: passPhase, layerInput: layerInput,
                        attentionInput: attention.mixed, routerInput: feedForward.mixed,
                        selection: moe.selection))
                routing.append(moe.selection.ids)
                gaps.append(moe.selection.boundaryGapSteps)
                guard let feedForwardInject = feedForward.inject else {
                    throw Qwen4Error.operatorInput("layer \(layer)'s MLP mixer has no inject")
                }
                hidden = try Qwen4GatedResidual.update(
                    residual: hidden, branch: moe.output, inject: feedForwardInject)
                layerTrace?(layer, layerInput, hidden)
                let layerOutputs = [hidden] + layerState
                if asyncInterLayer {
                    if let operand = operandToRelease {
                        operand.fence([hidden])
                        previousOperand = operand
                        operandToRelease = nil
                    }
                    deferredStates += layerState
                    clock.time(\.layerEvalSeconds) { asyncEval(layerOutputs) }
                } else {
                    clock.time(\.layerEvalSeconds) { eval(layerOutputs) }
                }
                profile?.countSync()
                profile?.charge(.feedForwardUpdate)
            }
            clock.timings.layers += 1
            MetalCommandTimeline.mark("layer \(layer)")
            onLayerCompleted?(layer + 1, plan.layers.count)
        }
        clock.add(\.layerWallSeconds, nanoseconds: MonotonicClock.now() &- layersStarted)

        MetalCommandTimeline.mark("head")
        let finalMixer: Qwen4GatedResidual.Weights
        if let pinnedFinalMixer {
            finalMixer = pinnedFinalMixer
        } else {
            let bytes = try streamed(plan.layers.count, clock: clock, head: false)
            finalMixer = try loadFinalMixer(arrays: container.adoptTensors(bytes))
        }
        let mixed = try Qwen4GatedResidual.mix(
            hidden, weights: finalMixer, convention: convention, eps: eps
        ).mixed
        let last = mixed[(n - 1)..<n]
        let drainArrays = (keepsStreams ? [hidden] : []) + deferredStates
        let logits: MLXArray
        let greedy: Int
        if pinnedHead != nil {
            let headStarted = MonotonicClock.now()
            if profile != nil {
                eval([last] + drainArrays)
                profile?.countSync()
                profile?.charge(.finalMixer)
                logits = try headLogits(last, profile: profile, clock: clock)
                profile?.charge(.head, forcing: [logits])
                guard logits.ndim == 2, logits.shape[0] == 1,
                    logits.shape[1] == config.vocabularySize
                else {
                    throw Qwen4Error.operatorInput(
                        "a decode pass gave logits of shape \(logits.shape)")
                }
                greedy = try Qwen4Head.greedyGPU(logits, keepLogits: true)[0]
                profile?.countSync()
                profile?.charge(.greedy)
            } else {
                logits = try headLogits(last, profile: nil, clock: clock)
                guard logits.ndim == 2, logits.shape[0] == 1,
                    logits.shape[1] == config.vocabularySize
                else {
                    throw Qwen4Error.operatorInput(
                        "a decode pass gave logits of shape \(logits.shape)")
                }
                greedy = try Qwen4Head.greedyGPU(
                    logits, alongside: drainArrays, keepLogits: true)[0]
            }
            if let finished = previousOperand {
                finished.complete()
                previousOperand = nil
            }
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- headStarted)
        } else {
            clock.time(\.headComputeSeconds) { eval([last] + drainArrays) }
            if let finished = previousOperand {
                finished.complete()
                previousOperand = nil
            }
            profile?.countSync()
            profile?.charge(.finalMixer)
            logits = try headLogits(last, profile: profile, clock: clock)
            profile?.charge(.head, forcing: [logits])
            let readbackStarted = MonotonicClock.now()
            guard logits.ndim == 2, logits.shape[0] == 1, logits.shape[1] == config.vocabularySize
            else {
                throw Qwen4Error.operatorInput(
                    "a decode pass gave logits of shape \(logits.shape)")
            }
            greedy = try Qwen4Head.greedyGPU(logits, keepLogits: true)[0]
            profile?.countSync()
            profile?.charge(.greedy)
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- readbackStarted)
        }

        var checkpoints = [Qwen4ModelState.Checkpoint]()
        if kept > 0 {
            for position in firstCheckpoint..<(start + n) {
                checkpoints.append(
                    .init(
                        position: position,
                        gatedDeltaNet: gatedDeltaNetCheckpoints[position] ?? [:],
                        ple: pleCheckpoints[position] ?? state.ple))
            }
        }
        state.layers = layers
        state.ple = Qwen4PLE.State(
            ngram: ple.ngram, convolution: ple.convolution.map { contiguous($0) })
        if let convolution = state.ple.convolution { eval(convolution) }
        state.position = start + n
        state.append(checkpoints)
        if options.recordsRouting {
            routingLog.append(
                Qwen4PassRouting(
                    phase: passPhase, tokens: n,
                    layers: routing.map { ids in
                        n == 1 ? ids[0] : Array(Set(ids.flatMap { $0 })).sorted()
                    }))
        }
        if let profile {
            profile.countSync(state.ple.convolution == nil ? 0 : 1)
            profile.charge(.stateFinish)
            profile.endToken()
        }
        MetalCommandTimeline.mark("end")
        var step = Qwen4Step(
            logitsStorage: Qwen4LazyHostLogits(array: logits), greedyTokenID: greedy,
            routing: routing, routingBoundaryGapSteps: gaps, attentionRows: attentionRows,
            seconds: MonotonicClock.seconds(since: started), passes: [n], timings: clock.timings)
        if keepsStreams { step.preMixerStreams = hidden }
        if let before = readerAtStart, let after = streamReader?.statistics {
            step.streamReader = Qwen4StreamReaderPass(
                busySeconds: after.busySeconds - before.busySeconds,
                bytes: after.bytesRead - before.bytesRead,
                waitSeconds: after.waitSeconds - before.waitSeconds,
                reads: after.itemsRead - before.itemsRead)
        }
        return step
    }

    // MARK: - The native decode pass

    /// Builds the native decode pass (``Qwen4NativePass``) and fused native
    /// head (``Qwen4NativeHead``) during model preparation, and when `withMTP`
    /// is true also prepares multi-row verify buffers/pipelines
    /// (``Qwen4NativePass/makeRows()``, ``Qwen4NativeHead/precompileMultiRow()``)
    /// and ``Qwen4NativeMTP`` (including its multi-row buffer/pipelines), so
    /// the first decode and verify steps incur no cold Metal compilation spike.
    ///
    /// Returns `true` when the native decode pass is ready, or `false` when
    /// `options.nativeDecode` is off. When `withMTP` is `false`, multi-row
    /// verify buffers, multi-row head pipelines, and `nativeMTP` are neither
    /// allocated nor compiled. Idempotent across held-model turns.
    @discardableResult
    public func prepareNativeDecode(
        withMTP: Bool = false, startPosition: Int = 0
    ) throws -> Bool {
        _ = startPosition
        guard options.nativeDecode, !forceNativeFallbackForTesting else {
            return false
        }
        let native = try ensureNativePass()
        if withMTP {
            let capacity = Swift.max(
                Qwen4NativeLayerRowsKernels.defaultRows,
                Swift.min(Qwen4NativeLayerRowsKernels.maximumRows, options.verifyRows))
            try ensureNativeVerifyRows(on: native, rows: capacity)
            if let w = mtpHead {
                _ = try ensureNativeMTP(head: w, on: native, prepareRows: true)
            }
        }
        return true
    }

    /// Whether a decode step at `state.position` goes through
    /// ``Qwen4NativePass``, which is made during preparation or at the first
    /// step that does. Throws by name for a model the pass cannot run.
    func usesNativeDecode(state: Qwen4ModelState) throws -> Bool {
        _ = state
        guard !forceNativeFallbackForTesting else { return false }
        _ = try ensureNativePass()
        return true
    }

    /// Builds `nativePass` and `nativeHead` once, verifying their allocated
    /// bytes against ``Qwen4NativeDecodeMemory/bytes(config:)``.
    private func ensureNativePass() throws -> Qwen4NativePass {
        if let nativePass { return nativePass }
        if let refused = Qwen4NativeDecodeMemory.refusal(
            residency: options.residency, heldExpertsPerLayer: options.heldExpertsPerLayer)
        {
            throw Qwen4Error.unsupportedArchitecture(refused)
        }
        guard let layers = pinnedLayers, pinnedFinalMixer != nil else {
            throw Qwen4Error.unsupportedArchitecture(
                "native decode needs the layers' dense weights resident (rung "
                    + "\(options.residency.description) streams them)")
        }
        guard options.activationDType == .bfloat16 else {
            throw Qwen4Error.unsupportedArchitecture("native decode runs BF16 activations only")
        }
        guard profile == nil else {
            throw Qwen4Error.unsupportedArchitecture("native decode does not run under a decode profile")
        }
        var stacks = [Qwen4MoE.ExpertStacks]()
        var resident: Bool?
        for spec in plan.layers {
            guard let found = try experts.nativeStacks(unit: Qwen4Manifest.layerUnit(spec.index)) else {
                throw Qwen4Error.unsupportedArchitecture(
                    "native decode needs every routed expert resident or a held pool; this model streams them")
            }
            stacks.append(found.stacks)
            resident = found.resident
        }
        var driverConfig = Qwen4NativeDriverConfig.fromEnvironment()
        driverConfig.residencyReservedHeadroomBytes = options.residencyReservedHeadroomBytes
        let made = try Qwen4NativePass(
            layerWeights: layers, experts: stacks, resident: resident ?? true,
            geometry: gatedDeltaNetGeometry, attention: attentionGeometry,
            topK: config.expertsPerToken, behaviour: container.behaviour, eps: config.rmsNormEpsilon,
            driverConfig: driverConfig, enableNativeEmbedding: true)
        let head: Qwen4NativeHead?
        if let finalMixer = pinnedFinalMixer, let pinnedHead,
            Qwen4NativeHead.supports(finalMixer: finalMixer, head: pinnedHead)
        {
            head = try Qwen4NativeHead(
                finalMixer: finalMixer, head: pinnedHead,
                convention: container.behaviour.normConvention,
                eps: config.rmsNormEpsilon, kernels: made.kernels)
        } else {
            head = nil
        }
        let addedBytes = made.addedBytes + (head?.allocatedBytes ?? 0)
        let copiedBytes = made.copiedWeightBytes + (head?.copiedWeightBytes ?? 0)
        let priced = Qwen4NativeDecodeMemory.bytes(config: config)
        guard addedBytes <= priced else {
            throw Qwen4Error.configuration(
                "native decode adds \(addedBytes) B (\(copiedBytes) B of it weights "
                    + "copied); its plan prices \(priced) B")
        }
        nativePass = made
        nativeHead = head
        if options.nativePrefetch { try experts.setStagesGuesses(true) }
        return made
    }

    /// Allocates multi-row verify buffers (`native.makeRows(rows:)`), enforces
    /// ``Qwen4NativeDecodeMemory/verifyBytes(config:rows:)``, and precompiles
    /// multi-row head pipelines (`nativeHead?.precompileMultiRow(upTo:)`).
    func ensureNativeVerifyRows(
        on native: Qwen4NativePass, rows: Int = Qwen4NativeLayerRowsKernels.defaultRows
    ) throws {
        let capacity =
            rows <= Qwen4NativeLayerRowsKernels.defaultRows
            ? Qwen4NativeLayerRowsKernels.defaultRows
            : Qwen4NativeLayerRowsKernels.maximumRows
        try native.makeRows(rows: capacity)
        let effectiveRows = native.rowsWorkspace?.rows ?? capacity
        let priced = Qwen4NativeDecodeMemory.verifyBytes(config: config, rows: effectiveRows)
        guard native.rowsBytes <= priced else {
            let actual = native.rowsBytes
            native.releaseRows()
            throw Qwen4Error.configuration(
                "native verify: its rows hold \(actual) B; the plan prices \(priced) B")
        }
        try nativeHead?.precompileMultiRow(upTo: effectiveRows)
    }

    /// Builds `nativeMTP` once when `w` and `pinnedHead` are supported,
    /// optionally preparing its multi-row buffer against `native.rowsWorkspace`,
    /// and enforces ``Qwen4NativeDecodeMemory/mtpBytes(config:rows:)``.
    func ensureNativeMTP(
        head w: Qwen4MTPHeadWeights, on native: Qwen4NativePass, prepareRows: Bool = false
    ) throws -> Qwen4NativeMTP? {
        guard let pinnedHead, options.activationDType == .bfloat16, profile == nil else {
            return nil
        }
        if nativeMTP == nil,
            let found = try experts.nativeStacks(unit: w.unit),
            Qwen4NativeMTP.supports(weights: w, head: pinnedHead)
        {
            let made = try Qwen4NativeMTP(
                weights: w, experts: found.stacks, resident: found.resident,
                head: pinnedHead, geometry: gatedDeltaNetGeometry,
                attention: attentionGeometry, topK: config.expertsPerToken,
                behaviour: container.behaviour, eps: config.rmsNormEpsilon,
                kernels: native.kernels, workspace: native.workspace,
                hitChain: native.hitChain)
            let priced = Qwen4NativeDecodeMemory.mtpBytes(config: config)
            guard made.allocatedBytes <= priced else {
                throw Qwen4Error.configuration(
                    "native MTP adds \(made.allocatedBytes) B (\(made.copiedWeightBytes) B "
                        + "of it weights copied); its plan prices \(priced) B")
            }
            nativeMTP = made
        }
        if prepareRows, let nativeMTP, let rowsWorkspace = native.rowsWorkspace {
            try nativeMTP.prepareRows(workspace: rowsWorkspace)
            let priced = Qwen4NativeDecodeMemory.mtpBytes(config: config, rows: rowsWorkspace.rows)
            guard nativeMTP.allocatedBytes <= priced else {
                let actual = nativeMTP.allocatedBytes
                self.nativeMTP = nil
                throw Qwen4Error.configuration(
                    "native MTP holds \(actual) B; its plan prices \(priced) B")
            }
        }
        return nativeMTP
    }

    /// Drops dead (`owner == nil`) zero-copy KV cache `MTLBuffer` wrappers
    /// held by the native pass's shared `Kernels` instance (e.g. after a
    /// verify rollback, MTP cache trim, or KV tail replacement).
    public func pruneNativeKVWrappers() {
        nativePass?.kernels.pruneDeadKVWrappers()
    }

    /// Bytes the native decode pass holds beside the model's arrays, once
    /// made (``Qwen4NativePass/addedBytes`` plus ``Qwen4NativeHead/allocatedBytes``);
    /// 0 before.
    public var nativeDecodeBytes: Int {
        guard let nativePass else { return nativeDecodeBytesForTesting }
        return nativePass.addedBytes + (nativeHead?.allocatedBytes ?? 0)
    }
    /// Tests only: the bytes of a pass a suite stands in for, on a model
    /// whose shapes the native layers do not take; 0 in the product.
    var nativeDecodeBytesForTesting = 0
    /// Tests only: when `true`, `prepareNativeDecode` and `usesNativeDecode`
    /// return `false` (leaving decode steps and verify passes to MLX) so
    /// runner suites over the 4-expert fixture can exercise native-switch
    /// lifecycle, cache-limit tightening, verify-row release, and fallback
    /// summaries now that native QSA covers positions >= `firstSelectingPosition`.
    /// Always `false` in the product.
    public var forceNativeFallbackForTesting = false
    /// Of ``nativeDecodeBytes``, weights the native layers and head copied.
    public var nativeDecodeCopiedWeightBytes: Int {
        (nativePass?.copiedWeightBytes ?? 0) + (nativeHead?.copiedWeightBytes ?? 0)
    }
    /// Bytes the native decode pass has allocated so far
    /// (``Qwen4NativePass/allocatedBytes`` plus ``Qwen4NativeHead/allocatedBytes``);
    /// 0 before it is made.
    public var nativeDecodeAllocatedBytes: Int {
        (nativePass?.allocatedBytes ?? 0) + (nativeHead?.allocatedBytes ?? 0)
    }
    /// Bytes of the native pass's state buffers that the model's Gated
    /// DeltaNet states wrap now (``Qwen4NativePass/stateBytes``): the
    /// model's state, not counted in ``nativeDecodeAllocatedBytes``.
    public var nativeDecodeStateBytes: Int { nativePass?.stateBytes ?? 0 }
    /// Bytes of the native pass's rows buffers and native MTP buffers, made
    /// during preparation or at the first multi-row verify or native MTP pass;
    /// 0 before.
    public var nativeVerifyBytes: Int {
        let actual = (nativePass?.rowsBytes ?? 0) + (nativeMTP?.allocatedBytes ?? 0)
        return actual > 0 ? actual : nativeVerifyBytesForTesting
    }
    /// Bytes held by ``Qwen4NativeMTP`` beside shared `nativePass` workspaces;
    /// 0 before preparation, the first native MTP pass, or after release.
    public var nativeMTPBytes: Int { nativeMTP?.allocatedBytes ?? 0 }
    /// Tests only: the rows buffers a suite stands in for, on a model whose
    /// shapes the native layers do not take; 0 in the product.
    var nativeVerifyBytesForTesting = 0

    /// One token through ``Qwen4NativePass``: the same embedding, PLE
    /// addition, final mixer, head, greedy choice, state and record as
    /// ``pass(_:state:onLayerCompleted:keepsStreams:)`` at one token.
    private func nativeDecode(
        _ token: Int, state: inout Qwen4ModelState,
        writeLogits: Bool = true,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)?
    ) throws -> Qwen4Step {
        let started = MonotonicClock.now()
        MetalCommandTimeline.mark("pass \(passPhase) native 1")
        let readerAtStart = streamReader?.statistics
        let clock = Qwen4PassClock()
        let config = self.config
        let start = state.position
        guard let native = nativePass, let finalMixer = pinnedFinalMixer else {
            throw Qwen4Error.operatorInput("native decode: the pass was not made")
        }
        guard start + 1 <= config.maximumPositionCount else {
            throw Qwen4Error.operatorInput(
                "position \(start) passes max_position_embeddings \(config.maximumPositionCount)")
        }
        guard state.layers.count == plan.layers.count,
            state.rollbackWindow == options.rollbackWindow
        else {
            throw Qwen4Error.operatorInput("the state was not made by this model")
        }
        guard (0..<config.vocabularySize).contains(token) else {
            throw Qwen4Error.operatorInput("token \(token) is outside the vocabulary")
        }
        let output: Qwen4NativePass.Output
        if let nativeEmbedding = native.nativeEmbedding {
            let raw = try container.readRawEmbeddingRows([token])
            let staged = try nativeEmbedding.stage(
                raw, streams: config.hyperConnectionCount, mode: options.rowDequantization)
            output = try nativeOneRow(
                native, hidden: nil, stagedEmbedding: staged, state: state, token: token, clock: clock)
        } else {
            let embedded = Qwen4AffineRows.dequantize(
                try container.embeddingRows([token]), mode: options.rowDequantization
            ).asType(options.activationDType)
            let hidden = try Qwen4Embedding.streams(embedded, count: config.hyperConnectionCount)
            eval(hidden)
            output = try nativeOneRow(native, hidden: hidden, state: state, token: token, clock: clock)
        }
        clock.timings.layers += plan.layers.count
        for layer in plan.layers.indices {
            onLayerCompleted?(layer + 1, plan.layers.count)
        }

        MetalCommandTimeline.mark("head")
        let logitsStorage: Qwen4LazyHostLogits
        let greedy: Int
        if let nativeHead {
            let headStarted = MonotonicClock.now()
            let lastLayer = native.layers[native.layers.count - 1]
            let headResult = try nativeHead.run(
                streams: Qwen4NativeLayer.Ref(lastLayer.hiddenOut), rows: 1,
                writeLogits: writeLogits,
                alongside: { if !output.pending.isEmpty { eval(output.pending) } })
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- headStarted)
            greedy = headResult.greedy[0]
            logitsStorage = Qwen4LazyHostLogits(nativeBuffer: headResult.logitsBuffer)
        } else {
            let mixed = try Qwen4GatedResidual.mix(
                output.hidden, weights: finalMixer, convention: container.behaviour.normConvention,
                eps: config.rmsNormEpsilon
            ).mixed
            let last = mixed[0..<1]
            let headStarted = MonotonicClock.now()
            let logits = try headLogits(last, profile: nil, clock: clock)
            guard logits.ndim == 2, logits.shape[0] == 1, logits.shape[1] == config.vocabularySize else {
                throw Qwen4Error.operatorInput("a decode pass gave logits of shape \(logits.shape)")
            }
            greedy = try Qwen4Head.greedyGPU(logits, alongside: output.pending, keepLogits: true)[0]
            clock.add(\.headComputeSeconds, nanoseconds: MonotonicClock.now() &- headStarted)
            logitsStorage = Qwen4LazyHostLogits(array: logits)
        }

        // The rollback window's checkpoint of a one-token pass: the state it
        // started from, as the MLX pass keeps it.
        var checkpoints = [Qwen4ModelState.Checkpoint]()
        if options.rollbackWindow > 0 {
            var gatedDeltaNet = [Int: Qwen4GatedDeltaNet.State]()
            for (index, layer) in state.layers.enumerated() {
                if case .gatedDeltaNet(let previous?) = layer { gatedDeltaNet[index] = previous }
            }
            checkpoints.append(.init(position: start, gatedDeltaNet: gatedDeltaNet, ple: state.ple))
        }
        state.layers = output.layers
        pruneNativeKVWrappers()
        if output.pleAlreadyEvaluated {
            state.ple = output.ple
        } else {
            state.ple = Qwen4PLE.State(
                ngram: output.ple.ngram, convolution: output.ple.convolution.map { contiguous($0) })
            if let convolution = state.ple.convolution { eval(convolution) }
        }
        state.position = start + 1
        state.append(checkpoints)
        if options.recordsRouting {
            routingLog.append(Qwen4PassRouting(phase: passPhase, tokens: 1, layers: output.routing))
        }
        nativeDecodeSteps += 1
        MetalCommandTimeline.mark("end")
        var step = Qwen4Step(
            logitsStorage: logitsStorage, greedyTokenID: greedy,
            routing: output.routing.map { [$0] }, routingBoundaryGapSteps: output.gaps.map { [$0] },
            attentionRows: output.attentionRows, seconds: MonotonicClock.seconds(since: started),
            passes: [1], timings: clock.timings)
        if let before = readerAtStart, let after = streamReader?.statistics {
            step.streamReader = Qwen4StreamReaderPass(
                busySeconds: after.busySeconds - before.busySeconds,
                bytes: after.bytesRead - before.bytesRead,
                waitSeconds: after.waitSeconds - before.waitSeconds,
                reads: after.itemsRead - before.itemsRead)
        }
        nativePassProfileSink?(
            NativePassProfile(
                rows: 1, seconds: step.seconds, timings: clock.timings,
                unions: output.routing.map { Set($0).count }))
        return step
    }

    /// One row through the native pass, as a decode step and a verify pass
    /// of one row take it: the reply's dispatch profile once
    /// (``requestNativeDispatchProfile(_:)``), and a held layer's missed
    /// reads overlapped under ``Qwen4ModelOptions/nativeHitWhileMiss``.
    func nativeOneRow(
        _ native: Qwen4NativePass, hidden: MLXArray?,
        stagedEmbedding: Qwen4NativeEmbedding.Staged? = nil,
        state: Qwen4ModelState, token: Int, clock: Qwen4PassClock
    ) throws -> Qwen4NativePass.Output {
        let requested = nativeDispatchProfileRequested
        native.overlapsMissedReads = options.nativeHitWhileMiss
        native.prefetchesGuesses = options.nativePrefetch
        let output = try native.step(
            hidden: hidden, stagedEmbedding: stagedEmbedding, state: state, model: self, token: token,
            clock: clock, profile: requested || nativePassProfileSink != nil)
        if requested { nativeDispatchProfileRequested = false }
        nativeOverlappedLayers += output.overlappedLayers
        nativeGuessedLayers += output.guessedLayers
        nativeLedLayers += output.ledLayers
        return output
    }

    // MARK: - Pieces

    func runPLE(
        hidden: MLXArray, tokens: [Int], weights: Qwen4PLE.Weights, state: Qwen4PLE.State
    ) throws -> (output: MLXArray, state: Qwen4PLE.State, window: MLXArray) {
        var context = state.ngram
        let rows = try hasher.rows(tokens: tokens, context: &context)
        let table = container.ngramTable
        let started = MonotonicClock.now()
        let fetched = try table.embeddingsWithStats(rows: rows, mode: options.rowDequantization)
        let embeddings = fetched.embeddings.asType(hidden.dtype)
        eval(embeddings)
        if fetched.pagesRead > 0 {
            container.reads.record(
                .ngram, bytes: fetched.pagesRead * table.layout.pageBytes, reads: fetched.pagesRead,
                seconds: MonotonicClock.seconds(since: started))
        }
        var convolution = state.convolution
        var window: MLXArray?
        let output = try Qwen4PLE.output(
            hidden: hidden, embeddings: embeddings, weights: weights,
            convention: container.behaviour.normConvention, eps: config.rmsNormEpsilon,
            convolutionState: &convolution, convolutionWindow: &window)
        guard let window else { throw Qwen4Error.operatorInput("the PLE convolution kept no window") }
        return (output, Qwen4PLE.State(ngram: context, convolution: convolution), window)
    }

    /// Route, then the routed experts and the shared expert (design 3.6).
    func mixtureOfExperts(
        _ x: MLXArray, weights: Qwen4LayerWeights, unit: String,
        profile: Qwen4DecodeProfile? = nil, clock: Qwen4PassClock? = nil
    ) throws -> (
        output: MLXArray, selection: Qwen4Router.Selection, operand: Qwen4ExpertOperand?
    ) {
        let topK = config.expertsPerToken
        let select = {
            try Qwen4Router.select(
                hidden: x, routerWeight: weights.router, topK: topK,
                arithmetic: self.container.behaviour.routerArithmetic)
        }
        let selection = try clock.map { try $0.time(\.routerSeconds, select) } ?? select()
        MetalCommandTimeline.mark("router")
        profile?.countSync()
        profile?.charge(.router, forcing: [selection.weights])
        let tokens = x.shape[0]
        let outputs: MLXArray
        var leased: Qwen4ExpertOperand?
        // The shared expert, built before the routed gathers only when the
        // held experts may go to the GPU while the missing ones are read.
        var earlyShared: MLXArray?
        if experts.isResident {
            let whole = try experts.stacks(unit: unit, experts: [0])
            outputs = try Qwen4MoE.expertOutputs(x, experts: whole.stacks, indices: selection.indices)
        } else if tokens == 1 || options.expertSchedule == .tokenMajor {
            let union = Array(Set(selection.ids.flatMap { $0 })).sorted()
            try experts.prefetch(unit: unit, experts: union)
            profile?.charge(.expertPrefetch)
            var split: (outputs: MLXArray, operand: Qwen4ExpertOperand)?
            var allHeld: Qwen4ExpertOperand?
            if tokens == 1, profile == nil, splitsHeldGathers {
                let shared = try Qwen4MoE.shared(x, expert: weights.shared)
                earlyShared = shared
                switch try heldGather(
                    x, ids: selection.ids, union: union, unit: unit, launching: [shared],
                    clock: clock)
                {
                case .allHeld(let operand): allHeld = operand
                case .split(let assembled, let operand): split = (assembled, operand)
                }
            }
            if let split {
                outputs = split.outputs
                split.operand.fence([outputs])
                leased = split.operand
            } else {
                let operand = try allHeld
                    ?? experts.operand(
                        unit: unit, experts: union, profile: profile, clock: clock,
                        prefetched: true)
                MetalCommandTimeline.mark("experts")
                profile?.charge(.expertArrays)
                let local = MLXArray(
                    selection.ids.flatMap { $0.map { operand.slot[$0]! } }, [tokens, topK])
                outputs = try Qwen4MoE.expertOutputs(x, experts: operand.stacks, indices: local)
                operand.fence([outputs])
                leased = operand
            }
        } else {
            outputs = try expertMajorOutputs(
                x, ids: selection.ids, unit: unit, clock: clock,
                seedsHeldSlab: passPhase == "prefill")
        }
        profile?.charge(.expertProducts, forcing: [outputs])
        let routed = (outputs * expandedDimensions(selection.weights, axis: -1))
            .sum(axis: 1).asType(x.dtype)
        let shared = try earlyShared ?? Qwen4MoE.shared(x, expert: weights.shared)
        profile?.charge(.sharedExpert, forcing: [shared])
        return (routed + shared, selection, leased)
    }

    /// The most (token, slot) rows one gather takes, so a hot expert in a
    /// long prompt has a bounded intermediate (V4.1's 256).
    static let expertMajorRowsPerProduct = 256

    /// Planned expert-major run schedule for one layer.
    struct ExpertMajorRunPlan: Equatable {
        /// Disjoint expert runs covering every distinct routed expert exactly once.
        let runs: [[Int]]
        /// Top `min(distinct, heldWidth)` experts ranked hottest to coldest for
        /// post-prefill slab seeding; empty when not seeding a held slab.
        let rankedHot: [Int]
        /// Leading count of `rankedHot` routed by at least two tokens.
        let multiHitCount: Int
    }

    /// Plans expert-major runs for `ids` (`[tokens][slots]`).
    ///
    /// When `seedsHeldSlab` is true over a held pool of `heldWidth` slots,
    /// partitions the layer's distinct experts into cold (`distinct - heldWidth`)
    /// and hot (`min(distinct, heldWidth)`, ranked by prefill frequency then
    /// latest token recency), scheduling cold chunks first (ascending ID order,
    /// full `heldWidth` chunks) and the single hot chunk last (ascending ID
    /// order). Total run count is `ceil(distinct / heldWidth)` (identical to
    /// ascending-ID staging, zero extra GPU syncs or SSD reads) while leaving
    /// the hottest prefill experts resident in the slab for Turn 1 decode.
    static func planExpertMajorRuns(
        ids: [[Int]],
        heldWidth: Int?,
        slots: Int,
        seedsHeldSlab: Bool
    ) throws -> ExpertMajorRunPlan {
        guard seedsHeldSlab, let width = heldWidth, width >= 1 else {
            let runWidth = heldWidth.map { Swift.max(1, $0) } ?? slots
            let runs = try DeepSeekV41ExpertStaging.expertMajorRuns(
                experts: ids.flatMap { $0 }, width: runWidth, placement: { (tile: $0, half: 0) })
            return ExpertMajorRunPlan(runs: runs, rankedHot: [], multiHitCount: 0)
        }
        var freq = [Int: Int]()
        var lastToken = [Int: Int]()
        for (token, row) in ids.enumerated() {
            for expert in row {
                freq[expert, default: 0] += 1
                lastToken[expert] = token
            }
        }
        guard !freq.isEmpty else {
            return ExpertMajorRunPlan(runs: [], rankedHot: [], multiHitCount: 0)
        }
        let ranked = freq.keys.sorted { a, b in
            let fa = freq[a]!, fb = freq[b]!
            if fa != fb { return fa > fb }
            let la = lastToken[a]!, lb = lastToken[b]!
            if la != lb { return la > lb }
            return a < b
        }
        let keepCount = Swift.min(ranked.count, width)
        let rankedHot = Array(ranked.prefix(keepCount))
        let multiHitCount = rankedHot.prefix(while: { freq[$0]! >= 2 }).count
        let cold = Array(ranked.dropFirst(keepCount)).sorted()

        var runs = [[Int]]()
        if !cold.isEmpty {
            for start in stride(from: 0, to: cold.count, by: width) {
                runs.append(Array(cold[start..<Swift.min(start + width, cold.count)]))
            }
        }
        runs.append(rankedHot.sorted())

        return ExpertMajorRunPlan(
            runs: runs, rankedHot: rankedHot, multiHitCount: multiHitCount)
    }

    /// `[T, k, D]` expert outputs, reading each routed expert of the layer
    /// once, in runs of at most the active pool's width.
    ///
    /// Each (token, slot) row is its own vector product with one gather
    /// index, the shape a decode step's down projection has, and the gate
    /// and up products take the token's row once per slot; nothing is summed
    /// here, so the slot sum is the same expression as in a decode step.
    func expertMajorOutputs(
        _ x: MLXArray, ids: [[Int]], unit: String, clock: Qwen4PassClock? = nil,
        seedsHeldSlab: Bool = false
    ) throws -> MLXArray {
        let tokens = x.shape[0]
        let slots = ids.first?.count ?? 0
        var rowsOfExpert = [Int: [Int]]()
        for token in 0..<tokens {
            for slot in 0..<slots {
                rowsOfExpert[ids[token][slot], default: []].append(token * slots + slot)
            }
        }
        let heldWidth = experts.held?.width
        let runPlan = try Self.planExpertMajorRuns(
            ids: ids, heldWidth: heldWidth, slots: slots, seedsHeldSlab: seedsHeldSlab)
        let runs = runPlan.runs
        var pieces = [MLXArray]()
        var produced = [Int]()
        produced.reserveCapacity(tokens * slots)
        var nextPrefetched = false
        if let first = runs.first {
            try experts.prefetch(unit: unit, experts: first)
            nextPrefetched = true
        }
        for (index, run) in runs.enumerated() {
            let operand = try experts.operand(
                unit: unit, experts: run, clock: clock, prefetched: nextPrefetched)
            // Every piece is evaluated before the next run claims a slot.
            defer { operand.complete() }
            nextPrefetched = false
            if index + 1 < runs.count,
                heldWidth == nil || run.count + runs[index + 1].count <= heldWidth!
            {
                try experts.prefetch(unit: unit, experts: runs[index + 1])
                nextPrefetched = true
            }
            var flatRows = [Int]()
            var local = [Int32]()
            for expert in run {
                for row in rowsOfExpert[expert] ?? [] {
                    flatRows.append(row)
                    local.append(operand.slot[expert]!)
                }
            }
            let stacks = operand.stacks
            for first in stride(from: 0, to: flatRows.count, by: Self.expertMajorRowsPerProduct) {
                let end = Swift.min(first + Self.expertMajorRowsPerProduct, flatRows.count)
                let count = end - first
                let chunk = Array(flatRows[first..<end])
                let rows = take(x, MLXArray(chunk.map { Int32($0 / slots) }), axis: 0)
                let indices = MLXArray(Array(local[first..<end]), [count, 1])
                let gate = affineGatherMM(rows, stacks.gate, rhsIndices: indices)
                let up = affineGatherMM(rows, stacks.up, rhsIndices: indices)
                let activated = (qwen4SiLU(gate) * up).reshaped([count, stacks.intermediate])
                let piece = affineGatherMM(activated, stacks.down, rhsIndices: indices)
                    .reshaped([count, stacks.hidden])
                eval(piece)
                operand.fence([piece])
                pieces.append(piece)
                produced.append(contentsOf: chunk)
            }
        }
        if seedsHeldSlab, !runPlan.rankedHot.isEmpty {
            experts.seedPrefillResidency(
                unit: unit, rankedExperts: runPlan.rankedHot, multiHitCount: runPlan.multiHitCount)
        }
        var placement = [Int32](repeating: 0, count: tokens * slots)
        for (position, row) in produced.enumerated() { placement[row] = Int32(position) }
        let table = concatenated(pieces, axis: 0)
        return take(table, MLXArray(placement), axis: 0).reshaped([tokens, slots, x.shape[1]])
    }

    func headLogits(
        _ hidden: MLXArray, profile: Qwen4DecodeProfile? = nil, clock: Qwen4PassClock? = nil
    ) throws -> MLXArray {
        if let pinnedHead {
            return try Qwen4Head.logits(hidden, head: pinnedHead)
        }
        // One window resident at a time: read (or take what the reader
        // read), multiply each tile, evaluate the window, release it.
        // Each tile's product is the one a window of one computes.
        var parts = [MLXArray]()
        let windows = streamItems.count - firstHeadItem
        for index in firstHeadItem..<streamItems.count {
            try autoreleasepool {
                let started = profile == nil ? 0 : MonotonicClock.now()
                let bytes = try clock.map { try streamed(index, clock: $0, head: true) }
                    ?? streamed(index)
                let tiles = try container.headTiles(bytes)
                if let profile { profile.carve(.headRead, nanoseconds: MonotonicClock.now() &- started) }
                let window = try clock.map {
                    try $0.time(\.headComputeSeconds) {
                        let w = try tiles.map { try Qwen4Head.logits(hidden, head: $0) }
                        eval(w)
                        return w
                    }
                } ?? {
                    let w = try tiles.map { try Qwen4Head.logits(hidden, head: $0) }
                    eval(w)
                    return w
                }()
                parts += window
            }
        }
        profile?.countSync(windows)
        return concatenated(parts, axis: -1)
    }

    // MARK: - Loading

    /// A's stored n-gram constants and the FP8 leftover `weight_scale`: in
    /// the layer stream, checked at build time against the configuration,
    /// and not read by the runner (design section 13, items 3 and 4).
    static func isUnreadConstant(_ tensor: Qwen4Manifest.Tensor) -> Bool {
        tensor.name.contains(".ple_embedding.")
    }

    // The same-input projections a resident layer reads as one merged
    // module (``Qwen4Container/readMergedAffine(_:category:regions:resident:mapsCleanFiles:)``),
    // as module suffixes in the order ``loadLayer(_:arrays:regions:names:unit:mergeResident:mappedBytes:)``
    // tries them; a group merges where ``Qwen4Container/canMergeAffineModules(_:within:)``
    // allows.
    static let attentionMixerMerge = [
        "attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.block_inject_weight",
    ]
    static let feedForwardMixerMerge = [
        "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.block_inject_weight",
    ]
    static let gatedDeltaNetMerge = [
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
        "linear_attn.in_proj_a",
    ]
    static let sparseAttentionMerge = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.indexer.index_qk_proj",
    ]
    static let sharedExpertMerge = ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]
    static let pleMerge = ["ple.key_proj", "ple.value_proj"]

    /// The merge groups ``loadLayer(_:arrays:regions:names:unit:mergeResident:mappedBytes:)``
    /// tries for `spec`, in its order.
    static func mergeGroups(
        _ spec: Qwen4LayerSpec, behaviour: Qwen4ArtifactBehaviour
    ) -> [[String]] {
        var groups = [[String]]()
        if !behaviour.hyperConnectionDownIncludesInject {
            groups += [attentionMixerMerge, feedForwardMixerMerge]
        }
        switch spec.kind {
        case .gatedDeltaNet: groups.append(gatedDeltaNetMerge)
        case .sparseAttention: groups.append(sparseAttentionMerge)
        }
        groups.append(sharedExpertMerge)
        if spec.hasPLE { groups.append(pleMerge) }
        return groups
    }

    /// Layer `spec`'s weights, from `arrays` (its tensors, already read) or
    /// read here when nil. When reading a resident layer directly from the
    /// container (`given == nil` and `mergeResident` or `pinsLayerDense`),
    /// compatible same-input affine projections are read once into merged
    /// resident buffers with zero-copy row slices.
    func loadLayer(
        _ spec: Qwen4LayerSpec, arrays given: [String: MLXArray]? = nil,
        regions: Qwen4RegionCollector? = nil,
        names stated: [String]? = nil, unit statedUnit: String? = nil,
        mergeResident: Bool = false, mappedBytes: UnsafeMutablePointer<Int>? = nil
    ) throws -> Qwen4LayerWeights {
        let manifest = container.manifest
        let unit = statedUnit ?? Qwen4Manifest.layerUnit(spec.index)
        let prefix = spec.modulePrefix(config.layout)
        let names = stated ?? layerTensorNames[spec.index]
        let shouldMerge = given == nil && (mergeResident || options.residency.pinsLayerDense)
        let allowedNames = Set(names)

        var mergedNames = Set<String>()
        var mergedBytes = 0
        var mergedArrays = [MLXArray]()
        func tryMerge(_ suffixes: [String]) throws -> (merged: AffineWeights, slices: [AffineWeights])? {
            guard shouldMerge else { return nil }
            let modules = suffixes.map { prefix + $0 }
            guard container.canMergeAffineModules(modules, within: allowedNames) else { return nil }
            let result = try container.readMergedAffine(
                modules, category: .layerDense, regions: regions,
                resident: mergeResident ? true : nil,
                mapsCleanFiles: options.mapsCleanResidentTensors)
            mappedBytes?.pointee += result.mappedBytes
            mergedNames.formUnion(result.tensorNames)
            mergedBytes += result.bytes
            mergedArrays += [result.merged.packed, result.merged.scales, result.merged.biases]
            return (result.merged, result.slices)
        }

        let behaviour = container.behaviour
        let mergedAttnHC = !behaviour.hyperConnectionDownIncludesInject
            ? try tryMerge(Self.attentionMixerMerge) : nil
        let mergedFFNHC = !behaviour.hyperConnectionDownIncludesInject
            ? try tryMerge(Self.feedForwardMixerMerge) : nil
        let mergedGDN: (merged: AffineWeights, slices: [AffineWeights])?
        let mergedQSA: (merged: AffineWeights, slices: [AffineWeights])?
        switch spec.kind {
        case .gatedDeltaNet:
            mergedGDN = try tryMerge(Self.gatedDeltaNetMerge)
            mergedQSA = nil
        case .sparseAttention:
            mergedGDN = nil
            mergedQSA = try tryMerge(Self.sparseAttentionMerge)
        }
        let mergedShared = try tryMerge(Self.sharedExpertMerge)
        let mergedPLE = spec.hasPLE
            ? try tryMerge(Self.pleMerge)
            : nil

        let remainingNames = mergedNames.isEmpty ? names : names.filter { !mergedNames.contains($0) }
        let arrays: [String: MLXArray]
        if let given {
            arrays = given
        } else {
            let loaded = try container.readTensorsWithMappingStats(
                remainingNames, category: .layerDense, regions: regions,
                resident: mergeResident ? true : nil,
                mapsCleanFiles: options.mapsCleanResidentTensors
                    && (mergeResident || options.residency.pinsLayerDense))
            arrays = loaded.arrays
            mappedBytes?.pointee += loaded.mappedBytes
        }
        var used = mergedNames
        func plain(_ name: String) throws -> MLXArray {
            guard let array = arrays[prefix + name] else {
                throw Qwen4Error.artifact("\(unit) has no tensor \(prefix + name)")
            }
            used.insert(prefix + name)
            return array
        }
        func plainAny(_ candidates: [String]) throws -> MLXArray {
            let tensor = try manifest.firstTensor(prefix: prefix, candidates)
            return try plain(String(tensor.name.dropFirst(prefix.count)))
        }
        func affine(_ module: String) throws -> AffineWeights {
            let weights = try container.affine(prefix + module, in: arrays)
            for part in ["weight", "scales", "biases"] { used.insert("\(prefix)\(module).\(part)") }
            return weights
        }
        func gatedResidual(
            _ name: String, mergedDownInject: AffineWeights?
        ) throws -> Qwen4GatedResidual.Weights {
            if let mergedDownInject {
                return try Qwen4GatedResidual.Weights(
                    normWeight: try plain("\(name).hc_norm.weight"),
                    down: mergedDownInject,
                    up: try affine("\(name).input_mix_weight_up"),
                    inject: .mergedIntoDown,
                    streams: config.hyperConnectionCount, hidden: config.hiddenSize)
            }
            return try Qwen4GatedResidual.Weights(
                normWeight: try plain("\(name).hc_norm.weight"),
                down: try affine("\(name).input_mix_weight_down"),
                up: try affine("\(name).input_mix_weight_up"),
                inject: behaviour.hyperConnectionDownIncludesInject
                    ? .mergedIntoDown : .separate(try affine("\(name).block_inject_weight")),
                streams: config.hyperConnectionCount, hidden: config.hiddenSize)
        }

        let attentionMixer = try gatedResidual(
            "attn_hyper_connection", mergedDownInject: mergedAttnHC?.merged)
        let feedForwardMixer = try gatedResidual(
            "mlp_hyper_connection", mergedDownInject: mergedFFNHC?.merged)
        let mixer: Qwen4LayerWeights.Mixer
        switch spec.kind {
        case .gatedDeltaNet:
            mixer = .gatedDeltaNet(
                try Qwen4GatedDeltaNet.Weights(
                    inProjQKV: try mergedGDN?.slices[0] ?? affine("linear_attn.in_proj_qkv"),
                    inProjZ: try mergedGDN?.slices[1] ?? affine("linear_attn.in_proj_z"),
                    inProjB: try mergedGDN?.slices[2] ?? affine("linear_attn.in_proj_b"),
                    inProjA: try mergedGDN?.slices[3] ?? affine("linear_attn.in_proj_a"),
                    outProj: try affine("linear_attn.out_proj"),
                    conv: try plain("linear_attn.conv1d.weight"),
                    aLog: try plain("linear_attn.A_log"), dtBias: try plain("linear_attn.dt_bias"),
                    normWeight: try plain("linear_attn.norm.weight"),
                    geometry: gatedDeltaNetGeometry,
                    mergedInputProjection: mergedGDN?.merged))
        case .sparseAttention:
            let weights = Qwen4SparseAttentionWeights(
                queryAndGate: try mergedQSA?.slices[0] ?? affine("self_attn.q_proj"),
                key: try mergedQSA?.slices[1] ?? affine("self_attn.k_proj"),
                value: try mergedQSA?.slices[2] ?? affine("self_attn.v_proj"),
                output: try affine("self_attn.o_proj"),
                queryNorm: try plain("self_attn.q_norm.weight"),
                keyNorm: try plain("self_attn.k_norm.weight"),
                indexerProjection: try mergedQSA?.slices[3] ?? affine("self_attn.indexer.index_qk_proj"),
                indexerQueryNorm: try plainAny([
                    "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.q_norm.weight",
                ]),
                indexerKeyNorm: try plainAny([
                    "self_attn.indexer.k_layernorm.weight", "self_attn.indexer.k_norm.weight",
                ]),
                mergedInputProjection: mergedQSA?.merged)
            try weights.validate(for: attentionGeometry)
            mixer = .sparseAttention(weights)
        }
        let router = try plain("mlp.gate.weight")
        let shared = try Qwen4MoE.SharedExpert(
            gate: try mergedShared?.slices[0] ?? affine("mlp.shared_expert.gate_proj"),
            up: try mergedShared?.slices[1] ?? affine("mlp.shared_expert.up_proj"),
            down: try affine("mlp.shared_expert.down_proj"),
            expertGate: try affine("mlp.shared_expert_gate"),
            mergedGateUp: mergedShared?.merged)

        var ple: Qwen4PLE.Weights?
        if spec.hasPLE {
            let convolution = try plainAny([
                "ple.conv.weight", "ple.conv1d.weight", "ple.short_conv.weight",
            ])
            ple = try Qwen4PLE.Weights(
                keyProjection: try mergedPLE?.slices[0] ?? affine("ple.key_proj"),
                valueProjection: try mergedPLE?.slices[1] ?? affine("ple.value_proj"),
                normKey: try plain("ple.norm_key.weight"), normQuery: try plain("ple.norm_query.weight"),
                normConv: try plain("ple.norm_conv.weight"), convolution: convolution,
                streams: config.hyperConnectionCount, hidden: config.hiddenSize,
                dilation: config.ngramSize,
                mergedKeyValue: mergedPLE?.merged)
            guard ple!.kernel == config.pleConvolutionKernel else {
                throw Qwen4Error.artifact(
                    "\(unit)'s PLE convolution has \(ple!.kernel) taps; ple_conv_kernel_size is "
                        + "\(config.pleConvolutionKernel)")
            }
        }
        // A container whose layer holds a tensor this assembly did not use is
        // one whose names the runner does not understand: refuse it by name
        // rather than run without it.
        let unused = Set(names).subtracting(used)
        guard unused.isEmpty else {
            throw Qwen4Error.artifact("\(unit) holds tensors the model does not read: \(unused.sorted())")
        }
        let bytes = mergedBytes + arrays.values.reduce(0) { $0 + $1.nbytes }
        if options.residency.pinsLayerDense || mergeResident {
            eval(Array(arrays.values) + mergedArrays)
        }
        return Qwen4LayerWeights(
            attentionMixer: attentionMixer, feedForwardMixer: feedForwardMixer, mixer: mixer,
            router: router, shared: shared, ple: ple, bytes: bytes)
    }

    func loadFinalMixer(
        arrays given: [String: MLXArray]? = nil, regions: Qwen4RegionCollector? = nil,
        mappedBytes: UnsafeMutablePointer<Int>? = nil
    ) throws -> Qwen4GatedResidual.Weights {
        let prefix = config.layout.textPrefix + "hyper_connection_mixer."
        let names = finalMixerTensorNames
        let arrays: [String: MLXArray]
        if let given {
            arrays = given
        } else {
            let loaded = try container.readTensorsWithMappingStats(
                names, category: .finalMixer, regions: regions,
                mapsCleanFiles: options.mapsCleanResidentTensors && options.residency.pinsLayerDense)
            arrays = loaded.arrays
            mappedBytes?.pointee += loaded.mappedBytes
        }
        guard let norm = arrays[prefix + "hc_norm.weight"] else {
            throw Qwen4Error.artifact("the final mixer has no hc_norm.weight")
        }
        let weights = try Qwen4GatedResidual.Weights(
            normWeight: norm, down: try container.affine(prefix + "input_mix_weight_down", in: arrays),
            up: try container.affine(prefix + "input_mix_weight_up", in: arrays), inject: .none,
            streams: config.hyperConnectionCount, hidden: config.hiddenSize)
        guard names.count == 7 else {
            throw Qwen4Error.artifact("the final mixer has \(names.count) tensors, not 7: \(names)")
        }
        finalMixerBytes = arrays.values.reduce(0) { $0 + $1.nbytes }
        if options.residency.pinsLayerDense { eval(Array(arrays.values)) }
        return weights
    }
}

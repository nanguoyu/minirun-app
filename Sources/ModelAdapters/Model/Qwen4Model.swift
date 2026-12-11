import Foundation
import MLX
import MLXBridge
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
    public var expertQueueDepth: Int = 4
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
    /// Eviction policy for held per-layer expert slabs (`.slru` or `.lru`).
    public var expertCachePolicy: Qwen4ExpertCachePolicy = .slru
    /// Pipeline pinned-layer single-token decode and verify passes with
    /// inter-layer `asyncEval` when experts are held or resident (`profile == nil`),
    /// keeping held slab leases fenced until the pass drains.
    public var interLayerAsyncEval = true
    /// Use clean read-only file-backed `mmap` (`PROT_READ, MAP_SHARED`) for
    /// pinned 16 KiB-aligned whole-page stream tensors when the container is
    /// confirmed on local, internal, non-removable storage.
    public var mapsCleanResidentTensors = false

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

/// Thread-safe lazy host materialization for one row of float32 logits.
final class Qwen4LazyHostLogits: @unchecked Sendable {
    private let lock = NSLock()
    private var array: MLXArray?
    private var cached: [Float]?

    init(values: [Float]) {
        self.cached = values
    }

    init(array: MLXArray) {
        self.array = array
    }

    func hostValues() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        if let cached { return cached }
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
    private var mtpHeadMappedBytes = 0
    /// Total bytes of pinned resident tensors currently backed by clean
    /// read-only file `mmap` zero-copy adopted by MLX.
    public var mappedResidentBytes: Int {
        layerDenseMappedBytes + finalMixerMappedBytes + mtpHeadMappedBytes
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
                cachePolicy: options.expertCachePolicy)
        } else {
            experts = try Qwen4ExpertStore(
                container: container, slots: defaultSlots,
                queueDepth: options.expertQueueDepth,
                verifiesTileDigests: options.verifiesTileDigests,
                readTimings: profile == nil ? nil : DeepSeekV41ExpertReadTimings(),
                expertsBypassFileCache: options.expertsBypassFileCache,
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
            let weights = try container.pinnedHead(regions: head)
            eval(weights.packed, weights.scales, weights.biases)
            pinnedHead = weights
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
            alreadyLockedBytes: experts.heldExpertLock?.lockedBytes ?? 0)
        return weightLock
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
                        geometry: attentionGeometry, rollbackWindow: attentionRollbackWindow))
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
    public func decode(
        _ token: Int, state: inout Qwen4ModelState,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil
    ) throws -> Qwen4Step {
        experts.countingPhase = .decode
        passPhase = "decode"
        return try pass([token], state: &state, onLayerCompleted: onLayerCompleted)
    }

    private func pass(
        _ tokens: [Int], state: inout Qwen4ModelState,
        onLayerCompleted: ((_ completed: Int, _ total: Int) -> Void)? = nil,
        keepsStreams: Bool = false
    ) throws -> Qwen4Step {
        let started = MonotonicClock.now()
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
                routing.append(moe.selection.ids)
                gaps.append(moe.selection.boundaryGapSteps)
                guard let feedForwardInject = feedForward.inject else {
                    throw Qwen4Error.operatorInput("layer \(layer)'s MLP mixer has no inject")
                }
                hidden = try Qwen4GatedResidual.update(
                    residual: hidden, branch: moe.output, inject: feedForwardInject)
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
            onLayerCompleted?(layer + 1, plan.layers.count)
        }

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

    // MARK: - Pieces

    func runPLE(
        hidden: MLXArray, tokens: [Int], weights: Qwen4PLE.Weights, state: Qwen4PLE.State
    ) throws -> (output: MLXArray, state: Qwen4PLE.State, window: MLXArray) {
        var context = state.ngram
        let rows = try hasher.rows(tokens: tokens, context: &context)
        let table = container.ngramTable
        let pages = Set(try rows.flatMap { $0 }.map { try table.layout.locate(row: $0).pageOffset })
        let started = MonotonicClock.now()
        let embeddings = try table.embeddings(rows: rows, mode: options.rowDequantization)
            .asType(hidden.dtype)
        eval(embeddings)
        container.reads.record(
            .ngram, bytes: pages.count * table.layout.pageBytes, reads: pages.count,
            seconds: MonotonicClock.seconds(since: started))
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
        profile?.countSync()
        profile?.charge(.router, forcing: [selection.weights])
        let tokens = x.shape[0]
        let outputs: MLXArray
        var leased: Qwen4ExpertOperand?
        if experts.isResident {
            let whole = try experts.stacks(unit: unit, experts: [0])
            outputs = try Qwen4MoE.expertOutputs(x, experts: whole.stacks, indices: selection.indices)
        } else if tokens == 1 || options.expertSchedule == .tokenMajor {
            let union = Array(Set(selection.ids.flatMap { $0 })).sorted()
            try experts.prefetch(unit: unit, experts: union)
            profile?.charge(.expertPrefetch)
            let operand = try experts.operand(
                unit: unit, experts: union, profile: profile, clock: clock, prefetched: true)
            profile?.charge(.expertArrays)
            let local = MLXArray(
                selection.ids.flatMap { $0.map { operand.slot[$0]! } }, [tokens, topK])
            outputs = try Qwen4MoE.expertOutputs(x, experts: operand.stacks, indices: local)
            operand.fence([outputs])
            leased = operand
        } else {
            outputs = try expertMajorOutputs(x, ids: selection.ids, unit: unit, clock: clock)
        }
        profile?.charge(.expertProducts, forcing: [outputs])
        let routed = (outputs * expandedDimensions(selection.weights, axis: -1))
            .sum(axis: 1).asType(x.dtype)
        let shared = try Qwen4MoE.shared(x, expert: weights.shared)
        profile?.charge(.sharedExpert, forcing: [shared])
        return (routed + shared, selection, leased)
    }

    /// The most (token, slot) rows one gather takes, so a hot expert in a
    /// long prompt has a bounded intermediate (V4.1's 256).
    static let expertMajorRowsPerProduct = 256

    /// `[T, k, D]` expert outputs, reading each routed expert of the layer
    /// once, in file order, in runs of `k` (`DeepSeekV41ExpertStaging`).
    ///
    /// Each (token, slot) row is its own vector product with one gather
    /// index, the shape a decode step's down projection has, and the gate
    /// and up products take the token's row once per slot; nothing is summed
    /// here, so the slot sum is the same expression as in a decode step.
    func expertMajorOutputs(
        _ x: MLXArray, ids: [[Int]], unit: String, clock: Qwen4PassClock? = nil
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
        let runWidth = heldWidth.map { Swift.max(1, $0) } ?? slots
        let runs = try DeepSeekV41ExpertStaging.expertMajorRuns(
            experts: ids.flatMap { $0 }, width: runWidth, placement: { (tile: $0, half: 0) })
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
                resident: mergeResident ? true : nil)
            mergedNames.formUnion(result.tensorNames)
            mergedBytes += result.bytes
            mergedArrays += [result.merged.packed, result.merged.scales, result.merged.biases]
            return (result.merged, result.slices)
        }

        let behaviour = container.behaviour
        let mergedAttnHC = !behaviour.hyperConnectionDownIncludesInject
            ? try tryMerge([
                "attn_hyper_connection.input_mix_weight_down",
                "attn_hyper_connection.block_inject_weight",
            ]) : nil
        let mergedFFNHC = !behaviour.hyperConnectionDownIncludesInject
            ? try tryMerge([
                "mlp_hyper_connection.input_mix_weight_down",
                "mlp_hyper_connection.block_inject_weight",
            ]) : nil
        let mergedGDN: (merged: AffineWeights, slices: [AffineWeights])?
        let mergedQSA: (merged: AffineWeights, slices: [AffineWeights])?
        switch spec.kind {
        case .gatedDeltaNet:
            mergedGDN = try tryMerge([
                "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                "linear_attn.in_proj_b", "linear_attn.in_proj_a",
            ])
            mergedQSA = nil
        case .sparseAttention:
            mergedGDN = nil
            mergedQSA = try tryMerge([
                "self_attn.q_proj", "self_attn.k_proj",
                "self_attn.v_proj", "self_attn.indexer.index_qk_proj",
            ])
        }
        let mergedShared = try tryMerge([
            "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
        ])
        let mergedPLE = spec.hasPLE
            ? try tryMerge(["ple.key_proj", "ple.value_proj"])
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

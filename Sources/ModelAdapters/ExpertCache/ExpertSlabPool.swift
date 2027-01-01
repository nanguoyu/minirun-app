import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Parameterized Layer 2 per-layer routed-expert slab pool.
///
/// Holds `width` experts per layer across tokens in adopted MLX slab arrays
/// that `gatherQuantizedMM` reads in place without per-token stack copies.
/// Supports:
/// - Biased 3-array projections (MLX affine: `packed`, `scales`, `biases`) and
///   biasless 2-array projections (`MXFP4`, 2-D Block-FP8: `packed`, `scales`).
/// - Co-located `EXPB` v1/v2 bundles (single 6- or 9-iovec `preadv`) and split
///   `QuantizedTileContainer` files (single-expert or multi-expert pair tiles).
/// - Per-layer SLRU or LRU eviction (``ExpertCachePolicy``).
/// - Layer 1 `mlock` physical wiring (``MemoryLock``) and Dual-FD Selective UBC
///   Victim Cache (``UBCVictimCache``).
/// - Optional contiguous single-region slab backing (``ExpertSlotBacking/contiguousSlot``)
///   for future DMA / single-region wiring.
public final class ExpertSlabPool: @unchecked Sendable {
    /// Slots in every layer's slab, in experts.
    public private(set) var width: Int
    public let verifiesTileDigests: Bool
    /// Whether opened file descriptors bypass the OS file cache (`F_NOCACHE`).
    public let bypassesFileCache: Bool
    /// Concurrent reader queue depth bounding in-flight storage reads.
    public let queueDepth: Int
    /// Whether misses use the Dual-FD Selective UBC Victim Cache.
    public var usesUBCVictimCache: Bool { victimCache != nil }
    /// Eviction policy for each layer's slab (`per-layer-slru` or `per-layer-lru`).
    public let cachePolicy: ExpertCachePolicy
    /// Memory backing strategy for newly allocated layer slabs.
    public let slotBacking: ExpertSlotBacking
    /// QoS class of the pool's concurrent expert-reader dispatch queue.
    public let readerQoS: DispatchQoS
    private let victimCache: UBCVictimCache?
    private let allowsUBCVictimCacheOnSplitTiles: Bool
    private let allowsDirectMappedFullBank: Bool
    private let minimumWidth: Int
    private let maximumWidth: Int
    /// Layers whose slabs `setLocksSlabs(true)` allocates eagerly (`layer < eagerLockLayerCount`).
    private let eagerLockLayerCount: Int
    /// Default layer set whose projection geometry `setStagingSlots` validates
    /// and admits when no explicit `eligibleLayers` override is passed; `nil`
    /// validates every layer in the pool.
    private let defaultStagingEligibleLayers: Set<Int>?
    public let readAccounting: DeepSeekV4ReadAccounting?
    public let readTimings: DeepSeekV41ExpertReadTimings?
    public let phaseAccounting: DeepSeekV4PhaseAccounting?

    /// Writes one expert's single projection into its slab slot. Returns bytes read.
    public typealias Fill = (
        _ layer: Int, _ expert: Int, _ role: ExpertProjectionRole,
        _ destination: ExpertProjectionDestination
    ) throws -> Int

    private let layers: [Int: ExpertLayerLayout]
    private let usesCustomFill: Bool
    private var fill: Fill!
    private let condition = NSCondition()
    private var slabs: [Int: LayerSlab] = [:]
    private var clock: UInt64 = 0
    private let queue: DispatchQueue
    private let semaphore: DispatchSemaphore
    private var shuttingDown = false
    /// Whether slabs are kept in memory, the calls that do it, the first
    /// refusal and the `RLIMIT_MEMLOCK` the last request saw.
    private var locksSlabs = false
    private var lockCalls: MemoryLockCalls = .system
    private var lockError: String?
    private var lockLimit: UInt64?
    private var alongsideLockedBytes = 0

    /// Projection tiles read since the pool opened (3 per missed expert).
    public private(set) var tileReads = 0
    /// Co-located `EXPB` expert bundles read via single vectored `preadv`.
    public private(set) var bundleReads = 0
    /// Whether at least one layer reads routed experts from `EXPB` bundles.
    public var usesExpertBundles: Bool { layers.values.contains(where: \.isBundled) }
    /// Projection tiles served from resident slab slots (3 per hit expert).
    public private(set) var tileHits = 0
    /// Projection tiles evicted from resident slab slots (3 per evicted expert).
    public private(set) var tileEvictions = 0
    private var phaseCounts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    private var phase = DeepSeekV41ExpertCountingPhase.prefill
    /// `eval` calls made to complete a fence before reusing a slot.
    public private(set) var fenceCompletions = 0
    /// Every read's count, bytes, seconds and interval since the last window
    /// was taken; under `condition`.
    private var readLedger = Qwen4ExpertReadLedger()

    /// The staging area (``setStagingSlots(_:eligibleLayers:)``): one slab's
    /// arrays outside every layer's, nil until asked for.
    private var staging: LayerSlab?
    private var stagingProjections: [ExpertProjectionRole: ExpertProjectionSpec]?
    private var stagingEligibleLayers: Set<Int>?
    private var staged: [StagedSlot] = []
    private var stagedSlotOf: [StagedExpert: Int] = [:]
    private var guessedLayers = Set<Int>()
    private var stagingTally = StagingCounts()

    /// Monotonic generation bumped whenever a layer slab is replaced (`resizeLayer`)
    /// or the pool shuts down, so native passes can detect slab pointer changes.
    public private(set) var slabGeneration: UInt64 = 1
    private var gpuSlotTableBuffer: MTLBuffer?
    private var gpuSlotTablePtr: UnsafeMutablePointer<Int16>?
    private var gpuSlotTableLayerCount = 0
    private var gpuSlotTableExpertStride = 0

    public func takeReadWindow() -> Qwen4ExpertReadWindow {
        condition.lock()
        let taken = readLedger.take()
        condition.unlock()
        return taken.resolved()
    }

    public var countingPhase: DeepSeekV41ExpertCountingPhase {
        get {
            condition.lock()
            defer { condition.unlock() }
            return phase
        }
        set {
            condition.lock()
            phase = newValue
            condition.unlock()
        }
    }

    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts {
        condition.lock()
        defer { condition.unlock() }
        return phaseCounts[phase.rawValue]
    }

    // MARK: Descriptors

    private let descriptorLock = NSLock()
    private var descriptors: [String: Int32] = [:]
    private var cachedDescriptors: [String: Int32] = [:]
    private var descriptorsClosed = false
    /// Files opened on the primary descriptor path, once each for the run.
    public private(set) var fileOpens = 0
    /// Secondary cached (`F_NOCACHE = 0`) descriptors opened lazily on ghost hits.
    public private(set) var cachedFileOpens = 0
    /// Opened descriptors on which `fcntl(F_NOCACHE, 1)` succeeded.
    public private(set) var fileCacheBypassedDescriptors = 0
    private let fileAccess: ModelFileAccess

    /// Cumulative Dual-FD Selective UBC Victim Cache telemetry.
    public var ubcVictimCacheStats: UBCVictimCacheStats {
        guard let victimCache else { return UBCVictimCacheStats(enabled: false) }
        descriptorLock.lock()
        let opens = cachedFileOpens
        descriptorLock.unlock()
        return victimCache.stats(cachedFileOpens: opens)
    }

    public init(
        layers: [ExpertLayerLayout],
        width: Int,
        minimumWidth: Int,
        maximumWidth: Int,
        eagerLockLayerCount: Int? = nil,
        stagingEligibleLayers: Set<Int>? = nil,
        queueDepth: Int,
        fileAccess: ModelFileAccess,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        allowsUBCVictimCacheOnSplitTiles: Bool = false,
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        cachePolicy: ExpertCachePolicy = .slru,
        slotBacking: ExpertSlotBacking = .perArrayAnonymous,
        readerQoS: DispatchQoS = .userInitiated,
        allowsDirectMappedFullBank: Bool = true,
        fill: Fill? = nil
    ) throws {
        guard minimumWidth >= 1, width >= minimumWidth, width <= maximumWidth, queueDepth >= 1 else {
            throw ExpertCacheError.configuration(
                "a held expert pool is \(minimumWidth) to \(maximumWidth) "
                    + "experts a layer with at least one reader; got \(width) and \(queueDepth)")
        }
        guard !layers.isEmpty else {
            throw ExpertCacheError.configuration("an expert slab pool requires at least one layer")
        }
        var byLayer = [Int: ExpertLayerLayout]()
        byLayer.reserveCapacity(layers.count)
        var hasBundles = false
        for layout in layers {
            guard byLayer[layout.layer] == nil else {
                throw ExpertCacheError.configuration("duplicate expert layout for layer \(layout.layer)")
            }
            for role in ExpertProjectionRole.allCases {
                guard let spec = layout.projections[role] else {
                    throw ExpertCacheError.artifact(
                        "layer \(layout.layer) (\(layout.unitID)) misses \(role.name) geometry")
                }
                try spec.validateForSlab(layer: layout.layer)
            }
            switch layout.source {
            case .bundle(let bundleLayout, _):
                hasBundles = true
                if verifiesTileDigests, bundleLayout.expertDigests == nil {
                    throw ExpertCacheError.artifact(
                        "\(layout.unitID) expert bundle carries no per-expert digests to verify")
                }
            case .splitTiles(let tileSources):
                for role in ExpertProjectionRole.allCases {
                    guard let tileSource = tileSources[role] else {
                        throw ExpertCacheError.artifact(
                            "\(layout.unitID) has no \(role.name) tiles")
                    }
                    if verifiesTileDigests, tileSource.layout.tileDigests == nil {
                        throw ExpertCacheError.artifact(
                            "\(layout.unitID) \(role.name) carries no tile digests to verify")
                    }
                }
            case .custom:
                guard fill != nil else {
                    throw ExpertCacheError.configuration(
                        "\(layout.unitID) declared custom source without a fill closure")
                }
            }
            byLayer[layout.layer] = layout
        }
        self.width = width
        self.verifiesTileDigests = verifiesTileDigests
        self.bypassesFileCache = bypassesFileCache
        self.queueDepth = queueDepth
        self.cachePolicy = cachePolicy
        self.slotBacking = slotBacking
        self.readerQoS = readerQoS
        self.allowsUBCVictimCacheOnSplitTiles = allowsUBCVictimCacheOnSplitTiles
        self.allowsDirectMappedFullBank = allowsDirectMappedFullBank
        let ubcRequested = usesUBCVictimCache || ubcVictimCacheConfiguration != nil
        if bypassesFileCache, ubcRequested, hasBundles || allowsUBCVictimCacheOnSplitTiles {
            self.victimCache = UBCVictimCache(
                configuration: ubcVictimCacheConfiguration ?? .default)
        } else {
            self.victimCache = nil
        }
        self.minimumWidth = minimumWidth
        self.maximumWidth = maximumWidth
        self.eagerLockLayerCount = eagerLockLayerCount ?? layers.count
        self.defaultStagingEligibleLayers = stagingEligibleLayers
        self.readAccounting = readAccounting
        self.readTimings = readTimings
        self.phaseAccounting = phaseAccounting
        self.layers = byLayer
        self.usesCustomFill = fill != nil
        self.fileAccess = fileAccess
        self.queue = DispatchQueue(
            label: "minirun.expert-slab-pool", qos: readerQoS, attributes: .concurrent)
        self.semaphore = DispatchSemaphore(value: queueDepth)
        if let fill {
            self.fill = fill
        } else {
            self.fill = { [unowned self] layer, expert, role, destination in
                try self.readFromSplitTile(
                    layer: layer, expert: expert, role: role, destination: destination,
                    useCachedFD: false)
            }
        }
    }

    deinit { shutdown() }

    // MARK: - Pricing

    /// Bytes one projection's arrays reserve at `width` slots, matching MLX's
    /// Metal allocator page rounding: an allocation larger than a page rounds up
    /// to whole pages, a smaller one does not.
    public static func reservedBytes(
        width: Int, packedBytes: Int, scaleBytes: Int, hasBiases: Bool = true,
        pageSize: Int = AlignedBuffer.pageSize
    ) -> UInt64 {
        func rounded(_ bytes: Int) -> UInt64 {
            let size = UInt64(width) * UInt64(bytes)
            let page = UInt64(pageSize)
            return size > page ? (size + page - 1) / page * page : size
        }
        let scaleTerms: UInt64 = hasBiases ? 2 : 1
        return rounded(packedBytes) + scaleTerms * rounded(scaleBytes)
    }

    /// What the slabs allocated so far reserve.
    public var allocatedBytes: UInt64 {
        condition.lock()
        defer { condition.unlock() }
        return slabs.values.reduce(0) { $0 + $1.reservedBytes }
    }

    /// Layers whose slab exists.
    public var allocatedLayers: Int {
        condition.lock()
        defer { condition.unlock() }
        return slabs.count
    }

    /// Protected segment capacity for a layer slab of `width` slots.
    ///
    /// Under `.slru`, reserves roughly 2/3 of the slab for proven multi-hit
    /// experts while keeping at least two probationary slots so cold scans do
    /// not immediately displace hot experts. Degrades to `0` (plain LRU) when
    /// `policy == .lru` or when `width <= minimumWidth + 1`.
    public static func protectedCapacity(
        width: Int, minimumWidth: Int, policy: ExpertCachePolicy
    ) -> Int {
        guard policy == .slru, width > minimumWidth + 1 else { return 0 }
        let probationary = Swift.max(2, width / 3)
        return Swift.max(0, width - probationary)
    }

    // MARK: - Reading ahead

    /// Give slots to the experts of `layer` that are neither held nor being
    /// read, and queue their reads without waiting.
    public func prefetch(layer: Int, experts: [Int]) throws {
        let slab = try slabFor(layer)
        let layerLayout = layers[layer]!
        let useBundle = !usesCustomFill && layerLayout.isBundled
        let tasksPerExpert = useBundle ? 1 : ExpertProjectionRole.allCases.count
        var queued = [(slot: Int, expert: Int, isGhostHit: Bool)]()
        var copies = [StagedCopy]()
        condition.lock()
        var protected = Set<Int>()
        for expert in experts {
            guard let slot = slab.slotOfExpert[expert] else { continue }
            protected.insert(slot)
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
        let missing = Array(Set(experts)).sorted().filter { slab.slotOfExpert[$0] == nil }
        let guessed = guessedLayers.remove(layer) != nil
        if guessed { stagingTally.misses += missing.count }
        for expert in missing where slab.slotOfExpert[expert] == nil {
            guard !shuttingDown else { break }
            let victim: Int?
            if slab.isDirectMapped {
                victim = claimDirectSlot(expert, in: slab)
            } else {
                victim = claimVictim(in: slab, excluding: protected)
            }
            guard let victim else {
                if slab.isDirectMapped { continue } else { break }
            }
            if slab.slotOfExpert[expert] != nil { continue }
            let isGhostHit = victimCache?.consumeGhostHit(layer: layer, expert: expert) ?? false
            assign(victim, to: expert, in: slab)
            protected.insert(victim)
            if linkStaged(layer: layer, expert: expert, to: victim, in: slab, copies: &copies) {
                continue
            }
            slab.slots[victim].filling = tasksPerExpert
            queued.append((victim, expert, isGhostHit))
        }
        if guessed { releaseStaged(layer: layer) }
        condition.unlock()
        for copy in copies {
            queue.async { [weak self] in self?.copyStaged(copy) }
        }
        if let readTimings {
            readTimings.recordBatch(requests: queued.count * tasksPerExpert, adjacent: 0)
        }
        if useBundle {
            for (slot, expert, isGhostHit) in queued {
                let submitted = MonotonicClock.now()
                queue.async { [weak self, slab] in
                    guard let self else { return }
                    self.semaphore.wait()
                    defer { self.semaphore.signal() }
                    let started = MonotonicClock.now()
                    self.readTimings?.recordQueueWait(nanoseconds: started &- submitted)
                    let length = try? self.readBundle(
                        slab: slab, slot: slot, layer: layer, expert: expert, demand: false,
                        isGhostHit: isGhostHit)
                    let ended = MonotonicClock.now()
                    self.condition.lock()
                    self.finishBundleRead(
                        slab: slab, slot: slot, expert: expert, length: length,
                        span: ReadSpan(queued: submitted, started: started, ended: ended))
                    self.condition.broadcast()
                    self.condition.unlock()
                }
            }
        } else {
            for (slot, expert, isGhostHit) in queued {
                let useCachedFD: Bool
                if !usesCustomFill, allowsUBCVictimCacheOnSplitTiles, let victimCache {
                    useCachedFD = victimCache.routeRead(isGhostHit: isGhostHit)
                } else {
                    useCachedFD = false
                }
                for role in ExpertProjectionRole.allCases {
                    let submitted = MonotonicClock.now()
                    queue.async { [weak self, slab] in
                        guard let self else { return }
                        self.semaphore.wait()
                        defer { self.semaphore.signal() }
                        let started = MonotonicClock.now()
                        self.readTimings?.recordQueueWait(nanoseconds: started &- submitted)
                        let length = try? self.readTile(
                            slab: slab, slot: slot, layer: layer, expert: expert,
                            role: role, demand: false, useCachedFD: useCachedFD)
                        let ended = MonotonicClock.now()
                        self.condition.lock()
                        self.finishRead(
                            slab: slab, slot: slot, expert: expert, length: length,
                            span: ReadSpan(queued: submitted, started: started, ended: ended))
                        self.condition.broadcast()
                        self.condition.unlock()
                    }
                }
            }
        }
    }

    // MARK: - Staging speculative guesses

    public struct StagingCounts: Sendable, Equatable {
        /// Guesses read into a staging slot.
        public var reads = 0
        /// Guesses neither held nor staged: no staging slot was free.
        public var skipped = 0
        /// Staged reads that failed.
        public var failed = 0
        /// Experts a guessed layer's routing found not held when their reads
        /// were queued, and of them those a staged read had.
        public var misses = 0
        public var covered = 0

        public init() {}
    }

    private struct StagedExpert: Hashable {
        let layer: Int
        let expert: Int
    }

    private struct StagedSlot {
        var guess: StagedExpert?
        var filling = 0
        var failed = false
        var stamp: UInt64 = 0
        var target: (slab: LayerSlab, slot: Int)?
    }

    private struct StagedCopy {
        let from: Int
        let slab: LayerSlab
        let slot: Int
        let expert: Int
    }

    public var stagingSlots: Int {
        condition.lock()
        defer { condition.unlock() }
        return staged.count
    }

    public var stagingBytes: UInt64 {
        condition.lock()
        defer { condition.unlock() }
        return staging?.reservedBytes ?? 0
    }

    public var stagingCounts: StagingCounts {
        condition.lock()
        defer { condition.unlock() }
        return stagingTally
    }

    /// Whether `layer` has an active staging area, matches its projection
    /// geometry and eligibility set, and does not already hold every expert of
    /// the layer in its slab.
    public func canStage(layer: Int) -> Bool {
        condition.lock()
        let hasStaging = staging != nil && !staged.isEmpty && !shuttingDown
        let currentWidth = width
        let projections = stagingProjections
        let eligible = stagingEligibleLayers
        condition.unlock()
        guard hasStaging, let layout = layers[layer] else { return false }
        if let eligible, !eligible.contains(layer) { return false }
        guard let projections, layout.projections == projections else { return false }
        return currentWidth < layout.expertCount
    }

    public func setStagingSlots(_ slots: Int, eligibleLayers: Set<Int>? = nil) throws {
        guard slots >= 0, slots <= maximumWidth else {
            throw ExpertCacheError.configuration(
                "a staging area is 0 to \(maximumWidth) experts; got \(slots)")
        }
        let resolvedEligible = eligibleLayers ?? defaultStagingEligibleLayers
        let shared: [ExpertProjectionRole: ExpertProjectionSpec]?
        if slots > 0 {
            let candidateLayouts: [ExpertLayerLayout]
            if let resolvedEligible {
                guard !resolvedEligible.isEmpty else {
                    throw ExpertCacheError.configuration(
                        "a staging area requires at least one eligible layer")
                }
                var matched = [ExpertLayerLayout]()
                matched.reserveCapacity(resolvedEligible.count)
                for layer in resolvedEligible.sorted() {
                    guard let layout = layers[layer] else {
                        throw ExpertCacheError.configuration(
                            "staging eligible layer \(layer) is not in this held expert pool")
                    }
                    matched.append(layout)
                }
                candidateLayouts = matched
            } else {
                candidateLayouts = Array(layers.values)
            }
            guard let first = candidateLayouts.first?.projections,
                candidateLayouts.allSatisfy({ $0.projections == first })
            else {
                throw ExpertCacheError.configuration(
                    "a staging area needs every eligible layer's experts of one geometry")
            }
            shared = first
        } else {
            shared = nil
        }
        condition.lock()
        while staged.contains(where: { $0.filling > 0 || $0.target != nil }), !shuttingDown {
            condition.wait()
        }
        guard !shuttingDown else {
            condition.unlock()
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        if staged.count == slots && (slots == 0 || stagingEligibleLayers == resolvedEligible) {
            condition.unlock()
            return
        }
        let dropped = staging
        staging = nil
        stagingProjections = nil
        stagingEligibleLayers = nil
        staged = []
        stagedSlotOf = [:]
        guessedLayers = []
        condition.unlock()
        dropped?.unlockAll()
        guard slots > 0, let shared else { return }
        let made = try LayerSlab(
            layer: -1, width: slots, expertCount: 0, projections: shared, backing: slotBacking)
        // The staging slab is only read via raw destination pointers in
        // `copyStaged`; drop its unused MLX array views immediately so they do
        // not occupy MLX Metal buffer working-set slots while keeping the
        // underlying LockableRegion backing alive via `regionOwners`.
        made.releaseMLXViews()
        condition.lock()
        if shuttingDown {
            condition.unlock()
            made.unlockAll()
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        staging = made
        stagingProjections = shared
        stagingEligibleLayers = resolvedEligible
        staged = Array(repeating: StagedSlot(), count: slots)
        condition.unlock()
        lockIfAsked(made)
    }

    public func stage(layer: Int, experts: [Int]) throws {
        guard let layerLayout = layers[layer] else {
            throw ExpertCacheError.operatorInput(
                "layer \(layer) is not in this held expert pool")
        }
        condition.lock()
        guard staging != nil, !shuttingDown else {
            condition.unlock()
            return
        }
        if let eligible = stagingEligibleLayers, !eligible.contains(layer) {
            condition.unlock()
            throw ExpertCacheError.configuration(
                "layer \(layer) (\(layerLayout.unitID)) is not eligible for staging")
        }
        guard let initialProjections = stagingProjections,
            layerLayout.projections == initialProjections
        else {
            condition.unlock()
            throw ExpertCacheError.configuration(
                "layer \(layer) (\(layerLayout.unitID)) projection geometry does not match the "
                    + "staging area")
        }
        condition.unlock()
        let slab = try slabFor(layer)
        let useBundle = !usesCustomFill && layerLayout.isBundled
        let tasks = useBundle ? 1 : ExpertProjectionRole.allCases.count
        var queued = [(slot: Int, expert: Int, isGhostHit: Bool)]()
        condition.lock()
        guard let staging, !shuttingDown else {
            condition.unlock()
            return
        }
        if let eligible = stagingEligibleLayers, !eligible.contains(layer) {
            condition.unlock()
            throw ExpertCacheError.configuration(
                "layer \(layer) (\(layerLayout.unitID)) is not eligible for staging")
        }
        guard let currentProjections = stagingProjections,
            layerLayout.projections == currentProjections
        else {
            condition.unlock()
            throw ExpertCacheError.configuration(
                "layer \(layer) (\(layerLayout.unitID)) projection geometry does not match the "
                    + "staging area")
        }
        guessedLayers.insert(layer)
        var seen = Set<Int>()
        for expert in experts where seen.insert(expert).inserted && slab.slotOfExpert[expert] == nil {
            let guess = StagedExpert(layer: layer, expert: expert)
            clock &+= 1
            if let slot = stagedSlotOf[guess] {
                staged[slot].stamp = clock
                continue
            }
            guard let slot = freeStagingSlot() else {
                stagingTally.skipped += 1
                continue
            }
            if let old = staged[slot].guess { stagedSlotOf[old] = nil }
            staged[slot] = StagedSlot(guess: guess, filling: tasks, stamp: clock)
            stagedSlotOf[guess] = slot
            stagingTally.reads += 1
            let isGhostHit = victimCache?.containsGhost(layer: layer, expert: expert) ?? false
            queued.append((slot, expert, isGhostHit))
        }
        condition.unlock()
        if let readTimings {
            readTimings.recordBatch(requests: queued.count * tasks, adjacent: 0)
        }
        let roles: [ExpertProjectionRole?] =
            useBundle ? [nil] : ExpertProjectionRole.allCases.map { $0 }
        for (slot, expert, isGhostHit) in queued {
            let useCachedSplitFD: Bool
            if !useBundle, !usesCustomFill, allowsUBCVictimCacheOnSplitTiles, let victimCache {
                useCachedSplitFD = victimCache.routeRead(isGhostHit: isGhostHit)
            } else {
                useCachedSplitFD = false
            }
            for role in roles {
                let submitted = MonotonicClock.now()
                queue.async { [weak self, staging] in
                    guard let self else { return }
                    self.semaphore.wait()
                    defer { self.semaphore.signal() }
                    let started = MonotonicClock.now()
                    self.readTimings?.recordQueueWait(nanoseconds: started &- submitted)
                    let length: Int?
                    if let role {
                        length = try? self.readTile(
                            slab: staging, slot: slot, layer: layer, expert: expert,
                            role: role, demand: false, useCachedFD: useCachedSplitFD)
                    } else {
                        length = try? self.readBundle(
                            slab: staging, slot: slot, layer: layer, expert: expert, demand: false,
                            isGhostHit: isGhostHit)
                    }
                    let span = ReadSpan(queued: submitted, started: started, ended: MonotonicClock.now())
                    self.condition.lock()
                    let copy = self.finishStagedRead(
                        slot: slot, staging: staging, length: length, bundle: role == nil,
                        span: span)
                    self.condition.broadcast()
                    self.condition.unlock()
                    if let copy { self.copyStaged(copy) }
                }
            }
        }
    }

    private func freeStagingSlot() -> Int? {
        var best: Int?
        for index in staged.indices where staged[index].filling == 0 && staged[index].target == nil {
            guard let current = best else {
                best = index
                continue
            }
            let candidate = (staged[index].guess == nil ? 0 : 1, staged[index].stamp)
            let incumbent = (staged[current].guess == nil ? 0 : 1, staged[current].stamp)
            if candidate < incumbent { best = index }
        }
        return best
    }

    private func linkStaged(
        layer: Int, expert: Int, to slot: Int, in slab: LayerSlab, copies: inout [StagedCopy]
    ) -> Bool {
        let guess = StagedExpert(layer: layer, expert: expert)
        guard staging != nil, let from = stagedSlotOf[guess],
            !(staged[from].filling == 0 && staged[from].failed)
        else { return false }
        stagedSlotOf[guess] = nil
        staged[from].guess = nil
        staged[from].target = (slab, slot)
        slab.slots[slot].filling = 1
        stagingTally.covered += 1
        if staged[from].filling == 0 {
            copies.append(StagedCopy(from: from, slab: slab, slot: slot, expert: expert))
        }
        return true
    }

    private func releaseStaged(layer: Int) {
        for (guess, slot) in stagedSlotOf where guess.layer == layer {
            stagedSlotOf[guess] = nil
            staged[slot].guess = nil
        }
    }

    private func finishStagedRead(
        slot: Int, staging: LayerSlab, length: Int?, bundle: Bool, span: ReadSpan
    ) -> StagedCopy? {
        guard staging === self.staging, staged.indices.contains(slot), staged[slot].filling > 0 else {
            return nil
        }
        staged[slot].filling -= 1
        if let length {
            if bundle { countBundleRead(length, span: span) } else { countRead(length, span: span) }
        } else {
            staged[slot].failed = true
        }
        guard staged[slot].filling == 0 else { return nil }
        if staged[slot].failed { stagingTally.failed += 1 }
        guard let target = staged[slot].target else { return nil }
        guard target.slab.slots[target.slot].filling > 0, let expert = target.slab.slots[target.slot].expert
        else {
            staged[slot].target = nil
            return nil
        }
        if staged[slot].failed {
            staged[slot].target = nil
            target.slab.slots[target.slot].filling = 0
            evict(target.slot, in: target.slab)
            return nil
        }
        return StagedCopy(from: slot, slab: target.slab, slot: target.slot, expert: expert)
    }

    private func copyStaged(_ copy: StagedCopy) {
        condition.lock()
        let source = staging
        condition.unlock()
        if let source {
            for role in ExpertProjectionRole.allCases {
                let from = source.destination(slot: copy.from, role)
                let to = copy.slab.destination(slot: copy.slot, role)
                to.packed.copyMemory(from: UnsafeRawBufferPointer(from.packed))
                to.scales.copyMemory(from: UnsafeRawBufferPointer(from.scales))
                if let toB = to.biases, let fromB = from.biases {
                    toB.copyMemory(from: UnsafeRawBufferPointer(fromB))
                }
            }
        }
        condition.lock()
        if staged.indices.contains(copy.from) { staged[copy.from] = StagedSlot() }
        if copy.slab.slots[copy.slot].expert == copy.expert, copy.slab.slots[copy.slot].filling > 0 {
            copy.slab.slots[copy.slot].filling = 0
            if source == nil {
                evict(copy.slot, in: copy.slab)
            } else {
                readLedger.recordMissedExpert()
                if copy.slab.slots[copy.slot].fences.isEmpty {
                    writeGPUSlotLocked(layer: copy.slab.layer, expert: copy.expert, slot: Int16(copy.slot))
                }
            }
        }
        condition.broadcast()
        condition.unlock()
    }

    // MARK: - Acquiring an operand

    /// The slab of `layer` with `experts` in it, each read if not held,
    /// and their slots leased until the returned lease completes.
    public func acquire(
        layer: Int, experts: [Int], prefetched: Bool = false
    ) throws -> Lease {
        guard !experts.isEmpty else {
            throw ExpertCacheError.operatorInput("no experts to gather")
        }
        let slab = try slabFor(layer)
        let distinct = Array(Set(experts)).sorted()
        guard distinct.count <= slab.width else {
            throw ExpertCacheError.configuration(
                "a gather over \(distinct.count) experts of layer \(layer) needs a held pool at "
                    + "least that wide; this one holds \(slab.width) a layer")
        }
        if !prefetched {
            try prefetch(layer: layer, experts: distinct)
        }
        var leased = [Int]()
        var slotOfExpert = [Int: Int]()
        condition.lock()
        do {
            for expert in distinct {
                let slot = try leaseOne(expert, in: slab, alreadyLeased: leased, wanted: distinct)
                leased.append(slot)
                slotOfExpert[expert] = slot
            }
        } catch {
            for slot in leased { slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1) }
            condition.broadcast()
            condition.unlock()
            throw error
        }
        condition.unlock()
        return Lease(
            pool: self, slab: slab, slots: leased,
            slotOfExpert: slotOfExpert.mapValues { Int32($0) })
    }

    /// The experts of `experts` that `layer` holds with every tile in place,
    /// leased now, and the rest ascending; nothing is read or waited for.
    public func acquireHeld(layer: Int, experts: [Int]) throws -> (lease: Lease?, pending: [Int]) {
        guard !experts.isEmpty else {
            throw ExpertCacheError.operatorInput("no experts to gather")
        }
        let slab = try slabFor(layer)
        let distinct = Array(Set(experts)).sorted()
        guard distinct.count <= slab.width else {
            throw ExpertCacheError.configuration(
                "a gather over \(distinct.count) experts of layer \(layer) needs a held pool at "
                    + "least that wide; this one holds \(slab.width) a layer")
        }
        var leased = [Int]()
        var slotOfExpert = [Int: Int]()
        var pending = [Int]()
        condition.lock()
        for expert in distinct {
            while true {
                guard !shuttingDown else {
                    for slot in leased {
                        slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1)
                    }
                    condition.broadcast()
                    condition.unlock()
                    throw ExpertCacheError.configuration("the held expert pool has been shut down")
                }
                guard let slot = slab.slotOfExpert[expert], slab.slots[slot].filling == 0 else {
                    pending.append(expert)
                    break
                }
                let stale = slab.slots[slot].fences
                if !stale.isEmpty {
                    complete(stale, in: slab)
                    continue
                }
                leaseFilled(slot, in: slab)
                leased.append(slot)
                slotOfExpert[expert] = slot
                break
            }
        }
        condition.unlock()
        guard !leased.isEmpty else { return (nil, pending) }
        return (
            Lease(
                pool: self, slab: slab, slots: leased,
                slotOfExpert: slotOfExpert.mapValues { Int32($0) }),
            pending
        )
    }

    /// Waits until at least one expert in `experts` is ready in `layer`'s slab
    /// (every tile filled and any pending MLX fences completed), leases all
    /// currently ready experts in `experts`, and returns that lease along with
    /// the remaining unready experts (ascending).
    ///
    /// If no expert in `experts` is currently resident or in flight
    /// (`filling > 0`), demand-reads the first missing expert so callers always
    /// make forward progress. `keepExperts` names all experts belonging to the
    /// same gather (e.g. already-leased hits plus still-pending misses) so a
    /// demand read never evicts another expert needed by this gather.
    public func acquireNextReady(
        layer: Int, experts: [Int], keepExperts: [Int] = []
    ) throws -> (lease: Lease, remaining: [Int]) {
        guard !experts.isEmpty else {
            throw ExpertCacheError.operatorInput("no experts to gather")
        }
        let slab = try slabFor(layer)
        let distinct = Array(Set(experts)).sorted()
        let allWanted = Array(Set(distinct + keepExperts)).sorted()
        guard distinct.count <= slab.width, allWanted.count <= slab.width else {
            throw ExpertCacheError.configuration(
                "a gather over \(Swift.max(distinct.count, allWanted.count)) experts of layer "
                    + "\(layer) needs a held pool at least that wide; this one holds "
                    + "\(slab.width) a layer")
        }
        condition.lock()
        do {
            while true {
                guard !shuttingDown else {
                    throw ExpertCacheError.configuration("the held expert pool has been shut down")
                }
                var staleFences: [MLXArray]?
                var readySlots = [(expert: Int, slot: Int)]()
                var anyFilling = false
                for expert in distinct {
                    if let slot = slab.slotOfExpert[expert] {
                        if slab.slots[slot].filling > 0 {
                            anyFilling = true
                        } else {
                            let stale = slab.slots[slot].fences
                            if !stale.isEmpty {
                                staleFences = stale
                                break
                            }
                            readySlots.append((expert, slot))
                        }
                    }
                }
                if let stale = staleFences {
                    complete(stale, in: slab)
                    continue
                }
                if !readySlots.isEmpty {
                    var leased = [Int]()
                    leased.reserveCapacity(readySlots.count)
                    var slotOfExpert = [Int: Int32]()
                    slotOfExpert.reserveCapacity(readySlots.count)
                    var readySet = Set<Int>()
                    readySet.reserveCapacity(readySlots.count)
                    for (expert, slot) in readySlots {
                        leaseFilled(slot, in: slab)
                        leased.append(slot)
                        slotOfExpert[expert] = Int32(slot)
                        readySet.insert(expert)
                    }
                    let remaining = distinct.filter { !readySet.contains($0) }
                    condition.unlock()
                    return (
                        Lease(pool: self, slab: slab, slots: leased, slotOfExpert: slotOfExpert),
                        remaining
                    )
                }
                if anyFilling {
                    condition.wait()
                    continue
                }
                let target = distinct[0]
                let slot = try leaseOne(target, in: slab, alreadyLeased: [], wanted: allWanted)
                let remaining = Array(distinct.dropFirst())
                condition.unlock()
                return (
                    Lease(
                        pool: self, slab: slab, slots: [slot],
                        slotOfExpert: [target: Int32(slot)]),
                    remaining
                )
            }
        } catch {
            condition.broadcast()
            condition.unlock()
            throw error
        }
    }

    private func leaseFilled(_ slot: Int, in slab: LayerSlab) {
        let tiles = ExpertProjectionRole.allCases.count
        slab.slots[slot].leases += 1
        if slab.slots[slot].fresh {
            slab.slots[slot].fresh = false
        } else {
            tileHits += tiles
            phaseCounts[phase.rawValue].hits += tiles
            promote(slot, in: slab)
        }
        clock &+= 1
        slab.slots[slot].stamp = clock
    }

    private func leaseOne(
        _ expert: Int, in slab: LayerSlab, alreadyLeased: [Int], wanted: [Int]
    ) throws -> Int {
        let tiles = ExpertProjectionRole.allCases.count
        while true {
            guard !shuttingDown else {
                throw ExpertCacheError.configuration("the held expert pool has been shut down")
            }
            if let slot = slab.slotOfExpert[expert] {
                if slab.slots[slot].filling > 0 {
                    condition.wait()
                    continue
                }
                let stale = slab.slots[slot].fences
                if !stale.isEmpty {
                    complete(stale, in: slab)
                    continue
                }
                leaseFilled(slot, in: slab)
                return slot
            }
            let victim: Int
            if slab.isDirectMapped {
                guard slab.slots.indices.contains(expert) else {
                    throw ExpertCacheError.operatorInput(
                        "expert \(expert) is outside 0..<\(slab.expertCount)")
                }
                if let direct = claimDirectSlot(expert, in: slab) {
                    victim = direct
                } else {
                    if slab.slotOfExpert[expert] != nil || slab.slots[expert].filling > 0 {
                        continue
                    }
                    throw ExpertCacheError.configuration(
                        "layer \(slab.layer) direct slot \(expert) is busy")
                }
            } else {
                let keep = Set(alreadyLeased).union(wanted.compactMap { slab.slotOfExpert[$0] })
                guard let chosen = claimVictim(in: slab, excluding: keep) else {
                    if slab.slots.contains(where: { $0.filling > 0 }) {
                        condition.wait()
                        continue
                    }
                    throw ExpertCacheError.configuration(
                        "layer \(slab.layer)'s held pool has \(width) slots, all leased by gathers "
                            + "not yet completed; one more expert does not fit")
                }
                victim = chosen
            }
            if slab.slotOfExpert[expert] != nil { continue }
            let layerLayout = layers[slab.layer]!
            let useBundle = !usesCustomFill && layerLayout.isBundled
            let isGhostHit = victimCache?.consumeGhostHit(layer: slab.layer, expert: expert) ?? false
            assign(victim, to: expert, in: slab)
            slab.slots[victim].filling = useBundle ? 1 : tiles
            slab.slots[victim].leases = 1
            condition.unlock()
            var failure: Error?
            var lengths = [(length: Int, span: ReadSpan)]()
            if useBundle {
                do {
                    let started = MonotonicClock.now()
                    let length = try readBundle(
                        slab: slab, slot: victim, layer: slab.layer, expert: expert, demand: true,
                        isGhostHit: isGhostHit)
                    lengths.append((length, ReadSpan(demandFrom: started)))
                } catch {
                    failure = error
                }
            } else {
                let useCachedFD: Bool
                if !usesCustomFill, allowsUBCVictimCacheOnSplitTiles, let victimCache {
                    useCachedFD = victimCache.routeRead(isGhostHit: isGhostHit)
                } else {
                    useCachedFD = false
                }
                for role in ExpertProjectionRole.allCases where failure == nil {
                    do {
                        let started = MonotonicClock.now()
                        let length = try readTile(
                            slab: slab, slot: victim, layer: slab.layer, expert: expert,
                            role: role, demand: true, useCachedFD: useCachedFD)
                        lengths.append((length, ReadSpan(demandFrom: started)))
                    } catch {
                        failure = error
                    }
                }
            }
            condition.lock()
            slab.slots[victim].filling = 0
            if let failure {
                slab.slots[victim].leases = 0
                evict(victim, in: slab)
                condition.broadcast()
                throw failure
            }
            if useBundle {
                countBundleRead(lengths[0].length, span: lengths[0].span)
            } else {
                for read in lengths { countRead(read.length, span: read.span) }
            }
            readLedger.recordMissedExpert()
            slab.slots[victim].fresh = false
            if slab.slots[victim].fences.isEmpty {
                writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: Int16(victim))
            }
            condition.broadcast()
            return victim
        }
    }

    struct ReadSpan {
        let queued: UInt64
        let started: UInt64
        let ended: UInt64

        init(queued: UInt64, started: UInt64, ended: UInt64) {
            self.queued = queued
            self.started = started
            self.ended = ended
        }

        @inline(__always)
        init(demandFrom started: UInt64) {
            self.init(queued: started, started: started, ended: MonotonicClock.now())
        }
    }

    private func finishRead(
        slab: LayerSlab, slot: Int, expert: Int, length: Int?, span: ReadSpan
    ) {
        guard slab.slots[slot].expert == expert, slab.slots[slot].filling > 0 else { return }
        slab.slots[slot].filling -= 1
        if let length {
            countRead(length, span: span)
        } else {
            slab.slots[slot].failed = true
        }
        if slab.slots[slot].filling == 0 {
            if slab.slots[slot].failed {
                evict(slot, in: slab)
            } else {
                readLedger.recordMissedExpert()
                if slab.slots[slot].fences.isEmpty {
                    writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: Int16(slot))
                }
            }
        }
    }

    private func finishBundleRead(
        slab: LayerSlab, slot: Int, expert: Int, length: Int?, span: ReadSpan
    ) {
        guard slab.slots[slot].expert == expert, slab.slots[slot].filling > 0 else { return }
        slab.slots[slot].filling -= 1
        if let length {
            countBundleRead(length, span: span)
            readLedger.recordMissedExpert()
            if slab.slots[slot].filling == 0, !slab.slots[slot].failed, slab.slots[slot].fences.isEmpty {
                writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: Int16(slot))
            }
        } else {
            slab.slots[slot].failed = true
        }
        if slab.slots[slot].filling == 0, slab.slots[slot].failed {
            evict(slot, in: slab)
        }
    }

    private func countRead(_ length: Int, span: ReadSpan) {
        tileReads += 1
        phaseCounts[phase.rawValue].reads += 1
        readAccounting?.recordExpert(UInt64(length), didOverflow: false)
        readLedger.recordRead(
            bundle: false, bytes: length, queued: span.queued, started: span.started,
            ended: span.ended)
    }

    private func countBundleRead(_ length: Int, span: ReadSpan) {
        bundleReads += 1
        let tilesPerBundle = ExpertProjectionRole.allCases.count
        tileReads += tilesPerBundle
        phaseCounts[phase.rawValue].reads += tilesPerBundle
        readAccounting?.recordExpert(UInt64(length), didOverflow: false)
        readLedger.recordRead(
            bundle: true, bytes: length, queued: span.queued, started: span.started,
            ended: span.ended)
    }

    // MARK: - Leases

    /// One projection of one expert inside a slab: its packed run and its scale
    /// run, each at an offset into the slab array that holds it
    /// (``Lease/run(of:role:)``).
    public struct ExpertSlabRun {
        public let packedArray: UnsafeRawPointer
        public let packedArrayBytes: Int
        public let packedOffset: Int
        public let packedBytes: Int
        public let scaleArray: UnsafeRawPointer
        public let scaleArrayBytes: Int
        public let scaleOffset: Int
        public let scaleBytes: Int
        public let hasBiases: Bool
    }

    /// The slots one gather operand holds, and the slab arrays built on them.
    public final class Lease: @unchecked Sendable {
        private let pool: ExpertSlabPool
        private let slab: LayerSlab
        private let slots: [Int]
        /// Each expert's slot, which is its row in ``stacks``.
        public let slotOfExpert: [Int: Int32]
        private let lock = NSLock()
        private var pending: [MLXArray] = []
        private var completed = false

        fileprivate init(
            pool: ExpertSlabPool, slab: LayerSlab, slots: [Int], slotOfExpert: [Int: Int32]
        ) {
            self.pool = pool
            self.slab = slab
            self.slots = slots
            self.slotOfExpert = slotOfExpert
        }

        /// The layer's three slabs.
        public var stacks: ExpertLayerStacks { slab.stacks }

        /// Where `expert`'s `role` lies in the slab, for a reader that binds
        /// the slab's memory itself instead of through ``stacks`` (the V4.1
        /// native pass); nil when this lease does not hold the expert. The
        /// bytes stay put until the lease completes.
        public func run(of expert: Int, role: ExpertProjectionRole) -> ExpertSlabRun? {
            guard let slot = slotOfExpert[expert].map(Int.init), slot >= 0, slot < slab.width,
                let projection = slab.projections[role]
            else { return nil }
            let spec = projection.spec
            return ExpertSlabRun(
                packedArray: UnsafeRawPointer(projection.packedBase),
                packedArrayBytes: slab.width * spec.packedBytes,
                packedOffset: slot * spec.packedBytes, packedBytes: spec.packedBytes,
                scaleArray: UnsafeRawPointer(projection.scaleBase),
                scaleArrayBytes: slab.width * spec.scaleBytes,
                scaleOffset: slot * spec.scaleBytes, scaleBytes: spec.scaleBytes,
                hasBiases: spec.hasBiases)
        }

        /// A value made once and kept with the slab for the slab's life: a
        /// reader's view of its memory (a Metal buffer over it) that must not
        /// outlive the memory and need not be made again.
        public func attachment(_ key: String, make: () -> AnyObject?) -> AnyObject? {
            slab.attachmentLock.lock()
            defer { slab.attachmentLock.unlock() }
            if let made = slab.attachments[key] { return made }
            let made = make()
            if let made { slab.attachments[key] = made }
            return made
        }

        /// Arrays that read these slots lazily: they are evaluated before the
        /// slots can be reused.
        public func fence(_ arrays: [MLXArray]) {
            lock.lock()
            if !completed { pending += arrays }
            lock.unlock()
        }

        /// Evaluates `arrays` and removes them from this lease's pending fences
        /// so long multi-chunk gathers keep bounded retention without releasing
        /// the lease early.
        public func completeFences(_ arrays: [MLXArray]) {
            guard !arrays.isEmpty else { return }
            let started = MonotonicClock.now()
            MLX.eval(arrays)
            pool.phaseAccounting?.recordGPUWait(nanoseconds: MonotonicClock.now() &- started)
            let done = Set(arrays.map { ObjectIdentifier($0) })
            lock.lock()
            pending.removeAll { done.contains(ObjectIdentifier($0)) }
            lock.unlock()
        }

        /// Evaluate what was fenced and give the slots back.
        public func complete() {
            lock.lock()
            guard !completed else {
                lock.unlock()
                return
            }
            completed = true
            let toEval = pending
            pending = []
            lock.unlock()
            if !toEval.isEmpty { MLX.eval(toEval) }
            pool.release(slots, in: slab, fences: [])
        }

        deinit {
            lock.lock()
            guard !completed else {
                lock.unlock()
                return
            }
            completed = true
            let remaining = pending
            pending = []
            lock.unlock()
            pool.release(slots, in: slab, fences: remaining)
        }
    }

    // MARK: - Full-bank resident mode (direct-mapped `width == expertCount`)

    /// Contiguous direct-mapped backing description of one projection across
    /// every expert `0..<expertCount` in a full-bank resident layer slab.
    public struct FullBankProjectionDescriptor {
        public let packedArray: UnsafeRawPointer
        public let packedArrayBytes: Int
        public let packedSlotStride: Int
        public let scaleArray: UnsafeRawPointer
        public let scaleArrayBytes: Int
        public let scaleSlotStride: Int
        public let expertCount: Int
        public let rows: Int
        public let columns: Int
        public let hasBiases: Bool
    }

    /// Pin over a full-bank direct-mapped layer slab (`slot == expert` for all
    /// `0..<expertCount`). Keeps the slab and its backing memory alive and
    /// blocks `resize` until ``complete()`` or `deinit`.
    public final class FullBankLease: @unchecked Sendable {
        private let pool: ExpertSlabPool
        private let slab: LayerSlab
        public let layer: Int
        public let expertCount: Int
        private let lock = NSLock()
        private var completed = false

        fileprivate init(pool: ExpertSlabPool, slab: LayerSlab) {
            self.pool = pool
            self.slab = slab
            self.layer = slab.layer
            self.expertCount = slab.expertCount
        }

        public func descriptor(for role: ExpertProjectionRole) -> FullBankProjectionDescriptor? {
            guard slab.isDirectMapped, let projection = slab.projections[role] else { return nil }
            let spec = projection.spec
            return FullBankProjectionDescriptor(
                packedArray: UnsafeRawPointer(projection.packedBase),
                packedArrayBytes: slab.width * spec.packedBytes,
                packedSlotStride: spec.packedBytes,
                scaleArray: UnsafeRawPointer(projection.scaleBase),
                scaleArrayBytes: slab.width * spec.scaleBytes,
                scaleSlotStride: spec.scaleBytes,
                expertCount: slab.expertCount,
                rows: spec.geometry.rows,
                columns: spec.geometry.cols,
                hasBiases: spec.hasBiases)
        }

        public func attachment(_ key: String, make: () -> AnyObject?) -> AnyObject? {
            slab.attachmentLock.lock()
            defer { slab.attachmentLock.unlock() }
            if let made = slab.attachments[key] { return made }
            let made = make()
            if let made { slab.attachments[key] = made }
            return made
        }

        public func complete() {
            lock.lock()
            guard !completed else {
                lock.unlock()
                return
            }
            completed = true
            lock.unlock()
            pool.releaseFullBank(slab)
        }

        deinit { complete() }
    }

    /// Whether `layer` is configured at full-bank width (`width == expertCount`)
    /// so every expert `0..<expertCount` can reside simultaneously at direct-mapped
    /// slot `slot == expert` with zero eviction.
    public func isFullBankResident(layer: Int) -> Bool {
        guard allowsDirectMappedFullBank else { return false }
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown, let layout = layers[layer], layout.expertCount > 0 else {
            return false
        }
        guard width == layout.expertCount else { return false }
        if let slab = slabs[layer] {
            return slab.width == layout.expertCount && slab.isDirectMapped
        }
        return true
    }

    /// Whether every layer in this pool is configured at full-bank width
    /// (`width == expertCount`). Immediately returns `false` if `resize(width:)`
    /// shrinks `width` below any layer's `expertCount`.
    public var isFullBankResident: Bool {
        guard allowsDirectMappedFullBank else { return false }
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown, !layers.isEmpty else { return false }
        return layers.values.allSatisfy { layout in
            guard layout.expertCount > 0, width == layout.expertCount else { return false }
            if let slab = slabs[layout.layer] {
                return slab.width == layout.expertCount && slab.isDirectMapped
            }
            return true
        }
    }

    /// Ensures every expert `0..<expertCount` of `layer` is populated at its
    /// direct-mapped slot `slot == expert` and returns a ``FullBankLease`` that
    /// pins the slab until ``FullBankLease/complete()``. Returns `nil` without
    /// allocating anything when `width < expertCount` or the pool is shut down.
    public func acquireFullBank(layer: Int) throws -> FullBankLease? {
        guard allowsDirectMappedFullBank else { return nil }
        condition.lock()
        guard !shuttingDown, let layerLayout = layers[layer] else {
            condition.unlock()
            return nil
        }
        let expertCount = layerLayout.expertCount
        guard expertCount > 0, width == expertCount else {
            condition.unlock()
            return nil
        }
        if let existing = slabs[layer],
            existing.width == expertCount,
            existing.isDirectMapped,
            existing.fullBankPopulated
        {
            existing.fullBankLeases += 1
            condition.unlock()
            return FullBankLease(pool: self, slab: existing)
        }
        condition.unlock()

        let slab = try slabFor(layer)
        while true {
            condition.lock()
            guard !shuttingDown,
                width == expertCount,
                slabs[layer] === slab,
                slab.width == expertCount,
                slab.isDirectMapped
            else {
                condition.unlock()
                return nil
            }
            let missing = (0..<expertCount).filter { slab.slotOfExpert[$0] == nil }
            if !missing.isEmpty {
                condition.unlock()
                try prefetch(layer: layer, experts: missing)
                condition.lock()
                while !shuttingDown, slabs[layer] === slab,
                    slab.slots.contains(where: { $0.filling > 0 })
                {
                    condition.wait()
                }
                guard !shuttingDown, width == expertCount, slabs[layer] === slab else {
                    condition.unlock()
                    return nil
                }
                let stillMissing = (0..<expertCount).filter { slab.slotOfExpert[$0] == nil }
                if !stillMissing.isEmpty {
                    do {
                        for expert in stillMissing {
                            let slot = try leaseOne(
                                expert, in: slab, alreadyLeased: [], wanted: [expert])
                            slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1)
                        }
                    } catch {
                        condition.broadcast()
                        condition.unlock()
                        throw error
                    }
                    condition.broadcast()
                }
                condition.unlock()
                continue
            }
            if slab.slots.contains(where: { $0.filling > 0 }) {
                condition.wait()
                condition.unlock()
                continue
            }
            let pending = slab.slots.flatMap(\.fences)
            if !pending.isEmpty {
                complete(pending, in: slab)
                condition.unlock()
                continue
            }
            var verified = true
            for expert in 0..<expertCount {
                guard slab.slotOfExpert[expert] == expert,
                    slab.slots[expert].expert == expert,
                    slab.slots[expert].filling == 0,
                    slab.slots[expert].fences.isEmpty
                else {
                    verified = false
                    break
                }
                slab.slots[expert].fresh = false
            }
            guard verified else {
                condition.unlock()
                continue
            }
            slab.fullBankPopulated = true
            slab.fullBankLeases += 1
            condition.unlock()
            return FullBankLease(pool: self, slab: slab)
        }
    }

    /// Records `expertsPerToken` resident hits served via a full-bank GPU-indirect
    /// dispatch where every routed expert is guaranteed resident in the slab.
    public func recordFullBankHits(expertsPerToken: Int) {
        guard expertsPerToken > 0 else { return }
        let tiles = expertsPerToken * ExpertProjectionRole.allCases.count
        condition.lock()
        tileHits += tiles
        phaseCounts[phase.rawValue].hits += tiles
        condition.unlock()
    }

    fileprivate func releaseFullBank(_ slab: LayerSlab) {
        condition.lock()
        slab.fullBankLeases = max(0, slab.fullBankLeases - 1)
        condition.broadcast()
        condition.unlock()
    }

    fileprivate func release(_ slots: [Int], in slab: LayerSlab, fences: [MLXArray]) {
        condition.lock()
        if !fences.isEmpty {
            slab.fullBankPopulated = false
        }
        for slot in slots where slab.slots.indices.contains(slot) {
            slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1)
            slab.slots[slot].fences += fences
            if !fences.isEmpty, let expert = slab.slots[slot].expert, slab.slotOfExpert[expert] == slot {
                writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: -1)
            }
        }
        condition.broadcast()
        condition.unlock()
    }

    private func complete(_ arrays: [MLXArray], in slab: LayerSlab) {
        condition.unlock()
        let started = MonotonicClock.now()
        MLX.eval(arrays)
        phaseAccounting?.recordGPUWait(nanoseconds: MonotonicClock.now() &- started)
        staleFencesHook?()
        condition.lock()
        fenceCompletions += 1
        let done = Set(arrays.map { ObjectIdentifier($0) })
        for slot in slab.slots.indices {
            let hadFences = !slab.slots[slot].fences.isEmpty
            slab.slots[slot].fences.removeAll { done.contains(ObjectIdentifier($0)) }
            if hadFences, slab.slots[slot].fences.isEmpty,
                slab.slots[slot].filling == 0, !slab.slots[slot].failed,
                let expert = slab.slots[slot].expert, slab.slotOfExpert[expert] == slot
            {
                writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: Int16(slot))
            }
        }
    }

    // MARK: - Slots

    private func claimDirectSlot(_ expert: Int, in slab: LayerSlab) -> Int? {
        guard slab.slots.indices.contains(expert) else { return nil }
        while true {
            guard !shuttingDown else { return nil }
            if slab.slotOfExpert[expert] != nil { return nil }
            let slot = slab.slots[expert]
            guard slot.leases == 0, slot.filling == 0 else { return nil }
            let pending = slot.fences
            if pending.isEmpty { return expert }
            complete(pending, in: slab)
        }
    }

    private func claimVictim(in slab: LayerSlab, excluding pinned: Set<Int>) -> Int? {
        while true {
            var best: Int?
            for index in slab.slots.indices {
                let slot = slab.slots[index]
                guard !pinned.contains(index), slot.leases == 0, slot.filling == 0 else {
                    continue
                }
                guard let current = best else {
                    best = index
                    continue
                }
                let incumbent = slab.slots[current]
                let slotTier = slot.expert == nil ? 0 : (slot.protected ? 2 : 1)
                let incumbentTier = incumbent.expert == nil ? 0 : (incumbent.protected ? 2 : 1)
                if (slotTier, slot.stamp) < (incumbentTier, incumbent.stamp) {
                    best = index
                }
            }
            guard let victim = best else { return nil }
            let pending = slab.slots[victim].fences
            if pending.isEmpty { return victim }
            complete(pending, in: slab)
        }
    }

    private func promote(_ slot: Int, in slab: LayerSlab) {
        let cap = Self.protectedCapacity(
            width: slab.width, minimumWidth: minimumWidth, policy: cachePolicy)
        guard cap > 0, !slab.slots[slot].protected else { return }
        slab.slots[slot].protected = true
        var protectedCount = 0
        var oldestProtected: Int?
        for index in slab.slots.indices where slab.slots[index].protected {
            protectedCount += 1
            if index == slot { continue }
            if let current = oldestProtected {
                if slab.slots[index].stamp < slab.slots[current].stamp {
                    oldestProtected = index
                }
            } else {
                oldestProtected = index
            }
        }
        if protectedCount > cap, let demoted = oldestProtected {
            slab.slots[demoted].protected = false
            clock &+= 1
            slab.slots[demoted].stamp = clock
        }
    }

    private func assign(_ slot: Int, to expert: Int, in slab: LayerSlab) {
        if let previous = slab.slots[slot].expert {
            if !slab.slots[slot].failed {
                victimCache?.recordEviction(layer: slab.layer, expert: previous)
            }
            slab.slotOfExpert[previous] = nil
            writeGPUSlotLocked(layer: slab.layer, expert: previous, slot: -1)
            tileEvictions += ExpertProjectionRole.allCases.count
        }
        slab.slots[slot].expert = expert
        slab.slots[slot].failed = false
        slab.slots[slot].fresh = true
        slab.slots[slot].protected = false
        slab.slotOfExpert[expert] = slot
        writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: -1)
        clock &+= 1
        slab.slots[slot].stamp = clock
    }

    private func evict(_ slot: Int, in slab: LayerSlab) {
        slab.fullBankPopulated = false
        if let expert = slab.slots[slot].expert, slab.slotOfExpert[expert] == slot {
            slab.slotOfExpert[expert] = nil
            writeGPUSlotLocked(layer: slab.layer, expert: expert, slot: -1)
        }
        slab.slots[slot].expert = nil
        slab.slots[slot].failed = false
        slab.slots[slot].fresh = false
        slab.slots[slot].protected = false
    }

    private func slabFor(_ layer: Int, lockImmediately: Bool = true) throws -> LayerSlab {
        condition.lock()
        if let existing = slabs[layer] {
            condition.unlock()
            return existing
        }
        let closed = shuttingDown
        let currentWidth = width
        condition.unlock()
        guard !closed else {
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        guard let layerLayout = layers[layer] else {
            throw ExpertCacheError.operatorInput("layer \(layer) has no routed experts")
        }
        let made = try LayerSlab(
            layer: layer, width: currentWidth, expertCount: layerLayout.expertCount,
            allowsDirectMapped: allowsDirectMappedFullBank,
            projections: layerLayout.projections, backing: slotBacking)
        if lockImmediately { lockIfAsked(made) }
        condition.lock()
        if let existing = slabs[layer] {
            condition.unlock()
            made.unlockAll()
            return existing
        }
        slabs[layer] = made
        condition.unlock()
        return made
    }

    // MARK: - Keeping slabs in memory (Layer 1 MemoryLock)

    @discardableResult
    public func setLocksSlabs(
        _ locks: Bool, calls: MemoryLockCalls = .system, alongsideLockedBytes: Int = 0
    ) throws -> MemoryLockOutcome? {
        condition.lock()
        locksSlabs = locks
        lockCalls = calls
        self.alongsideLockedBytes = alongsideLockedBytes
        if !locks {
            lockError = nil
            lockLimit = nil
        }
        let current = Array(slabs.values) + [staging].compactMap { $0 }
        condition.unlock()
        guard locks else {
            for slab in current { slab.unlockAll() }
            return nil
        }
        for layer in layers.keys.sorted() where layer < eagerLockLayerCount {
            _ = try slabFor(layer, lockImmediately: false)
        }
        condition.lock()
        let regions = slabs.keys.sorted().flatMap { slabs[$0]!.regions } + (staging?.regions ?? [])
        condition.unlock()
        let outcome = MemoryLock.lock(
            regions, calls: calls, alreadyLockedBytes: alongsideLockedBytes)
        condition.lock()
        if lockError == nil { lockError = outcome.error }
        lockLimit = outcome.memlockLimitBytes
        condition.unlock()
        return lockOutcome
    }

    public var lockOutcome: MemoryLockOutcome? {
        condition.lock()
        defer { condition.unlock() }
        guard locksSlabs else { return nil }
        let regions = slabs.keys.sorted().flatMap { slabs[$0]!.regions } + (staging?.regions ?? [])
        return MemoryLock.state(of: regions, error: lockError, memlockLimitBytes: lockLimit)
    }

    private func lockIfAsked(_ slab: LayerSlab) {
        condition.lock()
        let asked = locksSlabs
        let calls = lockCalls
        let alongside = alongsideLockedBytes
        let held = (Array(slabs.values) + [staging].compactMap { $0 }).reduce(0) { total, other in
            other === slab
                ? total : total + other.regions.filter(\.isLocked).reduce(0) { $0 + $1.byteCount }
        }
        condition.unlock()
        guard asked else { return }
        let outcome = MemoryLock.lock(
            slab.regions, calls: calls, alreadyLockedBytes: alongside + held)
        condition.lock()
        if lockError == nil { lockError = outcome.error }
        lockLimit = outcome.memlockLimitBytes
        condition.unlock()
    }

    // MARK: - Resizing and lifecycle

    public func resize(width newWidth: Int) throws {
        guard newWidth >= minimumWidth, newWidth <= maximumWidth else {
            throw ExpertCacheError.configuration(
                "a held expert pool is \(minimumWidth) to \(maximumWidth) experts a layer; got "
                    + "\(newWidth)")
        }
        condition.lock()
        guard !shuttingDown else {
            condition.unlock()
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        for slab in slabs.values {
            if slab.fullBankLeases > 0 || slab.gpuBatchPins > 0 || slab.slots.contains(where: { $0.leases > 0 }) {
                condition.unlock()
                throw ExpertCacheError.configuration(
                    "cannot resize the held expert pool while a gather lease is outstanding")
            }
        }
        while slabs.values.contains(where: { $0.slots.contains(where: { $0.filling > 0 }) })
            || staged.contains(where: { $0.filling > 0 || $0.target != nil })
        {
            guard !shuttingDown else {
                condition.unlock()
                throw ExpertCacheError.configuration("the held expert pool has been shut down")
            }
            if slabs.values.contains(where: {
                $0.fullBankLeases > 0 || $0.gpuBatchPins > 0 || $0.slots.contains(where: { $0.leases > 0 })
            }) {
                condition.unlock()
                throw ExpertCacheError.configuration(
                    "cannot resize the held expert pool while a gather lease is outstanding")
            }
            condition.wait()
        }
        guessedLayers.removeAll()
        let existingLayers = slabs.keys.sorted()
        let allMatch = slabs.values.allSatisfy { $0.width == newWidth }
        if allMatch {
            self.width = newWidth
            condition.unlock()
            return
        }
        condition.unlock()

        for layer in existingLayers {
            try autoreleasepool {
                try resizeLayer(layer, to: newWidth)
            }
            MLX.Memory.clearCache()
        }
        condition.lock()
        self.width = newWidth
        condition.unlock()
    }

    private func resizeLayer(_ layer: Int, to newWidth: Int) throws {
        condition.lock()
        guard !shuttingDown else {
            condition.unlock()
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        guard let oldSlab = slabs[layer] else {
            condition.unlock()
            return
        }
        guard oldSlab.width != newWidth else {
            condition.unlock()
            return
        }
        if oldSlab.fullBankLeases > 0 || oldSlab.gpuBatchPins > 0 || oldSlab.slots.contains(where: { $0.leases > 0 }) {
            condition.unlock()
            throw ExpertCacheError.configuration(
                "cannot resize layer \(layer)'s held pool while a gather lease is outstanding")
        }
        while oldSlab.slots.contains(where: { $0.filling > 0 }) {
            guard !shuttingDown else {
                condition.unlock()
                throw ExpertCacheError.configuration("the held expert pool has been shut down")
            }
            condition.wait()
        }
        let pending = oldSlab.slots.flatMap(\.fences)
        if !pending.isEmpty {
            complete(pending, in: oldSlab)
        }
        if oldSlab.fullBankLeases > 0 || oldSlab.gpuBatchPins > 0 || oldSlab.slots.contains(where: { $0.leases > 0 }) {
            condition.unlock()
            throw ExpertCacheError.configuration(
                "cannot resize layer \(layer)'s held pool while a gather lease is outstanding")
        }
        guard let layerLayout = layers[layer] else {
            condition.unlock()
            throw ExpertCacheError.operatorInput("layer \(layer) has no routed experts")
        }
        let newProtectedCap = Self.protectedCapacity(
            width: newWidth, minimumWidth: minimumWidth, policy: cachePolicy)
        let ranked = oldSlab.slots.enumerated()
            .filter { $0.element.expert != nil && !$0.element.failed && $0.element.filling == 0 }
            .sorted {
                let lhs = ($0.element.protected ? 1 : 0, $0.element.stamp)
                let rhs = ($1.element.protected ? 1 : 0, $1.element.stamp)
                return lhs > rhs
            }
        let keepCount = Swift.min(oldSlab.width, newWidth)
        let kept = ranked
            .prefix(keepCount)
            .map {
                (
                    oldIndex: $0.offset, expert: $0.element.expert!,
                    stamp: $0.element.stamp, fresh: $0.element.fresh,
                    protected: $0.element.protected
                )
            }
        if let victimCache, ranked.count > keepCount {
            for dropped in ranked.dropFirst(keepCount).reversed() {
                if let expert = dropped.element.expert {
                    victimCache.recordEviction(layer: layer, expert: expert)
                }
            }
        }
        let hadMLXViews = oldSlab.hasMLXViews
        condition.unlock()

        let newSlab = try LayerSlab(
            layer: layer, width: newWidth, expertCount: layerLayout.expertCount,
            allowsDirectMapped: allowsDirectMappedFullBank,
            projections: layerLayout.projections, backing: slotBacking)
        if !hadMLXViews {
            newSlab.releaseMLXViews()
        }
        lockIfAsked(newSlab)
        var protectedKept = 0
        for (seqIndex, item) in kept.enumerated() {
            let newIndex = newSlab.isDirectMapped ? item.expert : seqIndex
            for role in ExpertProjectionRole.allCases {
                let src = oldSlab.destination(slot: item.oldIndex, role)
                let dst = newSlab.destination(slot: newIndex, role)
                dst.packed.copyMemory(from: UnsafeRawBufferPointer(src.packed))
                dst.scales.copyMemory(from: UnsafeRawBufferPointer(src.scales))
                if let dstB = dst.biases, let srcB = src.biases {
                    dstB.copyMemory(from: UnsafeRawBufferPointer(srcB))
                }
            }
            newSlab.slots[newIndex].expert = item.expert
            newSlab.slots[newIndex].stamp = item.stamp
            newSlab.slots[newIndex].fresh = item.fresh
            if item.protected, protectedKept < newProtectedCap {
                newSlab.slots[newIndex].protected = true
                protectedKept += 1
            } else {
                newSlab.slots[newIndex].protected = false
            }
            newSlab.slotOfExpert[item.expert] = newIndex
        }
        condition.lock()
        slabs[layer] = newSlab
        slabGeneration &+= 1
        syncLayerGPUSlotTableLocked(layer: layer, slab: newSlab)
        condition.unlock()
        oldSlab.unlockAll()
    }

    /// Releases MLX `MLXArray` wrappers for every allocated layer slab while
    /// keeping the underlying anonymous ``LockableRegion`` memory and all
    /// resident expert bytes intact for native Metal decode.
    ///
    /// Called immediately after an MLX prefill before switching to the native
    /// Metal chain so MLX's adopted slab `MTLBuffer`s are destroyed instead of
    /// competing with the native chain's `bytesNoCopy` wrappers inside
    /// `MTLDevice.recommendedMaxWorkingSetSize` on the first decode passes.
    /// Any subsequent MLX gather (fallback or next-turn prefill) lazily
    /// re-adopts the exact same backing pointers with zero copy.
    @discardableResult
    public func releaseMLXViews() -> Int {
        condition.lock()
        let activeSlabs = Array(slabs.values)
        let stagingSlab = staging
        condition.unlock()
        var released = 0
        for slab in activeSlabs {
            if slab.releaseMLXViews() { released += 1 }
        }
        _ = stagingSlab?.releaseMLXViews()
        return released
    }

    /// Every layer slab's current resident `MLXArray` view status (for tests).
    internal var retainedMLXViewCount: Int {
        condition.lock()
        let activeSlabs = Array(slabs.values)
        condition.unlock()
        return activeSlabs.filter(\.hasMLXViews).count
    }

    public func shutdown() {
        condition.lock()
        shuttingDown = true
        slabGeneration &+= 1
        clearGPUSlotTableLocked()
        gpuSlotTableBuffer = nil
        gpuSlotTablePtr = nil
        gpuSlotTableLayerCount = 0
        gpuSlotTableExpertStride = 0
        let dropped = Array(slabs.values) + [staging].compactMap { $0 }
        slabs.removeAll(keepingCapacity: false)
        staging = nil
        stagingProjections = nil
        stagingEligibleLayers = nil
        staged = []
        stagedSlotOf = [:]
        locksSlabs = false
        lockError = nil
        lockLimit = nil
        condition.broadcast()
        condition.unlock()
        for slab in dropped { slab.unlockAll() }
        descriptorLock.lock()
        descriptorsClosed = true
        for descriptor in descriptors.values { _ = Darwin.close(descriptor) }
        descriptors.removeAll()
        for descriptor in cachedDescriptors.values { _ = Darwin.close(descriptor) }
        cachedDescriptors.removeAll()
        descriptorLock.unlock()
    }

    public func slabStacks(layer: Int) throws -> ExpertLayerStacks {
        try slabFor(layer).stacks
    }

    /// Returns the layer index registered for `unitID` (e.g. `"mtp00"`), or
    /// `nil` when the pool has no layout for that unit.
    public func layerIndex(forUnit unitID: String) -> Int? {
        layers.values.first(where: { $0.unitID == unitID })?.layer
    }

    /// Orders the recency stamps and SLRU protected flags of `layer`'s slab
    /// from a completed prefill pass's expert ranking without reading storage,
    /// allocating memory, or modifying read/hit/eviction counters.
    ///
    /// - Parameters:
    ///   - layer: layer index in the pool.
    ///   - rankedExperts: experts ordered from hottest (most frequently routed /
    ///     most recent in prefill) to coldest.
    ///   - multiHitCount: leading count of `rankedExperts` routed by at least
    ///     two tokens during prefill and thus eligible for SLRU protected
    ///     promotion (capped at ``protectedCapacity(width:minimumWidth:policy:)``).
    public func seedPrefillResidency(
        layer: Int, rankedExperts: [Int], multiHitCount: Int
    ) {
        guard !rankedExperts.isEmpty else { return }
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown, let slab = slabs[layer] else { return }
        for expert in rankedExperts.reversed() {
            guard let slot = slab.slotOfExpert[expert],
                slab.slots[slot].filling == 0, !slab.slots[slot].failed
            else { continue }
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
        let cap = Self.protectedCapacity(
            width: slab.width, minimumWidth: minimumWidth, policy: cachePolicy)
        guard cap > 0, multiHitCount > 0 else { return }
        let promoteCount = Swift.min(cap, Swift.min(multiHitCount, rankedExperts.count))
        for expert in rankedExperts.prefix(promoteCount).reversed() {
            guard let slot = slab.slotOfExpert[expert],
                slab.slots[slot].filling == 0, !slab.slots[slot].failed
            else { continue }
            promote(slot, in: slab)
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
    }

    // MARK: - GPU slot table mirror & hit-chain batch pins

    /// Minimum byte length required for a shared `MTLBuffer` mirroring
    /// `[layerCount][expertCount]` `Int16` slab slot indices.
    public static func gpuSlotTableByteCount(layerCount: Int, expertCount: Int) -> Int {
        Swift.max(16, Swift.max(0, layerCount) * Swift.max(0, expertCount) * MemoryLayout<Int16>.stride)
    }

    /// Attaches a shared `MTLBuffer` to mirror `[layerCount][expertCount]`
    /// `Int16` expert-to-slot indices coherently on every slab install,
    /// eviction, fence transition, resize, and shutdown.
    ///
    /// An entry holds `Int16(slot) >= 0` if and only if the expert is fully
    /// resident (`filling == 0`, `!failed`, and `fences.isEmpty`); otherwise `-1`.
    public func attachGPUSlotTable(_ buffer: MTLBuffer, layerCount: Int, expertCount: Int) throws {
        let required = Self.gpuSlotTableByteCount(layerCount: layerCount, expertCount: expertCount)
        guard layerCount > 0, expertCount > 0, maximumWidth <= Int(Int16.max), buffer.length >= required else {
            throw ExpertCacheError.configuration(
                "GPU slot table requires at least \(required) B for \(layerCount)x\(expertCount) Int16s "
                    + "(width <= \(Int16.max)); got \(buffer.length) B, maxWidth \(maximumWidth)")
        }
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown else {
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        gpuSlotTableBuffer = buffer
        gpuSlotTablePtr = buffer.contents().bindMemory(to: Int16.self, capacity: layerCount * expertCount)
        gpuSlotTableLayerCount = layerCount
        gpuSlotTableExpertStride = expertCount
        clearGPUSlotTableLocked()
        for (layer, slab) in slabs where layer >= 0 && layer < layerCount {
            syncLayerGPUSlotTableLocked(layer: layer, slab: slab)
        }
    }

    /// Allocates and attaches a shared `MTLBuffer` mirroring this pool's
    /// `[layerCount][expertCount]` `Int16` expert-to-slot table.
    public func makeGPUSlotTable(
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        layerCount: Int? = nil,
        expertCount: Int? = nil,
        options: MTLResourceOptions = .storageModeShared
    ) throws -> MTLBuffer {
        guard let device else {
            throw ExpertCacheError.configuration("GPU slot table requires a Metal device")
        }
        let resolvedLayers = layerCount ?? (layers.keys.max().map { $0 + 1 } ?? 0)
        let resolvedExperts = expertCount ?? (layers.values.map(\.expertCount).max() ?? 0)
        let bytes = Self.gpuSlotTableByteCount(layerCount: resolvedLayers, expertCount: resolvedExperts)
        guard let buffer = device.makeBuffer(length: bytes, options: options) else {
            throw ExpertCacheError.configuration("failed to allocate \(bytes) B GPU slot table")
        }
        try attachGPUSlotTable(buffer, layerCount: resolvedLayers, expertCount: resolvedExperts)
        return buffer
    }

    /// Detaches any attached GPU slot table without altering pool residency.
    public func detachGPUSlotTable() {
        condition.lock()
        gpuSlotTableBuffer = nil
        gpuSlotTablePtr = nil
        gpuSlotTableLayerCount = 0
        gpuSlotTableExpertStride = 0
        condition.unlock()
    }

    /// Returns the currently attached GPU slot table buffer, if any.
    public var attachedGPUSlotTable: MTLBuffer? {
        condition.lock()
        defer { condition.unlock() }
        return gpuSlotTableBuffer
    }

    @inline(__always)
    private func writeGPUSlotLocked(layer: Int, expert: Int, slot: Int16) {
        guard let ptr = gpuSlotTablePtr,
            layer >= 0, layer < gpuSlotTableLayerCount,
            expert >= 0, expert < gpuSlotTableExpertStride
        else { return }
        ptr[layer * gpuSlotTableExpertStride + expert] = slot
    }

    private func clearGPUSlotTableLocked() {
        guard let ptr = gpuSlotTablePtr else { return }
        let count = gpuSlotTableLayerCount * gpuSlotTableExpertStride
        for i in 0..<count { ptr[i] = -1 }
    }

    private func syncLayerGPUSlotTableLocked(layer: Int, slab: LayerSlab) {
        guard let ptr = gpuSlotTablePtr, layer >= 0, layer < gpuSlotTableLayerCount else { return }
        let base = layer * gpuSlotTableExpertStride
        for e in 0..<gpuSlotTableExpertStride { ptr[base + e] = -1 }
        for (expert, slot) in slab.slotOfExpert where expert >= 0 && expert < gpuSlotTableExpertStride {
            let state = slab.slots[slot]
            if state.filling == 0, !state.failed, state.fences.isEmpty {
                ptr[base + expert] = Int16(slot)
            }
        }
    }

    /// Pins a range of layer slabs while a GPU hit-chain command buffer reads
    /// their resident slots, preventing `resize` until ``complete(recordingHits:)``
    /// or ``releaseWithoutHits()`` / `deinit`.
    public final class GPUBatchPin: @unchecked Sendable {
        private let pool: ExpertSlabPool
        private let slabs: [LayerSlab]
        private let lock = NSLock()
        private var released = false

        fileprivate init(pool: ExpertSlabPool, slabs: [LayerSlab]) {
            self.pool = pool
            self.slabs = slabs
        }

        /// Releases the slab pins and replays exact per-layer SLRU/LRU recency,
        /// promotion, and hit accounting for each 100%-hit layer completed in
        /// the batch, in exact layer order.
        public func complete(recordingHits completedLayers: [(layer: Int, experts: [Int])]) {
            let shouldRun: Bool = lock.withLock {
                guard !released else { return false }
                released = true
                return true
            }
            guard shouldRun else { return }
            pool.finishGPUBatch(slabs: slabs, completedHits: completedLayers)
        }

        /// Releases the slab pins without recording any hit telemetry (e.g. on
        /// command-buffer failure before completion).
        public func releaseWithoutHits() {
            complete(recordingHits: [])
        }

        deinit { releaseWithoutHits() }
    }

    /// Pins all allocated slabs in `layerRange` for one GPU hit-chain command
    /// buffer. Returns `nil` if the pool is shut down, has no attached GPU slot
    /// table, or any layer in `layerRange` has not yet allocated its slab.
    public func beginGPUBatch(layers layerRange: Range<Int>) -> GPUBatchPin? {
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown, gpuSlotTablePtr != nil, !layerRange.isEmpty else { return nil }
        var pinned = [LayerSlab]()
        pinned.reserveCapacity(layerRange.count)
        for layer in layerRange {
            guard layer >= 0, layer < gpuSlotTableLayerCount, let slab = slabs[layer] else {
                return nil
            }
            pinned.append(slab)
        }
        for slab in pinned { slab.gpuBatchPins += 1 }
        return GPUBatchPin(pool: self, slabs: pinned)
    }

    private func finishGPUBatch(
        slabs pinned: [LayerSlab], completedHits: [(layer: Int, experts: [Int])]
    ) {
        let tiles = ExpertProjectionRole.allCases.count
        condition.lock()
        for slab in pinned {
            slab.gpuBatchPins = max(0, slab.gpuBatchPins - 1)
        }
        if !shuttingDown {
            for (layer, experts) in completedHits {
                guard let slab = slabs[layer], !experts.isEmpty else { continue }
                let distinct = Array(Set(experts)).sorted()
                // Pass 1: exact match to `prefetch(layer:experts:)` hit stamp bumps
                // so already-protected experts in `distinct` refresh before any
                // probationary expert in `distinct` promotes in pass 2.
                for expert in distinct {
                    guard let slot = slab.slotOfExpert[expert] else { continue }
                    clock &+= 1
                    slab.slots[slot].stamp = clock
                }
                if guessedLayers.remove(layer) != nil {
                    releaseStaged(layer: layer)
                }
                // Pass 2: exact match to `leaseFilled(_:in:)` + `release`.
                for expert in distinct {
                    guard let slot = slab.slotOfExpert[expert] else { continue }
                    if slab.slots[slot].fresh {
                        slab.slots[slot].fresh = false
                    } else {
                        tileHits += tiles
                        phaseCounts[phase.rawValue].hits += tiles
                        promote(slot, in: slab)
                    }
                    clock &+= 1
                    slab.slots[slot].stamp = clock
                }
            }
        }
        condition.broadcast()
        condition.unlock()
    }

    // MARK: - Test seams

    public func slot(layer: Int, expert: Int) -> Int? {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer], let slot = slab.slotOfExpert[expert],
            slab.slots[slot].filling == 0
        else { return nil }
        return slot
    }

    public func heldExperts(layer: Int) -> Set<Int> {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer] else { return [] }
        return Set(slab.slots.compactMap { $0.filling == 0 ? $0.expert : nil })
    }

    public func isProtected(layer: Int, expert: Int) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer], let slot = slab.slotOfExpert[expert],
            slab.slots[slot].filling == 0
        else { return false }
        return slab.slots[slot].protected
    }

    public func openDescriptorsSnapshot() -> (primary: [Int32], cached: [Int32]) {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        return (Array(descriptors.values), Array(cachedDescriptors.values))
    }

    public func ghostEntries(layer: Int) -> [Int] {
        victimCache?.ghostEntries(layer: layer) ?? []
    }

    /// Returns the single contiguous backing region of `layer`'s slab when
    /// ``slotBacking`` is ``ExpertSlotBacking/contiguousSlot``, or `nil`.
    public func contiguousBackingRegion(layer: Int) -> LockableRegion? {
        condition.lock()
        defer { condition.unlock() }
        return slabs[layer]?.contiguousBacking
    }

    /// All backing regions of `layer`'s slab (for tests verifying deterministic release).
    internal func backingRegions(layer: Int) -> [LockableRegion] {
        condition.lock()
        defer { condition.unlock() }
        return slabs[layer]?.regions ?? []
    }

    // MARK: - Reading

    public var readHook: ((_ layer: Int, _ expert: Int) throws -> Void)?
    public var staleFencesHook: (() -> Void)?

    private func readTile(
        slab: LayerSlab, slot: Int, layer: Int, expert: Int, role: ExpertProjectionRole,
        demand: Bool, useCachedFD: Bool
    ) throws -> Int {
        try readHook?(layer, expert)
        readTimings?.beginRead()
        var length = 0
        defer { readTimings?.endRead(bytes: length, demand: demand) }
        if usesCustomFill {
            length = try fill(layer, expert, role, slab.destination(slot: slot, role))
        } else {
            length = try readFromSplitTile(
                layer: layer, expert: expert, role: role,
                destination: slab.destination(slot: slot, role),
                useCachedFD: useCachedFD)
        }
        return length
    }

    private func readBundle(
        slab: LayerSlab, slot: Int, layer: Int, expert: Int, demand: Bool,
        isGhostHit: Bool = false
    ) throws -> Int {
        try readHook?(layer, expert)
        readTimings?.beginRead()
        var length = 0
        defer { readTimings?.endRead(bytes: length, demand: demand) }
        guard let layerLayout = layers[layer],
            case .bundle(let layout, let reference) = layerLayout.source
        else {
            throw ExpertCacheError.artifact("layer \(layer) has no expert bundle")
        }
        guard (0..<layout.expertCount).contains(expert) else {
            throw ExpertCacheError.operatorInput("expert \(expert) is outside 0..<\(layout.expertCount)")
        }
        var regions = [UnsafeMutableRawBufferPointer]()
        regions.reserveCapacity(9)
        for role in ExpertProjectionRole.allCases {
            let proj = layout.projection(role.bundleSlot)
            let dst = slab.destination(slot: slot, role)
            guard dst.packed.count == proj.packedBytes,
                dst.scales.count == proj.scaleBytes,
                (dst.biases?.count ?? 0) == proj.biasBytes
            else {
                throw ExpertCacheError.artifact(
                    "layer \(layer) \(role.name): slot destination sizes do not match EXPB layout")
            }
            regions.append(dst.packed)
            regions.append(dst.scales)
            if proj.biasBytes > 0, let biases = dst.biases {
                regions.append(biases)
            }
        }
        let useCachedFD = victimCache?.routeRead(isGhostHit: isGhostHit) ?? false
        let timed = readTimings != nil
        let started = timed ? MonotonicClock.now() : 0
        let fd = try descriptor(reference, cached: useCachedFD)
        let opened = timed ? MonotonicClock.now() : 0
        try Self.readExactly(
            descriptor: fd, reference: reference, offset: layout.bundleOffset(expert),
            into: regions)
        let readDone = timed ? MonotonicClock.now() : 0
        if verifiesTileDigests {
            try ExpertBundleContainer.verifyExpertDigest(
                segments: regions.map { UnsafeRawBufferPointer($0) },
                layout: layout,
                expert: expert)
        }
        if let readTimings {
            readTimings.recordPhases(
                header: opened &- started, pread: readDone &- opened,
                digest: verifiesTileDigests ? MonotonicClock.now() &- readDone : 0)
        }
        length = layout.bundlePayloadBytes
        return length
    }

    private func descriptor(_ reference: String, cached: Bool = false) throws -> Int32 {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        guard !descriptorsClosed else {
            throw ExpertCacheError.configuration("the held expert pool has been shut down")
        }
        if cached, bypassesFileCache {
            if let open = cachedDescriptors[reference] { return open }
            let opened = try fileAccess.open(reference)
            cachedDescriptors[reference] = opened
            cachedFileOpens += 1
            return opened
        }
        if let open = descriptors[reference] { return open }
        let opened = try fileAccess.open(reference)
        if bypassesFileCache {
            if fcntl(opened, F_NOCACHE, 1) == -1 {
                let code = errno
                if code != ENOTSUP && code != EINVAL {
                    _ = Darwin.close(opened)
                    throw StorageCoreError.posix(
                        operation: "fcntl(F_NOCACHE)", path: reference, code: code)
                }
            } else {
                fileCacheBypassedDescriptors += 1
            }
        }
        descriptors[reference] = opened
        fileOpens += 1
        return opened
    }

    private func readFromSplitTile(
        layer: Int, expert: Int, role: ExpertProjectionRole,
        destination: ExpertProjectionDestination,
        useCachedFD: Bool
    ) throws -> Int {
        guard let layerLayout = layers[layer],
            case .splitTiles(let tileSources) = layerLayout.source,
            let source = tileSources[role]
        else {
            throw ExpertCacheError.artifact("layer \(layer) has no \(role.name) tiles")
        }
        let layout = source.layout
        let members = source.membersPerTile
        let linearSlot: Int
        if let map = source.expertSlotMap {
            guard let mapped = map[expert] else {
                throw ExpertCacheError.operatorInput(
                    "expert \(expert) is outside \(layerLayout.unitID)'s expert_order")
            }
            linearSlot = mapped
        } else {
            linearSlot = expert
        }
        let tileIndex = linearSlot / members
        let member = linearSlot % members
        guard (0..<layout.tileCount).contains(tileIndex) else {
            throw ExpertCacheError.operatorInput(
                "expert \(expert) maps to tile \(tileIndex) outside 0..<\(layout.tileCount)")
        }

        let g = layout.geometry
        let packedPerMember = g.packedBytes / members
        let scalePerMember = g.scaleBytes / members
        let biasPerMember = g.biasBytes / members
        guard destination.packed.count == packedPerMember,
            destination.scales.count == scalePerMember,
            (destination.biases?.count ?? 0) == biasPerMember
        else {
            throw ExpertCacheError.artifact(
                "layer \(layer) \(role.name): slot destination sizes do not match tile layout")
        }

        let timed = readTimings != nil
        let started = timed ? MonotonicClock.now() : 0
        let fd = try descriptor(source.reference, cached: useCachedFD)
        let opened = timed ? MonotonicClock.now() : 0

        let bytesRead: Int
        if members == 1 {
            var regions = [destination.packed, destination.scales]
            if biasPerMember > 0, let biases = destination.biases {
                regions.append(biases)
            }
            try Self.readExactly(
                descriptor: fd, reference: source.reference, offset: layout.tileOffset(tileIndex),
                into: regions)
            let readDone = timed ? MonotonicClock.now() : 0
            if verifiesTileDigests {
                try TileDigestCheck.verify(
                    regions: regions.map { UnsafeRawBufferPointer($0) },
                    layout: layout, tile: tileIndex)
            }
            if let readTimings {
                readTimings.recordPhases(
                    header: opened &- started, pread: readDone &- opened,
                    digest: verifiesTileDigests ? MonotonicClock.now() &- readDone : 0)
            }
            bytesRead = layout.tileStride
        } else if verifiesTileDigests {
            var tile = [UInt8](repeating: 0, count: layout.tileStride)
            try tile.withUnsafeMutableBytes { buf in
                guard let base = buf.baseAddress else { return }
                try Self.readExactly(
                    descriptor: fd, reference: source.reference,
                    offset: layout.tileOffset(tileIndex), length: layout.tileStride,
                    destination: base)
            }
            let readDone = timed ? MonotonicClock.now() : 0
            try tile.withUnsafeBytes { bytes in
                try TileDigestCheck.verify(bytes, layout: layout, tile: tileIndex)
                guard let base = bytes.baseAddress else { return }
                destination.packed.copyMemory(
                    from: UnsafeRawBufferPointer(
                        start: base + member * packedPerMember, count: packedPerMember))
                destination.scales.copyMemory(
                    from: UnsafeRawBufferPointer(
                        start: base + layout.scaleOffsetInTile + member * scalePerMember,
                        count: scalePerMember))
                if biasPerMember > 0, let biases = destination.biases,
                    let biasOffset = layout.biasOffsetInTile
                {
                    biases.copyMemory(
                        from: UnsafeRawBufferPointer(
                            start: base + biasOffset + member * biasPerMember,
                            count: biasPerMember))
                }
            }
            if let readTimings {
                readTimings.recordPhases(
                    header: opened &- started, pread: readDone &- opened,
                    digest: MonotonicClock.now() &- readDone)
            }
            bytesRead = layout.tileStride
        } else {
            let baseOffset = layout.tileOffset(tileIndex)
            if let packedBase = destination.packed.baseAddress, packedPerMember > 0 {
                try Self.readExactly(
                    descriptor: fd, reference: source.reference,
                    offset: baseOffset + UInt64(member * packedPerMember),
                    length: packedPerMember, destination: packedBase)
            }
            if let scaleBase = destination.scales.baseAddress, scalePerMember > 0 {
                try Self.readExactly(
                    descriptor: fd, reference: source.reference,
                    offset: baseOffset + UInt64(layout.scaleOffsetInTile + member * scalePerMember),
                    length: scalePerMember, destination: scaleBase)
            }
            if biasPerMember > 0, let biasBase = destination.biases?.baseAddress,
                let biasOffset = layout.biasOffsetInTile
            {
                try Self.readExactly(
                    descriptor: fd, reference: source.reference,
                    offset: baseOffset + UInt64(biasOffset + member * biasPerMember),
                    length: biasPerMember, destination: biasBase)
            }
            if let readTimings {
                readTimings.recordPhases(
                    header: opened &- started, pread: MonotonicClock.now() &- opened, digest: 0)
            }
            bytesRead = packedPerMember + scalePerMember + biasPerMember
        }
        return bytesRead
    }

    /// Reads `regions` in order from `offset` via `preadv`, resuming after
    /// short transfers; refuses errors or premature EOF.
    public static func readExactly(
        descriptor: Int32, reference: String, offset: UInt64,
        into regions: [UnsafeMutableRawBufferPointer]
    ) throws {
        guard let start = off_t(exactly: offset) else {
            throw ExpertCacheError.artifact("\(reference): an unrepresentable tile offset")
        }
        var remaining = regions.filter { $0.count > 0 }
        let total = remaining.reduce(0) { $0 + $1.count }
        var completed = 0
        while !remaining.isEmpty {
            let vectors = remaining.map { iovec(iov_base: $0.baseAddress, iov_len: $0.count) }
            let result = vectors.withUnsafeBufferPointer {
                preadv(descriptor, $0.baseAddress, Int32($0.count), start + off_t(completed))
            }
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "preadv", path: reference, code: errno)
            }
            guard result > 0 else {
                throw StorageCoreError.shortTransfer(
                    operation: "preadv", path: reference, offset: offset + UInt64(completed),
                    expected: total - completed, actual: 0)
            }
            completed += result
            var advanced = result
            while advanced > 0, let first = remaining.first {
                if advanced >= first.count {
                    advanced -= first.count
                    remaining.removeFirst()
                } else {
                    remaining[0] = UnsafeMutableRawBufferPointer(
                        start: first.baseAddress! + advanced, count: first.count - advanced)
                    advanced = 0
                }
            }
        }
    }

    /// Reads `length` contiguous bytes from `offset` into `destination` via `pread`.
    public static func readExactly(
        descriptor: Int32, reference: String, offset: UInt64, length: Int,
        destination: UnsafeMutableRawPointer
    ) throws {
        guard length >= 0, let start = off_t(exactly: offset) else {
            throw ExpertCacheError.artifact("\(reference): an unrepresentable read range")
        }
        var completed = 0
        while completed < length {
            let result = pread(
                descriptor, destination + completed, length - completed,
                start + off_t(completed))
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: reference, code: errno)
            }
            guard result > 0 else {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: reference, offset: offset + UInt64(completed),
                    expected: length - completed, actual: 0)
            }
            completed += result
        }
    }

    // MARK: - The slab

    struct Slot {
        var expert: Int?
        var filling = 0
        var failed = false
        var fresh = false
        var protected = false
        var leases = 0
        var fences: [MLXArray] = []
        var stamp: UInt64 = 0
    }

    /// Reference-counted owner of a ``LockableRegion`` shared by a ``LayerSlab``
    /// and any live zero-copy `MLXArray` view adopted from it.
    ///
    /// Uses an explicit thread-safe refcount rather than relying on Swift
    /// closure-capture `deinit`, because `mlx-swift 0.31.4`'s `MLXArray(rawPointer:)`
    /// finalizer trampoline runs the closure body without releasing the closure
    /// box. Calling ``release()`` inside each `finalizer` closure and in
    /// ``LayerSlab/deinit`` deterministically unwires and unmaps ``region``
    /// once both the slab and every adopted `MLXArray` have been released.
    private final class SlabRegionOwner: @unchecked Sendable {
        let region: LockableRegion
        private let lock = NSLock()
        private var holds: Int

        /// Starts with 1 hold for the owning ``LayerSlab``.
        init(_ region: LockableRegion) {
            self.region = region
            self.holds = 1
        }

        /// Increments the hold count for a newly adopted `MLXArray` view.
        /// Must be called while the caller already holds at least one live hold.
        func retain() {
            lock.lock()
            precondition(holds > 0, "SlabRegionOwner retained after final release")
            holds += 1
            lock.unlock()
        }

        /// Decrements the hold count and frees ``region`` once it reaches zero.
        /// Thread-safe and idempotent against over-release.
        func release() {
            let shouldFree: Bool = lock.withLock {
                guard holds > 0 else { return false }
                holds -= 1
                return holds == 0
            }
            if shouldFree {
                region.free()
            }
        }

        deinit { region.free() }
    }

    private final class CopyFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var flag = false
        func mark() { lock.withLock { flag = true } }
        var isMarked: Bool { lock.withLock { flag } }
    }

    final class LayerSlab: @unchecked Sendable {
        struct Projection {
            let spec: ExpertProjectionSpec
            let packedBase: UnsafeMutableRawPointer
            let scaleBase: UnsafeMutableRawPointer
            let biasBase: UnsafeMutableRawPointer?
        }

        private struct StackSpec {
            let spec: ExpertProjectionSpec
            let packedBase: UnsafeMutableRawPointer
            let packedShape: [Int]
            let packedOwner: SlabRegionOwner
            let scaleBase: UnsafeMutableRawPointer
            let scaleShape: [Int]
            let scaleDType: DType
            let scaleOwner: SlabRegionOwner
            let biasBase: UnsafeMutableRawPointer?
            let biasOwner: SlabRegionOwner?

            func makeWeights() -> ExpertProjectionWeights {
                let pOwner = packedOwner
                let sOwner = scaleOwner
                pOwner.retain()
                let packed = MLXArray(
                    rawPointer: packedBase, packedShape, dtype: .uint32,
                    finalizer: { pOwner.release() })
                sOwner.retain()
                let scales = MLXArray(
                    rawPointer: scaleBase, scaleShape, dtype: scaleDType,
                    finalizer: { sOwner.release() })
                let biases: MLXArray? = biasBase.flatMap { base in
                    guard let bOwner = biasOwner else { return nil }
                    bOwner.retain()
                    return MLXArray(
                        rawPointer: base, scaleShape, dtype: scaleDType,
                        finalizer: { bOwner.release() })
                }
                return ExpertProjectionWeights(
                    packed: packed, scales: scales, biases: biases, geometry: spec.geometry)
            }
        }

        let layer: Int
        let width: Int
        let expertCount: Int
        let allowsDirectMapped: Bool
        var isDirectMapped: Bool { allowsDirectMapped && expertCount > 0 && width == expertCount }
        var fullBankLeases = 0
        var gpuBatchPins = 0
        var fullBankPopulated = false
        let projections: [ExpertProjectionRole: Projection]
        let reservedBytes: UInt64
        /// Lockable regions backing this slab (6 or 9 regions under
        /// `.perArrayAnonymous`, 1 contiguous region under `.contiguousSlot`).
        let regions: [LockableRegion]
        /// Reference-counted owners keeping every backing region alive while
        /// either this slab or any adopted `MLXArray` still references it.
        private let regionOwners: [SlabRegionOwner]
        private let stackSpecs: [ExpertProjectionRole: StackSpec]
        private let stacksLock = NSLock()
        private var _stacks: ExpertLayerStacks?
        /// The single contiguous backing region when allocated with
        /// ``ExpertSlotBacking/contiguousSlot``; `nil` otherwise.
        let contiguousBacking: LockableRegion?
        var slots: [Slot]
        var slotOfExpert: [Int: Int] = [:]
        /// ``Lease/attachment(_:make:)``'s values, released with the slab.
        var attachments: [String: AnyObject] = [:]
        let attachmentLock = NSLock()

        var stacks: ExpertLayerStacks {
            stacksLock.lock()
            defer { stacksLock.unlock() }
            if let existing = _stacks { return existing }
            let built = ExpertLayerStacks(
                gate: stackSpecs[.gate]!.makeWeights(),
                up: stackSpecs[.up]!.makeWeights(),
                down: stackSpecs[.down]!.makeWeights())
            _stacks = built
            return built
        }

        var hasMLXViews: Bool {
            stacksLock.withLock { _stacks != nil }
        }

        @discardableResult
        func releaseMLXViews() -> Bool {
            stacksLock.withLock {
                guard _stacks != nil else { return false }
                _stacks = nil
                return true
            }
        }

        deinit {
            // Destroy native Metal `bytesNoCopy` attachments and MLX array
            // views strictly before releasing this slab's own holds on the
            // backing regions so no `MTLBuffer(bytesNoCopy: deallocator: nil)`
            // ever outlives its `LockableRegion`.
            attachmentLock.withLock { attachments.removeAll() }
            stacksLock.withLock { _stacks = nil }
            for owner in regionOwners { owner.release() }
        }

        func unlockAll() {
            for region in regions { region.unlock() }
        }

        init(
            layer: Int, width: Int, expertCount: Int,
            allowsDirectMapped: Bool = true,
            projections specs: [ExpertProjectionRole: ExpertProjectionSpec],
            backing: ExpertSlotBacking
        ) throws {
            self.layer = layer
            self.width = width
            self.expertCount = expertCount
            self.allowsDirectMapped = allowsDirectMapped
            var weights = [ExpertProjectionRole: ExpertProjectionWeights]()
            var projections = [ExpertProjectionRole: Projection]()
            var stackSpecs = [ExpertProjectionRole: StackSpec]()
            var regions = [LockableRegion]()
            var regionOwners = [SlabRegionOwner]()
            var reserved: UInt64 = 0

            switch backing {
            case .perArrayAnonymous:
                self.contiguousBacking = nil
                var pendingOwners = [SlabRegionOwner]()
                do {
                    for role in ExpertProjectionRole.allCases {
                        guard let spec = specs[role] else {
                            throw ExpertCacheError.artifact(
                                "layer \(layer) has no \(role.name) spec")
                        }
                        try spec.validateForSlab(layer: layer)
                        let g = spec.geometry
                        func adopted(_ shape: [Int], _ dtype: DType, _ part: String) throws -> (
                            MLXArray, UnsafeMutableRawPointer, SlabRegionOwner
                        ) {
                            let count = shape.reduce(1, *) * dtype.size
                            guard let region = LockableRegion.anonymous(
                                byteCount: count, kind: "heldExperts")
                            else {
                                throw ExpertCacheError.artifact(
                                    "layer \(layer) \(role.name): the system did not map "
                                        + "\(count) B for a slab")
                            }
                            let owner = SlabRegionOwner(region)
                            pendingOwners.append(owner)
                            owner.retain()
                            let finalized = CopyFlag()
                            let array = MLXArray(
                                rawPointer: region.pointer, shape, dtype: dtype,
                                finalizer: {
                                    finalized.mark()
                                    owner.release()
                                })
                            guard !finalized.isMarked else {
                                throw ExpertCacheError.artifact(
                                    "layer \(layer) \(role.name) \(part): MLX copied the slab "
                                        + "instead of adopting it; refusing to run on a copy")
                            }
                            try Self.checkOwnership(
                                array, base: region.pointer, count: count,
                                name: "layer \(layer) \(role.name) \(part)")
                            return (array, region.pointer, owner)
                        }
                        let packedShape = spec.packedShape(width: width)
                        let scaleShape = spec.scaleShape(width: width)
                        let packed = try adopted(packedShape, .uint32, "packed")
                        let scales = try adopted(scaleShape, spec.scaleMLXType, "scales")
                        let biasPart: (MLXArray, UnsafeMutableRawPointer, SlabRegionOwner)?
                        if spec.hasBiases {
                            biasPart = try adopted(scaleShape, spec.scaleMLXType, "biases")
                            regionOwners += [packed.2, scales.2, biasPart!.2]
                            regions += [packed.2.region, scales.2.region, biasPart!.2.region]
                        } else {
                            biasPart = nil
                            regionOwners += [packed.2, scales.2]
                            regions += [packed.2.region, scales.2.region]
                        }
                        projections[role] = Projection(
                            spec: spec, packedBase: packed.1, scaleBase: scales.1,
                            biasBase: biasPart?.1)
                        stackSpecs[role] = StackSpec(
                            spec: spec, packedBase: packed.1, packedShape: packedShape,
                            packedOwner: packed.2, scaleBase: scales.1, scaleShape: scaleShape,
                            scaleDType: spec.scaleMLXType, scaleOwner: scales.2,
                            biasBase: biasPart?.1, biasOwner: biasPart?.2)
                        weights[role] = ExpertProjectionWeights(
                            packed: packed.0, scales: scales.0, biases: biasPart?.0, geometry: g)
                        reserved += ExpertSlabPool.reservedBytes(
                            width: width, packedBytes: spec.packedBytes,
                            scaleBytes: spec.scaleBytes, hasBiases: spec.hasBiases)
                    }
                } catch {
                    weights.removeAll()
                    for owner in pendingOwners { owner.release() }
                    throw error
                }

            case .contiguousSlot:
                let page = Swift.max(CleanFileMapping.pageSize, AlignedBuffer.pageSize)
                func alignPage(_ value: Int) -> Int {
                    Swift.max(page, ((value + page - 1) / page) * page)
                }
                struct PartPlan {
                    let role: ExpertProjectionRole
                    let part: String
                    let shape: [Int]
                    let dtype: DType
                    let byteCount: Int
                    let offset: Int
                }
                var plans = [PartPlan]()
                var cursor = 0
                for role in ExpertProjectionRole.allCases {
                    guard let spec = specs[role] else {
                        throw ExpertCacheError.artifact("layer \(layer) has no \(role.name) spec")
                    }
                    try spec.validateForSlab(layer: layer)
                    let pShape = spec.packedShape(width: width)
                    let pBytes = pShape.reduce(1, *) * DType.uint32.size
                    plans.append(PartPlan(
                        role: role, part: "packed", shape: pShape, dtype: .uint32,
                        byteCount: pBytes, offset: cursor))
                    cursor += alignPage(pBytes)

                    let sShape = spec.scaleShape(width: width)
                    let sBytes = sShape.reduce(1, *) * spec.scaleMLXType.size
                    plans.append(PartPlan(
                        role: role, part: "scales", shape: sShape, dtype: spec.scaleMLXType,
                        byteCount: sBytes, offset: cursor))
                    cursor += alignPage(sBytes)

                    if spec.hasBiases {
                        plans.append(PartPlan(
                            role: role, part: "biases", shape: sShape, dtype: spec.scaleMLXType,
                            byteCount: sBytes, offset: cursor))
                        cursor += alignPage(sBytes)
                    }
                }
                guard let region = LockableRegion.anonymous(byteCount: cursor, kind: "heldExperts")
                else {
                    throw ExpertCacheError.artifact(
                        "layer \(layer): the system did not map \(cursor) B for contiguous slab")
                }
                let owner = SlabRegionOwner(region)
                var adoptedArrays = [String: (MLXArray, UnsafeMutableRawPointer)]()
                do {
                    for plan in plans {
                        let ptr = region.pointer + plan.offset
                        owner.retain()
                        let finalized = CopyFlag()
                        let array = MLXArray(
                            rawPointer: ptr, plan.shape, dtype: plan.dtype,
                            finalizer: {
                                finalized.mark()
                                owner.release()
                            })
                        guard !finalized.isMarked else {
                            throw ExpertCacheError.artifact(
                                "layer \(layer) \(plan.role.name) \(plan.part): MLX copied the "
                                    + "contiguous slab instead of adopting it")
                        }
                        try Self.checkOwnership(
                            array, base: ptr, count: plan.byteCount,
                            name: "layer \(layer) \(plan.role.name) \(plan.part)")
                        adoptedArrays["\(plan.role.name).\(plan.part)"] = (array, ptr)
                    }
                } catch {
                    adoptedArrays.removeAll()
                    owner.release()
                    throw error
                }
                for role in ExpertProjectionRole.allCases {
                    let spec = specs[role]!
                    let p = adoptedArrays["\(role.name).packed"]!
                    let s = adoptedArrays["\(role.name).scales"]!
                    let b = spec.hasBiases ? adoptedArrays["\(role.name).biases"] : nil
                    projections[role] = Projection(
                        spec: spec, packedBase: p.1, scaleBase: s.1, biasBase: b?.1)
                    stackSpecs[role] = StackSpec(
                        spec: spec, packedBase: p.1, packedShape: spec.packedShape(width: width),
                        packedOwner: owner, scaleBase: s.1,
                        scaleShape: spec.scaleShape(width: width), scaleDType: spec.scaleMLXType,
                        scaleOwner: owner, biasBase: b?.1, biasOwner: b != nil ? owner : nil)
                    weights[role] = ExpertProjectionWeights(
                        packed: p.0, scales: s.0, biases: b?.0, geometry: spec.geometry)
                }
                self.contiguousBacking = region
                regionOwners = [owner]
                regions = [region]
                reserved = UInt64(region.byteCount)
            }

            self._stacks = ExpertLayerStacks(
                gate: weights[.gate]!, up: weights[.up]!, down: weights[.down]!)
            self.projections = projections
            self.stackSpecs = stackSpecs
            self.regionOwners = regionOwners
            self.regions = regions
            self.reservedBytes = reserved
            self.slots = Array(repeating: Slot(), count: width)
        }

        func destination(slot: Int, _ role: ExpertProjectionRole) -> ExpertProjectionDestination {
            let p = projections[role]!
            let g = p.spec.geometry
            let biasPtr: UnsafeMutableRawBufferPointer? = p.biasBase.map { base in
                UnsafeMutableRawBufferPointer(
                    start: base + slot * g.biasBytes, count: g.biasBytes)
            }
            return ExpertProjectionDestination(
                packed: UnsafeMutableRawBufferPointer(
                    start: p.packedBase + slot * g.packedBytes, count: g.packedBytes),
                scales: UnsafeMutableRawBufferPointer(
                    start: p.scaleBase + slot * g.scaleBytes, count: g.scaleBytes),
                biases: biasPtr)
        }

        private static func checkOwnership(
            _ array: MLXArray, base: UnsafeMutableRawPointer, count: Int, name: String
        ) throws {
            let head: UInt8 = 0x5A
            let tail: UInt8 = 0xC3
            base.storeBytes(of: head, toByteOffset: 0, as: UInt8.self)
            base.storeBytes(of: tail, toByteOffset: count - 1, as: UInt8.self)
            let bytes = array.view(dtype: .uint8).reshaped([-1])
            let seen = (bytes[0].item(UInt8.self), bytes[count - 1].item(UInt8.self))
            base.storeBytes(of: UInt8(0), toByteOffset: 0, as: UInt8.self)
            base.storeBytes(of: UInt8(0), toByteOffset: count - 1, as: UInt8.self)
            guard seen.0 == head, seen.1 == tail else {
                throw ExpertCacheError.artifact(
                    "\(name): a write through the slab's pointer was not visible to MLX; refusing "
                        + "to run on a copy")
            }
        }
    }
}

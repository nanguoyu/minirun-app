import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// Eviction policy for ``Qwen4ExpertSlabPool``'s per-layer slots.
public enum Qwen4ExpertCachePolicy: String, Codable, Sendable, CaseIterable {
    /// Plain per-layer least-recently-used eviction.
    case lru = "per-layer-lru"
    /// Scan-resistant Segmented LRU: probationary and protected segments per
    /// layer, degrading cleanly to LRU when the slab width leaves no room for
    /// a protected segment above one token's routed experts.
    case slru = "per-layer-slru"
}

/// Qwen4's routed experts held across tokens: for every layer, `width` slots,
/// each one expert's three projections, in MLX arrays a gather reads in place.
///
/// ## Why a layer's own slab
///
/// A token routes `k` of a layer's experts, and about half of them are ones
/// the previous token routed at the same layer
/// (`docs/experiments/2026-12-05-qwen4-decode-profile.md`). The streaming pool
/// (``DeepSeekV41ExpertTilePool``, one layer's tiles) has evicted them by then,
/// so a token reads and hashes 960 tiles. Here each layer keeps its own
/// `width` experts, evicting its own least recently used, so what a layer
/// routed recently is still there when the next token reaches that layer.
/// `width` is the budget's: from `k`, the previous token's set, to every
/// routed expert, where nothing is ever evicted.
///
/// ## Reads go straight into the arrays
///
/// A layer's slab is nine MLX arrays, the packed values, scales and biases
/// of each projection, `[width, rows, ...]`, created once the first time a
/// pass reaches the layer. Each array adopts its own zeroed anonymous mapping
/// without a copy, as the resident dense weights adopt theirs, so its pages
/// are taken as slots are written and the pool can keep them in memory
/// (``setLocksSlabs(_:alongsideLockedBytes:)``). A slot is a row of all nine,
/// and a read writes a tile's three runs into its slot's rows with one
/// `preadv` through those pointers; the same sentinel check as
/// ``DeepSeekV41ExpertSlabPool``'s refuses a pointer that is not the array's
/// storage. A gather names the slots in its `rhsIndices`, so nothing is
/// copied into a stack and no array is built per token.
///
/// ## Kept in memory, or not
///
/// When asked, every layer's slab is made at once and each of its nine
/// mappings is wired (`mlock`), each granted or refused on its own; a slab
/// made later (a resize) is wired as it is made. A slab the pool lets go (a
/// resize, ``shutdown()``) is unwired first, and a mapping is unwired again
/// in its array's finalizer before it is unmapped, so nothing freed stays
/// wired.
///
/// ## Every read is verified, and a slot is read once
///
/// When the pool verifies digests (the default), the SHA-256 of the three
/// runs, in the tile's order, is checked against the container's digest of
/// that tile before the slot can be used: the same digest, range and refusal
/// as a whole-tile check, computed across the three destinations instead of
/// over a copy. A slot holding an expert was verified when it was read and is
/// not read again while the expert stays, so a hit costs neither a read nor a
/// digest. A failed read or digest empties the slot, and the gather that wants
/// the expert reads it itself and meets the error.
///
/// ## The slot-lifetime rule
///
/// A gather over a slab is a lazy read of the slots it names. A slot is
/// therefore given to another expert only when no ``Lease`` holds it and the
/// gathers that read it have been evaluated: an operand holds its slots until
/// ``Lease/complete()`` (which evaluates what it fenced, a no-op for arrays
/// already evaluated) or, if it is dropped without completing, its fences
/// stay on the slots and are evaluated before the slots are reused. Slots are
/// assigned only on the graph's own thread (``prefetch(layer:experts:)`` and
/// ``acquire(layer:experts:)``); reader threads only fill the slots they were
/// given.
///
/// ## Files
///
/// Each tile file is opened once and its descriptor kept until
/// ``shutdown()``; its header is the one the container parsed and checked at
/// open (``Qwen4Container/expertLayouts``), so a read does not open the file
/// or parse its header again. The digest of every read is still checked
/// against that header's table.
public final class Qwen4ExpertSlabPool: @unchecked Sendable {
    /// Slots in every layer's slab, in experts.
    public private(set) var width: Int
    public let verifiesTileDigests: Bool
    /// Whether opened tile descriptors bypass the OS file cache (`F_NOCACHE`).
    public let bypassesFileCache: Bool
    /// Whether v2 bundle misses use the Dual-FD Selective UBC Victim Cache.
    public var usesUBCVictimCache: Bool { victimCache != nil }
    /// Eviction policy for each layer's slab (`per-layer-slru` or `per-layer-lru`).
    public let cachePolicy: Qwen4ExpertCachePolicy
    private let victimCache: Qwen4UBCVictimCache?
    private let minimumWidth: Int
    private let maximumWidth: Int
    /// The decoder's layers, the slabs a lock makes at once; the MTP head's
    /// layer, which follows them, gets its slab when a draft first reaches
    /// it, as before.
    private let decoderLayers: Int
    let readAccounting: DeepSeekV4ReadAccounting?
    let readTimings: DeepSeekV41ExpertReadTimings?

    /// Writes one tile into its slot: the packed run, the scales and the
    /// biases, each exactly its region's length. Returns the bytes read.
    typealias Fill = (
        _ layer: Int, _ expert: Int, _ projection: Qwen4ExpertProjection,
        _ destination: TileDestination
    ) throws -> Int

    /// Where one tile's three runs go.
    struct TileDestination {
        let packed: UnsafeMutableRawBufferPointer
        let scales: UnsafeMutableRawBufferPointer
        let biases: UnsafeMutableRawBufferPointer
    }

    private let geometry: [Int: [Qwen4ExpertProjection: TileGeometry]]
    /// `[layer][projection]`: legacy v1 tile file headers and references.
    private let tiles: [Int: [Qwen4ExpertProjection: (layout: QuantizedTileContainer.Layout, reference: String)]]
    /// `[layer]`: v2 co-located routed-expert bundle headers (`EXPB`) and references.
    private let bundles: [Int: (layout: ExpertBundleContainer.Layout, reference: String)]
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
    private var lockCalls: Qwen4MemoryLockCalls = .system
    private var lockError: String?
    private var lockLimit: UInt64?
    private var alongsideLockedBytes = 0

    /// Tiles read since the pool opened, and tiles a gather found held from
    /// an earlier gather (three an expert), by the phase in force when each
    /// moved. A tile read for the gather that asks for it is a read, not a
    /// hit, so the two sum to the tiles gathers asked for.
    public private(set) var tileReads = 0
    /// Co-located v2 expert bundles read via single 9-iovec `preadv`.
    public private(set) var bundleReads = 0
    /// Whether this pool reads routed experts from v2 co-located bundles.
    public var usesExpertBundles: Bool { !bundles.isEmpty }
    public private(set) var tileHits = 0
    public private(set) var tileEvictions = 0
    private var phaseCounts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    private var phase = DeepSeekV41ExpertCountingPhase.prefill
    /// `eval` calls made to complete a fence before reusing a slot.
    public private(set) var fenceCompletions = 0
    /// Every read's count, bytes, seconds and interval since the last window
    /// was taken; under `condition`, where the counts above are kept.
    private var readLedger = Qwen4ExpertReadLedger()

    /// The staging area (``setStagingSlots(_:)``): one slab's arrays outside
    /// every layer's, nil until asked for; its slots, the guess each holds,
    /// the layers staged since their routing last came, and the counts.
    private var staging: LayerSlab?
    private var staged: [StagedSlot] = []
    private var stagedSlotOf: [StagedExpert: Int] = [:]
    private var guessedLayers = Set<Int>()
    private var stagingTally = StagingCounts()

    /// The reads that landed since the last call (or since the pool opened),
    /// and a new window begun: what one pass line says about its experts.
    public func takeReadWindow() -> Qwen4ExpertReadWindow {
        condition.lock()
        let taken = readLedger.take()
        condition.unlock()
        return taken.resolved()
    }

    /// The phase reads and hits are counted against from now on.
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
    var fileCacheBypassedDescriptors = 0
    private let fileAccess: ModelFileAccess

    /// Cumulative Dual-FD Selective UBC Victim Cache telemetry.
    public var ubcVictimCacheStats: Qwen4UBCVictimCacheStats {
        guard let victimCache else { return Qwen4UBCVictimCacheStats(enabled: false) }
        descriptorLock.lock()
        let opens = cachedFileOpens
        descriptorLock.unlock()
        return victimCache.stats(cachedFileOpens: opens)
    }

    /// - Parameters:
    ///   - width: slots a layer, at least `k` (one token's experts) and at
    ///     most the layer's routed experts.
    ///   - queueDepth: reader threads.
    public convenience init(
        container: Qwen4Container, width: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        cachePolicy: Qwen4ExpertCachePolicy = .slru
    ) throws {
        try self.init(
            container: container, width: width, queueDepth: queueDepth,
            verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
            readTimings: readTimings, bypassesFileCache: bypassesFileCache,
            usesUBCVictimCache: usesUBCVictimCache, ubcVictimCacheConfiguration: nil,
            cachePolicy: cachePolicy, fill: nil)
    }

    /// The pool with its reads replaced, so the slot logic can be held to
    /// bytes a test controls. `fill` nil is the container's own reads.
    init(
        container: Qwen4Container, width: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: Qwen4UBCVictimCache.Configuration? = nil,
        cachePolicy: Qwen4ExpertCachePolicy = .slru,
        fill: Fill?
    ) throws {
        let config = container.config
        guard width >= config.expertsPerToken, width <= config.routedExpertCount, queueDepth >= 1
        else {
            throw Qwen4Error.configuration(
                "a held expert pool is \(config.expertsPerToken) to \(config.routedExpertCount) "
                    + "experts a layer with at least one reader; got \(width) and \(queueDepth)")
        }
        var geometry = [Int: [Qwen4ExpertProjection: TileGeometry]]()
        var tiles = [Int: [Qwen4ExpertProjection: (layout: QuantizedTileContainer.Layout, reference: String)]]()
        var bundles = [Int: (layout: ExpertBundleContainer.Layout, reference: String)]()
        for (layer, unit) in container.routedExpertUnits.enumerated() {
            var byProjection = [Qwen4ExpertProjection: TileGeometry]()
            if let bundleLayout = container.expertBundles[unit] {
                if verifiesTileDigests, bundleLayout.expertDigests == nil {
                    throw Qwen4Error.artifact(
                        "\(unit) expert bundle carries no per-expert digests to verify")
                }
                guard let bundleFile = container.manifest.bundleFile(unit: unit) else {
                    throw Qwen4Error.artifact("\(unit) has no expert bundle file in manifest")
                }
                let mapping: [(Qwen4ExpertProjection, ExpertBundleContainer.ProjectionLayout)] = [
                    (.gate, bundleLayout.gate),
                    (.up, bundleLayout.up),
                    (.down, bundleLayout.down),
                ]
                for (projection, projLayout) in mapping {
                    let g = projLayout.geometry
                    guard g.packedBytes + 2 * g.scaleBytes == projLayout.payloadBytes else {
                        throw Qwen4Error.artifact(
                            "\(unit) \(projection.rawValue): bundle projection payload "
                                + "\(projLayout.payloadBytes) B is not \(g.packedBytes) packed "
                                + "and twice \(g.scaleBytes) scale bytes")
                    }
                    byProjection[projection] = g
                }
                bundles[layer] = (bundleLayout, container.reference(bundleFile.path))
            } else {
                for projection in Qwen4ExpertProjection.allCases {
                    guard let layout = container.expertLayouts[unit]?[projection] else {
                        throw Qwen4Error.artifact("\(unit) has no \(projection.rawValue) tiles")
                    }
                    if verifiesTileDigests, layout.tileDigests == nil {
                        throw Qwen4Error.artifact(
                            "\(unit) \(projection.rawValue) carries no tile digests to verify")
                    }
                    let g = layout.geometry
                    guard g.packedBytes + 2 * g.scaleBytes == layout.tileStride else {
                        throw Qwen4Error.artifact(
                            "\(unit) \(projection.rawValue): a \(layout.tileStride)-byte tile is not "
                                + "\(g.packedBytes) packed and twice \(g.scaleBytes) scale bytes")
                    }
                    byProjection[projection] = g
                    let file = try container.manifest.tileFile(unit: unit, kind: projection.rawValue)
                    tiles[layer, default: [:]][projection] = (layout, container.reference(file.path))
                }
            }
            geometry[layer] = byProjection
        }
        self.width = width
        self.verifiesTileDigests = verifiesTileDigests
        self.bypassesFileCache = bypassesFileCache
        self.cachePolicy = cachePolicy
        // Dual-FD UBC victim cache activates only when F_NOCACHE is on and
        // reads come from bounded v2 EXPB bundle files (<= 41 extra FDs).
        if bypassesFileCache, usesUBCVictimCache || ubcVictimCacheConfiguration != nil,
            !bundles.isEmpty
        {
            self.victimCache = Qwen4UBCVictimCache(
                configuration: ubcVictimCacheConfiguration ?? .default)
        } else {
            self.victimCache = nil
        }
        self.minimumWidth = config.expertsPerToken
        self.maximumWidth = config.routedExpertCount
        self.decoderLayers = config.numberOfLayers
        self.readAccounting = readAccounting
        self.readTimings = readTimings
        self.geometry = geometry
        self.tiles = tiles
        self.bundles = bundles
        self.usesCustomFill = fill != nil
        self.fileAccess = container.fileAccess
        self.queue = DispatchQueue(
            label: "minirun.qwen4-expert-slab", qos: .userInitiated, attributes: .concurrent)
        self.semaphore = DispatchSemaphore(value: queueDepth)
        if let fill {
            self.fill = fill
        } else {
            self.fill = { [unowned self] layer, expert, projection, destination in
                try self.readFromContainer(
                    layer: layer, expert: expert, projection: projection, destination: destination)
            }
        }
    }

    deinit { shutdown() }

    // MARK: - Pricing

    /// Bytes one projection's three arrays reserve at `width` slots, as MLX's
    /// Metal allocator rounds them: an allocation larger than a page is
    /// rounded up to whole pages, a smaller one is not
    /// (``DeepSeekV41ExpertSlabPool/reservedBytes(slotsPerProjection:membersPerSlot:packedBytes:scaleBytes:pageSize:)``).
    public static func reservedBytes(
        width: Int, packedBytes: Int, scaleBytes: Int, pageSize: Int = AlignedBuffer.pageSize
    ) -> UInt64 {
        func rounded(_ bytes: Int) -> UInt64 {
            let size = UInt64(width) * UInt64(bytes)
            let page = UInt64(pageSize)
            return size > page ? (size + page - 1) / page * page : size
        }
        return rounded(packedBytes) + 2 * rounded(scaleBytes)
    }

    /// What the slabs allocated so far reserve: the plan's held term once
    /// every layer has been reached.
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
        width: Int, minimumWidth: Int, policy: Qwen4ExpertCachePolicy
    ) -> Int {
        guard policy == .slru, width > minimumWidth + 1 else { return 0 }
        let probationary = Swift.max(2, width / 3)
        return Swift.max(0, width - probationary)
    }

    // MARK: - Reading ahead

    /// Give slots to the experts of `layer` that are neither held nor being
    /// read, and queue their reads without waiting.
    ///
    /// Slots that already hold one of `experts` are kept from eviction in this
    /// call. A request for which no slot is free (every slot leased, filling or
    /// protected) is skipped, and the gather that wants it reads it itself.
    ///
    /// A missed expert the native pass staged for `layer`
    /// (``stage(layer:experts:)``) takes its slot as any miss does, and the
    /// staged bytes are copied into it instead of read again: now when they
    /// have landed, else once they do. The layer's other staged guesses are
    /// let go.
    public func prefetch(layer: Int, experts: [Int]) throws {
        let slab = try slabFor(layer)
        let useBundle = !usesCustomFill && bundles[layer] != nil
        let tasksPerExpert = useBundle ? 1 : Qwen4ExpertProjection.allCases.count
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
            guard let victim = claimVictim(in: slab, excluding: protected) else { break }
            // `claimVictim` may have let the lock go to complete a fence.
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
            for (slot, expert, _) in queued {
                for projection in Qwen4ExpertProjection.allCases {
                    let submitted = MonotonicClock.now()
                    // The slab is captured strongly: a read still writing when the
                    // run shuts down writes into memory that still exists.
                    queue.async { [weak self, slab] in
                        guard let self else { return }
                        self.semaphore.wait()
                        defer { self.semaphore.signal() }
                        let started = MonotonicClock.now()
                        self.readTimings?.recordQueueWait(nanoseconds: started &- submitted)
                        let length = try? self.readTile(
                            slab: slab, slot: slot, layer: layer, expert: expert,
                            projection: projection, demand: false)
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

    // MARK: - Staging the native pass's guesses

    /// What the native pass's guessed reads (``stage(layer:experts:)``) did
    /// since the pool opened.
    public struct StagingCounts: Sendable, Equatable {
        /// Guesses read into a staging slot.
        public var reads = 0
        /// Guesses neither held nor staged: no staging slot was free.
        public var skipped = 0
        /// Staged reads that failed.
        public var failed = 0
        /// Experts a guessed layer's routing found not held when their reads
        /// were queued (``prefetch(layer:experts:)``), and of them those a
        /// staged read had, copied into the layer's slab instead of read.
        public var misses = 0
        public var covered = 0

        public init() {}
    }

    /// One staged guess: `expert` of `layer`.
    private struct StagedExpert: Hashable {
        let layer: Int
        let expert: Int
    }

    /// One staging slot.
    private struct StagedSlot {
        /// The guess the slot holds or is being read for; nil when free, or
        /// when its layer's routing let it go while it was still read.
        var guess: StagedExpert?
        /// Reads still writing into the slot.
        var filling = 0
        var failed = false
        var stamp: UInt64 = 0
        /// The slab slot the guess goes to once its layer's routing named
        /// it (``prefetch(layer:experts:)``); cleared when it has been copied.
        var target: (slab: LayerSlab, slot: Int)?
    }

    /// A landed guess to copy into the slab slot its miss took.
    private struct StagedCopy {
        let from: Int
        let slab: LayerSlab
        let slot: Int
        let expert: Int
    }

    /// Slots in the staging area, `k` (one token's experts) or none: a
    /// layer's guesses are at most `k`, and a layer's staged reads are copied
    /// or let go before the next layer's guesses come.
    public var stagingSlots: Int {
        condition.lock()
        defer { condition.unlock() }
        return staged.count
    }

    /// What the staging area reserves: one layer's slab at ``stagingSlots``
    /// slots (``reservedBytes(width:packedBytes:scaleBytes:pageSize:)``).
    public var stagingBytes: UInt64 {
        condition.lock()
        defer { condition.unlock() }
        return staging?.reservedBytes ?? 0
    }

    /// The counts so far.
    public var stagingCounts: StagingCounts {
        condition.lock()
        defer { condition.unlock() }
        return stagingTally
    }

    /// Makes the staging area of `slots` slots, or lets it go at 0, waiting
    /// for the reads and copies in it to finish. Every layer must have the
    /// same expert geometry, which a staging slot takes.
    public func setStagingSlots(_ slots: Int) throws {
        guard slots >= 0, slots <= maximumWidth else {
            throw Qwen4Error.configuration(
                "a staging area is 0 to \(maximumWidth) experts; got \(slots)")
        }
        condition.lock()
        while staged.contains(where: { $0.filling > 0 || $0.target != nil }), !shuttingDown {
            condition.wait()
        }
        guard !shuttingDown else {
            condition.unlock()
            throw Qwen4Error.configuration("the held expert pool has been shut down")
        }
        if staged.count == slots {
            condition.unlock()
            return
        }
        let dropped = staging
        staging = nil
        staged = []
        stagedSlotOf = [:]
        guessedLayers = []
        condition.unlock()
        dropped?.unlockAll()
        guard slots > 0 else { return }
        guard let shared = geometry.values.first,
            geometry.values.allSatisfy({ $0 == shared })
        else {
            throw Qwen4Error.unsupportedArchitecture(
                "a staging area needs every layer's experts of one geometry")
        }
        // Allocated outside the lock, as a layer's slab is.
        let made = try LayerSlab(layer: -1, width: slots, geometry: shared)
        condition.lock()
        staging = made
        staged = Array(repeating: StagedSlot(), count: slots)
        condition.unlock()
        lockIfAsked(made)
    }

    /// Reads the experts of `experts`, in order, that `layer` neither holds
    /// nor has staged into staging slots, before the layer's routing is
    /// known: the native pass's guesses (``Qwen4NativePass/prefetchesGuesses``).
    /// No slot of a slab is taken, so the experts a layer holds stay as they
    /// are; a guess the routing names is copied into the slot its miss takes
    /// (``prefetch(layer:experts:)``), one it does not is let go. A guess no
    /// staging slot is free for is skipped. Returns at once; does nothing
    /// without staging slots.
    public func stage(layer: Int, experts: [Int]) throws {
        let slab = try slabFor(layer)
        let useBundle = !usesCustomFill && bundles[layer] != nil
        let tasks = useBundle ? 1 : Qwen4ExpertProjection.allCases.count
        var queued = [(slot: Int, expert: Int, isGhostHit: Bool)]()
        condition.lock()
        guard let staging, !shuttingDown else {
            condition.unlock()
            return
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
        // A bundle is one read an expert; v1 tiles are three, one a projection.
        let projections: [Qwen4ExpertProjection?] =
            useBundle ? [nil] : Qwen4ExpertProjection.allCases.map { $0 }
        for (slot, expert, isGhostHit) in queued {
            for projection in projections {
                let submitted = MonotonicClock.now()
                // The staging slab is captured strongly, as a layer's slab is.
                queue.async { [weak self, staging] in
                    guard let self else { return }
                    self.semaphore.wait()
                    defer { self.semaphore.signal() }
                    let started = MonotonicClock.now()
                    self.readTimings?.recordQueueWait(nanoseconds: started &- submitted)
                    let length: Int?
                    if let projection {
                        length = try? self.readTile(
                            slab: staging, slot: slot, layer: layer, expert: expert,
                            projection: projection, demand: false)
                    } else {
                        length = try? self.readBundle(
                            slab: staging, slot: slot, layer: layer, expert: expert, demand: false,
                            isGhostHit: isGhostHit)
                    }
                    let span = ReadSpan(queued: submitted, started: started, ended: MonotonicClock.now())
                    self.condition.lock()
                    let copy = self.finishStagedRead(
                        slot: slot, staging: staging, length: length, bundle: projection == nil,
                        span: span)
                    self.condition.broadcast()
                    self.condition.unlock()
                    if let copy { self.copyStaged(copy) }
                }
            }
        }
    }

    /// A staging slot a guess may take: free first, then the least recently
    /// staged guess that has landed and no miss is waiting for. Called with
    /// the lock held.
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

    /// Ties the staged guess `expert` of `layer`, if there is one that has
    /// not failed, to `slot` of `slab`, which a miss of it has just taken:
    /// the slot fills when the guess is copied in, which is added to
    /// `copies` when the guess has landed (else its read's end makes it).
    /// Returns false, the slot left as it was, when nothing was staged.
    /// Called with the lock held.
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

    /// Lets go of `layer`'s staged guesses its routing did not name: a slot
    /// still being read is free once its reads end. Called with the lock
    /// held.
    private func releaseStaged(layer: Int) {
        for (guess, slot) in stagedSlotOf where guess.layer == layer {
            stagedSlotOf[guess] = nil
            staged[slot].guess = nil
        }
    }

    /// One staged read has landed, or failed. When it was the slot's last
    /// and a miss waits for it: the copy to make, or, when a read failed,
    /// the miss's slot emptied so the gather reads the expert itself and
    /// meets the error. Called with the lock held.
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

    /// Copies a landed guess into the slab slot its miss took, outside the
    /// lock; then the slot is filled, as a read's landing fills it, and the
    /// staging slot is free.
    private func copyStaged(_ copy: StagedCopy) {
        condition.lock()
        let source = staging
        condition.unlock()
        if let source {
            for projection in Qwen4ExpertProjection.allCases {
                let from = source.destination(slot: copy.from, projection)
                let to = copy.slab.destination(slot: copy.slot, projection)
                to.packed.copyMemory(from: UnsafeRawBufferPointer(from.packed))
                to.scales.copyMemory(from: UnsafeRawBufferPointer(from.scales))
                to.biases.copyMemory(from: UnsafeRawBufferPointer(from.biases))
            }
        }
        condition.lock()
        if staged.indices.contains(copy.from) { staged[copy.from] = StagedSlot() }
        if copy.slab.slots[copy.slot].expert == copy.expert, copy.slab.slots[copy.slot].filling > 0 {
            copy.slab.slots[copy.slot].filling = 0
            if source == nil {
                // The staging area went with the pool: the gather reads it.
                evict(copy.slot, in: copy.slab)
            } else {
                readLedger.recordMissedExpert()
            }
        }
        condition.broadcast()
        condition.unlock()
    }

    // MARK: - Acquiring an operand

    /// The slab of `layer` with `experts` in it, each read if it is not held,
    /// and their slots leased until the returned lease completes.
    public func acquire(
        layer: Int, experts: [Int], prefetched: Bool = false
    ) throws -> Lease {
        guard !experts.isEmpty else {
            throw Qwen4Error.operatorInput("no experts to gather")
        }
        let slab = try slabFor(layer)
        let distinct = Array(Set(experts)).sorted()
        guard distinct.count <= slab.width else {
            throw Qwen4Error.configuration(
                "a gather over \(distinct.count) experts of layer \(layer) needs a held pool at "
                    + "least that wide; this one holds \(slab.width) a layer")
        }
        // What is missing is queued on the readers first, so a gather that
        // was not read ahead (the next run of an expert-major pass when the
        // pool is too narrow to read it ahead) still reads in parallel.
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
    /// leased now, and the rest, ascending: nothing is read and nothing
    /// waited for.
    ///
    /// A slot counts as it would in ``acquire(layer:experts:prefetched:)``:
    /// a hit unless it was read for this gather. The pending experts are
    /// taken with `acquire` once their reads (queued by
    /// ``prefetch(layer:experts:)``) land; the slots leased here are not
    /// given to them.
    public func acquireHeld(layer: Int, experts: [Int]) throws -> (lease: Lease?, pending: [Int]) {
        guard !experts.isEmpty else {
            throw Qwen4Error.operatorInput("no experts to gather")
        }
        let slab = try slabFor(layer)
        let distinct = Array(Set(experts)).sorted()
        guard distinct.count <= slab.width else {
            throw Qwen4Error.configuration(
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
                    throw Qwen4Error.configuration("the held expert pool has been shut down")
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

    /// Lease a slot whose expert's tiles are all in place: a hit unless it
    /// was read since a gather last leased it. Called with the lock held.
    private func leaseFilled(_ slot: Int, in slab: LayerSlab) {
        let tiles = Qwen4ExpertProjection.allCases.count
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

    /// One expert, with the lock held on entry and on return.
    private func leaseOne(
        _ expert: Int, in slab: LayerSlab, alreadyLeased: [Int], wanted: [Int]
    ) throws -> Int {
        let tiles = Qwen4ExpertProjection.allCases.count
        while true {
            guard !shuttingDown else {
                throw Qwen4Error.configuration("the held expert pool has been shut down")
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
            // Not a slot that holds another expert this gather wants.
            let keep = Set(alreadyLeased).union(wanted.compactMap { slab.slotOfExpert[$0] })
            guard let victim = claimVictim(in: slab, excluding: keep) else {
                if slab.slots.contains(where: { $0.filling > 0 }) {
                    condition.wait()
                    continue
                }
                throw Qwen4Error.configuration(
                    "layer \(slab.layer)'s held pool has \(width) slots, all leased by gathers "
                        + "not yet completed; one more expert does not fit")
            }
            if slab.slotOfExpert[expert] != nil { continue }
            let useBundle = !usesCustomFill && bundles[slab.layer] != nil
            let isGhostHit = victimCache?.consumeGhostHit(layer: slab.layer, expert: expert) ?? false
            assign(victim, to: expert, in: slab)
            slab.slots[victim].filling = useBundle ? 1 : tiles
            slab.slots[victim].leases = 1
            condition.unlock()
            var failure: Error?
            // Read on this thread, so queued when started: no reader's queue.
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
                for projection in Qwen4ExpertProjection.allCases where failure == nil {
                    do {
                        let started = MonotonicClock.now()
                        let length = try readTile(
                            slab: slab, slot: victim, layer: slab.layer, expert: expert,
                            projection: projection, demand: true)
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
            condition.broadcast()
            return victim
        }
    }

    /// When one read was queued, started and ended (``MonotonicClock``).
    struct ReadSpan {
        let queued: UInt64
        let started: UInt64
        let ended: UInt64

        init(queued: UInt64, started: UInt64, ended: UInt64) {
            self.queued = queued
            self.started = started
            self.ended = ended
        }

        /// A read the caller's thread did from `started` until now: it was
        /// in no reader's queue.
        @inline(__always)
        init(demandFrom started: UInt64) {
            self.init(queued: started, started: started, ended: MonotonicClock.now())
        }
    }

    /// One prefetched tile has landed, or failed. Called with the lock held.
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
                // The gather that wants it reads it again and meets the error.
                evict(slot, in: slab)
            } else {
                readLedger.recordMissedExpert()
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
        let tilesPerBundle = Qwen4ExpertProjection.allCases.count
        tileReads += tilesPerBundle
        phaseCounts[phase.rawValue].reads += tilesPerBundle
        readAccounting?.recordExpert(UInt64(length), didOverflow: false)
        readLedger.recordRead(
            bundle: true, bytes: length, queued: span.queued, started: span.started,
            ended: span.ended)
    }

    // MARK: - Leases

    /// The slots one gather operand holds, and the arrays built on them.
    public final class Lease {
        private let pool: Qwen4ExpertSlabPool
        private let slab: LayerSlab
        private let slots: [Int]
        /// Each expert's slot, which is its row in ``stacks``.
        public let slotOfExpert: [Int: Int32]
        private var pending: [MLXArray] = []
        private var completed = false

        fileprivate init(
            pool: Qwen4ExpertSlabPool, slab: LayerSlab, slots: [Int], slotOfExpert: [Int: Int32]
        ) {
            self.pool = pool
            self.slab = slab
            self.slots = slots
            self.slotOfExpert = slotOfExpert
        }

        /// The layer's three slabs.
        public var stacks: Qwen4MoE.ExpertStacks { slab.stacks }

        /// Arrays that read these slots lazily: they are evaluated before the
        /// slots can be reused.
        public func fence(_ arrays: [MLXArray]) {
            pending += arrays
        }

        /// Evaluate what was fenced (nothing for arrays already evaluated)
        /// and give the slots back.
        public func complete() {
            guard !completed else { return }
            completed = true
            if !pending.isEmpty { MLX.eval(pending) }
            pending = []
            pool.release(slots, in: slab, fences: [])
        }

        deinit {
            guard !completed else { return }
            pool.release(slots, in: slab, fences: pending)
        }
    }

    fileprivate func release(_ slots: [Int], in slab: LayerSlab, fences: [MLXArray]) {
        condition.lock()
        for slot in slots where slab.slots.indices.contains(slot) {
            slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1)
            slab.slots[slot].fences += fences
        }
        condition.broadcast()
        condition.unlock()
    }

    /// Evaluate `arrays` and drop them from every slot of `slab`. Called with
    /// the lock held; lets it go while MLX evaluates.
    private func complete(_ arrays: [MLXArray], in slab: LayerSlab) {
        condition.unlock()
        MLX.eval(arrays)
        staleFencesHook?()
        condition.lock()
        fenceCompletions += 1
        let done = Set(arrays.map { ObjectIdentifier($0) })
        for slot in slab.slots.indices {
            slab.slots[slot].fences.removeAll { done.contains(ObjectIdentifier($0)) }
        }
    }

    // MARK: - Slots

    /// A slot that may take a new expert, its fences completed, or nil when
    /// every slot is leased, filling or pinned by the caller. Empty slots
    /// first, then probationary LRU, then protected LRU (under `.lru` every
    /// occupied slot is probationary). Called with the lock held; may let it
    /// go to complete a fence.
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

    /// Promote a hit slot to the SLRU protected segment, demoting the oldest
    /// protected slot back to the MRU end of probationary if over capacity.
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
            tileEvictions += Qwen4ExpertProjection.allCases.count
        }
        slab.slots[slot].expert = expert
        slab.slots[slot].failed = false
        slab.slots[slot].fresh = true
        slab.slots[slot].protected = false
        slab.slotOfExpert[expert] = slot
        clock &+= 1
        slab.slots[slot].stamp = clock
    }

    private func evict(_ slot: Int, in slab: LayerSlab) {
        if let expert = slab.slots[slot].expert, slab.slotOfExpert[expert] == slot {
            slab.slotOfExpert[expert] = nil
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
        condition.unlock()
        guard !closed else { throw Qwen4Error.configuration("the held expert pool has been shut down") }
        guard let byProjection = geometry[layer] else {
            throw Qwen4Error.operatorInput("layer \(layer) has no routed experts")
        }
        // Allocated outside the lock: this evaluates MLX arrays, and the
        // readers that need the lock never need MLX.
        let made = try LayerSlab(layer: layer, width: width, geometry: byProjection)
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

    // MARK: - Keeping the slabs in memory

    /// Keeps every layer's slab in physical memory (`mlock`), making the
    /// decoder layers' slabs not yet made first, or lets them go. A refusal is per mapping and
    /// leaves the pool running on what was granted. `alongsideLockedBytes` is
    /// what the process already keeps wired by another request (the resident
    /// weights), for the `RLIMIT_MEMLOCK` the request raises.
    @discardableResult
    public func setLocksSlabs(
        _ locks: Bool, calls: Qwen4MemoryLockCalls = .system, alongsideLockedBytes: Int = 0
    ) throws -> Qwen4WeightLockOutcome? {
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
        // Ensure all decoder slabs exist first, then wire all slab regions in
        // one bounded-concurrency pass so multi-layer mlock overlaps cleanly.
        for layer in geometry.keys.sorted() where layer < decoderLayers {
            _ = try slabFor(layer, lockImmediately: false)
        }
        condition.lock()
        let regions = slabs.keys.sorted().flatMap { slabs[$0]!.regions } + (staging?.regions ?? [])
        condition.unlock()
        let outcome = Qwen4WeightLockOutcome.lock(
            regions, calls: calls, alreadyLockedBytes: alongsideLockedBytes)
        condition.lock()
        if lockError == nil { lockError = outcome.error }
        lockLimit = outcome.memlockLimitBytes
        condition.unlock()
        return lockOutcome
    }

    /// What keeping the slabs in memory asked and holds now; nil when the
    /// pool is not asked to.
    public var lockOutcome: Qwen4WeightLockOutcome? {
        condition.lock()
        defer { condition.unlock() }
        guard locksSlabs else { return nil }
        let regions = slabs.keys.sorted().flatMap { slabs[$0]!.regions } + (staging?.regions ?? [])
        return Qwen4WeightLockOutcome.state(
            of: regions, error: lockError, memlockLimitBytes: lockLimit)
    }

    /// Wires `slab` when the pool is asked to; records the first refusal.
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
        let outcome = Qwen4WeightLockOutcome.lock(
            slab.regions, calls: calls, alreadyLockedBytes: alongside + held)
        condition.lock()
        if lockError == nil { lockError = outcome.error }
        lockLimit = outcome.memlockLimitBytes
        condition.unlock()
    }

    /// Resize every layer's slab to `newWidth` between turns, when no lease
    /// is outstanding.
    ///
    /// Layers resize one at a time: allocate the new slab of `newWidth`, copy
    /// the `min(oldWidth, newWidth)` most recently used experts across through
    /// the slab pointers in recency order, drop the old slab, and clear MLX's
    /// cache before moving to the next layer. Peak resize transient is
    /// therefore one layer's new slab.
    public func resize(width newWidth: Int) throws {
        guard newWidth >= minimumWidth, newWidth <= maximumWidth else {
            throw Qwen4Error.configuration(
                "a held expert pool is \(minimumWidth) to \(maximumWidth) experts a layer; got "
                    + "\(newWidth)")
        }
        condition.lock()
        guard !shuttingDown else {
            condition.unlock()
            throw Qwen4Error.configuration("the held expert pool has been shut down")
        }
        for slab in slabs.values {
            if slab.slots.contains(where: { $0.leases > 0 }) {
                condition.unlock()
                throw Qwen4Error.configuration(
                    "cannot resize the held expert pool while a gather lease is outstanding")
            }
        }
        while slabs.values.contains(where: { $0.slots.contains(where: { $0.filling > 0 }) }) {
            guard !shuttingDown else {
                condition.unlock()
                throw Qwen4Error.configuration("the held expert pool has been shut down")
            }
            if slabs.values.contains(where: { $0.slots.contains(where: { $0.leases > 0 }) }) {
                condition.unlock()
                throw Qwen4Error.configuration(
                    "cannot resize the held expert pool while a gather lease is outstanding")
            }
            condition.wait()
        }
        let layers = slabs.keys.sorted()
        let allMatch = slabs.values.allSatisfy { $0.width == newWidth }
        if allMatch {
            self.width = newWidth
            condition.unlock()
            return
        }
        condition.unlock()

        for layer in layers {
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
            throw Qwen4Error.configuration("the held expert pool has been shut down")
        }
        guard let oldSlab = slabs[layer] else {
            condition.unlock()
            return
        }
        guard oldSlab.width != newWidth else {
            condition.unlock()
            return
        }
        if oldSlab.slots.contains(where: { $0.leases > 0 }) {
            condition.unlock()
            throw Qwen4Error.configuration(
                "cannot resize layer \(layer)'s held pool while a gather lease is outstanding")
        }
        while oldSlab.slots.contains(where: { $0.filling > 0 }) {
            guard !shuttingDown else {
                condition.unlock()
                throw Qwen4Error.configuration("the held expert pool has been shut down")
            }
            condition.wait()
        }
        let pending = oldSlab.slots.flatMap(\.fences)
        if !pending.isEmpty {
            complete(pending, in: oldSlab)
        }
        if oldSlab.slots.contains(where: { $0.leases > 0 }) {
            condition.unlock()
            throw Qwen4Error.configuration(
                "cannot resize layer \(layer)'s held pool while a gather lease is outstanding")
        }
        guard let byProjection = geometry[layer] else {
            condition.unlock()
            throw Qwen4Error.operatorInput("layer \(layer) has no routed experts")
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
        condition.unlock()

        let newSlab = try LayerSlab(layer: layer, width: newWidth, geometry: byProjection)
        lockIfAsked(newSlab)
        var protectedKept = 0
        for (newIndex, item) in kept.enumerated() {
            for projection in Qwen4ExpertProjection.allCases {
                let src = oldSlab.destination(slot: item.oldIndex, projection)
                let dst = newSlab.destination(slot: newIndex, projection)
                dst.packed.copyMemory(from: UnsafeRawBufferPointer(src.packed))
                dst.scales.copyMemory(from: UnsafeRawBufferPointer(src.scales))
                dst.biases.copyMemory(from: UnsafeRawBufferPointer(src.biases))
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
        condition.unlock()
        // What the pool lets go is not left wired, whoever still holds it.
        oldSlab.unlockAll()
    }

    /// Drop every slab and close every file. A pool that finished a run must
    /// not still hold them. A read in flight keeps its slab alive until it
    /// lands.
    public func shutdown() {
        condition.lock()
        shuttingDown = true
        let dropped = Array(slabs.values) + [staging].compactMap { $0 }
        slabs.removeAll(keepingCapacity: false)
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

    /// The slab of `layer`, made if it was not: the arrays a native decode
    /// pass binds once and names slots of (``Qwen4NativePass``).
    func slabStacks(layer: Int) throws -> Qwen4MoE.ExpertStacks {
        try slabFor(layer).stacks
    }

    // MARK: - Test seams

    /// The slot holding `expert` of `layer`, nil when it is not held.
    func slot(layer: Int, expert: Int) -> Int? {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer], let slot = slab.slotOfExpert[expert],
            slab.slots[slot].filling == 0
        else { return nil }
        return slot
    }

    /// Experts `layer` holds now.
    func heldExperts(layer: Int) -> Set<Int> {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer] else { return [] }
        return Set(slab.slots.compactMap { $0.filling == 0 ? $0.expert : nil })
    }

    /// Whether `expert` of `layer` is currently in the SLRU protected segment.
    func isProtected(layer: Int, expert: Int) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer], let slot = slab.slotOfExpert[expert],
            slab.slots[slot].filling == 0
        else { return false }
        return slab.slots[slot].protected
    }

    /// Snapshot of currently open primary and cached descriptors (test seam).
    func openDescriptorsSnapshot() -> (primary: [Int32], cached: [Int32]) {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        return (Array(descriptors.values), Array(cachedDescriptors.values))
    }

    /// Current ghost entries for `layer` in LRU-to-MRU order (test seam).
    func ghostEntries(layer: Int) -> [Int] {
        victimCache?.ghostEntries(layer: layer) ?? []
    }

    // MARK: - Reading

    /// Test seam: called on the reading thread before each read of one of
    /// `expert`'s tiles or its bundle at `layer`; what it throws is that
    /// read's failure. Set before the reads start.
    var readHook: ((_ layer: Int, _ expert: Int) throws -> Void)?
    /// Test seam: called after a slot's stale fences were evaluated, with
    /// the pool's lock not held.
    var staleFencesHook: (() -> Void)?

    /// One tile of `expert` of `layer` into `slot` of `slab` (the layer's
    /// own, or the staging slots), through ``fill``, timed when a profile
    /// asked.
    private func readTile(
        slab: LayerSlab, slot: Int, layer: Int, expert: Int, projection: Qwen4ExpertProjection,
        demand: Bool
    ) throws -> Int {
        try readHook?(layer, expert)
        readTimings?.beginRead()
        var length = 0
        defer { readTimings?.endRead(bytes: length, demand: demand) }
        length = try fill(layer, expert, projection, slab.destination(slot: slot, projection))
        return length
    }

    /// All three projections (`gate`, `up`, `down`) of one expert of
    /// `layer` read from its co-located `EXPB` bundle with a single 9-iovec
    /// `preadv` directly into the nine rows of `slot` of `slab` (the layer's
    /// own, or the staging slots).
    private func readBundle(
        slab: LayerSlab, slot: Int, layer: Int, expert: Int, demand: Bool,
        isGhostHit: Bool = false
    ) throws -> Int {
        try readHook?(layer, expert)
        readTimings?.beginRead()
        var length = 0
        defer { readTimings?.endRead(bytes: length, demand: demand) }
        guard let bundle = bundles[layer] else {
            throw Qwen4Error.artifact("layer \(layer) has no expert bundle")
        }
        let layout = bundle.layout
        guard (0..<layout.expertCount).contains(expert) else {
            throw Qwen4Error.operatorInput("expert \(expert) is outside 0..<\(layout.expertCount)")
        }
        let gateDst = slab.destination(slot: slot, .gate)
        let upDst = slab.destination(slot: slot, .up)
        let downDst = slab.destination(slot: slot, .down)
        let checks: [(ExpertBundleContainer.ProjectionLayout, TileDestination)] = [
            (layout.gate, gateDst),
            (layout.up, upDst),
            (layout.down, downDst),
        ]
        for (proj, dst) in checks {
            guard dst.packed.count == proj.packedBytes,
                dst.scales.count == proj.scaleBytes,
                dst.biases.count == proj.biasBytes
            else {
                throw Qwen4Error.artifact(
                    "layer \(layer) \(proj.slot.name): slot destination sizes do not match "
                        + "EXPB layout")
            }
        }
        let useCachedFD = victimCache?.routeRead(isGhostHit: isGhostHit) ?? false
        let timed = readTimings != nil
        let started = timed ? MonotonicClock.now() : 0
        let fd = try descriptor(bundle.reference, cached: useCachedFD)
        let opened = timed ? MonotonicClock.now() : 0
        let regions: [UnsafeMutableRawBufferPointer] = [
            gateDst.packed, gateDst.scales, gateDst.biases,
            upDst.packed, upDst.scales, upDst.biases,
            downDst.packed, downDst.scales, downDst.biases,
        ]
        try Self.readExactly(
            descriptor: fd, reference: bundle.reference, offset: layout.bundleOffset(expert),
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

    /// The file's descriptor, opened the first time a read needs it.
    /// When `cached` is true (only for v2 bundles under the Dual-FD UBC victim
    /// cache), opens a separate cached descriptor (`F_NOCACHE = 0`) lazily so
    /// warm re-misses can populate and hit clean OS page cache.
    private func descriptor(_ reference: String, cached: Bool = false) throws -> Int32 {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        guard !descriptorsClosed else {
            throw Qwen4Error.configuration("the held expert pool has been shut down")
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

    /// The container's read: the tile's three runs `preadv` into the slot's
    /// three rows, and their SHA-256, in the tile's order, checked against
    /// the header's digest of that tile when the pool verifies.
    private func readFromContainer(
        layer: Int, expert: Int, projection: Qwen4ExpertProjection, destination: TileDestination
    ) throws -> Int {
        guard let tile = tiles[layer]?[projection] else {
            throw Qwen4Error.artifact("layer \(layer) has no \(projection.rawValue) tiles")
        }
        let layout = tile.layout
        guard (0..<layout.tileCount).contains(expert) else {
            throw Qwen4Error.operatorInput("expert \(expert) is outside 0..<\(layout.tileCount)")
        }
        let g = layout.geometry
        guard destination.packed.count == g.packedBytes, destination.scales.count == g.scaleBytes,
            destination.biases.count == g.scaleBytes
        else {
            throw Qwen4Error.artifact(
                "layer \(layer) \(projection.rawValue): a slot of \(destination.packed.count) + "
                    + "\(destination.scales.count) + \(destination.biases.count) B for a "
                    + "\(layout.tileStride)-byte tile")
        }
        let timed = readTimings != nil
        let started = timed ? MonotonicClock.now() : 0
        let reference = tile.reference
        let descriptor = try descriptor(reference)
        let opened = timed ? MonotonicClock.now() : 0
        // The tile's three runs are back to back in the file: one `preadv`
        // into the three rows.
        try Self.readExactly(
            descriptor: descriptor, reference: reference, offset: layout.tileOffset(expert),
            into: [destination.packed, destination.scales, destination.biases])
        let read = timed ? MonotonicClock.now() : 0
        if verifiesTileDigests {
            try TileDigestCheck.verify(
                regions: [
                    UnsafeRawBufferPointer(destination.packed),
                    UnsafeRawBufferPointer(destination.scales),
                    UnsafeRawBufferPointer(destination.biases),
                ], layout: layout, tile: expert)
        }
        if let readTimings {
            readTimings.recordPhases(
                header: opened &- started, pread: read &- opened,
                digest: verifiesTileDigests ? MonotonicClock.now() &- read : 0)
        }
        return layout.tileStride
    }

    /// `regions`' bytes in order from `offset` on, with `preadv`, resumed
    /// after a short transfer; an error or the end of the file is refused.
    static func readExactly(
        descriptor: Int32, reference: String, offset: UInt64,
        into regions: [UnsafeMutableRawBufferPointer]
    ) throws {
        guard let start = off_t(exactly: offset) else {
            throw Qwen4Error.artifact("\(reference): an unrepresentable tile offset")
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

    // MARK: - The slab

    struct Slot {
        var expert: Int?
        /// Tiles still being read.
        var filling = 0
        var failed = false
        /// Read since a gather last leased it.
        var fresh = false
        /// In the SLRU protected segment (promoted on a cache hit).
        var protected = false
        var leases = 0
        var fences: [MLXArray] = []
        var stamp: UInt64 = 0
    }

    /// One layer's nine arrays, the mappings they adopted, and
    /// the slots they are cut into. Mutated only under the pool's lock.
    final class LayerSlab: @unchecked Sendable {
        struct Projection {
            let geometry: TileGeometry
            /// The mappings' addresses, which live as long as their arrays,
            /// which ``stacks`` holds.
            let packedBase: UnsafeMutableRawPointer
            let scaleBase: UnsafeMutableRawPointer
            let biasBase: UnsafeMutableRawPointer
        }

        let layer: Int
        let width: Int
        let stacks: Qwen4MoE.ExpertStacks
        let projections: [Qwen4ExpertProjection: Projection]
        let reservedBytes: UInt64
        /// The nine mappings the arrays adopted, which may be kept in memory.
        let regions: [Qwen4LockableRegion]
        var slots: [Slot]
        var slotOfExpert: [Int: Int] = [:]

        /// Unwires every mapping (a no-op for one not wired).
        func unlockAll() {
            for region in regions { region.unlock() }
        }

        init(layer: Int, width: Int, geometry: [Qwen4ExpertProjection: TileGeometry]) throws {
            self.layer = layer
            self.width = width
            var weights = [Qwen4ExpertProjection: AffineWeights]()
            var projections = [Qwen4ExpertProjection: Projection]()
            var regions = [Qwen4LockableRegion]()
            var reserved: UInt64 = 0
            for projection in Qwen4ExpertProjection.allCases {
                guard let g = geometry[projection] else {
                    throw Qwen4Error.artifact("layer \(layer) has no \(projection.rawValue) geometry")
                }
                let packedRow = g.rows > 0 ? g.packedBytes / g.rows : 0
                let scaleRow = g.rows > 0 ? g.scaleBytes / g.rows : 0
                guard g.rows > 0, g.packedBytes % g.rows == 0, packedRow % 4 == 0, packedRow > 0,
                    g.scaleBytes % g.rows == 0, scaleRow % 2 == 0, scaleRow > 0
                else {
                    throw Qwen4Error.artifact(
                        "layer \(layer) \(projection.rawValue): a tile of \(g.packedBytes) packed and "
                            + "\(g.scaleBytes) scale bytes over \(g.rows) rows is not a slab row")
                }
                func adopted(_ shape: [Int], _ dtype: DType, _ part: String) throws -> (
                    MLXArray, UnsafeMutableRawPointer, Qwen4LockableRegion
                ) {
                    let count = shape.reduce(1, *) * dtype.size
                    guard let region = Qwen4LockableRegion.anonymous(
                        byteCount: count, kind: "heldExperts")
                    else {
                        throw Qwen4Error.artifact(
                            "layer \(layer) \(projection.rawValue): the system did not map "
                                + "\(count) B for a slab")
                    }
                    let array = MLXArray(
                        rawPointer: region.pointer, shape, dtype: dtype,
                        finalizer: { region.free() })
                    // MLX copies memory it cannot wrap and frees it at once; a
                    // slab must be the mapping itself.
                    guard !region.isFreed else {
                        throw Qwen4Error.artifact(
                            "layer \(layer) \(projection.rawValue) \(part): MLX copied the slab "
                                + "instead of adopting it; refusing to run on a copy")
                    }
                    try Self.checkOwnership(
                        array, base: region.pointer, count: count,
                        name: "layer \(layer) \(projection.rawValue) \(part)")
                    return (array, region.pointer, region)
                }
                let packed = try adopted([width, g.rows, packedRow / 4], .uint32, "packed")
                let scales = try adopted([width, g.rows, scaleRow / 2], .bfloat16, "scales")
                let biases = try adopted([width, g.rows, scaleRow / 2], .bfloat16, "biases")
                regions += [packed.2, scales.2, biases.2]
                projections[projection] = Projection(
                    geometry: g, packedBase: packed.1, scaleBase: scales.1, biasBase: biases.1)
                weights[projection] = try AffineWeights(
                    packed: packed.0, scales: scales.0, biases: biases.0, groupSize: g.groupSize,
                    bits: g.bits)
                reserved += Qwen4ExpertSlabPool.reservedBytes(
                    width: width, packedBytes: g.packedBytes, scaleBytes: g.scaleBytes)
            }
            self.stacks = try Qwen4MoE.ExpertStacks(
                gate: weights[.gate]!, up: weights[.up]!, down: weights[.down]!)
            self.projections = projections
            self.regions = regions
            self.reservedBytes = reserved
            self.slots = Array(repeating: Slot(), count: width)
        }

        func destination(slot: Int, _ projection: Qwen4ExpertProjection) -> TileDestination {
            let p = projections[projection]!
            let g = p.geometry
            return TileDestination(
                packed: UnsafeMutableRawBufferPointer(
                    start: p.packedBase + slot * g.packedBytes, count: g.packedBytes),
                scales: UnsafeMutableRawBufferPointer(
                    start: p.scaleBase + slot * g.scaleBytes, count: g.scaleBytes),
                biases: UnsafeMutableRawBufferPointer(
                    start: p.biasBase + slot * g.scaleBytes, count: g.scaleBytes))
        }

        /// Write through the pointer, read through MLX: a pointer that is not
        /// the array's storage would make every read invisible to the gather.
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
                throw Qwen4Error.artifact(
                    "\(name): a write through the slab's pointer was not visible to MLX; refusing "
                        + "to run on a copy")
            }
        }
    }
}

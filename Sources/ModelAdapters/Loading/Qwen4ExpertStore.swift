import Foundation
import MLX
import MLXBridge
import StorageCore

/// Where a run's routed experts come from: a bounded pool of tiles read on
/// demand; a pool that holds each layer's recently routed experts across
/// tokens (``Qwen4ExpertSlabPool``), sized by the budget; or every expert
/// resident (the memory dial's last rung).
///
/// ## The pool is V4.1's
///
/// ``DeepSeekV41ExpertTilePool`` holds whole tiles keyed by unit, projection
/// and tile, reads them with bounded `pread`s on its own workers, checks each
/// tile's SHA-256 when asked to, and evicts the least recently used tile no
/// caller is reading. A Qwen4 tile is one expert's projection, packed values,
/// scales and biases back to back (design section 5.2), so a Qwen4 expert is
/// a V4.1 request whose "half" is the whole tile: its placement names the
/// packed run at offset 0 and, as the second run, the scales and biases
/// together, which are contiguous. Read whole or as the two runs, an entry is
/// the tile image, byte for byte. What differs from V4.1 is only above the
/// pool: a stack here is three affine arrays (packed, scales, biases) rather
/// than MXFP4's two, so the stacks are built here, not by
/// ``DeepSeekV41PooledExpertSource``.
public final class Qwen4ExpertStore: @unchecked Sendable {
    public let container: Qwen4Container
    /// The streaming tile pool (legacy v1 containers); nil when using v2
    /// co-located bundles, held slabs, or resident experts.
    public private(set) var pool: DeepSeekV41ExpertTilePool?
    /// The streaming bundle reader (v2 `EXPB` containers); nil otherwise.
    public private(set) var bundleStreamer: Qwen4BundledExpertStreamer?
    /// The pool that holds experts across tokens; nil otherwise.
    public private(set) var held: Qwen4ExpertSlabPool?
    private var layerOfUnit: [String: Int] = [:]
    private let streamingSlots: Int
    private let explicitQueueDepth: Int?
    private let streamingQueueDepth: Int
    private let verifiesTileDigests: Bool
    /// Whether expert tile descriptors bypass the OS file cache (`F_NOCACHE`).
    public let expertsBypassFileCache: Bool
    /// Whether v2 bundle misses use the Dual-FD Selective UBC Victim Cache
    /// when `expertsBypassFileCache` is true.
    public let expertsUseUBCVictimCache: Bool
    /// Eviction policy used by held slabs created by this store.
    public let expertCachePolicy: Qwen4ExpertCachePolicy
    /// The pool's own count of expert bytes read.
    public let readAccounting: DeepSeekV4ReadAccounting
    /// The pool's read timings, when a profile asked for them.
    public let readTimings: DeepSeekV41ExpertReadTimings?
    /// `[unit]` stacks of every expert, when pinned.
    private var resident: [String: Qwen4MoE.ExpertStacks] = [:]
    /// Whether a held pool's slabs are kept in memory, and how.
    private var locksHeld = false
    private var lockCalls: Qwen4MemoryLockCalls = .system
    private var alongsideLockedBytes = 0

    /// Whether this target builds for a mobile OS (iOS / iPadOS) rather than macOS.
    public static var isMobilePlatform: Bool {
        #if os(macOS)
            return false
        #else
            return true
        #endif
    }

    /// Default concurrent reader count for v2 (`EXPB`) expert bundles:
    /// `4` on iOS/iPadOS (preventing 6-core CPU/NAND oversubscription and
    /// scheduler starvation), and `min(16, max(8, activeProcessorCount))` on
    /// macOS (scaling across 8-16+ core Macs to saturate NVMe queue depth
    /// during single-row decode and multi-row MTP verify misses).
    public static func defaultBundledHeldReaderCount(
        activeProcessorCount: Int = ProcessInfo.processInfo.activeProcessorCount,
        isMobile: Bool = Qwen4ExpertStore.isMobilePlatform
    ) -> Int {
        if isMobile { return 4 }
        return Swift.min(16, Swift.max(8, activeProcessorCount))
    }

    /// Default reader thread QoS for Qwen4 expert I/O pools: `.userInitiated`
    /// on iOS/iPadOS (below the `.userInteractive` main decode thread so
    /// 6-core schedulers and heartbeat timers are not starved), and
    /// `.userInteractive` on macOS.
    public static func defaultReaderQoS(
        isMobile: Bool = Qwen4ExpertStore.isMobilePlatform
    ) -> DispatchQoS {
        isMobile ? .userInitiated : .userInteractive
    }

    /// Reader threads of a held pool.
    ///
    /// Legacy v1 containers split each expert across three projection files,
    /// so a decode miss issues up to `3 * expertsPerToken` concurrent reads.
    /// Co-located v2 (`EXPB`) bundles read all three projections of one expert
    /// from one layer file in a single `preadv`: when `queueDepth` is `nil`,
    /// scale to ``defaultBundledHeldReaderCount(activeProcessorCount:isMobile:)``
    /// (`4` on iOS/iPadOS, `min(16, max(8, activeProcessorCount))` on macOS);
    /// when a caller supplies an explicit positive `queueDepth` override, honor
    /// it verbatim (`max(1, explicit)`).
    static func heldReaderCount(
        queueDepth: Int? = nil,
        config: Qwen4Config,
        isBundled: Bool = false,
        activeProcessorCount: Int = ProcessInfo.processInfo.activeProcessorCount,
        isMobile: Bool = Qwen4ExpertStore.isMobilePlatform
    ) -> Int {
        if isBundled {
            if let explicit = queueDepth {
                return Swift.max(1, explicit)
            }
            return defaultBundledHeldReaderCount(
                activeProcessorCount: activeProcessorCount, isMobile: isMobile)
        }
        return Swift.max(
            queueDepth ?? 1, Qwen4ExpertProjection.allCases.count * config.expertsPerToken)
    }

    /// Concurrency configured for the currently active held pool; 0 without one.
    public private(set) var activeHeldReaderCount = 0

    /// Active reader concurrency of the store: the held pool's reader count
    /// when held, the streaming reader's queue depth when streaming, or `nil`
    /// when every routed expert is resident.
    public var activeReaderCount: Int? {
        if isResident { return nil }
        return held != nil ? activeHeldReaderCount : streamingQueueDepth
    }

    /// - Parameters:
    ///   - slots: pool slots, in tiles; at least three, one projection each.
    ///   - queueDepth: optional explicit reader concurrency override; `nil`
    ///     uses ``defaultBundledHeldReaderCount(activeProcessorCount:isMobile:)``.
    ///   - verifiesTileDigests: read whole tiles and check each tile's SHA-256.
    ///   - readTimings: time the pool's reads (profiling only).
    public init(
        container: Qwen4Container, slots: Int, queueDepth: Int? = nil, verifiesTileDigests: Bool,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        expertsBypassFileCache: Bool = false,
        expertsUseUBCVictimCache: Bool = false,
        cachePolicy: Qwen4ExpertCachePolicy = .slru
    ) throws {
        guard slots >= 3 else {
            throw Qwen4Error.configuration("an expert pool needs at least three slots, got \(slots)")
        }
        let accounting = DeepSeekV4ReadAccounting()
        let resolvedStreamingDepth =
            queueDepth.map { Swift.max(1, $0) } ?? Self.defaultBundledHeldReaderCount()
        self.container = container
        self.streamingSlots = slots
        self.explicitQueueDepth = queueDepth
        self.streamingQueueDepth = resolvedStreamingDepth
        self.verifiesTileDigests = verifiesTileDigests
        self.expertsBypassFileCache = expertsBypassFileCache
        self.expertsUseUBCVictimCache = expertsUseUBCVictimCache
        self.expertCachePolicy = cachePolicy
        readAccounting = accounting
        self.readTimings = readTimings
        if !container.expertBundles.isEmpty {
            bundleStreamer = Qwen4BundledExpertStreamer(
                container: container, slots: slots, queueDepth: resolvedStreamingDepth,
                verifiesTileDigests: verifiesTileDigests, readAccounting: accounting,
                readTimings: readTimings, bypassesFileCache: expertsBypassFileCache,
                usesUBCVictimCache: expertsUseUBCVictimCache,
                readerQoS: Self.defaultReaderQoS())
        } else {
            bundleStreamer = nil
        }
        if !container.expertLayouts.isEmpty {
            pool = try DeepSeekV41ExpertTilePool(
                slots: slots, queueDepth: resolvedStreamingDepth, fileAccess: container.fileAccess,
                verifiesTileDigests: verifiesTileDigests, readAccounting: accounting,
                readTimings: readTimings, bypassesFileCache: expertsBypassFileCache)
        } else {
            pool = nil
        }
        held = nil
        for (layer, unit) in container.routedExpertUnits.enumerated() {
            layerOfUnit[unit] = layer
        }
    }

    /// Each layer's `heldExpertsPerLayer` most recently routed experts held
    /// across tokens, in slabs a gather reads in place.
    public init(
        container: Qwen4Container, heldExpertsPerLayer: Int, streamingSlots: Int? = nil,
        queueDepth: Int? = nil, verifiesTileDigests: Bool,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        expertsBypassFileCache: Bool = false,
        expertsUseUBCVictimCache: Bool = false,
        cachePolicy: Qwen4ExpertCachePolicy = .slru
    ) throws {
        let accounting = DeepSeekV4ReadAccounting()
        let resolvedStreamingDepth =
            queueDepth.map { Swift.max(1, $0) } ?? Self.defaultBundledHeldReaderCount()
        self.container = container
        self.streamingSlots = streamingSlots ?? 3 * container.config.expertsPerToken
        self.explicitQueueDepth = queueDepth
        self.streamingQueueDepth = resolvedStreamingDepth
        self.verifiesTileDigests = verifiesTileDigests
        self.expertsBypassFileCache = expertsBypassFileCache
        self.expertsUseUBCVictimCache = expertsUseUBCVictimCache
        self.expertCachePolicy = cachePolicy
        readAccounting = accounting
        self.readTimings = readTimings
        pool = nil
        bundleStreamer = nil
        let readerCount = Self.heldReaderCount(
            queueDepth: queueDepth, config: container.config,
            isBundled: !container.expertBundles.isEmpty)
        held = try Qwen4ExpertSlabPool(
            container: container, width: heldExpertsPerLayer,
            queueDepth: readerCount,
            verifiesTileDigests: verifiesTileDigests, readAccounting: accounting,
            readTimings: readTimings, bypassesFileCache: expertsBypassFileCache,
            usesUBCVictimCache: expertsUseUBCVictimCache,
            cachePolicy: cachePolicy,
            readerQoS: Self.defaultReaderQoS())
        activeHeldReaderCount = readerCount
        for (layer, unit) in container.routedExpertUnits.enumerated() {
            layerOfUnit[unit] = layer
        }
    }

    /// Every routed expert of every layer resident, read once now, and the
    /// MTP head's when `includingMTP` asks and the container carries them.
    public init(residentFrom container: Qwen4Container, includingMTP: Bool = false) throws {
        self.container = container
        self.streamingSlots = 0
        self.explicitQueueDepth = nil
        self.streamingQueueDepth = 0
        self.verifiesTileDigests = true
        self.expertsBypassFileCache = false
        self.expertsUseUBCVictimCache = false
        self.expertCachePolicy = .slru
        readAccounting = DeepSeekV4ReadAccounting()
        readTimings = nil
        pool = nil
        bundleStreamer = nil
        held = nil
        for unit in includingMTP
            ? container.routedExpertUnits : Array(container.routedExpertUnits.prefix(container.config.numberOfLayers))
        {
            resident[unit] = try Self.wholeStacks(container: container, unit: unit)
        }
    }

    deinit {
        pool?.shutdown()
        bundleStreamer?.shutdown()
        held?.shutdown()
    }

    /// Bytes the resident stacks hold.
    public var residentBytes: Int {
        resident.values.reduce(0) { total, stacks in
            total + [stacks.gate, stacks.up, stacks.down].reduce(0) {
                $0 + $1.packed.nbytes + $1.scales.nbytes + $1.biases.nbytes
            }
        }
    }

    public var isResident: Bool { pool == nil && bundleStreamer == nil && held == nil }

    /// Stated slot capacity of whichever streaming backend is active (`pool` or
    /// `bundleStreamer`), or `nil` when held or resident.
    public var streamingPoolSlots: Int? { pool?.slots ?? bundleStreamer?.slots }

    /// Read `unit`'s every routed expert into the resident stacks, when
    /// every expert is resident and the unit is not yet (the MTP head's,
    /// for a model that starts drafting).
    func makeResident(unit: String) throws {
        guard isResident, resident[unit] == nil else { return }
        resident[unit] = try Self.wholeStacks(container: container, unit: unit)
    }

    /// Experts each layer holds across tokens; 0 without a held pool.
    public var heldExpertsPerLayer: Int { held?.width ?? 0 }

    /// Active eviction policy of the held pool; nil without a held pool.
    public var heldCachePolicy: Qwen4ExpertCachePolicy? { held?.cachePolicy }

    /// What the held pool's slabs reserve so far.
    public var heldBytes: UInt64 { held?.allocatedBytes ?? 0 }

    /// The phase the pool counts reads and hits against.
    public var countingPhase: DeepSeekV41ExpertCountingPhase {
        get { held?.countingPhase ?? bundleStreamer?.countingPhase ?? pool?.countingPhase ?? .prefill }
        set {
            pool?.countingPhase = newValue
            bundleStreamer?.countingPhase = newValue
            held?.countingPhase = newValue
        }
    }

    /// Tiles read and found resident in `phase`; nil when every expert is
    /// resident.
    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts? {
        if let held { return held.tileCounts(phase) }
        switch (bundleStreamer, pool) {
        case let (b?, p?):
            let bc = b.tileCounts(phase)
            let pc = p.tileCounts(phase)
            return DeepSeekV41ExpertTileCounts(reads: bc.reads + pc.reads, hits: bc.hits + pc.hits)
        case let (b?, nil):
            return b.tileCounts(phase)
        case let (nil, p?):
            return p.tileCounts(phase)
        case (nil, nil):
            return nil
        }
    }

    /// The expert reads that landed since the last call, from the held pool
    /// or the v2 streamer, and a new window begun. Nil where they are not
    /// counted: every expert resident, or v1 tiles streamed through V4.1's
    /// pool.
    public func takeExpertReadWindow() -> Qwen4ExpertReadWindow? {
        if let held { return held.takeReadWindow() }
        guard pool == nil, let bundleStreamer else { return nil }
        return bundleStreamer.takeReadWindow()
    }

    /// Tiles evicted from the held pool so far; 0 without one.
    public var tileEvictions: Int { held?.tileEvictions ?? 0 }

    /// Dual-FD Selective UBC Victim Cache telemetry from the active v2 reader,
    /// or `nil` when experts are resident or streamed from v1 tiles.
    public var ubcVictimCacheStats: Qwen4UBCVictimCacheStats? {
        if let held { return held.ubcVictimCacheStats }
        if let bundleStreamer { return bundleStreamer.ubcVictimCacheStats }
        return nil
    }

    /// Switch between a held slab pool (`newWidth >= expertsPerToken`) and the
    /// streaming pool (`newWidth == 0`) between turns, or resize an active
    /// held pool in place. No lease may be outstanding.
    public func setHeldExpertsPerLayer(_ newWidth: Int, streamingSlots: Int? = nil) throws {
        if isResident {
            guard newWidth == 0 else {
                throw Qwen4Error.configuration(
                    "cannot size a held expert pool when every routed expert is resident")
            }
            return
        }
        let config = container.config
        guard newWidth == 0
            || (newWidth >= config.expertsPerToken && newWidth <= config.routedExpertCount)
        else {
            throw Qwen4Error.configuration(
                "a held expert pool is \(config.expertsPerToken) to \(config.routedExpertCount) "
                    + "experts a layer, or 0 to stream; got \(newWidth)")
        }
        let slots = streamingSlots ?? self.streamingSlots
        let phase = countingPhase
        if newWidth == 0 {
            guard slots >= 3 else {
                throw Qwen4Error.configuration(
                    "an expert pool needs at least three slots, got \(slots)")
            }
            if held == nil, streamingPoolSlots == slots {
                return
            }
            held?.shutdown()
            held = nil
            activeHeldReaderCount = 0
            pool?.shutdown()
            pool = nil
            bundleStreamer?.shutdown()
            bundleStreamer = nil
            MLX.Memory.clearCache()
            if !container.expertBundles.isEmpty {
                let made = Qwen4BundledExpertStreamer(
                    container: container, slots: slots, queueDepth: streamingQueueDepth,
                    verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
                    readTimings: readTimings, bypassesFileCache: expertsBypassFileCache,
                    usesUBCVictimCache: expertsUseUBCVictimCache,
                    readerQoS: Self.defaultReaderQoS())
                made.countingPhase = phase
                bundleStreamer = made
            }
            if !container.expertLayouts.isEmpty {
                let made = try DeepSeekV41ExpertTilePool(
                    slots: slots, queueDepth: streamingQueueDepth, fileAccess: container.fileAccess,
                    verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
                    readTimings: readTimings, bypassesFileCache: expertsBypassFileCache)
                made.countingPhase = phase
                pool = made
            }
            return
        }
        if let existingHeld = held {
            try existingHeld.resize(width: newWidth)
            return
        }
        pool?.shutdown()
        pool = nil
        bundleStreamer?.shutdown()
        bundleStreamer = nil
        MLX.Memory.clearCache()
        let readerCount = Self.heldReaderCount(
            queueDepth: explicitQueueDepth, config: config,
            isBundled: !container.expertBundles.isEmpty)
        let made = try Qwen4ExpertSlabPool(
            container: container, width: newWidth,
            queueDepth: readerCount,
            verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
            readTimings: readTimings, bypassesFileCache: expertsBypassFileCache,
            usesUBCVictimCache: expertsUseUBCVictimCache,
            cachePolicy: expertCachePolicy,
            readerQoS: Self.defaultReaderQoS())
        made.countingPhase = phase
        held = made
        activeHeldReaderCount = readerCount
        if stagesGuesses {
            try made.setStagingSlots(config.expertsPerToken)
        }
        if locksHeld {
            try made.setLocksSlabs(
                true, calls: lockCalls, alongsideLockedBytes: alongsideLockedBytes)
        }
    }

    /// Keeps the held pool's slabs in physical memory from now on, a pool
    /// made later included, or lets them go
    /// (``Qwen4ExpertSlabPool/setLocksSlabs(_:calls:alongsideLockedBytes:)``).
    /// Without a held pool it only records the request.
    @discardableResult
    public func setLocksHeldExperts(
        _ locks: Bool, calls: Qwen4MemoryLockCalls = .system, alongsideLockedBytes: Int = 0
    ) throws -> Qwen4WeightLockOutcome? {
        locksHeld = locks
        lockCalls = calls
        self.alongsideLockedBytes = alongsideLockedBytes
        return try held?.setLocksSlabs(
            locks, calls: calls, alongsideLockedBytes: alongsideLockedBytes)
    }

    /// What keeping the held pool in memory asked and holds now; nil when
    /// not asked or without a held pool.
    public var heldExpertLock: Qwen4WeightLockOutcome? { held?.lockOutcome }

    /// One expert's projection as the pool addresses it.
    func request(
        unit: String, projection: Qwen4ExpertProjection, expert: Int
    ) throws -> DeepSeekV41ExpertTilePool.Request {
        guard let layout = container.expertLayouts[unit]?[projection] else {
            throw Qwen4Error.artifact("\(unit) has no \(projection.rawValue) tiles")
        }
        guard (0..<layout.tileCount).contains(expert) else {
            throw Qwen4Error.operatorInput("expert \(expert) is outside 0..<\(layout.tileCount)")
        }
        let g = layout.geometry
        let file = try container.manifest.tileFile(unit: unit, kind: projection.rawValue)
        let placement = DeepSeekV41ExpertPlacement(
            expert: expert, projection: projection.poolProjection,
            fileReference: container.reference(file.path), tile: expert, half: 0, rows: g.rows,
            columns: g.cols, tileOffset: layout.tileOffset(expert), tileStride: layout.tileStride,
            packedOffsetInTile: 0, packedBytes: g.packedBytes,
            scaleOffsetInTile: layout.scaleOffsetInTile, scaleBytes: 2 * g.scaleBytes,
            scaleGroupSize: g.groupSize)
        guard let pool else { throw Qwen4Error.configuration("no expert pool") }
        return .init(
            key: .init(
                unit: unit, projection: projection.poolProjection, tile: expert,
                half: pool.holdsWholeTiles ? nil : 0),
            placement: placement)
    }

    /// Whether the held pool keeps a staging area for the native pass's
    /// guesses (``Qwen4ExpertSlabPool/setStagingSlots(_:)``), `k` slots,
    /// from now on, a pool made later included. Without a held pool it only
    /// records the request.
    public func setStagesGuesses(_ stages: Bool) throws {
        stagesGuesses = stages
        try held?.setStagingSlots(stages ? container.config.expertsPerToken : 0)
    }

    /// Whether ``setStagesGuesses(_:)`` asked for a staging area.
    public private(set) var stagesGuesses = false

    /// What the held pool's staging area reserves; 0 without one.
    public var stagingBytes: UInt64 { held?.stagingBytes ?? 0 }

    /// What the native pass's guessed reads did since the held pool opened;
    /// nil without a held pool.
    public var stagingCounts: Qwen4ExpertSlabPool.StagingCounts? { held?.stagingCounts }

    /// Over a held pool with a staging area: reads `experts` of `unit` that
    /// the layer does not hold before its routing is known
    /// (``Qwen4ExpertSlabPool/stage(layer:experts:)``); returns at once.
    /// Nothing otherwise.
    public func stage(unit: String, experts: [Int]) throws {
        guard let held else { return }
        try held.stage(layer: try layer(of: unit), experts: experts)
    }

    /// Orders `unit`'s held slab recency stamps and SLRU protected flags from
    /// a completed prefill pass's expert ranking without extra I/O or memory.
    func seedPrefillResidency(unit: String, rankedExperts: [Int], multiHitCount: Int) {
        guard let held, let layerIndex = layerOfUnit[unit] else { return }
        held.seedPrefillResidency(
            layer: layerIndex, rankedExperts: rankedExperts, multiHitCount: multiHitCount)
    }

    /// Queue the reads of `experts`' three projections; returns at once.
    public func prefetch(unit: String, experts: [Int]) throws {
        if let held {
            try held.prefetch(layer: try layer(of: unit), experts: experts)
            return
        }
        if let bundleStreamer, container.expertBundles[unit] != nil {
            try bundleStreamer.prefetch(unit: unit, experts: experts)
            return
        }
        guard let pool else { return }
        var requests = [DeepSeekV41ExpertTilePool.Request]()
        for projection in Qwen4ExpertProjection.allCases {
            for expert in experts.sorted() {
                requests.append(try request(unit: unit, projection: projection, expert: expert))
            }
        }
        pool.prefetch(requests)
    }

    /// The three stacks a gather multiplies, and each expert's slot in them.
    ///
    /// Pooled: a stack of exactly `experts`, in the order given, assembled into
    /// a reusable page-aligned buffer adopted by MLX without an extra copy, so
    /// the pool may evict the tiles as soon as this returns and reclaims the
    /// stack buffer when MLX finalizes its arrays. Resident: the unit's whole
    /// stacks, where an expert's slot is its id.
    ///
    /// `clock`, when given, takes the tiles' waits and copies: the same
    /// brackets the profile takes, without its forcing points.
    public func stacks(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil
    ) throws -> (stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32]) {
        try stacks(unit: unit, experts: experts, profile: profile, clock: nil)
    }

    func stacks(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil,
        clock: Qwen4PassClock?
    ) throws -> (stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32]) {
        guard !experts.isEmpty else { throw Qwen4Error.operatorInput("no experts to stack") }
        if held != nil {
            // The held slabs are lent only to a lease; a caller that wants
            // stacks of its own gets the experts' rows copied out.
            let operand = try self.operand(
                unit: unit, experts: experts, profile: profile, clock: clock)
            let order = experts.map { operand.slot[$0]! }
            let rows = MLXArray(order)
            func copied(_ weights: AffineWeights) throws -> AffineWeights {
                try AffineWeights(
                    packed: take(weights.packed, rows, axis: 0),
                    scales: take(weights.scales, rows, axis: 0),
                    biases: take(weights.biases, rows, axis: 0), groupSize: weights.groupSize,
                    bits: weights.bits)
            }
            let stacks = try Qwen4MoE.ExpertStacks(
                gate: try copied(operand.stacks.gate), up: try copied(operand.stacks.up),
                down: try copied(operand.stacks.down))
            operand.fence([
                stacks.gate.packed, stacks.gate.scales, stacks.gate.biases, stacks.up.packed,
                stacks.up.scales, stacks.up.biases, stacks.down.packed, stacks.down.scales,
                stacks.down.biases,
            ])
            operand.complete()
            var slot = [Int: Int32]()
            for (index, expert) in experts.enumerated() { slot[expert] = Int32(index) }
            return (stacks, slot)
        }
        if let whole = resident[unit] {
            return (whole, Dictionary(uniqueKeysWithValues: experts.map { ($0, Int32($0)) }))
        }
        if let bundleStreamer, container.expertBundles[unit] != nil {
            return try bundleStreamer.stacks(
                unit: unit, experts: experts, profile: profile, clock: clock)
        }
        var projections = [Qwen4ExpertProjection: AffineWeights]()
        for projection in Qwen4ExpertProjection.allCases {
            projections[projection] = try stack(
                unit: unit, projection: projection, experts: experts, profile: profile,
                clock: clock)
        }
        let stacks = try Qwen4MoE.ExpertStacks(
            gate: projections[.gate]!, up: projections[.up]!, down: projections[.down]!)
        var slot = [Int: Int32]()
        for (index, expert) in experts.enumerated() { slot[expert] = Int32(index) }
        return (stacks, slot)
    }

    /// The stacks a native decode pass binds for `unit` once: every routed
    /// expert when they are resident (slot `e` is expert `e`), or the held
    /// pool's slab, whose slots a step names; nil when they are streamed.
    func nativeStacks(unit: String) throws -> (stacks: Qwen4MoE.ExpertStacks, resident: Bool)? {
        if let whole = resident[unit] { return (whole, true) }
        if let held { return (try held.slabStacks(layer: try layer(of: unit)), false) }
        return nil
    }

    /// The operand a gather multiplies: the stacks, each expert's slot in
    /// them, and, over a held pool, the lease that keeps those slots until
    /// the gathers built on them are evaluated (``Qwen4ExpertOperand/complete()``).
    public func operand(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil
    ) throws -> Qwen4ExpertOperand {
        try operand(unit: unit, experts: experts, profile: profile, clock: nil)
    }

    func operand(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil,
        clock: Qwen4PassClock?, prefetched: Bool = false
    ) throws -> Qwen4ExpertOperand {
        guard let held else {
            let built = try stacks(unit: unit, experts: experts, profile: profile, clock: clock)
            return Qwen4ExpertOperand(stacks: built.stacks, slot: built.slot, lease: nil)
        }
        let timed = profile != nil || clock != nil
        let asked = timed ? MonotonicClock.now() : 0
        let lease = try held.acquire(
            layer: try layer(of: unit), experts: experts, prefetched: prefetched)
        let waitNanoseconds = timed ? MonotonicClock.now() &- asked : 0
        if let profile {
            profile.countTileRequests(Qwen4ExpertProjection.allCases.count * experts.count)
            profile.carve(.expertWait, nanoseconds: waitNanoseconds)
        }
        clock?.add(\.expertWaitSeconds, nanoseconds: waitNanoseconds)
        return Qwen4ExpertOperand(stacks: lease.stacks, slot: lease.slotOfExpert, lease: lease)
    }

    /// Over a held pool: the experts of `experts` whose slots are already
    /// filled, leased now without reading or waiting, and the rest, still
    /// being read (or not yet queued), for ``operand(unit:experts:profile:clock:prefetched:)``
    /// to take once they land. Nil without a held pool.
    func heldOperand(
        unit: String, experts: [Int], clock: Qwen4PassClock?
    ) throws -> (ready: Qwen4ExpertOperand?, pending: [Int])? {
        guard let held else { return nil }
        let asked = clock == nil ? 0 : MonotonicClock.now()
        let acquired = try held.acquireHeld(layer: try layer(of: unit), experts: experts)
        if let clock { clock.add(\.expertWaitSeconds, nanoseconds: MonotonicClock.now() &- asked) }
        let ready = acquired.lease.map {
            Qwen4ExpertOperand(stacks: $0.stacks, slot: $0.slotOfExpert, lease: $0)
        }
        return (ready, acquired.pending)
    }

    private func layer(of unit: String) throws -> Int {
        guard let layer = layerOfUnit[unit] else {
            throw Qwen4Error.operatorInput("\(unit) is not a layer with routed experts")
        }
        return layer
    }

    /// Page-aligned layout of one Qwen4 gather operand (`packed | scales | biases`)
    /// inside a single reusable ``AlignedBuffer``.
    struct StackLayout {
        let packedStride: Int
        let scaleStride: Int
        let biasStride: Int
        let scaleOffset: Int
        let biasOffset: Int
        let totalBytes: Int

        init(experts: Int, geometry g: TileGeometry) throws {
            guard experts >= 1, g.packedBytes > 0, g.scaleBytes > 0, g.biasBytes > 0,
                (g.cols * g.bits) % 32 == 0
            else {
                throw Qwen4Error.artifact(
                    "invalid Qwen4 expert stack geometry: \(experts) experts, "
                        + "\(g.rows)x\(g.cols) at \(g.bits) bits")
            }
            packedStride = g.packedBytes
            scaleStride = g.scaleBytes
            biasStride = g.biasBytes
            let page = AlignedBuffer.pageSize
            func roundUp(_ value: Int) -> Int { (value + page - 1) / page * page }
            scaleOffset = roundUp(experts * packedStride)
            biasOffset = scaleOffset + roundUp(experts * scaleStride)
            totalBytes = biasOffset + roundUp(experts * biasStride)
        }
    }

    /// One page-aligned allocation shared by three adopted `MLXArray`s
    /// (`packed`, `scales`, `biases`), returned to the pool when all three
    /// finalizers have run.
    private final class AdoptedStack: @unchecked Sendable {
        private let lock = NSLock()
        private var buffer: AlignedBuffer?
        private var holds: Int
        private weak var pool: DeepSeekV41ExpertTilePool?

        init(buffer: AlignedBuffer, holds: Int, pool: DeepSeekV41ExpertTilePool) {
            self.buffer = buffer
            self.holds = holds
            self.pool = pool
        }

        func release() {
            lock.lock()
            holds -= 1
            let spare = holds <= 0 ? buffer : nil
            if holds <= 0 { buffer = nil }
            lock.unlock()
            if let spare { pool?.returnOperandBuffer(spare) }
        }
    }

    private func stack(
        unit: String, projection: Qwen4ExpertProjection, experts: [Int],
        profile: Qwen4DecodeProfile? = nil, clock: Qwen4PassClock? = nil
    ) throws -> AffineWeights {
        let timed = profile != nil || clock != nil
        guard let pool, let layout = container.expertLayouts[unit]?[projection] else {
            throw Qwen4Error.artifact("\(unit) has no \(projection.rawValue) tiles")
        }
        let g = layout.geometry
        let count = experts.count
        let stackLayout = try StackLayout(experts: count, geometry: g)
        let allocated = timed ? MonotonicClock.now() : 0
        let buffer = try pool.takeOperandBuffer(atLeast: stackLayout.totalBytes)
        var ownedBuffer: AlignedBuffer? = buffer
        defer {
            if let unowned = ownedBuffer {
                pool.returnOperandBuffer(unowned)
            }
        }
        let base = buffer.pointer
        let scaleBase = base + stackLayout.scaleOffset
        let biasBase = base + stackLayout.biasOffset
        var copyNanoseconds: UInt64 = 0
        var waitNanoseconds: UInt64 = 0
        if timed { copyNanoseconds = MonotonicClock.now() &- allocated }
        profile?.countTileRequests(count)
        let whole = pool.holdsWholeTiles
        let expectedBytes = whole ? layout.tileStride : g.packedBytes + g.scaleBytes + g.biasBytes
        let scaleSourceOffset = whole ? layout.scaleOffsetInTile : g.packedBytes
        let biasSourceOffset =
            whole
            ? (layout.biasOffsetInTile ?? (layout.scaleOffsetInTile + g.scaleBytes))
            : (g.packedBytes + g.scaleBytes)
        // Ascending by tile, so the reads walk the file forward.
        for slot in experts.indices.sorted(by: { experts[$0] < experts[$1] }) {
            let asked = timed ? MonotonicClock.now() : 0
            var bodyStart: UInt64 = 0
            var bodyEnd: UInt64 = 0
            defer {
                if timed, bodyStart != 0 {
                    copyNanoseconds &+= bodyEnd &- bodyStart
                    waitNanoseconds &+= bodyStart &- asked
                }
            }
            try pool.withTile(try request(unit: unit, projection: projection, expert: experts[slot])) {
                bytes in
                if timed { bodyStart = MonotonicClock.now() }
                defer { if timed { bodyEnd = MonotonicClock.now() } }
                guard let source = bytes.baseAddress, bytes.count == expectedBytes,
                    scaleSourceOffset + g.scaleBytes <= bytes.count,
                    biasSourceOffset + g.biasBytes <= bytes.count
                else {
                    throw Qwen4Error.artifact(
                        "the pool handed \(bytes.count) bytes for a \(expectedBytes)-byte tile")
                }
                (base + slot * stackLayout.packedStride).copyMemory(
                    from: source, byteCount: g.packedBytes)
                (scaleBase + slot * stackLayout.scaleStride).copyMemory(
                    from: source + scaleSourceOffset, byteCount: g.scaleBytes)
                (biasBase + slot * stackLayout.biasStride).copyMemory(
                    from: source + biasSourceOffset, byteCount: g.biasBytes)
            }
        }
        if let profile {
            profile.carve(.expertWait, nanoseconds: waitNanoseconds)
            profile.carve(.expertCopy, nanoseconds: copyNanoseconds)
        }
        clock?.add(\.expertWaitSeconds, nanoseconds: waitNanoseconds)
        let arrays = clock == nil ? 0 : MonotonicClock.now()
        ownedBuffer = nil
        let holder = AdoptedStack(buffer: buffer, holds: 3, pool: pool)
        let weights = try AffineWeights.adopting(
            packedPointer: base,
            scalesPointer: scaleBase,
            biasesPointer: biasBase,
            scaleDType: .bfloat16,
            experts: count,
            outFeatures: g.rows,
            inFeatures: g.cols,
            groupSize: g.groupSize,
            bits: g.bits,
            packedFinalizer: { holder.release() },
            scalesFinalizer: { holder.release() },
            biasesFinalizer: { holder.release() })
        clock?.add(
            \.expertCopySeconds,
            nanoseconds: copyNanoseconds &+ (clock == nil ? 0 : MonotonicClock.now() &- arrays))
        return weights
    }

    static func affine(
        packed: [UInt8], scales: [UInt8], biases: [UInt8], count: Int, _ g: TileGeometry
    ) throws -> AffineWeights {
        let packedRowBytes = g.packedBytes / g.rows
        let scaleRowBytes = g.scaleBytes / g.rows
        return try AffineWeights(
            packed: MLXArray(packed, [count, g.rows, packedRowBytes]).view(dtype: .uint32),
            scales: MLXArray(scales, [count, g.rows, scaleRowBytes]).view(dtype: .bfloat16),
            biases: MLXArray(biases, [count, g.rows, scaleRowBytes]).view(dtype: .bfloat16),
            groupSize: g.groupSize, bits: g.bits)
    }

    /// A unit's routed experts read whole and laid out as stacks (v2 bundle or
    /// legacy v1 three tile files).
    static func wholeStacks(container: Qwen4Container, unit: String) throws
        -> Qwen4MoE.ExpertStacks
    {
        if let bundleLayout = container.expertBundles[unit],
            let bundleFile = container.manifest.bundleFile(unit: unit)
        {
            let count = bundleLayout.expertCount
            let gateG = bundleLayout.gate.geometry
            let upG = bundleLayout.up.geometry
            let downG = bundleLayout.down.geometry
            var gP = [UInt8](repeating: 0, count: count * gateG.packedBytes)
            var gS = [UInt8](repeating: 0, count: count * gateG.scaleBytes)
            var gB = [UInt8](repeating: 0, count: count * gateG.biasBytes)
            var uP = [UInt8](repeating: 0, count: count * upG.packedBytes)
            var uS = [UInt8](repeating: 0, count: count * upG.scaleBytes)
            var uB = [UInt8](repeating: 0, count: count * upG.biasBytes)
            var dP = [UInt8](repeating: 0, count: count * downG.packedBytes)
            var dS = [UInt8](repeating: 0, count: count * downG.scaleBytes)
            var dB = [UInt8](repeating: 0, count: count * downG.biasBytes)

            try container.fileAccess.withDescriptor(container.reference(bundleFile.path)) {
                descriptor in
                try gP.withUnsafeMutableBytes { gPBuf in
                    try gS.withUnsafeMutableBytes { gSBuf in
                        try gB.withUnsafeMutableBytes { gBBuf in
                            try uP.withUnsafeMutableBytes { uPBuf in
                                try uS.withUnsafeMutableBytes { uSBuf in
                                    try uB.withUnsafeMutableBytes { uBBuf in
                                        try dP.withUnsafeMutableBytes { dPBuf in
                                            try dS.withUnsafeMutableBytes { dSBuf in
                                                try dB.withUnsafeMutableBytes { dBBuf in
                                                    for expert in 0..<count {
                                                        let regions: [UnsafeMutableRawBufferPointer] = [
                                                            UnsafeMutableRawBufferPointer(
                                                                start: gPBuf.baseAddress! + expert * gateG.packedBytes,
                                                                count: gateG.packedBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: gSBuf.baseAddress! + expert * gateG.scaleBytes,
                                                                count: gateG.scaleBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: gBBuf.baseAddress! + expert * gateG.biasBytes,
                                                                count: gateG.biasBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: uPBuf.baseAddress! + expert * upG.packedBytes,
                                                                count: upG.packedBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: uSBuf.baseAddress! + expert * upG.scaleBytes,
                                                                count: upG.scaleBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: uBBuf.baseAddress! + expert * upG.biasBytes,
                                                                count: upG.biasBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: dPBuf.baseAddress! + expert * downG.packedBytes,
                                                                count: downG.packedBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: dSBuf.baseAddress! + expert * downG.scaleBytes,
                                                                count: downG.scaleBytes),
                                                            UnsafeMutableRawBufferPointer(
                                                                start: dBBuf.baseAddress! + expert * downG.biasBytes,
                                                                count: downG.biasBytes),
                                                        ]
                                                        try Qwen4ExpertSlabPool.readExactly(
                                                            descriptor: descriptor,
                                                            reference: bundleFile.path,
                                                            offset: bundleLayout.bundleOffset(expert),
                                                            into: regions)
                                                        if bundleLayout.expertDigests != nil {
                                                            try ExpertBundleContainer.verifyExpertDigest(
                                                                segments: regions.map {
                                                                    UnsafeRawBufferPointer($0)
                                                                },
                                                                layout: bundleLayout,
                                                                expert: expert)
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let stacks = try Qwen4MoE.ExpertStacks(
                gate: try affine(packed: gP, scales: gS, biases: gB, count: count, gateG),
                up: try affine(packed: uP, scales: uS, biases: uB, count: count, upG),
                down: try affine(packed: dP, scales: dS, biases: dB, count: count, downG))
            eval(
                stacks.gate.packed, stacks.gate.scales, stacks.gate.biases, stacks.up.packed,
                stacks.up.scales, stacks.up.biases, stacks.down.packed, stacks.down.scales,
                stacks.down.biases)
            return stacks
        }

        var projections = [Qwen4ExpertProjection: AffineWeights]()
        for projection in Qwen4ExpertProjection.allCases {
            guard let layout = container.expertLayouts[unit]?[projection] else {
                throw Qwen4Error.artifact("\(unit) has no \(projection.rawValue) tiles")
            }
            let g = layout.geometry
            let file = try container.manifest.tileFile(unit: unit, kind: projection.rawValue)
            let count = layout.tileCount
            var packed = [UInt8](repeating: 0, count: count * g.packedBytes)
            var scales = [UInt8](repeating: 0, count: count * g.scaleBytes)
            var biases = [UInt8](repeating: 0, count: count * g.scaleBytes)
            try container.fileAccess.withDescriptor(container.reference(file.path)) { descriptor in
                for tile in 0..<count {
                    let buffer = try Qwen4Container.read(
                        descriptor: descriptor, path: file.path, offset: layout.tileOffset(tile),
                        bytes: layout.tileStride, reads: Qwen4ReadCounter(), category: .layerDense)
                    defer { buffer.deallocate() }
                    try TileDigestCheck.verify(
                        UnsafeRawBufferPointer(start: buffer, count: layout.tileStride),
                        layout: layout, tile: tile)
                    packed.withUnsafeMutableBytes {
                        ($0.baseAddress! + tile * g.packedBytes).copyMemory(
                            from: buffer, byteCount: g.packedBytes)
                    }
                    scales.withUnsafeMutableBytes {
                        ($0.baseAddress! + tile * g.scaleBytes).copyMemory(
                            from: buffer + g.packedBytes, byteCount: g.scaleBytes)
                    }
                    biases.withUnsafeMutableBytes {
                        ($0.baseAddress! + tile * g.scaleBytes).copyMemory(
                            from: buffer + g.packedBytes + g.scaleBytes, byteCount: g.scaleBytes)
                    }
                }
            }
            projections[projection] = try affine(
                packed: packed, scales: scales, biases: biases, count: count, g)
        }
        let stacks = try Qwen4MoE.ExpertStacks(
            gate: projections[.gate]!, up: projections[.up]!, down: projections[.down]!)
        eval(
            stacks.gate.packed, stacks.gate.scales, stacks.gate.biases, stacks.up.packed,
            stacks.up.scales, stacks.up.biases, stacks.down.packed, stacks.down.scales,
            stacks.down.biases)
        return stacks
    }
}

/// What one gather multiplies: three stacks and each expert's slot in them.
///
/// Over a held pool the stacks are the layer's slabs and the slots are leased:
/// fence the arrays built on them, and complete the operand once those are
/// evaluated, so the slots can take other experts. Over the streaming pool or
/// resident experts both calls do nothing.
public struct Qwen4ExpertOperand {
    public let stacks: Qwen4MoE.ExpertStacks
    public let slot: [Int: Int32]
    /// Over a held pool, the leases that keep the slots: one, or two when
    /// the experts already held were leased before the missing ones landed.
    public let leases: [Qwen4ExpertSlabPool.Lease]

    init(stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32], lease: Qwen4ExpertSlabPool.Lease?) {
        self.init(stacks: stacks, slot: slot, leases: lease.map { [$0] } ?? [])
    }

    init(stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32], leases: [Qwen4ExpertSlabPool.Lease]) {
        self.stacks = stacks
        self.slot = slot
        self.leases = leases
    }

    public func fence(_ arrays: [MLXArray]) { for lease in leases { lease.fence(arrays) } }
    public func complete() { for lease in leases { lease.complete() } }
}

import Foundation

/// Cumulative telemetry for the Dual-FD Selective UBC Victim Cache.
///
/// Tracks per-layer ARC ghost-list hits, reads routed to the cached file
/// descriptor (`fd_cached`, `F_NOCACHE = 0`) vs the uncached descriptor
/// (`fd_nocache`, `F_NOCACHE = 1`), and `compressedBytes` circuit-breaker
/// trips.
public struct UBCVictimCacheStats: Codable, Equatable, Sendable {
    /// Whether the Dual-FD UBC victim cache is active for this reader.
    public var enabled: Bool
    /// Misses whose expert ID was present in that layer's ghost list.
    public var ghostHits: Int
    /// Expert reads routed through `fd_cached` (`F_NOCACHE = 0`).
    public var cachedReads: Int
    /// Expert reads routed through `fd_nocache` (`F_NOCACHE = 1`).
    public var nocacheReads: Int
    /// Number of transitions into the circuit-breaker-tripped state.
    public var breakerTrips: Int
    /// Whether the circuit breaker is currently active (forcing `fd_nocache`).
    public var circuitBreakerActive: Bool
    /// Secondary cached file descriptors (`fd_cached`) opened lazily so far.
    public var cachedFileOpens: Int
    /// Highest `task_vm_info.compressed` sample observed by the breaker, if any.
    public var peakCompressedBytes: UInt64?

    public init(
        enabled: Bool = false,
        ghostHits: Int = 0,
        cachedReads: Int = 0,
        nocacheReads: Int = 0,
        breakerTrips: Int = 0,
        circuitBreakerActive: Bool = false,
        cachedFileOpens: Int = 0,
        peakCompressedBytes: UInt64? = nil
    ) {
        self.enabled = enabled
        self.ghostHits = ghostHits
        self.cachedReads = cachedReads
        self.nocacheReads = nocacheReads
        self.breakerTrips = breakerTrips
        self.circuitBreakerActive = circuitBreakerActive
        self.cachedFileOpens = cachedFileOpens
        self.peakCompressedBytes = peakCompressedBytes
    }

    /// Total reads evaluated by the victim cache router.
    public var totalReads: Int { cachedReads + nocacheReads }

    /// Fraction of routed reads that hit the per-layer ghost list.
    public var ghostHitRate: Double {
        totalReads > 0 ? Double(ghostHits) / Double(totalReads) : 0
    }

    /// Cumulative delta since `baseline` (preserving current `enabled`,
    /// `circuitBreakerActive`, and `peakCompressedBytes`).
    public func subtracting(_ baseline: UBCVictimCacheStats) -> UBCVictimCacheStats {
        UBCVictimCacheStats(
            enabled: enabled,
            ghostHits: max(0, ghostHits - baseline.ghostHits),
            cachedReads: max(0, cachedReads - baseline.cachedReads),
            nocacheReads: max(0, nocacheReads - baseline.nocacheReads),
            breakerTrips: max(0, breakerTrips - baseline.breakerTrips),
            circuitBreakerActive: circuitBreakerActive,
            cachedFileOpens: max(0, cachedFileOpens - baseline.cachedFileOpens),
            peakCompressedBytes: peakCompressedBytes)
    }
}

/// Per-layer ARC Ghost list and `compressedBytes` circuit breaker for Dual-FD
/// Selective UBC caching of routed-expert weight files.
///
/// ## Design
///
/// When `F_NOCACHE` is enabled, cold first-misses read through `fd_nocache`
/// (`F_NOCACHE = 1`) so one-off scans never pollute the OS Unified Buffer
/// Cache (UBC). Whenever an expert is evicted from a layer's SLRU slab (or
/// missed in streaming mode), its `UInt16` ID is recorded in that layer's
/// fixed-capacity LRU ghost ring (default 32 slots = 64 bytes/layer; scaled
/// via ``Configuration/forBudget(declaredBudgetBytes:physicalMemoryBytes:hasProcessMemoryLimit:expertCount:ghostCapacity:sampleInterval:compressedBytesProvider:)``
/// on large-RAM hosts with large expert banks).
///
/// If a later miss hits the layer's ghost list while the circuit breaker is
/// clear, the read routes through `fd_cached` (`F_NOCACHE = 0`): the first
/// warm re-miss populates clean file-backed UBC pages (excluded from
/// `phys_footprint`), and subsequent warm re-misses hit DRAM page cache instead
/// of flash storage.
///
/// To prevent UBC pressure from inducing anonymous-page VM compression on
/// memory-tight devices, `task_vm_info.compressed` is sampled cheaply every
/// `sampleInterval` reads (outside any lock). If `compressedBytes` exceeds
/// `compressedBytesTripThreshold` (default 256 MiB), the circuit breaker trips
/// and forces all reads back to `fd_nocache` until `compressedBytes` drops at
/// or below `compressedBytesRecoverThreshold` (default 192 MiB).
public final class UBCVictimCache: @unchecked Sendable {
    public struct Configuration: Sendable {
        /// Default slots per layer (32 × `UInt16` = 64 bytes/layer).
        public static let defaultGhostCapacity = 32
        /// Maximum capability-scaled ghost slots per layer (96 × `UInt16` = 192 bytes/layer).
        public static let maximumScaledGhostCapacity = 96
        /// Reference layer expert count (256 experts/layer) above which large
        /// expert banks may widen `ghostCapacity` when host RAM headroom is ample.
        public static let baselineGhostExpertCount = 256
        /// Host unused RAM headroom floor (`physicalMemoryBytes - declaredBudgetBytes`)
        /// required before scaling `ghostCapacity` above `defaultGhostCapacity` (12 GiB).
        public static let ghostScalingHeadroomFloorBytes: UInt64 = 12 << 30
        /// Unused host RAM headroom above `ghostScalingHeadroomFloorBytes` per
        /// additional ghost slot (512 MiB/slot, i.e. +2 slots per GiB above 12 GiB).
        public static let ghostScalingHeadroomBytesPerSlot: UInt64 = 512 << 20
        /// Default `compressedBytes` trip watermark (256 MiB).
        public static let defaultCompressedBytesTripThreshold: UInt64 = 256 << 20
        /// Default `compressedBytes` recovery watermark (192 MiB, 75% of trip).
        public static let defaultCompressedBytesRecoverThreshold: UInt64 = 192 << 20
        /// Maximum capability-scaled `compressedBytes` trip watermark (4 GiB).
        public static let maximumScaledCompressedBytesTripThreshold: UInt64 = 4 << 30
        /// Physical RAM floor above which the compressed-memory breaker may
        /// scale past the tight-device 256 MiB default (16 GiB).
        public static let scalingPhysicalMemoryFloorBytes: UInt64 = 16 << 30
        /// Declared budget floor above which the compressed-memory breaker may
        /// scale past the tight-device 256 MiB default (8 GB).
        public static let scalingBudgetFloorBytes: UInt64 = 8_000_000_000
        /// Default number of reads between `ProcessFootprint` samples.
        public static let defaultSampleInterval = 32

        public var ghostCapacity: Int
        public var compressedBytesTripThreshold: UInt64
        public var compressedBytesRecoverThreshold: UInt64
        public var sampleInterval: Int
        /// Injectable `compressedBytes` sampler; defaults to `ProcessFootprint.current()?.compressedBytes`.
        public var compressedBytesProvider: @Sendable () -> UInt64?

        public init(
            ghostCapacity: Int = defaultGhostCapacity,
            compressedBytesTripThreshold: UInt64 = defaultCompressedBytesTripThreshold,
            compressedBytesRecoverThreshold: UInt64 = defaultCompressedBytesRecoverThreshold,
            sampleInterval: Int = defaultSampleInterval,
            compressedBytesProvider: (@Sendable () -> UInt64?)? = nil
        ) {
            self.ghostCapacity = max(1, ghostCapacity)
            self.compressedBytesTripThreshold = compressedBytesTripThreshold
            self.compressedBytesRecoverThreshold = min(
                compressedBytesRecoverThreshold, compressedBytesTripThreshold)
            self.sampleInterval = max(1, sampleInterval)
            self.compressedBytesProvider =
                compressedBytesProvider ?? { ProcessFootprint.current()?.compressedBytes }
        }

        public static let `default` = Configuration()

        /// Computes a capability- and headroom-scaled ghost-ring width without
        /// device-model constants (`DECISIONS.md` entry 3).
        ///
        /// Keeps `defaultGhostCapacity` (`32`) whenever:
        /// - the process is subject to a jetsam/per-process memory limit
        ///   (`hasProcessMemoryLimit == true`),
        /// - `physicalMemoryBytes <= 16 GiB`,
        /// - `declaredBudgetBytes <= 8 GB`,
        /// - unused host RAM headroom (`physicalMemoryBytes - declaredBudgetBytes`)
        ///   is below `12 GiB`, or
        /// - `expertCount` is `nil` or at or below `256`.
        ///
        /// When headroom is ample and `expertCount > 256`, scales smoothly with
        /// both unused headroom (`32 + (headroom - 12 GiB) / 512 MiB`) and bank
        /// size (`32 + (expertCount - 256) / 2`), clamped to
        /// `maximumScaledGhostCapacity`.
        public static func scaledGhostCapacity(
            declaredBudgetBytes: UInt64,
            physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
            hasProcessMemoryLimit: Bool = ProcessFootprint.availableMemory() != nil,
            expertCount: Int? = nil
        ) -> Int {
            guard !hasProcessMemoryLimit,
                physicalMemoryBytes > scalingPhysicalMemoryFloorBytes,
                declaredBudgetBytes > scalingBudgetFloorBytes,
                physicalMemoryBytes > declaredBudgetBytes
            else {
                return defaultGhostCapacity
            }
            let headroomBytes = physicalMemoryBytes - declaredBudgetBytes
            guard headroomBytes >= ghostScalingHeadroomFloorBytes else {
                return defaultGhostCapacity
            }
            guard let expertCount, expertCount > baselineGhostExpertCount else {
                return defaultGhostCapacity
            }
            let maxExtra = maximumScaledGhostCapacity - defaultGhostCapacity
            let headroomExtra = Int(
                min(
                    UInt64(maxExtra),
                    (headroomBytes - ghostScalingHeadroomFloorBytes)
                        / ghostScalingHeadroomBytesPerSlot))
            let bankExtra = min(maxExtra, (expertCount - baselineGhostExpertCount) / 2)
            return defaultGhostCapacity + min(headroomExtra, bankExtra)
        }

        /// Derives capability- and budget-scaled compressed-memory watermarks
        /// and ghost-ring capacity without device-model constants
        /// (`DECISIONS.md` entry 3).
        ///
        /// - Tight or jetsam-limited environments (`hasProcessMemoryLimit`,
        ///   `physicalMemoryBytes <= 16 GiB`, or `declaredBudgetBytes <= 8 GB`)
        ///   keep the strict `256 MiB / 192 MiB` watermark and `32`-slot ghost ring.
        /// - Large-memory systems without a per-process memory limit and with a
        ///   declared budget above `8 GB` scale the trip watermark as
        ///   `clamp(min(declaredBudgetBytes / 4, physicalMemoryBytes / 16), 256 MiB, 4 GiB)`
        ///   with 75% recovery hysteresis (`trip * 3 / 4`), and scale `ghostCapacity`
        ///   via ``scaledGhostCapacity(declaredBudgetBytes:physicalMemoryBytes:hasProcessMemoryLimit:expertCount:)``
        ///   unless an explicit `ghostCapacity` override is provided.
        public static func forBudget(
            declaredBudgetBytes: UInt64,
            physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
            hasProcessMemoryLimit: Bool = ProcessFootprint.availableMemory() != nil,
            expertCount: Int? = nil,
            ghostCapacity: Int? = nil,
            sampleInterval: Int = defaultSampleInterval,
            compressedBytesProvider: (@Sendable () -> UInt64?)? = nil
        ) -> Configuration {
            let trip: UInt64
            let recover: UInt64
            if hasProcessMemoryLimit
                || physicalMemoryBytes <= scalingPhysicalMemoryFloorBytes
                || declaredBudgetBytes <= scalingBudgetFloorBytes
            {
                trip = defaultCompressedBytesTripThreshold
                recover = defaultCompressedBytesRecoverThreshold
            } else {
                let candidate = min(declaredBudgetBytes / 4, physicalMemoryBytes / 16)
                trip = min(
                    maximumScaledCompressedBytesTripThreshold,
                    max(defaultCompressedBytesTripThreshold, candidate))
                recover = trip * 3 / 4
            }
            let resolvedGhostCapacity =
                ghostCapacity
                ?? scaledGhostCapacity(
                    declaredBudgetBytes: declaredBudgetBytes,
                    physicalMemoryBytes: physicalMemoryBytes,
                    hasProcessMemoryLimit: hasProcessMemoryLimit,
                    expertCount: expertCount)
            return Configuration(
                ghostCapacity: resolvedGhostCapacity,
                compressedBytesTripThreshold: trip,
                compressedBytesRecoverThreshold: recover,
                sampleInterval: sampleInterval,
                compressedBytesProvider: compressedBytesProvider)
        }
    }

    /// Fixed-capacity LRU ring of `UInt16` expert IDs (64 B payload at capacity 32).
    private struct LayerGhost {
        var entries: [UInt16] = []

        mutating func record(_ expert: Int, capacity: Int) {
            guard let id = UInt16(exactly: expert) else { return }
            if let existing = entries.firstIndex(of: id) {
                if existing != entries.count - 1 {
                    entries.remove(at: existing)
                    entries.append(id)
                }
                return
            }
            if entries.count >= capacity {
                entries.removeFirst()
            } else if entries.capacity < capacity {
                entries.reserveCapacity(capacity)
            }
            entries.append(id)
        }

        mutating func consumeIfPresent(_ expert: Int) -> Bool {
            guard let id = UInt16(exactly: expert), let index = entries.firstIndex(of: id) else {
                return false
            }
            entries.remove(at: index)
            return true
        }

        func contains(_ expert: Int) -> Bool {
            guard let id = UInt16(exactly: expert) else { return false }
            return entries.contains(id)
        }

        mutating func checkAndTouch(_ expert: Int, capacity: Int) -> Bool {
            guard let id = UInt16(exactly: expert) else { return false }
            if let index = entries.firstIndex(of: id) {
                if index != entries.count - 1 {
                    entries.remove(at: index)
                    entries.append(id)
                }
                return true
            }
            if entries.count >= capacity {
                entries.removeFirst()
            } else if entries.capacity < capacity {
                entries.reserveCapacity(capacity)
            }
            entries.append(id)
            return false
        }
    }

    public let configuration: Configuration
    private let lock = NSLock()
    private var ghosts: [Int: LayerGhost] = [:]
    private var ghostHits = 0
    private var cachedReads = 0
    private var nocacheReads = 0
    private var breakerTrips = 0
    private var circuitBreakerActive = false
    private var readsUntilNextSample = 0
    private var peakCompressedBytes: UInt64?

    public init(configuration: Configuration = .default) {
        self.configuration = configuration
    }

    /// Bytes of `UInt16` ghost metadata per layer at full capacity.
    public var ghostPayloadBytesPerLayer: Int {
        MemoryLayout<UInt16>.stride * configuration.ghostCapacity
    }

    /// Record an expert evicted from `layer`'s SLRU slab into its ghost list.
    public func recordEviction(layer: Int, expert: Int) {
        lock.lock()
        ghosts[layer, default: LayerGhost()].record(expert, capacity: configuration.ghostCapacity)
        lock.unlock()
    }

    /// Check whether `expert` is in `layer`'s ghost list and remove it on a hit
    /// (ARC semantics: an expert re-entering the live slab leaves the ghost list).
    public func consumeGhostHit(layer: Int, expert: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return ghosts[layer]?.consumeIfPresent(expert) ?? false
    }

    /// Non-consuming check for speculative staging reads.
    public func containsGhost(layer: Int, expert: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return ghosts[layer]?.contains(expert) ?? false
    }

    /// Streaming mode (`held == 0`): return true if `expert` is in `layer`'s
    /// ghost list and move it to MRU; otherwise insert it at MRU and return false.
    public func checkAndTouchGhost(layer: Int, expert: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return ghosts[layer, default: LayerGhost()].checkAndTouch(
            expert, capacity: configuration.ghostCapacity)
    }

    /// Decide whether a missed read should use `fd_cached` (`true`) or
    /// `fd_nocache` (`false`), sampling `compressedBytes` outside the lock every
    /// `configuration.sampleInterval` reads and updating telemetry counters.
    public func routeRead(isGhostHit: Bool) -> Bool {
        lock.lock()
        let shouldSample: Bool
        if readsUntilNextSample <= 0 {
            shouldSample = true
            readsUntilNextSample = configuration.sampleInterval - 1
        } else {
            shouldSample = false
            readsUntilNextSample -= 1
        }
        lock.unlock()

        if shouldSample, let compressed = configuration.compressedBytesProvider() {
            observeCompressedBytes(compressed)
        }

        lock.lock()
        defer { lock.unlock() }
        if isGhostHit {
            ghostHits += 1
            if !circuitBreakerActive {
                cachedReads += 1
                return true
            }
        }
        nocacheReads += 1
        return false
    }

    /// Update circuit-breaker state from an externally obtained `compressedBytes` sample.
    public func observeCompressedBytes(_ compressedBytes: UInt64) {
        lock.lock()
        if let peak = peakCompressedBytes {
            if compressedBytes > peak { peakCompressedBytes = compressedBytes }
        } else {
            peakCompressedBytes = compressedBytes
        }
        if !circuitBreakerActive {
            if compressedBytes > configuration.compressedBytesTripThreshold {
                circuitBreakerActive = true
                breakerTrips += 1
            }
        } else if compressedBytes <= configuration.compressedBytesRecoverThreshold {
            circuitBreakerActive = false
        }
        lock.unlock()
    }

    /// Current cumulative statistics, annotated with `cachedFileOpens`.
    public func stats(cachedFileOpens: Int) -> UBCVictimCacheStats {
        lock.lock()
        defer { lock.unlock() }
        return UBCVictimCacheStats(
            enabled: true,
            ghostHits: ghostHits,
            cachedReads: cachedReads,
            nocacheReads: nocacheReads,
            breakerTrips: breakerTrips,
            circuitBreakerActive: circuitBreakerActive,
            cachedFileOpens: cachedFileOpens,
            peakCompressedBytes: peakCompressedBytes)
    }

    /// Current ghost entries for `layer` in LRU-to-MRU order (test seam).
    public func ghostEntries(layer: Int) -> [Int] {
        lock.lock()
        defer { lock.unlock() }
        return ghosts[layer]?.entries.map(Int.init) ?? []
    }
}

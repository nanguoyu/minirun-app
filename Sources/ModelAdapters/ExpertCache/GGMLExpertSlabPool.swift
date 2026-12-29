import Darwin
import Foundation
import Metal
import StorageCore

/// Errors raised by ``GGMLExpertSlabPool``.
public enum GGMLExpertSlabPoolError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case configuration(String)
    case artifact(String)
    case operatorInput(String)
    case metalUnavailable
    case allocationFailed(layer: Int, bytes: Int)
    case shutDown

    public var description: String {
        switch self {
        case .configuration(let detail):
            return "GGMLExpertSlabPool configuration: \(detail)"
        case .artifact(let detail):
            return "GGMLExpertSlabPool artifact: \(detail)"
        case .operatorInput(let detail):
            return "GGMLExpertSlabPool input: \(detail)"
        case .metalUnavailable:
            return "GGMLExpertSlabPool: Metal device unavailable"
        case .allocationFailed(let layer, let bytes):
            return "GGMLExpertSlabPool: failed to allocate \(bytes)-byte Metal slab for layer \(layer)"
        case .shutDown:
            return "GGMLExpertSlabPool: pool has been shut down"
        }
    }

    public var errorDescription: String? { description }
}

/// Complete description of one MoE layer's `EXPB` v3 routed-expert file for
/// ``GGMLExpertSlabPool`` (shared by Qwen4 GSQ-RCO and DeepSeek-V4.1 GSQ-RCO).
public struct GGMLExpertLayerDescriptor: Sendable, Equatable {
    public let layer: Int
    public let unitID: String
    public let layout: ExpertBundleContainer.GGMLLayout
    /// File reference passed to ``ModelFileAccess`` (empty when using a custom fill closure).
    public let reference: String

    public init(
        layer: Int,
        unitID: String,
        layout: ExpertBundleContainer.GGMLLayout,
        reference: String
    ) {
        self.layer = layer
        self.unitID = unitID
        self.layout = layout
        self.reference = reference
    }

    public var expertCount: Int { layout.expertCount }
    public var bundlePayloadBytes: Int { layout.bundlePayloadBytes }
    public var bundleStride: Int { layout.bundleStride }
    public var gate: ExpertBundleContainer.GGMLProjectionLayout { layout.gate }
    public var up: ExpertBundleContainer.GGMLProjectionLayout { layout.up }
    public var down: ExpertBundleContainer.GGMLProjectionLayout { layout.down }

    /// Exact byte size of one layer slab `MTLBuffer` at `width` slots.
    /// Already a whole multiple of `ExpertBundleContainer.regionAlignment` (16 KiB).
    public func slabBufferBytes(width: Int) throws -> Int {
        guard width > 0, width <= layout.expertCount else {
            throw GGMLExpertSlabPoolError.configuration(
                "slab width \(width) must be in 1...\(layout.expertCount) for layer \(layer)")
        }
        let (bytes, overflow) = width.multipliedReportingOverflow(by: layout.bundleStride)
        guard !overflow else {
            throw GGMLExpertSlabPoolError.configuration(
                "layer \(layer) slab size overflows Int (\(width) * \(layout.bundleStride))")
        }
        return bytes
    }
}

/// Shared zero-MLX, page-aligned `MTLBuffer` expert slab pool over `EXPB` v3
/// (`ExpertBundleContainer.GGMLLayout`), reusable by both Qwen4 GSQ-RCO and
/// DeepSeek-V4.1 GSQ-RCO.
///
/// Each layer owns one contiguous page-aligned anonymous ``LockableRegion``
/// wrapped zero-copy into a shared `MTLBuffer` of `width * layout.bundleStride`
/// bytes:
/// - **Streaming SLRU mode (`width < expertCount`)**: single-`pread` miss fills
///   directly into the slot pointer, optional per-expert SHA-256 verification,
///   scan-resistant SLRU eviction (or plain LRU), reference-counted lease
///   pinning (sync `complete()` or GPU completion handler via
///   `completeOnCommandBuffer(_:)`), `F_NOCACHE` / Dual-FD Selective UBC Victim
///   Cache, and optional Layer 1 `mlock`.
/// - **Full-residency fast path (`width == expertCount`)**: every expert resides
///   at direct-mapped slot `slot == expert` in one contiguous
///   `[expertCount * bundleStride]` `MTLBuffer` per layer. After ``preloadAll()``
///   (or `preloadFullResidency: true`), ``acquire(layer:experts:prefetched:)``
///   takes a lock-free-of-SLRU fast path with 0 misses and 0 eviction checks.
///
/// Zero `MLX` or `MLXBridge` dependency: links only `Darwin`, `Foundation`,
/// `Metal`, and `StorageCore`.
public final class GGMLExpertSlabPool: @unchecked Sendable {
    /// Writes one expert's contiguous `[gate | up | down]` single-plane GGML
    /// payload (`layout.bundlePayloadBytes` bytes) into `destination`. Returns
    /// the number of bytes written.
    public typealias Fill = (
        _ layer: Int, _ expert: Int, _ destination: UnsafeMutableRawBufferPointer
    ) throws -> Int

    /// Snapshot of cumulative slab pool telemetry and memory accounting.
    public struct Telemetry: Sendable, Equatable {
        public let bundleReads: Int
        public let expertHits: Int
        public let expertEvictions: Int
        public let bytesRead: UInt64
        public let readNanoseconds: UInt64
        public let fileOpens: Int
        public let cachedFileOpens: Int
        public let fileCacheBypassedDescriptors: Int
        public let residentBufferBytes: Int
        public let allocatedLayers: Int
        public let prefetchYieldCount: Int
        public let guesses: GuessTelemetry
    }

    /// What the early reads of guessed experts came to (``readGuesses(layer:ranked:candidates:limit:)``).
    public struct GuessTelemetry: Sendable, Equatable {
        /// Experts read on a guess and their bytes, also part of `bundleReads` and `bytesRead`.
        public internal(set) var read = 0
        public internal(set) var bytesRead: UInt64 = 0
        /// Those of them the layer then asked for: the misses covered.
        public internal(set) var used = 0
        /// Those of the used that were there when the layer asked.
        public internal(set) var ready = 0
        /// Guesses given up before their read began.
        public internal(set) var dropped = 0
        /// Experts a guess replaced and the same layer asked for: demand reads it caused.
        public internal(set) var displaced = 0

        public init() {}

        public func since(_ start: Self) -> Self {
            var delta = self
            delta.read -= start.read
            delta.bytesRead -= start.bytesRead
            delta.used -= start.used
            delta.ready -= start.ready
            delta.dropped -= start.dropped
            delta.displaced -= start.displaced
            return delta
        }
    }

    /// Wave schedule produced by ``planPrefillWaves(layer:tokenIDs:preserveProtected:)``
    /// for multi-token prefill over a streaming SLRU slab pool.
    public struct PrefillWavePlan: Sendable, Equatable {
        public struct WaveStep: Sendable, Equatable {
            public let experts: [Int]
            public let preserveProtected: Bool
            public let seedHotAfterWave: [Int]?
        }

        /// All unique routed experts in the chunk, ranked hottest-first
        /// (descending token-hit frequency, then descending last-token index,
        /// then ascending expert ID).
        public let rankedExperts: [Int]
        /// Leading expert count in ``rankedExperts`` eligible for `.protected`
        /// promotion at the end of a prompt prefill chunk.
        public let seedPromoteCount: Int
        /// Whether all experts can be served in a single lease without
        /// evicting warm `.protected` experts.
        public let useSingleLeaseFastPath: Bool
        /// Whether warm `.protected` decode experts are being preserved
        /// (short follow-up turn `1 < T <= 64`, `position > 0`).
        public let preserveProtected: Bool
        /// Ordered wave steps covering every expert in ``rankedExperts``
        /// exactly once, each with `1 <= experts.count <= width`.
        public let waveSteps: [WaveStep]
    }

    public let device: MTLDevice
    /// Number of expert slots held per layer slab.
    public let width: Int
    /// Minimum active experts per token (used for SLRU protected capacity).
    public let minimumWidth: Int
    /// Whether every miss / preload verifies the expert's recorded SHA-256 digest.
    public let verifiesDigests: Bool
    /// Whether primary descriptors set `F_NOCACHE = 1`.
    public let bypassesFileCache: Bool
    /// Maximum concurrent background prefetch readers.
    public let queueDepth: Int
    /// Per-layer eviction policy (`.slru` or `.lru`).
    public let cachePolicy: ExpertCachePolicy
    /// QoS class of the background prefetch queue.
    public let readerQoS: DispatchQoS
    /// Whether Dual-FD Selective UBC Victim Cache is active.
    public var usesUBCVictimCache: Bool { victimCache != nil }

    private let layers: [Int: GGMLExpertLayerDescriptor]
    private let orderedLayerIDs: [Int]
    private let fileAccess: ModelFileAccess
    private let customFill: Fill?
    private let victimCache: UBCVictimCache?
    private let queue: DispatchQueue
    private let semaphore: DispatchSemaphore
    /// Tracks every in-flight expert read (prefetch workers, demand reads, and
    /// preloads) so `shutdown()` drains all I/O before closing file descriptors
    /// or unlocking/dropping slabs.
    private let ioGroup = DispatchGroup()

    // Main state lock protecting slabs, SLRU metadata, leases, and telemetry.
    private let condition = NSCondition()
    private var slabs: [Int: LayerSlab] = [:]
    private var clock: UInt64 = 0
    private var shuttingDown = false

    // Separate fast-path lock for already-preloaded full-residency layers so
    // hot decode acquires never contend with `condition` or background I/O.
    private let fullResidencyLock = NSLock()
    private var preloadedFullSlabs: [Int: LayerSlab] = [:]
    private var fullResidencyShutDown = false
    private var fastPathHits: Int = 0

    // Physical memory lock state (Layer 1 MemoryLock).
    private var locksSlabs = false
    private var lockCalls: MemoryLockCalls = .system
    private var lockError: String?
    private var lockLimit: UInt64?
    private var alongsideLockedBytes = 0

    // Telemetry protected by `condition`.
    private var _bundleReads = 0
    private var _expertHits = 0
    private var _expertEvictions = 0
    private var _bytesRead: UInt64 = 0
    private var _readNanoseconds: UInt64 = 0
    private var _activeDemandMisses = 0
    private var _prefetchYieldCount = 0
    private var _guesses = GuessTelemetry()
    private var readLedger = Qwen4ExpertReadLedger()

    // Early reads of guessed experts, protected by `condition`: those whose layer has not asked
    // for its experts yet, and the number of workers that have not ended.
    private var openGuesses: [GuessRead] = []
    private var guessWorkers = 0

    // File descriptor cache protected by `descriptorLock`.
    private let descriptorLock = NSLock()
    private var descriptors: [String: Int32] = [:]
    private var cachedDescriptors: [String: Int32] = [:]
    private var descriptorsClosed = false
    private var _fileOpens = 0
    private var _cachedFileOpens = 0
    private var _fileCacheBypassedDescriptors = 0

    /// Optional test seam called before each expert read (demand, prefetch, or preload).
    public var readHook: ((_ layer: Int, _ expert: Int) throws -> Void)?

    // MARK: - Init

    public init(
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        layers: [GGMLExpertLayerDescriptor],
        width: Int,
        minimumWidth: Int = 1,
        queueDepth: Int = 4,
        fileAccess: ModelFileAccess = .filesystem,
        verifiesDigests: Bool = false,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        cachePolicy: ExpertCachePolicy = .slru,
        readerQoS: DispatchQoS = .userInitiated,
        preloadFullResidency: Bool = false,
        fill: Fill? = nil
    ) throws {
        guard let resolvedDevice = device else {
            throw GGMLExpertSlabPoolError.metalUnavailable
        }
        guard !layers.isEmpty else {
            throw GGMLExpertSlabPoolError.configuration("GGMLExpertSlabPool requires at least one layer")
        }
        guard minimumWidth >= 1, width >= minimumWidth, queueDepth >= 1 else {
            throw GGMLExpertSlabPoolError.configuration(
                "invalid pool width \(width) (minimum \(minimumWidth)) or queueDepth \(queueDepth)")
        }

        var byLayer = [Int: GGMLExpertLayerDescriptor]()
        byLayer.reserveCapacity(layers.count)
        let pageSize = Int(vm_page_size)
        for descriptor in layers {
            guard byLayer[descriptor.layer] == nil else {
                throw GGMLExpertSlabPoolError.configuration(
                    "duplicate GGML expert descriptor for layer \(descriptor.layer)")
            }
            guard descriptor.layout.formatVersion == ExpertBundleContainer.ggmlVersion else {
                throw GGMLExpertSlabPoolError.artifact(
                    "layer \(descriptor.layer) (\(descriptor.unitID)) is EXPB v\(descriptor.layout.formatVersion), expected v3")
            }
            guard descriptor.layout.bundleStride > 0,
                descriptor.layout.bundleStride % pageSize == 0,
                descriptor.layout.bundleStride % ExpertBundleContainer.regionAlignment == 0
            else {
                throw GGMLExpertSlabPoolError.artifact(
                    "layer \(descriptor.layer) bundleStride \(descriptor.layout.bundleStride) is not 16 KiB / page aligned")
            }
            guard width <= descriptor.expertCount else {
                throw GGMLExpertSlabPoolError.configuration(
                    "slab width \(width) exceeds layer \(descriptor.layer) expertCount \(descriptor.expertCount)")
            }
            let requiredBytes = try descriptor.slabBufferBytes(width: width)
            guard requiredBytes <= resolvedDevice.maxBufferLength else {
                throw GGMLExpertSlabPoolError.configuration(
                    "layer \(descriptor.layer) slab (\(requiredBytes) B) exceeds device maxBufferLength (\(resolvedDevice.maxBufferLength) B)")
            }
            if verifiesDigests, descriptor.layout.expertDigests == nil {
                throw GGMLExpertSlabPoolError.artifact(
                    "layer \(descriptor.layer) (\(descriptor.unitID)) carries no per-expert SHA-256 digests")
            }
            if fill == nil, descriptor.reference.isEmpty {
                throw GGMLExpertSlabPoolError.configuration(
                    "layer \(descriptor.layer) (\(descriptor.unitID)) has empty file reference without a custom fill closure")
            }
            byLayer[descriptor.layer] = descriptor
        }

        self.device = resolvedDevice
        self.layers = byLayer
        self.orderedLayerIDs = byLayer.keys.sorted()
        self.width = width
        self.minimumWidth = minimumWidth
        self.verifiesDigests = verifiesDigests
        self.bypassesFileCache = bypassesFileCache
        self.queueDepth = queueDepth
        self.cachePolicy = cachePolicy
        self.readerQoS = readerQoS
        self.fileAccess = fileAccess
        self.customFill = fill

        let ubcRequested = usesUBCVictimCache || ubcVictimCacheConfiguration != nil
        if bypassesFileCache, ubcRequested {
            self.victimCache = UBCVictimCache(
                configuration: ubcVictimCacheConfiguration ?? .default)
        } else {
            self.victimCache = nil
        }

        self.queue = DispatchQueue(
            label: "minirun.ggml-expert-slab-pool", qos: readerQoS, attributes: .concurrent)
        self.semaphore = DispatchSemaphore(value: queueDepth)

        if preloadFullResidency, isFullResidency {
            try preloadAll()
        }
    }

    deinit { shutdown() }

    // MARK: - Pricing & Deterministic Budget Accounting

    /// Exact deterministic `MTLBuffer` byte size for one layer slab at `width` slots.
    public static func slabBytes(
        layout: ExpertBundleContainer.GGMLLayout, width: Int
    ) throws -> Int {
        guard width > 0, width <= layout.expertCount else {
            throw GGMLExpertSlabPoolError.configuration(
                "slab width \(width) must be in 1...\(layout.expertCount)")
        }
        let (bytes, overflow) = width.multipliedReportingOverflow(by: layout.bundleStride)
        guard !overflow else {
            throw GGMLExpertSlabPoolError.configuration("slab byte size overflows Int")
        }
        return bytes
    }

    /// Exact deterministic total slab byte budget across `layers` at `width` slots.
    public static func totalBudgetBytes(
        layers: [GGMLExpertLayerDescriptor], width: Int
    ) throws -> UInt64 {
        var total: UInt64 = 0
        for layer in layers {
            let bytes = UInt64(try slabBytes(layout: layer.layout, width: width))
            let (next, overflow) = total.addingReportingOverflow(bytes)
            guard !overflow else {
                throw GGMLExpertSlabPoolError.configuration("total slab budget overflows UInt64")
            }
            total = next
        }
        return total
    }

    /// Protected segment capacity for a layer slab under SLRU eviction.
    public static func protectedCapacity(
        width: Int, minimumWidth: Int, policy: ExpertCachePolicy
    ) -> Int {
        guard policy == .slru, width > minimumWidth + 1 else { return 0 }
        let probationary = Swift.max(2, width / 3)
        return Swift.max(0, width - probationary)
    }

    /// Resolves an adaptive Dual-FD Selective UBC Victim Cache configuration
    /// without device-model constants (`DECISIONS.md` entry 3):
    /// - Jetsam-limited environments (iOS/iPadOS) or tight budgets keep the
    ///   strict `256 MiB / 192 MiB` `compressedBytes` circuit breaker and
    ///   `32`-slot ghost ring.
    /// - High-headroom hosts (`physicalMemoryBytes - declaredBudgetBytes >= 12 GiB`,
    ///   `!hasProcessMemoryLimit`) scale the ghost ring up to `96` slots for
    ///   `384`-expert banks (e.g., DeepSeek-V4.1) and scale the breaker
    ///   watermarks proportionally.
    public static func resolveUBCVictimCacheConfiguration(
        declaredBudgetBytes: UInt64,
        expertCount: Int,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        hasProcessMemoryLimit: Bool = ProcessFootprint.availableMemory() != nil,
        compressedBytesProvider: (@Sendable () -> UInt64?)? = nil
    ) -> UBCVictimCache.Configuration {
        UBCVictimCache.Configuration.forBudget(
            declaredBudgetBytes: declaredBudgetBytes,
            physicalMemoryBytes: physicalMemoryBytes,
            hasProcessMemoryLimit: hasProcessMemoryLimit,
            expertCount: expertCount,
            compressedBytesProvider: compressedBytesProvider)
    }

    /// Whether `layer` is configured for full-residency (`width == expertCount`).
    public func isFullResidency(layer: Int) -> Bool {
        guard let descriptor = layers[layer] else { return false }
        return width == descriptor.expertCount
    }

    /// Whether every layer in this pool is configured for full-residency
    /// (`width == expertCount`).
    public var isFullResidency: Bool {
        !layers.isEmpty && layers.values.allSatisfy { width == $0.expertCount }
    }

    /// Exact total `MTLBuffer` bytes currently allocated across all live layer slabs.
    public var residentBufferBytes: Int {
        condition.lock()
        defer { condition.unlock() }
        return slabs.values.reduce(0) { $0 + $1.buffer.length }
    }

    /// Number of layers whose `MTLBuffer` slab has been allocated.
    public var allocatedLayers: Int {
        condition.lock()
        defer { condition.unlock() }
        return slabs.count
    }

    public var bundleReads: Int {
        condition.lock()
        defer { condition.unlock() }
        return _bundleReads
    }

    public var expertHits: Int {
        condition.lock()
        let base = _expertHits
        condition.unlock()
        fullResidencyLock.lock()
        let fast = fastPathHits
        fullResidencyLock.unlock()
        return base + fast
    }

    public var expertEvictions: Int {
        condition.lock()
        defer { condition.unlock() }
        return _expertEvictions
    }

    public var bytesRead: UInt64 {
        condition.lock()
        defer { condition.unlock() }
        return _bytesRead
    }

    public var fileOpens: Int {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        return _fileOpens
    }

    public var cachedFileOpens: Int {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        return _cachedFileOpens
    }

    public var fileCacheBypassedDescriptors: Int {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        return _fileCacheBypassedDescriptors
    }

    /// Number of foreground `acquire` demand misses currently in flight.
    public var activeDemandMisses: Int {
        condition.lock()
        defer { condition.unlock() }
        return _activeDemandMisses
    }

    /// Number of background `prefetch` tasks that yielded to an in-flight
    /// foreground demand miss before claiming an I/O slot.
    public var prefetchYieldCount: Int {
        condition.lock()
        defer { condition.unlock() }
        return _prefetchYieldCount
    }

    /// Cumulative Dual-FD Selective UBC Victim Cache statistics.
    public var ubcVictimCacheStats: UBCVictimCacheStats {
        guard let victimCache else { return UBCVictimCacheStats(enabled: false) }
        descriptorLock.lock()
        let opens = _cachedFileOpens
        descriptorLock.unlock()
        return victimCache.stats(cachedFileOpens: opens)
    }

    /// Combined snapshot of read counts, hits, evictions, descriptors, and resident bytes.
    public var telemetry: Telemetry {
        condition.lock()
        let reads = _bundleReads
        let baseHits = _expertHits
        let evictions = _expertEvictions
        let bytes = _bytesRead
        let nanos = _readNanoseconds
        let yields = _prefetchYieldCount
        let guesses = _guesses
        let resident = slabs.values.reduce(0) { $0 + $1.buffer.length }
        let allocLayers = slabs.count
        condition.unlock()

        fullResidencyLock.lock()
        let fastHits = fastPathHits
        fullResidencyLock.unlock()

        descriptorLock.lock()
        let opens = _fileOpens
        let cachedOpens = _cachedFileOpens
        let bypassed = _fileCacheBypassedDescriptors
        descriptorLock.unlock()

        return Telemetry(
            bundleReads: reads,
            expertHits: baseHits + fastHits,
            expertEvictions: evictions,
            bytesRead: bytes,
            readNanoseconds: nanos,
            fileOpens: opens,
            cachedFileOpens: cachedOpens,
            fileCacheBypassedDescriptors: bypassed,
            residentBufferBytes: resident,
            allocatedLayers: allocLayers,
            prefetchYieldCount: yields,
            guesses: guesses)
    }

    /// Takes the read ledger window since the last call and starts a new window.
    public func takeReadWindow() -> Qwen4ExpertReadWindow {
        condition.lock()
        let taken = readLedger.take()
        condition.unlock()
        return taken.resolved()
    }

    /// Returns the layer descriptor for `layer`, if present.
    public func descriptor(forLayer layer: Int) -> GGMLExpertLayerDescriptor? {
        layers[layer]
    }

    /// Returns the preloaded full-residency `MTLBuffer` and validated `EXPB` v3
    /// layout for `layer` without allocating a ``Lease``, or `nil` if `layer` is
    /// not preloaded in full-residency mode or the pool has shut down.
    public func fullResidencySlab(
        layer: Int
    ) -> (buffer: MTLBuffer, layout: ExpertBundleContainer.GGMLLayout)? {
        fullResidencyLock.lock()
        defer { fullResidencyLock.unlock() }
        guard !fullResidencyShutDown, let slab = preloadedFullSlabs[layer] else {
            return nil
        }
        return (slab.buffer, slab.layout)
    }

    /// Records `count` routed-expert hits from the zero-sync GPU-routed
    /// full-residency fast path so ``expertHits`` and ``telemetry`` stay exact.
    public func recordFullResidencyHits(count: Int) {
        guard count > 0 else { return }
        fullResidencyLock.lock()
        if !fullResidencyShutDown {
            fastPathHits += count
        }
        fullResidencyLock.unlock()
    }

    // MARK: - Full-Residency Preloading

    /// Sequentially preloads every expert of every full-residency layer
    /// (`width == expertCount`) into slot `e == expert` of its contiguous
    /// `MTLBuffer`. Once preloaded, ``acquire(layer:experts:prefetched:)`` takes
    /// the zero-miss, zero-eviction fast path.
    public func preloadAll() throws {
        for layer in orderedLayerIDs where isFullResidency(layer: layer) {
            try preload(layer: layer)
        }
    }

    /// Sequentially preloads every expert `0..<expertCount` of `layer` into
    /// direct-mapped slot `e == expert` of its contiguous `MTLBuffer`.
    public func preload(layer: Int) throws {
        guard let layerDesc = layers[layer] else {
            throw GGMLExpertSlabPoolError.operatorInput("layer \(layer) has no routed experts")
        }
        guard width == layerDesc.expertCount else {
            throw GGMLExpertSlabPoolError.configuration(
                "cannot preload full residency for layer \(layer): width \(width) != expertCount \(layerDesc.expertCount)")
        }

        fullResidencyLock.lock()
        if preloadedFullSlabs[layer] != nil {
            fullResidencyLock.unlock()
            return
        }
        fullResidencyLock.unlock()

        let slab = try slabFor(layer)
        let expertCount = layerDesc.expertCount
        for expert in 0..<expertCount {
            condition.lock()
            guard !shuttingDown else {
                condition.unlock()
                throw GGMLExpertSlabPoolError.shutDown
            }
            if slab.slots[expert].expert == expert && !slab.slots[expert].filling
                && !slab.slots[expert].failed
            {
                slab.slots[expert].fresh = false
                condition.unlock()
                continue
            }
            while slab.slots[expert].filling && !shuttingDown {
                condition.wait()
            }
            guard !shuttingDown else {
                condition.unlock()
                throw GGMLExpertSlabPoolError.shutDown
            }
            if slab.slots[expert].expert == expert && !slab.slots[expert].failed {
                slab.slots[expert].fresh = false
                condition.unlock()
                continue
            }
            slab.slots[expert].expert = expert
            slab.slots[expert].filling = true
            slab.slots[expert].failed = false
            slab.slots[expert].fresh = false
            slab.slotOfExpert[expert] = expert
            ioGroup.enter()
            condition.unlock()

            let started = MonotonicClock.now()
            let readResult: Result<Int, Error>
            do {
                let bytes = try readExpertIntoSlot(
                    slab: slab, slot: expert, layerDesc: layerDesc, expert: expert,
                    isGhostHit: false)
                readResult = .success(bytes)
            } catch {
                readResult = .failure(error)
            }
            ioGroup.leave()
            let ended = MonotonicClock.now()

            condition.lock()
            slab.slots[expert].filling = false
            switch readResult {
            case .success(let bytes):
                slab.slots[expert].failed = false
                slab.slots[expert].fresh = false
                clock &+= 1
                slab.slots[expert].stamp = clock
                recordReadLocked(bytes: bytes, queued: started, started: started, ended: ended)
                condition.broadcast()
                condition.unlock()
            case .failure(let error):
                evictLocked(expert, in: slab)
                condition.broadcast()
                condition.unlock()
                throw error
            }
        }

        condition.lock()
        let stillAlive = !shuttingDown && slabs[layer] === slab
        if stillAlive {
            slab.fullResidencyLoaded = true
        }
        condition.unlock()

        if stillAlive {
            fullResidencyLock.lock()
            if !fullResidencyShutDown {
                preloadedFullSlabs[layer] = slab
            }
            fullResidencyLock.unlock()
        }
    }

    // MARK: - Prefetch & Demand-Priority I/O Gate

    /// Schedules asynchronous background reads for any expert in `experts` of
    /// `layer` that is not currently resident or being filled.
    ///
    /// Background prefetch tasks yield to in-flight foreground `acquire` misses
    /// (`activeDemandMisses > 0`) before claiming an I/O slot and issuing `pread`,
    /// preventing speculative reads from causing head-of-line NVMe stalls.
    public func prefetch(layer: Int, experts: [Int]) throws {
        try scheduleReads(layer: layer, experts: experts, isDemand: false, preserveProtected: false)
    }

    private typealias QueuedRead = (slot: Int, expert: Int, isGhostHit: Bool)

    private func scheduleReads(
        layer: Int,
        experts: [Int],
        isDemand: Bool,
        preserveProtected: Bool
    ) throws {
        guard let layerDesc = layers[layer] else {
            throw GGMLExpertSlabPoolError.operatorInput("layer \(layer) has no routed experts")
        }
        for expert in experts {
            guard (0..<layerDesc.expertCount).contains(expert) else {
                throw GGMLExpertSlabPoolError.operatorInput(
                    "expert \(expert) is outside 0..<\(layerDesc.expertCount)")
            }
        }
        guard !experts.isEmpty else { return }

        // Fast-path exit when this layer is already fully preloaded.
        fullResidencyLock.lock()
        let alreadyFull = preloadedFullSlabs[layer] != nil
        fullResidencyLock.unlock()
        if alreadyFull { return }

        let slab = try slabFor(layer)

        condition.lock()
        guard !shuttingDown else {
            condition.unlock()
            throw GGMLExpertSlabPoolError.shutDown
        }
        let scheduled = scheduleReadsLocked(
            expertsToSchedule: experts,
            pinnedExperts: [],
            in: slab,
            isDemand: isDemand,
            preserveProtected: preserveProtected)
        if scheduled.promotedExisting {
            condition.broadcast()
        }
        condition.unlock()

        if !scheduled.queued.isEmpty {
            dispatchQueuedReads(
                scheduled.queued, slab: slab, layerDesc: layerDesc, isDemand: isDemand)
        }
    }

    /// Must be called with `condition` held and `!shuttingDown`.
    /// Pins any resident or filling slots for `pinnedExperts` and
    /// `expertsToSchedule`, promotes in-flight filling slots in
    /// `expertsToSchedule` to demand priority when `isDemand == true`, and
    /// claims victims for missing experts in `expertsToSchedule`.
    ///
    /// The caller must broadcast `condition` when `promotedExisting == true`,
    /// unlock `condition`, and then dispatch `queued` via
    /// ``dispatchQueuedReads(_:slab:layerDesc:isDemand:)``.
    private func scheduleReadsLocked(
        expertsToSchedule: [Int],
        pinnedExperts: [Int],
        in slab: LayerSlab,
        isDemand: Bool,
        preserveProtected: Bool
    ) -> (queued: [QueuedRead], promotedExisting: Bool) {
        var pinned = Set<Int>()
        var promotedExisting = false

        for expert in pinnedExperts {
            if let slot = slab.slotOfExpert[expert] {
                pinned.insert(slot)
            }
        }
        for expert in expertsToSchedule {
            if let slot = slab.slotOfExpert[expert] {
                pinned.insert(slot)
                clock &+= 1
                slab.slots[slot].stamp = clock
                if isDemand && slab.slots[slot].filling && !slab.slots[slot].promotedToDemand {
                    slab.slots[slot].promotedToDemand = true
                    promotedExisting = true
                }
            }
        }

        var queued = [QueuedRead]()
        let missing = Array(Set(expertsToSchedule)).sorted().filter { (e: Int) -> Bool in
            slab.slotOfExpert[e] == nil
        }
        for expert in missing where slab.slotOfExpert[expert] == nil {
            guard !shuttingDown else { break }
            let victim: Int?
            if slab.isFullResidency {
                let s = slab.slots[expert]
                victim = (!s.filling && s.leases == 0 && s.expert == nil) ? expert : nil
            } else {
                victim = claimVictimLocked(
                    in: slab,
                    excluding: pinned,
                    allowProtectedEviction: !preserveProtected)
            }
            guard let victim else {
                if slab.isFullResidency { continue } else { break }
            }
            let isGhostHit = victimCache?.consumeGhostHit(layer: slab.layer, expert: expert) ?? false
            assignLocked(victim, to: expert, in: slab)
            slab.slots[victim].filling = true
            slab.slots[victim].promotedToDemand = isDemand
            if isDemand {
                _activeDemandMisses += 1
            }
            pinned.insert(victim)
            ioGroup.enter()
            queued.append((victim, expert, isGhostHit))
        }
        return (queued, promotedExisting)
    }

    private func dispatchQueuedReads(
        _ queued: [QueuedRead],
        slab: LayerSlab,
        layerDesc: GGMLExpertLayerDescriptor,
        isDemand: Bool
    ) {
        let group = ioGroup
        for (slot, expert, isGhostHit) in queued {
            let submitted = MonotonicClock.now()
            queue.async { [weak self, slab, group] in
                defer { group.leave() }
                guard let self else { return }

                var acquiredSemaphore = false
                var yielded = false
                while true {
                    self.condition.lock()
                    while !isDemand && self._activeDemandMisses > 0
                        && !self.shuttingDown && !slab.slots[slot].promotedToDemand
                    {
                        if !yielded {
                            self._prefetchYieldCount += 1
                            yielded = true
                        }
                        self.condition.wait()
                    }
                    if self.shuttingDown {
                        if isDemand {
                            self._activeDemandMisses = Swift.max(0, self._activeDemandMisses - 1)
                        }
                        if slab.slots[slot].expert == expert && slab.slots[slot].filling {
                            slab.slots[slot].filling = false
                            slab.slots[slot].promotedToDemand = false
                            self.evictLocked(slot, in: slab)
                        }
                        self.condition.broadcast()
                        self.condition.unlock()
                        return
                    }
                    let promoted = isDemand || slab.slots[slot].promotedToDemand
                    self.condition.unlock()

                    self.semaphore.wait()

                    self.condition.lock()
                    if self.shuttingDown {
                        if isDemand {
                            self._activeDemandMisses = Swift.max(0, self._activeDemandMisses - 1)
                        }
                        if slab.slots[slot].expert == expert && slab.slots[slot].filling {
                            slab.slots[slot].filling = false
                            slab.slots[slot].promotedToDemand = false
                            self.evictLocked(slot, in: slab)
                        }
                        self.condition.broadcast()
                        self.condition.unlock()
                        self.semaphore.signal()
                        return
                    }
                    let shouldYield = !promoted && self._activeDemandMisses > 0
                        && !slab.slots[slot].promotedToDemand
                    if shouldYield && !yielded {
                        self._prefetchYieldCount += 1
                        yielded = true
                    }
                    self.condition.unlock()

                    if shouldYield {
                        self.semaphore.signal()
                        continue
                    }
                    acquiredSemaphore = true
                    break
                }
                defer {
                    if acquiredSemaphore {
                        self.semaphore.signal()
                    }
                }

                let started = MonotonicClock.now()
                let readBytes = try? self.readExpertIntoSlot(
                    slab: slab, slot: slot, layerDesc: layerDesc, expert: expert,
                    isGhostHit: isGhostHit)
                let ended = MonotonicClock.now()

                self.condition.lock()
                if isDemand {
                    self._activeDemandMisses = Swift.max(0, self._activeDemandMisses - 1)
                }
                if slab.slots[slot].expert == expert && slab.slots[slot].filling {
                    slab.slots[slot].filling = false
                    slab.slots[slot].promotedToDemand = false
                    if let readBytes, !self.shuttingDown {
                        self.recordReadLocked(
                            bytes: readBytes, queued: submitted, started: started, ended: ended)
                    } else {
                        slab.slots[slot].failed = true
                        self.evictLocked(slot, in: slab)
                    }
                }
                self.condition.broadcast()
                self.condition.unlock()
            }
        }
    }

    // MARK: - Early Reads of Guessed Experts

    /// Starts reading experts of `layer` that a guess expects it to ask for, best guess first:
    /// at most `limit` of the first `candidates` in `ranked` that are not in the slab. The layer's
    /// next ``acquireImmediateHits(layer:experts:keepExperts:scheduleDemandMisses:preserveProtected:)``
    /// uses them, waits for them, or gives them up.
    ///
    /// A guess takes an empty slot or the coldest probationary one, never one that is leased,
    /// being filled, protected or held by an expert in `ranked`. Without such a slot it is left
    /// out. A guess only costs a read, so nothing here throws: what goes wrong comes up when the
    /// layer asks for the expert.
    public func readGuesses(layer: Int, ranked: [Int], candidates: Int, limit: Int) {
        guard limit > 0, let layerDesc = layers[layer], width < layerDesc.expertCount,
            let slab = try? slabFor(layer)
        else { return }

        var started = [GuessRead]()
        condition.lock()
        let keep = Set(ranked.compactMap { slab.slotOfExpert[$0] })
        for expert in ranked.prefix(candidates) where started.count < limit {
            guard !shuttingDown, (0..<layerDesc.expertCount).contains(expert),
                slab.slotOfExpert[expert] == nil
            else { continue }
            guard let victim = claimVictimLocked(
                in: slab, excluding: keep, allowProtectedEviction: false)
            else { break }
            let guess = GuessRead(
                slab: slab, slot: victim, expert: expert, replaced: slab.slots[victim])
            if let replaced = guess.replaced.expert {
                slab.slotOfExpert[replaced] = nil
            }
            clock &+= 1
            slab.slots[victim] = Slot(expert: expert, filling: true, fresh: true, stamp: clock)
            slab.slotOfExpert[expert] = victim
            guessWorkers += 1
            ioGroup.enter()
            openGuesses.append(guess)
            started.append(guess)
        }
        condition.unlock()

        for guess in started {
            queue.async { [weak self, ioGroup] in
                defer { ioGroup.leave() }
                self?.runGuess(guess, layerDesc: layerDesc)
            }
        }
    }

    /// Gives up the guesses whose layer never asked and waits until no guess is being read. For
    /// the end of a step, also of one that throws.
    public func settleGuesses() {
        condition.lock()
        resolveGuessesLocked(in: nil, wanted: [])
        while guessWorkers > 0 {
            condition.wait()
        }
        condition.unlock()
    }

    private func runGuess(_ guess: GuessRead, layerDesc: GGMLExpertLayerDescriptor) {
        let slab = guess.slab
        let queued = MonotonicClock.now()
        condition.lock()
        while guess.state == .queued, !shuttingDown, _activeDemandMisses > 0,
            !slab.slots[guess.slot].promotedToDemand
        {
            condition.wait()
        }
        condition.unlock()

        semaphore.wait()
        defer { semaphore.signal() }

        condition.lock()
        defer {
            guessWorkers -= 1
            condition.broadcast()
            condition.unlock()
        }
        if shuttingDown {
            dropGuessLocked(guess)
        }
        guard guess.state == .queued else { return }
        guess.state = .reading
        let isGhostHit = victimCache?.consumeGhostHit(layer: slab.layer, expert: guess.expert) ?? false
        if let replaced = guess.replaced.expert {
            victimCache?.recordEviction(layer: slab.layer, expert: replaced)
            _expertEvictions += 1
        }
        condition.unlock()

        let started = MonotonicClock.now()
        let bytes = try? readExpertIntoSlot(
            slab: slab, slot: guess.slot, layerDesc: layerDesc, expert: guess.expert,
            isGhostHit: isGhostHit)
        let ended = MonotonicClock.now()

        condition.lock()
        slab.slots[guess.slot].filling = false
        slab.slots[guess.slot].promotedToDemand = false
        if let bytes, !shuttingDown {
            guess.state = .read
            recordReadLocked(bytes: bytes, queued: queued, started: started, ended: ended)
            _guesses.read += 1
            _guesses.bytesRead &+= UInt64(bytes)
            if guess.isWanted { _guesses.used += 1 }
        } else {
            guess.state = .failed
            evictLocked(guess.slot, in: slab)
        }
    }

    /// Closes the open guesses of `slab`, or of every slab, against the experts its layer asks
    /// for. A wrong guess that is not being read yet gives its slot back as it was; any other is
    /// the slab's next victim. Must be called with `condition` held.
    private func resolveGuessesLocked(in slab: LayerSlab?, wanted: [Int]) {
        guard !openGuesses.isEmpty else { return }
        for guess in openGuesses where slab == nil || guess.slab === slab {
            if wanted.contains(guess.expert) {
                guess.isWanted = true
                if guess.state == .read {
                    _guesses.used += 1
                    _guesses.ready += 1
                }
            } else {
                dropGuessLocked(guess)
                if guess.state == .reading || guess.state == .read,
                    guess.slab.slots[guess.slot].expert == guess.expert
                {
                    guess.slab.slots[guess.slot].stamp = 0
                }
            }
            if guess.state != .dropped, let replaced = guess.replaced.expert,
                wanted.contains(replaced)
            {
                _guesses.displaced += 1
            }
        }
        openGuesses.removeAll { slab == nil || $0.slab === slab }
        condition.broadcast()
    }

    /// Puts back what the slot held if the read has not begun. Must be called with `condition` held.
    private func dropGuessLocked(_ guess: GuessRead) {
        guard guess.state == .queued else { return }
        guess.state = .dropped
        _guesses.dropped += 1
        let slab = guess.slab
        slab.slotOfExpert[guess.expert] = nil
        slab.slots[guess.slot] = Slot()
        if let replaced = guess.replaced.expert, slab.slotOfExpert[replaced] == nil {
            slab.slots[guess.slot] = guess.replaced
            slab.slotOfExpert[replaced] = guess.slot
        }
    }

    // MARK: - Lease & Acquire

    /// Active pin over one or more resident expert slots in a layer's `MTLBuffer`.
    ///
    /// Pinned slots cannot be evicted until ``complete()`` is called (or the
    /// lease is deallocated). For asynchronous GPU execution, pass the
    /// `MTLCommandBuffer` to ``completeOnCommandBuffer(_:)`` so slots remain
    /// pinned until the GPU finishes executing the encoded expert kernels.
    public final class Lease: @unchecked Sendable {
        private let pool: GGMLExpertSlabPool
        private let slab: LayerSlab
        private let pinnedSlots: [Int]
        private let isFullResidency: Bool

        public let layer: Int
        /// Contiguous `[width * layout.bundleStride]` Metal buffer for this layer.
        public let buffer: MTLBuffer
        /// Validated `EXPB` v3 layout for this layer.
        public let layout: ExpertBundleContainer.GGMLLayout
        /// Requested experts in the caller's order.
        public let experts: [Int]
        /// Slot index for each entry in ``experts``, in the caller's order.
        public let slotIndices: [Int]
        /// Byte offset (`slot * layout.bundleStride`) in ``buffer`` for each
        /// entry in ``experts``, in the caller's order.
        public let slotOffsets: [Int]
        /// Map from expert ID to its slot index in ``buffer``.
        public let slotOfExpert: [Int: Int]

        private let stateLock = NSLock()
        private var completed = false

        public var gate: ExpertBundleContainer.GGMLProjectionLayout { layout.gate }
        public var up: ExpertBundleContainer.GGMLProjectionLayout { layout.up }
        public var down: ExpertBundleContainer.GGMLProjectionLayout { layout.down }

        fileprivate init(
            pool: GGMLExpertSlabPool,
            slab: LayerSlab,
            pinnedSlots: [Int],
            isFullResidency: Bool,
            experts: [Int],
            slotIndices: [Int],
            slotOffsets: [Int],
            slotOfExpert: [Int: Int]
        ) {
            self.pool = pool
            self.slab = slab
            self.pinnedSlots = pinnedSlots
            self.isFullResidency = isFullResidency
            self.layer = slab.layer
            self.buffer = slab.buffer
            self.layout = slab.layout
            self.experts = experts
            self.slotIndices = slotIndices
            self.slotOffsets = slotOffsets
            self.slotOfExpert = slotOfExpert
        }

        /// Byte offset of `expert`'s bundle start inside ``buffer``, or `nil` if
        /// not part of this lease.
        @inline(__always)
        public func slotOffset(forExpert expert: Int) -> Int? {
            guard let slot = slotOfExpert[expert] else { return nil }
            return slot * layout.bundleStride
        }

        /// Exact byte offset of `expert`'s `projection` (`gate`, `up`, `down`)
        /// inside ``buffer``, ready to pass directly as `weightByteOffset` to
        /// ``GGMLQuantMetalKernels/encodeMatvec`` or `encodeMatmul`.
        @inline(__always)
        public func weightByteOffset(
            forExpert expert: Int, projection: ExpertBundleContainer.ProjectionSlot
        ) -> Int? {
            guard let base = slotOffset(forExpert: expert) else { return nil }
            return base + layout.projection(projection).offsetInBundle
        }

        /// Exact byte offset of the `index`-th requested expert's `projection`
        /// inside ``buffer``, ready for ``GGMLQuantMetalKernels``.
        @inline(__always)
        public func weightByteOffset(
            atIndex index: Int, projection: ExpertBundleContainer.ProjectionSlot
        ) -> Int {
            slotOffsets[index] + layout.projection(projection).offsetInBundle
        }

        /// Attaches lease completion to `commandBuffer`'s completion handler so
        /// the pinned slots are released as soon as the GPU finishes executing.
        public func completeOnCommandBuffer(_ commandBuffer: MTLCommandBuffer) {
            commandBuffer.addCompletedHandler { [self] _ in
                self.complete()
            }
        }

        /// Releases the pinned slots back to the pool. Safe to call multiple times.
        public func complete() {
            stateLock.lock()
            guard !completed else {
                stateLock.unlock()
                return
            }
            completed = true
            stateLock.unlock()
            if !isFullResidency {
                pool.release(pinnedSlots, in: slab)
            }
        }

        deinit { complete() }
    }

    /// Acquires and pins the requested `experts` of `layer` in `layer`'s slab
    /// `MTLBuffer`, reading any missed experts on demand (or awaiting in-flight
    /// prefetches).
    ///
    /// When `preserveProtected == true` (short Turn 2+ follow-up prefills),
    /// cache hits do not promote probationary experts into `.protected` (preventing
    /// demotion of warm `.protected` decode experts) and evictions strictly prefer
    /// empty/probationary slots, falling back to `.protected` only when every
    /// non-protected slot is pinned.
    public func acquire(
        layer: Int,
        experts: [Int],
        prefetched: Bool = false,
        preserveProtected: Bool = false
    ) throws -> Lease {
        guard !experts.isEmpty else {
            throw GGMLExpertSlabPoolError.operatorInput("no experts to acquire")
        }
        guard let layerDesc = layers[layer] else {
            throw GGMLExpertSlabPoolError.operatorInput("layer \(layer) has no routed experts")
        }
        for expert in experts {
            guard (0..<layerDesc.expertCount).contains(expert) else {
                throw GGMLExpertSlabPoolError.operatorInput(
                    "expert \(expert) is outside 0..<\(layerDesc.expertCount)")
            }
        }

        // Fast path: full-residency layer already completely preloaded.
        // Zero SLRU lock contention, zero misses, slot == expert.
        fullResidencyLock.lock()
        let fullSlab = preloadedFullSlabs[layer]
        if fullSlab != nil {
            fastPathHits += Set(experts).count
        }
        fullResidencyLock.unlock()
        if let fullSlab {
            return makeFullResidencyLease(slab: fullSlab, experts: experts)
        }

        let distinct = Array(Set(experts)).sorted()
        guard distinct.count <= width else {
            throw GGMLExpertSlabPoolError.configuration(
                "acquiring \(distinct.count) distinct experts on layer \(layer) exceeds slab width \(width)")
        }

        if !prefetched, distinct.count > 1 {
            try scheduleReads(
                layer: layer, experts: distinct, isDemand: true,
                preserveProtected: preserveProtected)
        }

        let slab = try slabFor(layer)
        var leasedSlots = [Int]()
        leasedSlots.reserveCapacity(distinct.count)
        var slotMap = [Int: Int](minimumCapacity: distinct.count)

        condition.lock()
        let promotedFullSlab: LayerSlab?
        do {
            for expert in distinct {
                let slot = try leaseOneLocked(
                    expert, in: slab, layerDesc: layerDesc,
                    alreadyLeased: leasedSlots, wanted: distinct,
                    preserveProtected: preserveProtected)
                leasedSlots.append(slot)
                slotMap[expert] = slot
            }
            promotedFullSlab = takeFullResidencyPromotionLocked(slab, layerDesc: layerDesc)
            condition.unlock()
        } catch {
            for slot in leasedSlots {
                slab.slots[slot].leases = Swift.max(0, slab.slots[slot].leases - 1)
            }
            condition.broadcast()
            condition.unlock()
            throw error
        }
        publishFullResidencySlab(promotedFullSlab)

        return makeStreamingLease(
            slab: slab, pinnedSlots: leasedSlots, experts: experts, slotMap: slotMap)
    }

    /// Convenience prefill acquire that optionally preserves warm `.protected`
    /// decode experts on short follow-up turns (`protectWarmDecoded == true`).
    public func acquireForPrefill(
        layer: Int,
        experts: [Int],
        protectWarmDecoded: Bool
    ) throws -> Lease {
        try acquire(
            layer: layer,
            experts: experts,
            prefetched: false,
            preserveProtected: protectWarmDecoded)
    }

    /// Immediately leases every expert in `experts` that is already resident
    /// (and not filling or failed) in `layer`'s slab with zero wait, and returns
    /// the remaining distinct experts ascending in `pending`.
    ///
    /// When `scheduleDemandMisses == true` and `pending` is non-empty, schedules
    /// concurrent background demand reads (`isDemand == true`) for `pending`
    /// inside the same lock acquisition while pinning all resident/filling slots
    /// for `experts` and `keepExperts` so background fills never evict another
    /// expert needed by this gather. Any already-in-flight prefetch for an expert
    /// in `pending` is promoted to demand priority immediately.
    ///
    /// In the returned `Lease` (when non-`nil`), `experts`, `slotIndices`, and
    /// `slotOffsets` correspond 1-to-1 to the distinct resident hits in ascending
    /// expert-ID order, and `slotOfExpert` maps each hit expert ID to its slot.
    public func acquireImmediateHits(
        layer: Int,
        experts: [Int],
        keepExperts: [Int] = [],
        scheduleDemandMisses: Bool = true,
        preserveProtected: Bool = false
    ) throws -> (lease: Lease?, pending: [Int]) {
        let (layerDesc, distinct, allWanted) = try validateStreamingAcquireInputs(
            layer: layer, experts: experts, keepExperts: keepExperts)

        // Fast path: full-residency layer already completely preloaded.
        fullResidencyLock.lock()
        let fullSlab = preloadedFullSlabs[layer]
        if fullSlab != nil {
            fastPathHits += distinct.count
        }
        fullResidencyLock.unlock()
        if let fullSlab {
            return (makeFullResidencyLease(slab: fullSlab, experts: distinct), [])
        }

        let slab = try slabFor(layer)

        var hitExperts = [Int]()
        hitExperts.reserveCapacity(distinct.count)
        var leasedSlots = [Int]()
        leasedSlots.reserveCapacity(distinct.count)
        var slotMap = [Int: Int](minimumCapacity: distinct.count)
        var pending = [Int]()
        var queued = [QueuedRead]()
        var promotedExisting = false
        let promotedFullSlab: LayerSlab?

        condition.lock()
        guard !shuttingDown else {
            condition.unlock()
            throw GGMLExpertSlabPoolError.shutDown
        }
        resolveGuessesLocked(in: slab, wanted: allWanted)
        for expert in distinct {
            if let slot = slab.slotOfExpert[expert],
                !slab.slots[slot].filling,
                !slab.slots[slot].failed
            {
                leaseResidentSlotLocked(slot, in: slab, preserveProtected: preserveProtected)
                hitExperts.append(expert)
                leasedSlots.append(slot)
                slotMap[expert] = slot
            } else {
                pending.append(expert)
                if let slot = slab.slotOfExpert[expert],
                    slab.slots[slot].filling,
                    !slab.slots[slot].promotedToDemand
                {
                    slab.slots[slot].promotedToDemand = true
                    promotedExisting = true
                }
            }
        }
        if scheduleDemandMisses && !pending.isEmpty {
            let scheduled = scheduleReadsLocked(
                expertsToSchedule: pending,
                pinnedExperts: allWanted,
                in: slab,
                isDemand: true,
                preserveProtected: preserveProtected)
            queued = scheduled.queued
            if scheduled.promotedExisting {
                promotedExisting = true
            }
        }
        if promotedExisting {
            condition.broadcast()
        }
        promotedFullSlab = takeFullResidencyPromotionLocked(slab, layerDesc: layerDesc)
        condition.unlock()

        publishFullResidencySlab(promotedFullSlab)

        if !queued.isEmpty {
            dispatchQueuedReads(queued, slab: slab, layerDesc: layerDesc, isDemand: true)
        }

        guard !hitExperts.isEmpty else { return (nil, pending) }
        return (
            makeStreamingLease(
                slab: slab, pinnedSlots: leasedSlots, experts: hitExperts, slotMap: slotMap),
            pending
        )
    }

    /// Waits until at least one expert in `experts` is resident (and not filling
    /// or failed) in `layer`'s slab, leases every currently ready expert in
    /// `experts`, and returns that `Lease` alongside the remaining unready
    /// distinct experts (ascending).
    ///
    /// Wakes as soon as the first in-flight miss finishes without waiting for
    /// slower stragglers. If no expert in `experts` is currently resident or in
    /// flight (e.g. caller did not pre-schedule, a background read failed and was
    /// evicted, or the slab was full during ``acquireImmediateHits``), loads the
    /// first missing expert synchronously via `leaseOneLocked` while protecting
    /// `keepExperts` from eviction so callers always make forward progress.
    ///
    /// In the returned `Lease`, `experts`, `slotIndices`, and `slotOffsets`
    /// correspond 1-to-1 to the distinct ready experts in ascending expert-ID
    /// order, and `slotOfExpert` maps each ready expert ID to its slot.
    public func acquireNextReady(
        layer: Int,
        experts: [Int],
        keepExperts: [Int] = [],
        preserveProtected: Bool = false
    ) throws -> (lease: Lease, remaining: [Int]) {
        let (layerDesc, distinct, allWanted) = try validateStreamingAcquireInputs(
            layer: layer, experts: experts, keepExperts: keepExperts)

        // Fast path: full-residency layer already completely preloaded.
        fullResidencyLock.lock()
        let fullSlab = preloadedFullSlabs[layer]
        if fullSlab != nil {
            fastPathHits += distinct.count
        }
        fullResidencyLock.unlock()
        if let fullSlab {
            return (makeFullResidencyLease(slab: fullSlab, experts: distinct), [])
        }

        let slab = try slabFor(layer)

        condition.lock()
        do {
            while true {
                guard !shuttingDown else {
                    throw GGMLExpertSlabPoolError.shutDown
                }
                var readySlots = [(expert: Int, slot: Int)]()
                readySlots.reserveCapacity(distinct.count)
                var anyFilling = false
                var promotedAny = false
                for expert in distinct {
                    if let slot = slab.slotOfExpert[expert] {
                        if slab.slots[slot].filling {
                            if !slab.slots[slot].promotedToDemand {
                                slab.slots[slot].promotedToDemand = true
                                promotedAny = true
                            }
                            anyFilling = true
                        } else if !slab.slots[slot].failed {
                            readySlots.append((expert, slot))
                        }
                    }
                }
                if promotedAny {
                    condition.broadcast()
                }
                if !readySlots.isEmpty {
                    var readyExperts = [Int]()
                    readyExperts.reserveCapacity(readySlots.count)
                    var leasedSlots = [Int]()
                    leasedSlots.reserveCapacity(readySlots.count)
                    var slotMap = [Int: Int](minimumCapacity: readySlots.count)
                    for (expert, slot) in readySlots {
                        leaseResidentSlotLocked(
                            slot, in: slab, preserveProtected: preserveProtected)
                        readyExperts.append(expert)
                        leasedSlots.append(slot)
                        slotMap[expert] = slot
                    }
                    let remaining = distinct.filter { (e: Int) -> Bool in slotMap[e] == nil }
                    let promotedFullSlab = takeFullResidencyPromotionLocked(
                        slab, layerDesc: layerDesc)
                    condition.unlock()
                    publishFullResidencySlab(promotedFullSlab)
                    return (
                        makeStreamingLease(
                            slab: slab, pinnedSlots: leasedSlots,
                            experts: readyExperts, slotMap: slotMap),
                        remaining
                    )
                }
                if anyFilling {
                    condition.wait()
                    continue
                }
                // Fallback: no remaining expert is resident or in flight; load
                // the first missing expert synchronously for forward progress.
                let target = distinct[0]
                let slot = try leaseOneLocked(
                    target,
                    in: slab,
                    layerDesc: layerDesc,
                    alreadyLeased: [],
                    wanted: allWanted,
                    preserveProtected: preserveProtected)
                let remaining = Array(distinct.dropFirst())
                let promotedFullSlab = takeFullResidencyPromotionLocked(slab, layerDesc: layerDesc)
                condition.unlock()
                publishFullResidencySlab(promotedFullSlab)
                return (
                    makeStreamingLease(
                        slab: slab, pinnedSlots: [slot],
                        experts: [target], slotMap: [target: slot]),
                    remaining
                )
            }
        } catch {
            condition.broadcast()
            condition.unlock()
            throw error
        }
    }

    private func validateStreamingAcquireInputs(
        layer: Int,
        experts: [Int],
        keepExperts: [Int]
    ) throws -> (layerDesc: GGMLExpertLayerDescriptor, distinct: [Int], allWanted: [Int]) {
        guard !experts.isEmpty else {
            throw GGMLExpertSlabPoolError.operatorInput("no experts to acquire")
        }
        guard let layerDesc = layers[layer] else {
            throw GGMLExpertSlabPoolError.operatorInput("layer \(layer) has no routed experts")
        }
        for expert in experts {
            guard (0..<layerDesc.expertCount).contains(expert) else {
                throw GGMLExpertSlabPoolError.operatorInput(
                    "expert \(expert) is outside 0..<\(layerDesc.expertCount)")
            }
        }
        for expert in keepExperts {
            guard (0..<layerDesc.expertCount).contains(expert) else {
                throw GGMLExpertSlabPoolError.operatorInput(
                    "keepExpert \(expert) is outside 0..<\(layerDesc.expertCount)")
            }
        }
        let distinct = Array(Set(experts)).sorted()
        let allWanted = Array(Set(distinct + keepExperts)).sorted()
        guard distinct.count <= width, allWanted.count <= width else {
            throw GGMLExpertSlabPoolError.configuration(
                "acquiring \(Swift.max(distinct.count, allWanted.count)) distinct experts on layer "
                    + "\(layer) exceeds slab width \(width)")
        }
        return (layerDesc, distinct, allWanted)
    }

    private func makeFullResidencyLease(
        slab: LayerSlab,
        experts: [Int]
    ) -> Lease {
        let stride = slab.layout.bundleStride
        var slotIndices = [Int]()
        slotIndices.reserveCapacity(experts.count)
        var slotOffsets = [Int]()
        slotOffsets.reserveCapacity(experts.count)
        var slotMap = [Int: Int](minimumCapacity: experts.count)
        for expert in experts {
            slotIndices.append(expert)
            slotOffsets.append(expert * stride)
            slotMap[expert] = expert
        }
        return Lease(
            pool: self,
            slab: slab,
            pinnedSlots: [],
            isFullResidency: true,
            experts: experts,
            slotIndices: slotIndices,
            slotOffsets: slotOffsets,
            slotOfExpert: slotMap)
    }

    private func makeStreamingLease(
        slab: LayerSlab,
        pinnedSlots: [Int],
        experts: [Int],
        slotMap: [Int: Int]
    ) -> Lease {
        let stride = slab.layout.bundleStride
        var slotIndices = [Int]()
        slotIndices.reserveCapacity(experts.count)
        var slotOffsets = [Int]()
        slotOffsets.reserveCapacity(experts.count)
        for expert in experts {
            let slot = slotMap[expert]!
            slotIndices.append(slot)
            slotOffsets.append(slot * stride)
        }
        return Lease(
            pool: self,
            slab: slab,
            pinnedSlots: pinnedSlots,
            isFullResidency: false,
            experts: experts,
            slotIndices: slotIndices,
            slotOffsets: slotOffsets,
            slotOfExpert: slotMap)
    }

    /// Must be called with `condition` held. Pins a resident, non-filling slot,
    /// updates hit/freshness accounting and SLRU promotion, and advances recency.
    private func leaseResidentSlotLocked(
        _ slot: Int,
        in slab: LayerSlab,
        preserveProtected: Bool
    ) {
        slab.slots[slot].leases += 1
        if slab.slots[slot].fresh {
            slab.slots[slot].fresh = false
        } else {
            _expertHits += 1
            if !slab.isFullResidency && !preserveProtected {
                promoteLocked(slot, in: slab)
            }
        }
        clock &+= 1
        slab.slots[slot].stamp = clock
    }

    /// Must be called with `condition` held. If `slab` is a full-residency layer
    /// with every slot resident, clean, and already leased at least once
    /// (`!s.fresh`), marks it loaded and returns `slab` to publish via
    /// ``publishFullResidencySlab(_:)`` after releasing `condition`.
    private func takeFullResidencyPromotionLocked(
        _ slab: LayerSlab,
        layerDesc: GGMLExpertLayerDescriptor
    ) -> LayerSlab? {
        guard !shuttingDown,
            slabs[slab.layer] === slab,
            slab.isFullResidency,
            !slab.fullResidencyLoaded,
            slab.slotOfExpert.count == layerDesc.expertCount,
            slab.slots.allSatisfy({ (s: Slot) -> Bool in
                !s.filling && !s.failed && !s.fresh && s.expert != nil
            })
        else { return nil }
        slab.fullResidencyLoaded = true
        return slab
    }

    private func publishFullResidencySlab(_ slab: LayerSlab?) {
        guard let slab else { return }
        fullResidencyLock.lock()
        if !fullResidencyShutDown {
            preloadedFullSlabs[slab.layer] = slab
        }
        fullResidencyLock.unlock()
    }

    private func leaseOneLocked(
        _ expert: Int,
        in slab: LayerSlab,
        layerDesc: GGMLExpertLayerDescriptor,
        alreadyLeased: [Int],
        wanted: [Int],
        preserveProtected: Bool
    ) throws -> Int {
        while true {
            guard !shuttingDown else {
                throw GGMLExpertSlabPoolError.shutDown
            }
            if let slot = slab.slotOfExpert[expert] {
                if slab.slots[slot].filling {
                    if !slab.slots[slot].promotedToDemand {
                        slab.slots[slot].promotedToDemand = true
                        condition.broadcast()
                    }
                    condition.wait()
                    continue
                }
                leaseResidentSlotLocked(slot, in: slab, preserveProtected: preserveProtected)
                return slot
            }

            let victim: Int
            if slab.isFullResidency {
                let s = slab.slots[expert]
                if s.filling {
                    if !s.promotedToDemand {
                        slab.slots[expert].promotedToDemand = true
                        condition.broadcast()
                    }
                    condition.wait()
                    continue
                }
                if s.expert == expert {
                    continue
                }
                guard s.leases == 0 else {
                    throw GGMLExpertSlabPoolError.configuration(
                        "layer \(slab.layer) direct slot \(expert) is unexpectedly leased")
                }
                victim = expert
            } else {
                let keep = Set(alreadyLeased).union(wanted.compactMap { slab.slotOfExpert[$0] })
                let chosen: Int?
                if preserveProtected {
                    if let nonProtected = claimVictimLocked(
                        in: slab, excluding: keep, allowProtectedEviction: false)
                    {
                        chosen = nonProtected
                    } else if slab.slots.contains(where: { (s: Slot) -> Bool in
                        !s.protected && s.filling
                    }) {
                        condition.wait()
                        continue
                    } else {
                        chosen = claimVictimLocked(
                            in: slab, excluding: keep, allowProtectedEviction: true)
                    }
                } else {
                    chosen = claimVictimLocked(
                        in: slab, excluding: keep, allowProtectedEviction: true)
                }
                guard let victimChosen = chosen else {
                    if slab.slots.contains(where: \.filling) {
                        condition.wait()
                        continue
                    }
                    throw GGMLExpertSlabPoolError.configuration(
                        "layer \(slab.layer) has \(width) slots, all pinned by active leases; "
                            + "cannot load expert \(expert)")
                }
                victim = victimChosen
            }

            let isGhostHit = victimCache?.consumeGhostHit(layer: slab.layer, expert: expert) ?? false
            assignLocked(victim, to: expert, in: slab)
            slab.slots[victim].filling = true
            slab.slots[victim].promotedToDemand = true
            slab.slots[victim].leases = 1
            _activeDemandMisses += 1
            ioGroup.enter()
            condition.unlock()

            let started = MonotonicClock.now()
            let readResult: Result<Int, Error>
            do {
                let bytes = try readExpertIntoSlot(
                    slab: slab, slot: victim, layerDesc: layerDesc, expert: expert,
                    isGhostHit: isGhostHit)
                readResult = .success(bytes)
            } catch {
                readResult = .failure(error)
            }
            ioGroup.leave()
            let ended = MonotonicClock.now()

            condition.lock()
            _activeDemandMisses = Swift.max(0, _activeDemandMisses - 1)
            slab.slots[victim].filling = false
            slab.slots[victim].promotedToDemand = false
            switch readResult {
            case .success(let bytes):
                recordReadLocked(bytes: bytes, queued: started, started: started, ended: ended)
                slab.slots[victim].fresh = false
                condition.broadcast()
                return victim
            case .failure(let error):
                slab.slots[victim].leases = 0
                evictLocked(victim, in: slab)
                condition.broadcast()
                throw error
            }
        }
    }

    private func release(_ slots: [Int], in slab: LayerSlab) {
        condition.lock()
        for slot in slots where slab.slots.indices.contains(slot) {
            slab.slots[slot].leases = Swift.max(0, slab.slots[slot].leases - 1)
        }
        condition.broadcast()
        condition.unlock()
    }

    // MARK: - Prefill Wave Planning & Residency Seeding

    /// Number of resident, non-filling `.protected` slots currently held in `layer`'s slab.
    public func protectedCount(layer: Int) -> Int {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer] else { return 0 }
        return slab.slots.reduce(0) { (acc: Int, slot: Slot) -> Int in
            acc + (!slot.filling && !slot.failed && slot.expert != nil && slot.protected ? 1 : 0)
        }
    }

    /// Orders the recency stamps and SLRU protected flags of `layer`'s slab from
    /// a completed prefill pass's expert ranking without reading storage,
    /// allocating Metal memory (`0` extra resident bytes), or modifying read/hit/
    /// eviction counters. No-op when `layer` is configured for full residency.
    public func seedPrefillResidency(
        layer: Int, rankedExperts: [Int], multiHitCount: Int
    ) {
        guard !rankedExperts.isEmpty, !isFullResidency(layer: layer) else { return }
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown, let slab = slabs[layer] else { return }
        for expert in rankedExperts.reversed() {
            guard let slot = slab.slotOfExpert[expert],
                !slab.slots[slot].filling, !slab.slots[slot].failed
            else { continue }
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
        let cap = Self.protectedCapacity(
            width: slab.width, minimumWidth: minimumWidth, policy: cachePolicy)
        guard cap > 0, multiHitCount > 0 else { return }
        let eligible = rankedExperts.prefix(Swift.min(multiHitCount, rankedExperts.count))
        var toPromote: [Int] = []
        toPromote.reserveCapacity(cap)
        for expert in eligible {
            guard let slot = slab.slotOfExpert[expert],
                !slab.slots[slot].filling, !slab.slots[slot].failed
            else { continue }
            if !toPromote.contains(slot) {
                toPromote.append(slot)
                if toPromote.count == cap { break }
            }
        }
        for slot in toPromote.reversed() {
            promoteLocked(slot, in: slab)
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
    }

    /// Convenience overload promoting/seeding `hotExperts` (ordered hottest-first)
    /// into `layer`'s `.protected` slots with zero reads and zero extra Metal bytes.
    public func seedPrefillResidency(layer: Int, hotExperts: [Int]) {
        seedPrefillResidency(layer: layer, rankedExperts: hotExperts, multiHitCount: hotExperts.count)
    }

    /// Partitions the unique routed experts of a prefill chunk (`tokenIDs`) into
    /// disjoint waves of size `<= width`, keeping already-resident experts in
    /// Wave 0 (0 flash reads), preserving warm `.protected` decode experts on
    /// short follow-up turns (`preserveProtected == true`), and landing the
    /// prompt's hottest/tail experts in the final wave on prompt prefills.
    public func planPrefillWaves(
        layer: Int,
        tokenIDs: [[Int]],
        preserveProtected: Bool
    ) -> PrefillWavePlan {
        var freq = [Int: Int]()
        var lastToken = [Int: Int]()
        for (t, ids) in tokenIDs.enumerated() {
            for e in ids {
                freq[e, default: 0] += 1
                lastToken[e] = t
            }
        }
        let rankedExperts = freq.keys.sorted { (a: Int, b: Int) -> Bool in
            let fa = freq[a] ?? 0
            let fb = freq[b] ?? 0
            if fa != fb { return fa > fb }
            let la = lastToken[a] ?? -1
            let lb = lastToken[b] ?? -1
            if la != lb { return la > lb }
            return a < b
        }
        let multiHitCount = rankedExperts.reduce(0) { (acc: Int, e: Int) -> Int in
            acc + ((freq[e] ?? 0) >= 2 ? 1 : 0)
        }
        let tailCount = Set(tokenIDs.last ?? []).count
        let seedPromoteCount = Swift.min(
            rankedExperts.count, Swift.max(multiHitCount, tailCount))

        let W = width
        if isFullResidency(layer: layer) {
            return PrefillWavePlan(
                rankedExperts: rankedExperts,
                seedPromoteCount: 0,
                useSingleLeaseFastPath: true,
                preserveProtected: false,
                waveSteps: rankedExperts.isEmpty
                    ? []
                    : [PrefillWavePlan.WaveStep(
                        experts: rankedExperts,
                        preserveProtected: false,
                        seedHotAfterWave: nil)])
        }

        condition.lock()
        let resident: Set<Int>
        let protectedExperts: Set<Int>
        let protCount: Int
        if let slab = slabs[layer] {
            var res = Set<Int>()
            var prot = Set<Int>()
            for slot in slab.slots {
                guard !slot.filling, !slot.failed, let expert = slot.expert else { continue }
                res.insert(expert)
                if slot.protected {
                    prot.insert(expert)
                }
            }
            resident = res
            protectedExperts = prot
            protCount = prot.count
        } else {
            resident = []
            protectedExperts = []
            protCount = 0
        }
        condition.unlock()

        let effectivePreserve = preserveProtected && protCount > 0
        let coldExpertsRanked = rankedExperts.filter { (e: Int) -> Bool in !resident.contains(e) }
        let residentProbationaryHits = rankedExperts.reduce(0) { (acc: Int, e: Int) -> Int in
            acc + ((resident.contains(e) && !protectedExperts.contains(e)) ? 1 : 0)
        }
        let nonProtectedSlots = Swift.max(0, W - protCount)

        // Single-lease fast path when all experts fit in one slab lease without
        // evicting warm `.protected` experts on short follow-up turns (accounting for
        // both pinned probationary hits and newly loaded cold misses).
        if rankedExperts.count <= W
            && (!effectivePreserve
                || (residentProbationaryHits + coldExpertsRanked.count) <= nonProtectedSlots)
        {
            return PrefillWavePlan(
                rankedExperts: rankedExperts,
                seedPromoteCount: seedPromoteCount,
                useSingleLeaseFastPath: true,
                preserveProtected: effectivePreserve,
                waveSteps: rankedExperts.isEmpty
                    ? []
                    : [PrefillWavePlan.WaveStep(
                        experts: rankedExperts,
                        preserveProtected: effectivePreserve,
                        seedHotAfterWave: nil)])
        }

        func chunkFromEnd(_ items: [Int], maxSize: Int) -> [[Int]] {
            guard !items.isEmpty else { return [] }
            let cap = Swift.max(1, maxSize)
            if items.count <= cap { return [items] }
            var chunks: [[Int]] = []
            let rem = items.count % cap
            var idx = 0
            if rem > 0 {
                chunks.append(Array(items[0..<rem]))
                idx = rem
            }
            while idx < items.count {
                let end = Swift.min(items.count, idx + cap)
                chunks.append(Array(items[idx..<end]))
                idx = end
            }
            return chunks
        }

        var steps: [PrefillWavePlan.WaveStep] = []
        let residentWave = rankedExperts.filter { (e: Int) -> Bool in resident.contains(e) }

        if effectivePreserve {
            // Short Turn 2+ follow-up: run already-resident hits in Wave 0 (0 reads),
            // then stream cold experts through ONLY the non-protected probation slots
            // so zero warm `.protected` decode experts are evicted.
            if !residentWave.isEmpty {
                for chunk in chunkFromEnd(residentWave, maxSize: W) {
                    steps.append(PrefillWavePlan.WaveStep(
                        experts: chunk,
                        preserveProtected: true,
                        seedHotAfterWave: nil))
                }
            }
            let coldCap = Swift.max(1, nonProtectedSlots)
            for chunk in chunkFromEnd(Array(coldExpertsRanked.reversed()), maxSize: coldCap) {
                steps.append(PrefillWavePlan.WaveStep(
                    experts: chunk,
                    preserveProtected: true,
                    seedHotAfterWave: nil))
            }
        } else {
            // Prompt prefill warming: run already-resident experts in Wave 0 (0 reads),
            // then cold non-hot experts (coldest first), and land the prompt's hottest /
            // tail experts (`keepHot`) in the final wave so decode starts warm.
            let keepHot = Set(rankedExperts.prefix(W))
            let residentHot = residentWave.filter { (e: Int) -> Bool in keepHot.contains(e) }
            let coldNonHot = Array(
                rankedExperts.filter { (e: Int) -> Bool in
                    !resident.contains(e) && !keepHot.contains(e)
                }.reversed())
            let coldHot = Array(
                rankedExperts.filter { (e: Int) -> Bool in
                    !resident.contains(e) && keepHot.contains(e)
                }.reversed())
            let protCap = Self.protectedCapacity(
                width: W, minimumWidth: minimumWidth, policy: cachePolicy)

            let protectResidentHot = !residentHot.isEmpty && !coldExpertsRanked.isEmpty && protCap > 0
            if !residentWave.isEmpty {
                let seedHot = protectResidentHot
                    ? Array(residentHot.prefix(protCap))
                    : nil
                let resChunks = chunkFromEnd(residentWave, maxSize: W)
                for (idx, chunk) in resChunks.enumerated() {
                    steps.append(PrefillWavePlan.WaveStep(
                        experts: chunk,
                        preserveProtected: false,
                        seedHotAfterWave: idx == resChunks.count - 1 ? seedHot : nil))
                }
            }

            if protectResidentHot {
                let heldHotCount = Swift.min(residentHot.count, protCap)
                let coldCap = Swift.max(1, W - heldHotCount)
                for chunk in chunkFromEnd(coldNonHot, maxSize: coldCap) {
                    steps.append(PrefillWavePlan.WaveStep(
                        experts: chunk,
                        preserveProtected: true,
                        seedHotAfterWave: nil))
                }
                for chunk in chunkFromEnd(coldHot, maxSize: coldCap) {
                    steps.append(PrefillWavePlan.WaveStep(
                        experts: chunk,
                        preserveProtected: true,
                        seedHotAfterWave: nil))
                }
            } else {
                let coldOrdered = coldNonHot + coldHot
                for chunk in chunkFromEnd(coldOrdered, maxSize: W) {
                    steps.append(PrefillWavePlan.WaveStep(
                        experts: chunk,
                        preserveProtected: false,
                        seedHotAfterWave: nil))
                }
            }
        }

        return PrefillWavePlan(
            rankedExperts: rankedExperts,
            seedPromoteCount: seedPromoteCount,
            useSingleLeaseFastPath: false,
            preserveProtected: effectivePreserve,
            waveSteps: steps)
    }

    // MARK: - SLRU Slot Policy

    private func claimVictimLocked(
        in slab: LayerSlab,
        excluding pinned: Set<Int>,
        allowProtectedEviction: Bool = true
    ) -> Int? {
        var best: Int?
        for index in slab.slots.indices {
            let slot = slab.slots[index]
            guard !pinned.contains(index), slot.leases == 0, !slot.filling else { continue }
            if !allowProtectedEviction && slot.protected { continue }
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
        return best
    }

    private func promoteLocked(_ slot: Int, in slab: LayerSlab) {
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

    private func assignLocked(_ slot: Int, to expert: Int, in slab: LayerSlab) {
        if let previous = slab.slots[slot].expert {
            if !slab.slots[slot].failed {
                victimCache?.recordEviction(layer: slab.layer, expert: previous)
            }
            if slab.slotOfExpert[previous] == slot {
                slab.slotOfExpert[previous] = nil
            }
            _expertEvictions += 1
        }
        slab.slots[slot].expert = expert
        slab.slots[slot].failed = false
        slab.slots[slot].fresh = true
        slab.slots[slot].protected = false
        slab.slotOfExpert[expert] = slot
        clock &+= 1
        slab.slots[slot].stamp = clock
    }

    private func evictLocked(_ slot: Int, in slab: LayerSlab) {
        slab.fullResidencyLoaded = false
        if let expert = slab.slots[slot].expert, slab.slotOfExpert[expert] == slot {
            slab.slotOfExpert[expert] = nil
        }
        slab.slots[slot].expert = nil
        slab.slots[slot].failed = false
        slab.slots[slot].fresh = false
        slab.slots[slot].protected = false
    }

    private func recordReadLocked(bytes: Int, queued: UInt64, started: UInt64, ended: UInt64) {
        _bundleReads += 1
        _bytesRead &+= UInt64(bytes)
        _readNanoseconds &+= ended &- started
        readLedger.recordRead(
            bundle: true, bytes: bytes, queued: queued, started: started, ended: ended)
        readLedger.recordMissedExpert()
    }

    // MARK: - Single-pread EXPB v3 Reading & Verification

    private func readExpertIntoSlot(
        slab: LayerSlab,
        slot: Int,
        layerDesc: GGMLExpertLayerDescriptor,
        expert: Int,
        isGhostHit: Bool
    ) throws -> Int {
        try readHook?(layerDesc.layer, expert)
        let destination = slab.slotBuffer(slot)
        let bytesRead: Int
        if let customFill {
            bytesRead = try customFill(layerDesc.layer, expert, destination)
            guard bytesRead == layerDesc.bundlePayloadBytes else {
                throw GGMLExpertSlabPoolError.artifact(
                    "custom fill wrote \(bytesRead) B for layer \(layerDesc.layer) expert \(expert), "
                        + "expected \(layerDesc.bundlePayloadBytes) B")
            }
        } else {
            let useCachedFD = victimCache?.routeRead(isGhostHit: isGhostHit) ?? false
            let fd = try descriptor(layerDesc.reference, cached: useCachedFD)
            try ExpertBundleContainer.readGGMLBundle(
                fileDescriptor: fd,
                path: layerDesc.reference,
                layout: layerDesc.layout,
                expert: expert,
                into: destination)
            bytesRead = layerDesc.bundlePayloadBytes
        }

        if verifiesDigests {
            try ExpertBundleContainer.verifyExpertDigest(
                UnsafeRawBufferPointer(destination),
                layout: layerDesc.layout,
                expert: expert)
        }
        return bytesRead
    }

    private func descriptor(_ reference: String, cached: Bool = false) throws -> Int32 {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        guard !descriptorsClosed else {
            throw GGMLExpertSlabPoolError.shutDown
        }
        if cached, bypassesFileCache {
            if let open = cachedDescriptors[reference] { return open }
            let opened = try fileAccess.open(reference)
            cachedDescriptors[reference] = opened
            _cachedFileOpens += 1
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
                _fileCacheBypassedDescriptors += 1
            }
        }
        descriptors[reference] = opened
        _fileOpens += 1
        return opened
    }

    // MARK: - Slab Allocation & Layer 1 MemoryLock

    private func slabFor(_ layer: Int, lockImmediately: Bool = true) throws -> LayerSlab {
        condition.lock()
        if let existing = slabs[layer] {
            condition.unlock()
            return existing
        }
        let closed = shuttingDown
        condition.unlock()
        guard !closed else {
            throw GGMLExpertSlabPoolError.shutDown
        }
        guard let layerDesc = layers[layer] else {
            throw GGMLExpertSlabPoolError.operatorInput("layer \(layer) has no routed experts")
        }

        let made = try LayerSlab(device: device, descriptor: layerDesc, width: width)
        if lockImmediately {
            lockIfAsked(made)
        }
        condition.lock()
        if shuttingDown {
            condition.unlock()
            made.region.unlock()
            throw GGMLExpertSlabPoolError.shutDown
        }
        if let existing = slabs[layer] {
            condition.unlock()
            made.region.unlock()
            return existing
        }
        slabs[layer] = made
        condition.unlock()
        return made
    }

    /// Every layer's slab, allocated here if no read has asked for it yet (for tests).
    func slabBuffersForTesting() throws -> [MTLBuffer] {
        try orderedLayerIDs.map { try slabFor($0).buffer }
    }

    /// Wires (or unwires) all layer slabs in physical RAM via Layer 1 ``MemoryLock``.
    @discardableResult
    public func setLocksSlabs(
        _ locks: Bool,
        calls: MemoryLockCalls = .system,
        alongsideLockedBytes: Int = 0
    ) throws -> MemoryLockOutcome? {
        condition.lock()
        locksSlabs = locks
        lockCalls = calls
        self.alongsideLockedBytes = alongsideLockedBytes
        if !locks {
            lockError = nil
            lockLimit = nil
        }
        let current = Array(slabs.values)
        condition.unlock()

        guard locks else {
            for slab in current { slab.region.unlock() }
            return nil
        }

        do {
            for layer in orderedLayerIDs {
                _ = try slabFor(layer, lockImmediately: false)
            }
        } catch {
            condition.lock()
            locksSlabs = false
            lockError = nil
            lockLimit = nil
            let allocated = Array(slabs.values)
            condition.unlock()
            for slab in allocated { slab.region.unlock() }
            throw error
        }
        condition.lock()
        let regions = orderedLayerIDs.compactMap { slabs[$0]?.region }
        condition.unlock()

        let outcome = MemoryLock.lock(
            regions, calls: calls, alreadyLockedBytes: alongsideLockedBytes)
        condition.lock()
        if lockError == nil { lockError = outcome.error }
        lockLimit = outcome.memlockLimitBytes
        condition.unlock()
        return lockOutcome
    }

    /// Current ``MemoryLockOutcome`` when slab locking is active, or `nil`.
    public var lockOutcome: MemoryLockOutcome? {
        condition.lock()
        defer { condition.unlock() }
        guard locksSlabs else { return nil }
        let regions = orderedLayerIDs.compactMap { slabs[$0]?.region }
        return MemoryLock.state(of: regions, error: lockError, memlockLimitBytes: lockLimit)
    }

    private func lockIfAsked(_ slab: LayerSlab) {
        condition.lock()
        let asked = locksSlabs
        let calls = lockCalls
        let alongside = alongsideLockedBytes
        let held = slabs.values.reduce(0) { total, other in
            other === slab || !other.region.isLocked ? total : total + other.region.byteCount
        }
        condition.unlock()
        guard asked else { return }
        let outcome = MemoryLock.lock(
            [slab.region], calls: calls, alreadyLockedBytes: alongside + held)
        condition.lock()
        if lockError == nil { lockError = outcome.error }
        lockLimit = outcome.memlockLimitBytes
        condition.unlock()
    }

    /// Signals shutdown, drains all in-flight prefetch and demand reads, then
    /// unwires locked pages, drops slabs, and closes all open file descriptors.
    /// Any outstanding ``Lease`` keeps its `MTLBuffer` alive safely until the
    /// lease and its GPU command buffers complete.
    public func shutdown() {
        fullResidencyLock.lock()
        fullResidencyShutDown = true
        preloadedFullSlabs.removeAll(keepingCapacity: false)
        fullResidencyLock.unlock()

        condition.lock()
        shuttingDown = true
        condition.broadcast()
        condition.unlock()

        // Drain all in-flight I/O workers before closing descriptors or
        // unlocking/dropping slabs (prevents use-after-close FD races).
        ioGroup.wait()

        condition.lock()
        let dropped = Array(slabs.values)
        slabs.removeAll(keepingCapacity: false)
        locksSlabs = false
        lockError = nil
        lockLimit = nil
        condition.broadcast()
        condition.unlock()

        for slab in dropped {
            slab.region.unlock()
        }

        descriptorLock.lock()
        descriptorsClosed = true
        for fd in descriptors.values { _ = Darwin.close(fd) }
        descriptors.removeAll()
        for fd in cachedDescriptors.values { _ = Darwin.close(fd) }
        cachedDescriptors.removeAll()
        descriptorLock.unlock()
    }

    // MARK: - Test Seams

    public func slot(layer: Int, expert: Int) -> Int? {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer], let slot = slab.slotOfExpert[expert],
            !slab.slots[slot].filling
        else { return nil }
        return slot
    }

    public func heldExperts(layer: Int) -> Set<Int> {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer] else { return [] }
        return Set(slab.slots.compactMap { !$0.filling ? $0.expert : nil })
    }

    public func isProtected(layer: Int, expert: Int) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[layer], let slot = slab.slotOfExpert[expert],
            !slab.slots[slot].filling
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

    // MARK: - Per-Layer Slab Backing

    fileprivate struct Slot {
        var expert: Int?
        var filling = false
        var promotedToDemand = false
        var failed = false
        var fresh = false
        var protected = false
        var leases = 0
        var stamp: UInt64 = 0
    }

    /// One early read of a guessed expert. Its state changes under `condition`.
    fileprivate final class GuessRead: @unchecked Sendable {
        enum State { case queued, reading, read, failed, dropped }

        let slab: LayerSlab
        let slot: Int
        let expert: Int
        /// What the slot held. Its bytes are intact until the read begins.
        let replaced: Slot
        var state = State.queued
        /// Whether the layer asked for the expert.
        var isWanted = false

        init(slab: LayerSlab, slot: Int, expert: Int, replaced: Slot) {
            self.slab = slab
            self.slot = slot
            self.expert = expert
            self.replaced = replaced
        }
    }

    fileprivate final class LayerSlab: @unchecked Sendable {
        let layer: Int
        let width: Int
        let layout: ExpertBundleContainer.GGMLLayout
        let isFullResidency: Bool
        let region: LockableRegion
        let buffer: MTLBuffer
        let basePointer: UnsafeMutableRawPointer
        var slots: [Slot]
        var slotOfExpert: [Int: Int] = [:]
        var fullResidencyLoaded = false

        init(device: MTLDevice, descriptor: GGMLExpertLayerDescriptor, width: Int) throws {
            let totalBytes = try descriptor.slabBufferBytes(width: width)
            guard let region = LockableRegion.anonymous(
                byteCount: totalBytes, kind: "ggmlHeldExperts")
            else {
                throw GGMLExpertSlabPoolError.allocationFailed(
                    layer: descriptor.layer, bytes: totalBytes)
            }
            guard let buffer = device.makeBuffer(
                bytesNoCopy: region.pointer,
                length: region.byteCount,
                options: .storageModeShared,
                deallocator: { _, _ in region.free() })
            else {
                region.free()
                throw GGMLExpertSlabPoolError.allocationFailed(
                    layer: descriptor.layer, bytes: region.byteCount)
            }
            buffer.label = "minirun.ggml.expert_slab.\(descriptor.unitID)"
            self.layer = descriptor.layer
            self.width = width
            self.layout = descriptor.layout
            self.isFullResidency = (width == descriptor.expertCount)
            self.region = region
            self.buffer = buffer
            self.basePointer = region.pointer
            self.slots = Array(repeating: Slot(), count: width)
        }

        @inline(__always)
        func slotBuffer(_ slot: Int) -> UnsafeMutableRawBufferPointer {
            UnsafeMutableRawBufferPointer(
                start: basePointer.advanced(by: slot * layout.bundleStride),
                count: layout.bundlePayloadBytes)
        }
    }
}

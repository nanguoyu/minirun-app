import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// Eviction policy for ``Qwen4ExpertSlabPool``'s per-layer slots.
public typealias Qwen4ExpertCachePolicy = ExpertCachePolicy

/// Thin Qwen4 adapter over the parameterized Layer 2 ``ExpertSlabPool``.
///
/// Builds Qwen4 affine `[ExpertLayerLayout]` descriptors from a
/// ``Qwen4Container`` (supporting both v1 split tiles and v2 `EXPB` bundles),
/// forwards all lifecycle, SLRU, `mlock`, Dual-FD UBC, staging, resize, and
/// telemetry operations to ``ExpertSlabPool``, and projects slab arrays as
/// ``Qwen4MoE/ExpertStacks``.
public final class Qwen4ExpertSlabPool: @unchecked Sendable {
    public typealias StagingCounts = ExpertSlabPool.StagingCounts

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

    let inner: ExpertSlabPool

    init(inner: ExpertSlabPool) {
        self.inner = inner
    }

    public var width: Int { inner.width }
    public var slabGeneration: UInt64 { inner.slabGeneration }
    public var verifiesTileDigests: Bool { inner.verifiesTileDigests }
    public var bypassesFileCache: Bool { inner.bypassesFileCache }
    public var usesUBCVictimCache: Bool { inner.usesUBCVictimCache }
    public var cachePolicy: Qwen4ExpertCachePolicy { inner.cachePolicy }
    public var readerQoS: DispatchQoS { inner.readerQoS }
    var readAccounting: DeepSeekV4ReadAccounting? { inner.readAccounting }
    var readTimings: DeepSeekV41ExpertReadTimings? { inner.readTimings }

    public var tileReads: Int { inner.tileReads }
    public var bundleReads: Int { inner.bundleReads }
    public var usesExpertBundles: Bool { inner.usesExpertBundles }
    public var tileHits: Int { inner.tileHits }
    public var tileEvictions: Int { inner.tileEvictions }
    public var fenceCompletions: Int { inner.fenceCompletions }
    public var fileOpens: Int { inner.fileOpens }
    public var cachedFileOpens: Int { inner.cachedFileOpens }
    var fileCacheBypassedDescriptors: Int { inner.fileCacheBypassedDescriptors }

    public var ubcVictimCacheStats: Qwen4UBCVictimCacheStats { inner.ubcVictimCacheStats }

    public var countingPhase: DeepSeekV41ExpertCountingPhase {
        get { inner.countingPhase }
        set { inner.countingPhase = newValue }
    }

    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts {
        inner.tileCounts(phase)
    }

    public func takeReadWindow() -> Qwen4ExpertReadWindow {
        inner.takeReadWindow()
    }

    public convenience init(
        container: Qwen4Container, width: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        cachePolicy: Qwen4ExpertCachePolicy = .slru,
        readerQoS: DispatchQoS = Qwen4ExpertStore.defaultReaderQoS()
    ) throws {
        try self.init(
            container: container, width: width, queueDepth: queueDepth,
            verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
            readTimings: readTimings, bypassesFileCache: bypassesFileCache,
            usesUBCVictimCache: usesUBCVictimCache, ubcVictimCacheConfiguration: nil,
            cachePolicy: cachePolicy, readerQoS: readerQoS, fill: nil)
    }

    init(
        container: Qwen4Container, width: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: Qwen4UBCVictimCache.Configuration? = nil,
        cachePolicy: Qwen4ExpertCachePolicy = .slru,
        slotBacking: ExpertSlotBacking = .perArrayAnonymous,
        readerQoS: DispatchQoS = Qwen4ExpertStore.defaultReaderQoS(),
        fill: Fill?
    ) throws {
        let config = container.config
        guard width >= config.expertsPerToken, width <= config.routedExpertCount, queueDepth >= 1
        else {
            throw Qwen4Error.configuration(
                "a held expert pool is \(config.expertsPerToken) to \(config.routedExpertCount) "
                    + "experts a layer with at least one reader; got \(width) and \(queueDepth)")
        }

        var layerLayouts = [ExpertLayerLayout]()
        layerLayouts.reserveCapacity(container.routedExpertUnits.count)
        for (layer, unit) in container.routedExpertUnits.enumerated() {
            var specs = [ExpertProjectionRole: ExpertProjectionSpec]()
            let source: ExpertLayerLayout.Source
            if let bundleLayout = container.expertBundles[unit] {
                if verifiesTileDigests, bundleLayout.expertDigests == nil {
                    throw Qwen4Error.artifact(
                        "\(unit) expert bundle carries no per-expert digests to verify")
                }
                guard let bundleFile = container.manifest.bundleFile(unit: unit) else {
                    throw Qwen4Error.artifact("\(unit) has no expert bundle file in manifest")
                }
                let mapping: [(Qwen4ExpertProjection, ExpertProjectionRole, ExpertBundleContainer.ProjectionLayout)] = [
                    (.gate, .gate, bundleLayout.gate),
                    (.up, .up, bundleLayout.up),
                    (.down, .down, bundleLayout.down),
                ]
                for (projection, role, projLayout) in mapping {
                    let g = projLayout.geometry
                    guard g.packedBytes + 2 * g.scaleBytes == projLayout.payloadBytes else {
                        throw Qwen4Error.artifact(
                            "\(unit) \(projection.rawValue): bundle projection payload "
                                + "\(projLayout.payloadBytes) B is not \(g.packedBytes) packed "
                                + "and twice \(g.scaleBytes) scale bytes")
                    }
                    specs[role] = ExpertProjectionSpec(role: role, geometry: g)
                }
                source = .bundle(layout: bundleLayout, reference: container.reference(bundleFile.path))
            } else {
                var tileSources = [ExpertProjectionRole: ExpertLayerLayout.TileSource]()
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
                    let role = Self.role(for: projection)
                    specs[role] = ExpertProjectionSpec(role: role, geometry: g)
                    let file = try container.manifest.tileFile(unit: unit, kind: projection.rawValue)
                    tileSources[role] = ExpertLayerLayout.TileSource(
                        layout: layout, reference: container.reference(file.path))
                }
                source = .splitTiles(tileSources)
            }
            layerLayouts.append(
                ExpertLayerLayout(
                    layer: layer, unitID: unit, expertCount: config.routedExpertCount,
                    projections: specs, source: source))
        }

        let adaptedFill: ExpertSlabPool.Fill? = fill.map { custom in
            { layer, expert, role, dst in
                guard let biases = dst.biases else {
                    throw Qwen4Error.artifact("Qwen4 affine slot missing bias buffer")
                }
                return try custom(
                    layer, expert, Self.projection(for: role),
                    TileDestination(packed: dst.packed, scales: dst.scales, biases: biases))
            }
        }

        self.inner = try ExpertSlabPool(
            layers: layerLayouts,
            width: width,
            minimumWidth: config.expertsPerToken,
            maximumWidth: config.routedExpertCount,
            eagerLockLayerCount: config.numberOfLayers,
            stagingEligibleLayers: Set(0..<config.numberOfLayers),
            queueDepth: queueDepth,
            fileAccess: container.fileAccess,
            verifiesTileDigests: verifiesTileDigests,
            readAccounting: readAccounting,
            readTimings: readTimings,
            bypassesFileCache: bypassesFileCache,
            usesUBCVictimCache: usesUBCVictimCache,
            allowsUBCVictimCacheOnSplitTiles: false,
            ubcVictimCacheConfiguration: ubcVictimCacheConfiguration,
            cachePolicy: cachePolicy,
            slotBacking: slotBacking,
            readerQoS: readerQoS,
            allowsDirectMappedFullBank: false,
            fill: adaptedFill)
    }

    private static func role(for projection: Qwen4ExpertProjection) -> ExpertProjectionRole {
        switch projection {
        case .gate: return .gate
        case .up: return .up
        case .down: return .down
        }
    }

    private static func projection(for role: ExpertProjectionRole) -> Qwen4ExpertProjection {
        switch role {
        case .gate: return .gate
        case .up: return .up
        case .down: return .down
        }
    }

    // MARK: - Pricing

    public static func reservedBytes(
        width: Int, packedBytes: Int, scaleBytes: Int, pageSize: Int = AlignedBuffer.pageSize
    ) -> UInt64 {
        ExpertSlabPool.reservedBytes(
            width: width, packedBytes: packedBytes, scaleBytes: scaleBytes, hasBiases: true,
            pageSize: pageSize)
    }

    public var allocatedBytes: UInt64 { inner.allocatedBytes }
    public var allocatedLayers: Int { inner.allocatedLayers }

    public static func protectedCapacity(
        width: Int, minimumWidth: Int, policy: Qwen4ExpertCachePolicy
    ) -> Int {
        ExpertSlabPool.protectedCapacity(width: width, minimumWidth: minimumWidth, policy: policy)
    }

    // MARK: - Reading ahead & staging

    public func prefetch(layer: Int, experts: [Int]) throws {
        try inner.prefetch(layer: layer, experts: experts)
    }

    public var stagingSlots: Int { inner.stagingSlots }
    public var stagingBytes: UInt64 { inner.stagingBytes }
    public var stagingCounts: StagingCounts { inner.stagingCounts }

    public func canStage(layer: Int) -> Bool {
        inner.canStage(layer: layer)
    }

    public func setStagingSlots(_ slots: Int) throws {
        try inner.setStagingSlots(slots)
    }

    public func stage(layer: Int, experts: [Int]) throws {
        try inner.stage(layer: layer, experts: experts)
    }

    // MARK: - Leases

    public final class Lease {
        private let inner: ExpertSlabPool.Lease
        public let stacks: Qwen4MoE.ExpertStacks
        public var slotOfExpert: [Int: Int32] { inner.slotOfExpert }

        fileprivate init(inner: ExpertSlabPool.Lease) throws {
            self.inner = inner
            self.stacks = try inner.stacks.asQwen4Stacks()
        }

        public func fence(_ arrays: [MLXArray]) {
            inner.fence(arrays)
        }

        public func complete() {
            inner.complete()
        }
    }

    public func acquire(
        layer: Int, experts: [Int], prefetched: Bool = false
    ) throws -> Lease {
        try Lease(inner: try inner.acquire(layer: layer, experts: experts, prefetched: prefetched))
    }

    public func acquireHeld(layer: Int, experts: [Int]) throws -> (lease: Lease?, pending: [Int]) {
        let acquired = try inner.acquireHeld(layer: layer, experts: experts)
        let lease = try acquired.lease.map { try Lease(inner: $0) }
        return (lease, acquired.pending)
    }

    // MARK: - Memory locking, resize, shutdown

    @discardableResult
    public func setLocksSlabs(
        _ locks: Bool, calls: Qwen4MemoryLockCalls = .system, alongsideLockedBytes: Int = 0
    ) throws -> Qwen4WeightLockOutcome? {
        try inner.setLocksSlabs(locks, calls: calls, alongsideLockedBytes: alongsideLockedBytes)
    }

    public var lockOutcome: Qwen4WeightLockOutcome? { inner.lockOutcome }

    public func resize(width newWidth: Int) throws {
        try inner.resize(width: newWidth)
    }

    public func shutdown() {
        inner.shutdown()
    }

    public func seedPrefillResidency(
        layer: Int, rankedExperts: [Int], multiHitCount: Int
    ) {
        inner.seedPrefillResidency(
            layer: layer, rankedExperts: rankedExperts, multiHitCount: multiHitCount)
    }

    func slabStacks(layer: Int) throws -> Qwen4MoE.ExpertStacks {
        try inner.slabStacks(layer: layer).asQwen4Stacks()
    }

    public func layerIndex(forUnit unitID: String) -> Int? {
        inner.layerIndex(forUnit: unitID)
    }

    // MARK: - GPU slot table mirror

    public static func gpuSlotTableByteCount(layerCount: Int, expertCount: Int) -> Int {
        ExpertSlabPool.gpuSlotTableByteCount(layerCount: layerCount, expertCount: expertCount)
    }

    public func attachGPUSlotTable(_ buffer: MTLBuffer, layerCount: Int, expertCount: Int) throws {
        try inner.attachGPUSlotTable(buffer, layerCount: layerCount, expertCount: expertCount)
    }

    public func makeGPUSlotTable(
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        layerCount: Int? = nil,
        expertCount: Int? = nil,
        options: MTLResourceOptions = .storageModeShared
    ) throws -> MTLBuffer {
        try inner.makeGPUSlotTable(
            device: device, layerCount: layerCount, expertCount: expertCount, options: options)
    }

    public func detachGPUSlotTable() {
        inner.detachGPUSlotTable()
    }

    public var attachedGPUSlotTable: MTLBuffer? { inner.attachedGPUSlotTable }

    public func beginGPUBatch(layers layerRange: Range<Int>) -> ExpertSlabPool.GPUBatchPin? {
        inner.beginGPUBatch(layers: layerRange)
    }

    // MARK: - Test seams & helpers

    func slot(layer: Int, expert: Int) -> Int? { inner.slot(layer: layer, expert: expert) }
    func heldExperts(layer: Int) -> Set<Int> { inner.heldExperts(layer: layer) }
    func isProtected(layer: Int, expert: Int) -> Bool {
        inner.isProtected(layer: layer, expert: expert)
    }
    func openDescriptorsSnapshot() -> (primary: [Int32], cached: [Int32]) {
        inner.openDescriptorsSnapshot()
    }
    func ghostEntries(layer: Int) -> [Int] { inner.ghostEntries(layer: layer) }

    var readHook: ((_ layer: Int, _ expert: Int) throws -> Void)? {
        get { inner.readHook }
        set { inner.readHook = newValue }
    }
    var staleFencesHook: (() -> Void)? {
        get { inner.staleFencesHook }
        set { inner.staleFencesHook = newValue }
    }

    static func readExactly(
        descriptor: Int32, reference: String, offset: UInt64,
        into regions: [UnsafeMutableRawBufferPointer]
    ) throws {
        try ExpertSlabPool.readExactly(
            descriptor: descriptor, reference: reference, offset: offset, into: regions)
    }
}

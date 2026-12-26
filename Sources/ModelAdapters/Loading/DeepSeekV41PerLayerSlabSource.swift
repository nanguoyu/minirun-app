import Foundation
import Metal
import MLX
import MLXBridge
import StorageCore

/// One V4.1 block's routed experts backed by the parameterized Layer 2
/// ``ExpertSlabPool`` (per-layer SLRU, `mlock`, Dual-FD Selective UBC Victim
/// Cache).
///
/// One slot in ``ExpertSlabPool`` holds all three projections (`w1`/`gate`,
/// `w3`/`up`, `w2`/`down`) of an expert. Because ``DeepSeekV41RoutedExperts``
/// asks for `.gate`, `.up`, and `.down` sequentially for the same expert list
/// on every token or expert-major run, this source acquires one
/// ``ExpertSlabPool/Lease`` per distinct `(experts)` group and shares it across
/// the three projection operands without double-counting cache hits or
/// prematurely promoting a 1-hit expert in SLRU.
public final class DeepSeekV41PerLayerSlabSource: DeepSeekV41ProjectionScopedSource,
    @unchecked Sendable
{
    private let unitID: String
    private let layer: Int
    private let pool: ExpertSlabPool
    public let seedsPrefillResidency: Bool
    private let placement: (Int, DeepSeekV41ExpertProjection) throws -> DeepSeekV41ExpertPlacement
    private let operandGuard: (() throws -> Void)?

    private struct ActiveLease {
        let experts: [Int]
        let lease: ExpertSlabPool.Lease
        var remaining: Set<DeepSeekV41ExpertProjection>
    }

    private let lock = NSLock()
    private var activeLease: ActiveLease?
    private var lastPrefetchedExperts: [Int]?

    public var prefetchProjections: [DeepSeekV41ExpertProjection] =
        DeepSeekV41ExpertProjection.allCases

    public convenience init(
        artifact: DeepSeekV41BlockArtifact,
        layer: Int,
        pool: ExpertSlabPool,
        seedsPrefillResidency: Bool = true,
        operandGuard: (() throws -> Void)? = nil
    ) {
        self.init(
            unitID: artifact.unitID, layer: layer, pool: pool,
            seedsPrefillResidency: seedsPrefillResidency, operandGuard: operandGuard
        ) {
            try artifact.expert($0, projection: $1)
        }
    }

    public init(
        unitID: String,
        layer: Int,
        pool: ExpertSlabPool,
        seedsPrefillResidency: Bool = true,
        operandGuard: (() throws -> Void)? = nil,
        placement: @escaping (Int, DeepSeekV41ExpertProjection) throws
            -> DeepSeekV41ExpertPlacement
    ) {
        self.unitID = unitID
        self.layer = layer
        self.pool = pool
        self.seedsPrefillResidency = seedsPrefillResidency
        self.operandGuard = operandGuard
        self.placement = placement
    }

    private static func role(for projection: DeepSeekV41ExpertProjection) -> ExpertProjectionRole {
        switch projection {
        case .gate: return .gate
        case .up: return .up
        case .down: return .down
        }
    }

    public var supportsSpeculativeStaging: Bool {
        pool.canStage(layer: layer)
    }

    public func stage(_ experts: [Int]) throws {
        try pool.stage(layer: layer, experts: experts)
    }

    public func prefetch(_ experts: [Int]) throws {
        guard !experts.isEmpty else { return }
        lock.lock()
        lastPrefetchedExperts = experts
        lock.unlock()
        try measuringPhase(
            pool.phaseAccounting,
            excludingGPUBoundaryFrom: pool.phaseAccounting?.recordExpertPrefetch(nanoseconds:)
        ) {
            try pool.prefetch(layer: layer, experts: experts)
        }
    }

    /// Ranks a prefill pass's distinct routed experts hottest-to-coldest by
    /// frequency, then latest token recency, then ascending expert ID, and
    /// partitions them into the `min(distinct, slabWidth)` hot experts that
    /// fit in the slab and the remaining cold experts.
    public static func rankPrefillExperts(
        routedSets: [[Int]], slabWidth: Int
    ) -> (rankedHot: [Int], cold: [Int], multiHitCount: Int) {
        var freq = [Int: Int]()
        var lastToken = [Int: Int]()
        for (token, row) in routedSets.enumerated() {
            for expert in row {
                freq[expert, default: 0] += 1
                lastToken[expert] = token
            }
        }
        guard !freq.isEmpty else { return ([], [], 0) }
        let ranked = freq.keys.sorted { a, b in
            let fa = freq[a]!, fb = freq[b]!
            if fa != fb { return fa > fb }
            let la = lastToken[a]!, lb = lastToken[b]!
            if la != lb { return la > lb }
            return a < b
        }
        let keepCount = Swift.min(ranked.count, Swift.max(0, slabWidth))
        let rankedHot = Array(ranked.prefix(keepCount))
        let multiHitCount = rankedHot.prefix(while: { freq[$0]! >= 2 }).count
        let cold = Array(ranked.dropFirst(keepCount))
        return (rankedHot, cold, multiHitCount)
    }

    /// Plans cold-first, hot-last expert-major runs of at most `runWidth`
    /// experts each so the `slabWidth` hottest prefill experts land in the
    /// slab at the end of prefill while preserving file/pair-tile ordering
    /// within the cold and hot partitions.
    public static func planExpertMajorRuns(
        routedSets: [[Int]],
        runWidth: Int,
        slabWidth: Int,
        placement: (Int) throws -> (tile: Int, half: Int)
    ) throws -> [[Int]] {
        let (rankedHot, cold, _) = rankPrefillExperts(
            routedSets: routedSets, slabWidth: slabWidth)
        var runs = [[Int]]()
        if !cold.isEmpty {
            runs.append(
                contentsOf: try DeepSeekV41ExpertStaging.expertMajorRuns(
                    experts: cold, width: runWidth, placement: placement))
        }
        if !rankedHot.isEmpty {
            runs.append(
                contentsOf: try DeepSeekV41ExpertStaging.expertMajorRuns(
                    experts: rankedHot, width: runWidth, placement: placement))
        }
        return runs
    }

    public func expertMajorRuns(routedSets: [[Int]], width: Int) throws -> [[Int]] {
        if let accounting = pool.phaseAccounting {
            for routedSet in routedSets {
                var members = [Int: Int]()
                for expert in routedSet {
                    let tile = try placement(expert, .gate).tile
                    members[tile, default: 0] += 1
                }
                accounting.recordExpertRoutedSet(
                    collisions: members.values.filter { $0 > 1 }.count)
            }
        }
        let place: (Int) throws -> (tile: Int, half: Int) = { expert in
            let placed = try self.placement(expert, .gate)
            return (placed.tile, placed.half)
        }
        if seedsPrefillResidency {
            return try Self.planExpertMajorRuns(
                routedSets: routedSets, runWidth: width, slabWidth: pool.width, placement: place)
        }
        return try DeepSeekV41ExpertStaging.expertMajorRuns(
            experts: routedSets.flatMap { $0 }, width: width, placement: place)
    }

    public func didFinishExpertMajorPass(routedSets: [[Int]]) {
        guard seedsPrefillResidency else { return }
        let (rankedHot, _, multiHitCount) = Self.rankPrefillExperts(
            routedSets: routedSets, slabWidth: pool.width)
        guard !rankedHot.isEmpty else { return }
        pool.seedPrefillResidency(
            layer: layer, rankedExperts: rankedHot, multiHitCount: multiHitCount)
    }

    public func gatherOperand(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41GatherOperand {
        try operand(experts, projection: projection, isRoutedSet: true)
    }

    public func gatherOperandForRun(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41GatherOperand {
        try operand(experts, projection: projection, isRoutedSet: false)
    }

    public func stack(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> MXFP4Weights {
        let stacked = try operand(experts, projection: projection, isRoutedSet: false)
            .materializedStack()
        guard experts.count == 1 else { return stacked }
        return try MXFP4Weights(packed: stacked.packed[0], scales: stacked.scales[0])
    }

    private func operand(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection, isRoutedSet: Bool
    ) throws -> DeepSeekV41GatherOperand {
        guard !experts.isEmpty else {
            throw DeepSeekV41Error.experts("expert source: asked for no experts")
        }
        try operandGuard?()
        let accounting = pool.phaseAccounting
        if isRoutedSet, projection == .gate, let accounting {
            var members = [Int: Int]()
            for expert in experts {
                let tile = try placement(expert, .gate).tile
                members[tile, default: 0] += 1
            }
            accounting.recordExpertRoutedSet(
                collisions: members.values.filter { $0 > 1 }.count)
        }

        let lease = try sharedLease(for: experts, projection: projection)
        let buildStart = MonotonicClock.now()
        defer {
            accounting?.recordExpertOperandBuild(
                nanoseconds: MonotonicClock.now() &- buildStart, adopted: false)
        }
        let role = Self.role(for: projection)
        let weights = try lease.stacks[role].asMXFP4Weights()
        let leadingIndex = try experts.map { expert -> Int32 in
            guard let slot = lease.slotOfExpert[expert] else {
                throw DeepSeekV41Error.experts(
                    "\(unitID): expert \(expert) missing from acquired slab lease")
            }
            return slot
        }
        return DeepSeekV41GatherOperand(slab: weights, leadingIndex: leadingIndex, lease: lease)
    }

    /// Reuses an active lease across `.gate`, `.up`, and `.down` for the same
    /// `experts` list so all three projections share one acquire / hit count /
    /// SLRU promotion.
    private func sharedLease(
        for experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> ExpertSlabPool.Lease {
        lock.lock()
        if var active = activeLease, active.experts == experts, active.remaining.contains(projection)
        {
            active.remaining.remove(projection)
            activeLease = active.remaining.isEmpty ? nil : active
            lock.unlock()
            return active.lease
        }
        let wasPrefetched = (lastPrefetchedExperts == experts)
        if wasPrefetched { lastPrefetchedExperts = nil }
        // Drop any stale partial lease before acquiring a new one so its slots
        // become reclaimable when `width == experts.count`.
        activeLease = nil
        lock.unlock()

        let started = MonotonicClock.now()
        let acquired = try pool.acquire(layer: layer, experts: experts, prefetched: wasPrefetched)
        pool.phaseAccounting?.recordExpertIOWait(nanoseconds: MonotonicClock.now() &- started)

        var remaining = Set(prefetchProjections)
        remaining.remove(projection)
        if !remaining.isEmpty {
            lock.lock()
            activeLease = ActiveLease(experts: experts, lease: acquired, remaining: remaining)
            lock.unlock()
        }
        return acquired
    }
}

// MARK: - Read in place by the native pass

extension DeepSeekV41PerLayerSlabSource: DeepSeekV41NativeExpertSource {
    /// A lease holds whole experts, a slot each with all three projections,
    /// and the pool refuses a gather wider than a layer's slots.
    var nativePinCapacity: Int { 3 * pool.width }

    var nativeBypassesFileCache: Bool { pool.bypassesFileCache }

    var isFullBankResident: Bool { pool.isFullBankResident(layer: layer) }

    var supportsStreamingMissTake: Bool { true }

    func nativeFullBank(wrap: DeepSeekV41NativeWrap) throws -> DeepSeekV41NativeFullBank? {
        guard pool.isFullBankResident(layer: layer) else { return nil }
        try operandGuard?()
        lock.lock()
        activeLease = nil
        lock.unlock()
        guard let lease = try pool.acquireFullBank(layer: layer) else { return nil }
        var handedOver = false
        defer { if !handedOver { lease.complete() } }

        func bankProjection(
            _ projection: DeepSeekV41ExpertProjection
        ) throws -> DeepSeekV41NativeBankProjection {
            let layout = try nativeLayout(0, projection: projection)
            guard let desc = lease.descriptor(for: Self.role(for: projection)),
                !desc.hasBiases,
                desc.expertCount == lease.expertCount,
                desc.packedSlotStride == layout.packedBytes,
                desc.scaleSlotStride == layout.scaleBytes,
                desc.packedSlotStride > 0,
                desc.scaleSlotStride > 0,
                desc.expertCount * desc.packedSlotStride <= desc.packedArrayBytes,
                desc.expertCount * desc.scaleSlotStride <= desc.scaleArrayBytes
            else {
                throw DeepSeekV41Error.experts(
                    "\(unitID): full-bank \(projection.rawValue) descriptor mismatch")
            }
            let views = withoutActuallyEscaping(wrap) { wrap in
                func view(
                    _ part: String, _ base: UnsafeRawPointer, _ count: Int
                ) -> DeepSeekV41NativeSlabView? {
                    let made = lease.attachment("v41-native.\(projection.rawValue).\(part)") {
                        wrap(base, count).map {
                            DeepSeekV41NativeSlabView(buffer: $0.buffer, offset: $0.offset)
                        }
                    }
                    return made as? DeepSeekV41NativeSlabView
                }
                return (
                    view("packed", desc.packedArray, desc.packedArrayBytes),
                    view("scales", desc.scaleArray, desc.scaleArrayBytes)
                )
            }
            guard let packed = views.0, let scales = views.1 else {
                throw NativeMetalRuntimeError.wrap(
                    "\(unitID): full-bank \(projection.rawValue) slab could not be mapped for Metal")
            }
            return DeepSeekV41NativeBankProjection(
                packed: packed.buffer,
                packedBaseOffset: packed.offset,
                packedSlotStride: desc.packedSlotStride,
                scales: scales.buffer,
                scaleBaseOffset: scales.offset,
                scaleSlotStride: desc.scaleSlotStride,
                layout: layout)
        }

        let gate = try bankProjection(.gate)
        let up = try bankProjection(.up)
        let down = try bankProjection(.down)
        let poolRef = self.pool
        handedOver = true
        return DeepSeekV41NativeFullBank(
            expertCount: lease.expertCount,
            gate: gate,
            up: up,
            down: down,
            recordHits: { count in
                poolRef.recordFullBankHits(expertsPerToken: count)
            },
            release: { lease.complete() })
    }

    func nativeLayout(
        _ expert: Int, projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41NativeExpertLayout {
        let placed = try placement(expert, projection)
        return DeepSeekV41NativeExpertLayout(
            rows: placed.rows, columns: placed.columns, packedBytes: placed.packedBytes,
            scaleBytes: placed.scaleBytes)
    }

    func willServeNatively(_ experts: [Int], recordsRoutedSet: Bool) throws {
        try operandGuard?()
        // The record the `.gate` operand of a routed set makes on the MLX path.
        guard recordsRoutedSet, let accounting = pool.phaseAccounting else { return }
        var members = [Int: Int]()
        for expert in experts { members[try placement(expert, .gate).tile, default: 0] += 1 }
        accounting.recordExpertRoutedSet(collisions: members.values.filter { $0 > 1 }.count)
    }

    /// One lease over the entries' distinct experts, as the MLX path's three
    /// operands share one (``sharedLease(for:projection:)``): the same acquire,
    /// the same hits, the same promotion.
    func nativeTake(
        _ entries: [DeepSeekV41NativeEntry], waiting: Bool, wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?] {
        let experts = Array(Set(entries.map(\.expert))).sorted()
        guard !experts.isEmpty else { return [] }
        let lease: ExpertSlabPool.Lease?
        if waiting {
            // The block's read-ahead queued every routed expert. Under the
            // overlap the resident ones were taken first, so this call names
            // only the rest: they are queued if they are part of it, and what
            // they consume of it is not matched again.
            lock.lock()
            let wanted = Set(experts)
            let wasPrefetched =
                lastPrefetchedExperts.map { wanted.isSubset(of: Set($0)) } ?? false
            if wasPrefetched {
                let left = lastPrefetchedExperts!.filter { !wanted.contains($0) }
                lastPrefetchedExperts = left.isEmpty ? nil : left
            }
            activeLease = nil
            lock.unlock()
            let started = MonotonicClock.now()
            lease = try pool.acquire(layer: layer, experts: experts, prefetched: wasPrefetched)
            pool.phaseAccounting?.recordExpertIOWait(nanoseconds: MonotonicClock.now() &- started)
        } else {
            lease = try pool.acquireHeld(layer: layer, experts: experts).lease
        }
        guard let lease else {
            return [DeepSeekV41NativeExpertBytes?](repeating: nil, count: entries.count)
        }
        return try wrapLease(lease, for: entries, wrap: wrap)
    }

    func nativeTakeNextReady(
        _ entries: [DeepSeekV41NativeEntry],
        keepExperts: [Int],
        wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?] {
        let experts = Array(Set(entries.map(\.expert))).sorted()
        guard !experts.isEmpty else { return [] }
        lock.lock()
        let wanted = Set(experts)
        let wasPrefetched =
            lastPrefetchedExperts.map { wanted.isSubset(of: Set($0)) } ?? false
        activeLease = nil
        lock.unlock()
        if !wasPrefetched {
            try pool.prefetch(layer: layer, experts: experts)
            lock.lock()
            lastPrefetchedExperts = experts
            lock.unlock()
        }
        let started = MonotonicClock.now()
        let acquired = try pool.acquireNextReady(
            layer: layer, experts: experts, keepExperts: keepExperts)
        pool.phaseAccounting?.recordExpertIOWait(nanoseconds: MonotonicClock.now() &- started)
        let readyExperts = Set(acquired.lease.slotOfExpert.keys)
        lock.lock()
        if let prev = lastPrefetchedExperts {
            let left = prev.filter { !readyExperts.contains($0) }
            lastPrefetchedExperts = (left.isEmpty || acquired.remaining.isEmpty) ? nil : left
        }
        lock.unlock()
        return try wrapLease(acquired.lease, for: entries, wrap: wrap)
    }

    private func wrapLease(
        _ lease: ExpertSlabPool.Lease,
        for entries: [DeepSeekV41NativeEntry],
        wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?] {
        var taken = [DeepSeekV41NativeExpertBytes?](repeating: nil, count: entries.count)
        let held = entries.indices.filter { lease.slotOfExpert[entries[$0].expert] != nil }
        guard !held.isEmpty else {
            lease.complete()
            return taken
        }
        let share = DeepSeekV41NativeSharedRelease(count: held.count) { lease.complete() }
        var made = 0
        do {
            for index in held {
                let entry = entries[index]
                let layout = try nativeLayout(entry.expert, projection: entry.projection)
                // From here this entry's share is given back on every path.
                made += 1
                guard let run = lease.run(of: entry.expert, role: Self.role(for: entry.projection))
                else {
                    share.releaseOne()
                    throw DeepSeekV41Error.experts(
                        "\(unitID): expert \(entry.expert) missing from its slab lease")
                }
                taken[index] = try DeepSeekV41NativeSlabView.bytes(
                    run, layout: layout, projection: entry.projection,
                    attachment: lease.attachment(_:make:), wrap: wrap,
                    release: { share.releaseOne() })
            }
        } catch {
            for bytes in taken { bytes?.release() }
            for _ in made..<held.count { share.releaseOne() }
            throw error
        }
        return taken
    }
}


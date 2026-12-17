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
        operandGuard: (() throws -> Void)? = nil
    ) {
        self.init(
            unitID: artifact.unitID, layer: layer, pool: pool, operandGuard: operandGuard
        ) {
            try artifact.expert($0, projection: $1)
        }
    }

    public init(
        unitID: String,
        layer: Int,
        pool: ExpertSlabPool,
        operandGuard: (() throws -> Void)? = nil,
        placement: @escaping (Int, DeepSeekV41ExpertProjection) throws
            -> DeepSeekV41ExpertPlacement
    ) {
        self.unitID = unitID
        self.layer = layer
        self.pool = pool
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
        return try DeepSeekV41ExpertStaging.expertMajorRuns(
            experts: routedSets.flatMap { $0 }, width: width
        ) { expert in
            let placed = try placement(expert, .gate)
            return (placed.tile, placed.half)
        }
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
        var taken = [DeepSeekV41NativeExpertBytes?](repeating: nil, count: entries.count)
        guard let lease else { return taken }
        let held = entries.indices.filter { lease.slotOfExpert[entries[$0].expert] != nil }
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


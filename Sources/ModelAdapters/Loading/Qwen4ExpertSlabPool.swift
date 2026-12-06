import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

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
/// of each projection, `[width, rows, ...]`, created once (zeros, evaluated)
/// the first time a pass reaches the layer. A slot is a row of all nine, and
/// a read `pread`s a tile's three runs into its slot's rows through the
/// pointers MLX's own storage has (``DeepSeekV41ExpertSlabPool`` explains why
/// that is safe on this MLX, and the same sentinel check refuses a pointer
/// that is not the array's storage). A gather names the slots in its
/// `rhsIndices`, so nothing is copied into a stack and no array is built per
/// token.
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
    private let minimumWidth: Int
    private let maximumWidth: Int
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
    /// `[layer][projection]`: the tile file's header, as the container
    /// parsed it at open, and the reference its reads open.
    private let tiles: [Int: [Qwen4ExpertProjection: (layout: QuantizedTileContainer.Layout, reference: String)]]
    private var fill: Fill!
    private let condition = NSCondition()
    private var slabs: [Int: LayerSlab] = [:]
    private var clock: UInt64 = 0
    private let queue: DispatchQueue
    private let semaphore: DispatchSemaphore
    private var shuttingDown = false

    /// Tiles read since the pool opened, and tiles a gather found held from
    /// an earlier gather (three an expert), by the phase in force when each
    /// moved. A tile read for the gather that asks for it is a read, not a
    /// hit, so the two sum to the tiles gathers asked for.
    public private(set) var tileReads = 0
    public private(set) var tileHits = 0
    public private(set) var tileEvictions = 0
    private var phaseCounts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    private var phase = DeepSeekV41ExpertCountingPhase.prefill
    /// `eval` calls made to complete a fence before reusing a slot.
    public private(set) var fenceCompletions = 0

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
    /// Files opened, once each for the run.
    public private(set) var fileOpens = 0
    private let fileAccess: ModelFileAccess

    /// - Parameters:
    ///   - width: slots a layer, at least `k` (one token's experts) and at
    ///     most the layer's routed experts.
    ///   - queueDepth: reader threads.
    public convenience init(
        container: Qwen4Container, width: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil
    ) throws {
        try self.init(
            container: container, width: width, queueDepth: queueDepth,
            verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
            readTimings: readTimings, fill: nil)
    }

    /// The pool with its reads replaced, so the slot logic can be held to
    /// bytes a test controls. `fill` nil is the container's own reads.
    init(
        container: Qwen4Container, width: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil, fill: Fill?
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
        for layer in 0..<config.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(layer)
            var byProjection = [Qwen4ExpertProjection: TileGeometry]()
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
            geometry[layer] = byProjection
        }
        self.width = width
        self.verifiesTileDigests = verifiesTileDigests
        self.minimumWidth = config.expertsPerToken
        self.maximumWidth = config.routedExpertCount
        self.readAccounting = readAccounting
        self.readTimings = readTimings
        self.geometry = geometry
        self.tiles = tiles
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

    // MARK: - Reading ahead

    /// Give slots to the experts of `layer` that are neither held nor being
    /// read, and queue their reads without waiting.
    ///
    /// Slots that already hold one of `experts` are kept from eviction in this
    /// call. A request for which no slot is free (every slot leased, filling or
    /// protected) is skipped, and the gather that wants it reads it itself.
    public func prefetch(layer: Int, experts: [Int]) throws {
        let slab = try slabFor(layer)
        var queued = [(slot: Int, expert: Int)]()
        condition.lock()
        var protected = Set<Int>()
        for expert in experts {
            guard let slot = slab.slotOfExpert[expert] else { continue }
            protected.insert(slot)
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
        for expert in Array(Set(experts)).sorted() where slab.slotOfExpert[expert] == nil {
            guard !shuttingDown else { break }
            guard let victim = claimVictim(in: slab, excluding: protected) else { break }
            // `claimVictim` may have let the lock go to complete a fence.
            if slab.slotOfExpert[expert] != nil { continue }
            assign(victim, to: expert, in: slab)
            slab.slots[victim].filling = Qwen4ExpertProjection.allCases.count
            protected.insert(victim)
            queued.append((victim, expert))
        }
        condition.unlock()
        if let readTimings {
            readTimings.recordBatch(
                requests: queued.count * Qwen4ExpertProjection.allCases.count, adjacent: 0)
        }
        for (slot, expert) in queued {
            for projection in Qwen4ExpertProjection.allCases {
                let submitted = readTimings == nil ? 0 : MonotonicClock.now()
                // The slab is captured strongly: a read still writing when the
                // run shuts down writes into memory that still exists.
                queue.async { [weak self, slab] in
                    guard let self else { return }
                    self.semaphore.wait()
                    defer { self.semaphore.signal() }
                    self.readTimings?.recordQueueWait(nanoseconds: MonotonicClock.now() &- submitted)
                    let length = try? self.readTile(
                        slab: slab, slot: slot, expert: expert, projection: projection,
                        demand: false)
                    self.condition.lock()
                    self.finishRead(slab: slab, slot: slot, expert: expert, length: length)
                    self.condition.broadcast()
                    self.condition.unlock()
                }
            }
        }
    }

    // MARK: - Acquiring an operand

    /// The slab of `layer` with `experts` in it, each read if it is not held,
    /// and their slots leased until the returned lease completes.
    public func acquire(layer: Int, experts: [Int]) throws -> Lease {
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
        try prefetch(layer: layer, experts: distinct)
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
                slab.slots[slot].leases += 1
                clock &+= 1
                slab.slots[slot].stamp = clock
                if slab.slots[slot].fresh {
                    slab.slots[slot].fresh = false
                } else {
                    tileHits += tiles
                    phaseCounts[phase.rawValue].hits += tiles
                }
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
            assign(victim, to: expert, in: slab)
            slab.slots[victim].filling = tiles
            slab.slots[victim].leases = 1
            condition.unlock()
            var failure: Error?
            var lengths = [Int]()
            for projection in Qwen4ExpertProjection.allCases where failure == nil {
                do {
                    lengths.append(
                        try readTile(
                            slab: slab, slot: victim, expert: expert, projection: projection,
                            demand: true))
                } catch {
                    failure = error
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
            for length in lengths { countRead(length) }
            slab.slots[victim].fresh = false
            condition.broadcast()
            return victim
        }
    }

    /// One prefetched tile has landed, or failed. Called with the lock held.
    private func finishRead(slab: LayerSlab, slot: Int, expert: Int, length: Int?) {
        guard slab.slots[slot].expert == expert, slab.slots[slot].filling > 0 else { return }
        slab.slots[slot].filling -= 1
        if let length {
            countRead(length)
        } else {
            slab.slots[slot].failed = true
        }
        if slab.slots[slot].filling == 0, slab.slots[slot].failed {
            // The gather that wants it reads it again and meets the error.
            evict(slot, in: slab)
        }
    }

    private func countRead(_ length: Int) {
        tileReads += 1
        phaseCounts[phase.rawValue].reads += 1
        readAccounting?.recordExpert(UInt64(length), didOverflow: false)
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
        condition.lock()
        fenceCompletions += 1
        let done = Set(arrays.map { ObjectIdentifier($0) })
        for slot in slab.slots.indices {
            slab.slots[slot].fences.removeAll { done.contains(ObjectIdentifier($0)) }
        }
    }

    // MARK: - Slots

    /// A slot that may take a new expert, its fences completed, or nil when
    /// every slot is leased, filling or protected. Empty slots first, then
    /// the layer's least recently used. Called with the lock held; may let it
    /// go to complete a fence.
    private func claimVictim(in slab: LayerSlab, excluding protected: Set<Int>) -> Int? {
        while true {
            var best: Int?
            for index in slab.slots.indices {
                let slot = slab.slots[index]
                guard !protected.contains(index), slot.leases == 0, slot.filling == 0 else {
                    continue
                }
                guard let current = best else {
                    best = index
                    continue
                }
                let incumbent = slab.slots[current]
                if (slot.expert == nil ? 0 : 1, slot.stamp)
                    < (incumbent.expert == nil ? 0 : 1, incumbent.stamp)
                {
                    best = index
                }
            }
            guard let victim = best else { return nil }
            let pending = slab.slots[victim].fences
            if pending.isEmpty { return victim }
            complete(pending, in: slab)
        }
    }

    private func assign(_ slot: Int, to expert: Int, in slab: LayerSlab) {
        if let previous = slab.slots[slot].expert {
            slab.slotOfExpert[previous] = nil
            tileEvictions += Qwen4ExpertProjection.allCases.count
        }
        slab.slots[slot].expert = expert
        slab.slots[slot].failed = false
        slab.slots[slot].fresh = true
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
    }

    private func slabFor(_ layer: Int) throws -> LayerSlab {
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
        condition.lock()
        defer { condition.unlock() }
        if let existing = slabs[layer] { return existing }
        slabs[layer] = made
        return made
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
        let kept = oldSlab.slots.enumerated()
            .filter { $0.element.expert != nil && !$0.element.failed && $0.element.filling == 0 }
            .sorted { $0.element.stamp > $1.element.stamp }
            .prefix(Swift.min(oldSlab.width, newWidth))
            .map {
                (
                    oldIndex: $0.offset, expert: $0.element.expert!,
                    stamp: $0.element.stamp, fresh: $0.element.fresh
                )
            }
        condition.unlock()

        let newSlab = try LayerSlab(layer: layer, width: newWidth, geometry: byProjection)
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
            newSlab.slotOfExpert[item.expert] = newIndex
        }
        condition.lock()
        slabs[layer] = newSlab
        condition.unlock()
    }

    /// Drop every slab and close every file. A pool that finished a run must
    /// not still hold them. A read in flight keeps its slab alive until it
    /// lands.
    public func shutdown() {
        condition.lock()
        shuttingDown = true
        slabs.removeAll(keepingCapacity: false)
        condition.broadcast()
        condition.unlock()
        descriptorLock.lock()
        for descriptor in descriptors.values { _ = Darwin.close(descriptor) }
        descriptors.removeAll()
        descriptorLock.unlock()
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

    // MARK: - Reading

    /// One tile into its slot, through ``fill``, timed when a profile asked.
    private func readTile(
        slab: LayerSlab, slot: Int, expert: Int, projection: Qwen4ExpertProjection, demand: Bool
    ) throws -> Int {
        readTimings?.beginRead()
        var length = 0
        defer { readTimings?.endRead(bytes: length, demand: demand) }
        length = try fill(slab.layer, expert, projection, slab.destination(slot: slot, projection))
        return length
    }

    /// The file's descriptor, opened the first time a read needs it.
    private func descriptor(_ reference: String) throws -> Int32 {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        if let open = descriptors[reference] { return open }
        let opened = try fileAccess.open(reference)
        descriptors[reference] = opened
        fileOpens += 1
        return opened
    }

    /// The container's read: the tile's three runs `pread` into the slot's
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
        let offset = layout.tileOffset(expert)
        var position = offset
        for region in [destination.packed, destination.scales, destination.biases] {
            try DeepSeekV41ExpertTilePool.readExactly(
                descriptor: descriptor, reference: reference, offset: position,
                length: region.count, destination: region.baseAddress!)
            position += UInt64(region.count)
        }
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

    // MARK: - The slab

    struct Slot {
        var expert: Int?
        /// Tiles still being read.
        var filling = 0
        var failed = false
        /// Read since a gather last leased it.
        var fresh = false
        var leases = 0
        var fences: [MLXArray] = []
        var stamp: UInt64 = 0
    }

    /// One layer's nine arrays, the pointers into MLX's storage for them, and
    /// the slots they are cut into. Mutated only under the pool's lock.
    final class LayerSlab: @unchecked Sendable {
        struct Projection {
            let geometry: TileGeometry
            let packedBase: UnsafeMutableRawPointer
            let scaleBase: UnsafeMutableRawPointer
            let biasBase: UnsafeMutableRawPointer
            /// The `Data` views the pointers were taken from, held so the
            /// pointers never outlive what produced them.
            let views: [Data]
        }

        let layer: Int
        let width: Int
        let stacks: Qwen4MoE.ExpertStacks
        let projections: [Qwen4ExpertProjection: Projection]
        let reservedBytes: UInt64
        var slots: [Slot]
        var slotOfExpert: [Int: Int] = [:]

        init(layer: Int, width: Int, geometry: [Qwen4ExpertProjection: TileGeometry]) throws {
            self.layer = layer
            self.width = width
            var weights = [Qwen4ExpertProjection: AffineWeights]()
            var projections = [Qwen4ExpertProjection: Projection]()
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
                let packed = MLXArray.zeros([width, g.rows, packedRow / 4], dtype: .uint32)
                let scales = MLXArray.zeros([width, g.rows, scaleRow / 2], dtype: .bfloat16)
                let biases = MLXArray.zeros([width, g.rows, scaleRow / 2], dtype: .bfloat16)
                MLX.eval(packed, scales, biases)
                let bases = try [packed, scales, biases].map { array -> (UnsafeMutableRawPointer, Data) in
                    let data = array.asData(access: .noCopy)
                    let expected = array.shape.reduce(1, *) * array.dtype.size
                    let shape = array.shape
                    let rowMajor = [shape[1] * shape[2], shape[2], 1]
                    guard data.data.count == expected, data.strides == rowMajor,
                        let base = data.data.withUnsafeBytes({ $0.baseAddress })
                    else {
                        throw Qwen4Error.artifact(
                            "layer \(layer) \(projection.rawValue): MLX did not allocate a slab as "
                                + "one contiguous buffer")
                    }
                    try Self.checkOwnership(
                        array, base: UnsafeMutableRawPointer(mutating: base), count: expected,
                        name: "layer \(layer) \(projection.rawValue)")
                    return (UnsafeMutableRawPointer(mutating: base), data.data)
                }
                projections[projection] = Projection(
                    geometry: g, packedBase: bases[0].0, scaleBase: bases[1].0,
                    biasBase: bases[2].0, views: bases.map(\.1))
                weights[projection] = try AffineWeights(
                    packed: packed, scales: scales, biases: biases, groupSize: g.groupSize,
                    bits: g.bits)
                reserved += Qwen4ExpertSlabPool.reservedBytes(
                    width: width, packedBytes: g.packedBytes, scaleBytes: g.scaleBytes)
            }
            self.stacks = try Qwen4MoE.ExpertStacks(
                gate: weights[.gate]!, up: weights[.up]!, down: weights[.down]!)
            self.projections = projections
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

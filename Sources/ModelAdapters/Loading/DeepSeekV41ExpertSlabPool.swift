import Darwin
import Foundation
import Metal
import MLX
import MLXBridge
import StorageCore

/// A run-scoped routed-expert residency held as **one MLX array per projection**,
/// so a gather reads the experts where they were read to.
///
/// ## Why a slab
///
/// ``DeepSeekV41ExpertTilePool`` keeps every entry as its own Swift buffer, and
/// a gather needs its experts contiguous along a leading axis, so every
/// projection of every block copies six entries into a fresh stack and MLX
/// copies that stack again into array storage. At 15 GB with every dense block
/// pinned that host work was 0.47 s of stack copy and 0.13 s of operand build in
/// a 3.046 s pass (`docs/experiments/2026-09-11-v41-phase3-runner.md`,
/// "Gather host work", arm `copy-15g`). Adopting a page-aligned stack per
/// operand removed most of it and lost the pass, because Metal charges more to
/// make 240 fresh external buffers a pass GPU-resident than the memcpy cost
/// (open item 11).
///
/// A slab removes both. `w1`, `w3` and `w2` each get one array that `gather_qmm`
/// already accepts — packed `[rows, N, K / 8]` `uint32` and scales
/// `[rows, N, K / 32]` `uint8` — and `rhsIndices` names the slots. A read
/// `pread`s an expert's two byte runs straight into its slot, so no stack is
/// built, and the arrays are created once per run, so nothing is wrapped per
/// pass.
///
/// ## Whose memory it is
///
/// MLX allocates the slab (`MLXArray.zeros`, evaluated), and the pool takes the
/// pointer to MLX's own buffer through `asData(access: .noCopy)`. The array is
/// therefore an ordinary MLX array in an ordinary MLX buffer — not an adopted
/// external one, which is the path open item 11 found slow. The pointer is
/// checked rather than trusted: a sentinel written through it at both ends is
/// read back through MLX before the slab is used, and a slab whose pointer is
/// not the array's storage refuses to run (`Slab.init`).
/// On mlx-swift 0.31.4 this is safe for three reasons, each a property of that
/// version: the storage is `MTLResourceStorageModeShared`, so a host write is
/// visible to the next command buffer without a blit; an evaluated array's
/// buffer never moves while the array is referenced; and the pool holds the
/// array for the whole run, so MLX can never donate the buffer to an output.
///
/// ## The slot-lifetime rule
///
/// A gather over the slab is a *lazy* read of the slots its `rhsIndices` name,
/// so the danger is overwriting a slot that a graph has been built against but
/// not yet evaluated. The rule, which this type enforces rather than asks its
/// callers to keep:
///
/// > **A slot is reassigned only after every gather that read it has been
/// > evaluated, and never while an operand naming it is alive.** Every gather
/// > is built by ``DeepSeekV41GatherOperand`` and registered here as a fence on
/// > its slots; before the pool hands a slot to a new expert it evaluates that
/// > slot's outstanding fences, on the thread that is building the graph.
///
/// The same completion runs when a resident slot is leased again for the same
/// expert, and when an operand builds its next gather. Neither is needed for
/// correctness; both bound how many evaluated outputs the fences keep alive to
/// one operand's latest gather per slot.
///
/// Evaluating a fence that is already evaluated costs MLX an `Event.wait` on a
/// signalled event and nothing else (`mlx::core::eval` returns before building a
/// tape when no output is unscheduled). In the two schedules the product runs,
/// that is the only case that occurs: a decode step's block `N` claims slots
/// after its router has evaluated block `N - 1`'s gathers, and the expert-major
/// walk evaluates each product before it builds the next and claims a run's
/// slots only after the previous run's products are evaluated. The unbounded
/// token-major loop is the one place a claim forces a pending gather early; it
/// is still correct, and the arithmetic is the same because the same kernels
/// run on the same operands.
///
/// Slot assignment — in ``prefetch(_:)`` and in ``acquire(_:)`` — therefore
/// has to happen on the graph's own thread, and it does: both are called from
/// the operator. The read workers never choose a slot; they write into a slot
/// that was assigned to them, reclaimed and fenced, and nothing else may touch
/// it until they mark it filled.
///
/// ## What it does with memory
///
/// `3 x slotsPerProjection x membersPerSlot` experts, allocated once, priced by
/// ``reservedBytes(slotsPerProjection:membersPerSlot:packedBytes:scaleBytes:)``
/// exactly as MLX's allocator rounds them. There are no stacks: a gather's
/// operand is the slab, so the routed gather's live-operand term is zero.
public final class DeepSeekV41ExpertSlabPool: @unchecked Sendable {
    public typealias Key = DeepSeekV41ExpertTilePool.Key

    /// One expert's residency request, with the placement it is read from.
    public struct Request: Sendable {
        public let key: Key
        public let placement: DeepSeekV41ExpertPlacement

        public init(key: Key, placement: DeepSeekV41ExpertPlacement) {
            self.key = key
            self.placement = placement
        }
    }

    /// Writes one request's bytes into a slot: one expert's packed run at
    /// `packed` and its scale run at `scales`, or, for a pool that holds whole
    /// tiles, all `membersPerSlot` experts' runs back to back. Returns the
    /// bytes read from storage.
    typealias Fill = (
        _ request: Request, _ wholeTile: Bool, _ membersPerSlot: Int,
        _ packed: UnsafeMutableRawPointer, _ scales: UnsafeMutableRawPointer
    ) throws -> Int

    /// Slots in each of the three slabs.
    public let slotsPerProjection: Int
    /// Experts one slot holds: the tile's members when the pool verifies
    /// digests, and one when it does not.
    public let membersPerSlot: Int
    /// Whether a slot is a whole pair tile, read and digest-checked as one.
    public var holdsWholeTiles: Bool { verifiesTileDigests }

    private let verifiesTileDigests: Bool
    private let fill: Fill
    private let readAccounting: DeepSeekV4ReadAccounting?
    let phaseAccounting: DeepSeekV4PhaseAccounting?
    private let condition = NSCondition()
    private var slabs: [DeepSeekV41ExpertProjection: Slab] = [:]
    private var clock: UInt64 = 0
    private let queue: DispatchQueue
    private let semaphore: DispatchSemaphore
    private var shuttingDown = false

    /// Slots filled from storage since the pool was opened, and slots a caller
    /// found resident.
    public private(set) var tileReads = 0
    public private(set) var tileHits = 0
    /// The same two counts, split by the phase in force when each moved.
    private var phaseCounts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    private var phase = DeepSeekV41ExpertCountingPhase.prefill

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

    /// Reads and hits counted while `phase` was in force. The phases sum to
    /// ``tileReads`` and ``tileHits``.
    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts {
        condition.lock()
        defer { condition.unlock() }
        return phaseCounts[phase.rawValue]
    }
    /// `eval` calls the pool made to complete a fence before reusing a slot.
    public private(set) var fenceCompletions = 0

    public convenience init(
        slotsPerProjection: Int,
        membersPerTile: Int,
        queueDepth: Int,
        fileAccess: ModelFileAccess,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        readTimings: DeepSeekV41ExpertReadTimings? = nil
    ) throws {
        try self.init(
            slotsPerProjection: slotsPerProjection, membersPerTile: membersPerTile,
            queueDepth: queueDepth, verifiesTileDigests: verifiesTileDigests,
            readAccounting: readAccounting, phaseAccounting: phaseAccounting
        ) { request, wholeTile, members, packed, scales in
            // Profiling only: the whole read, header and digest included, is
            // charged as the read's `pread`.
            guard let readTimings else {
                return try DeepSeekV41ExpertSlabPool.readFromContainer(
                    fileAccess: fileAccess, request: request, wholeTile: wholeTile,
                    membersPerSlot: members, packed: packed, scales: scales)
            }
            readTimings.beginRead()
            let start = MonotonicClock.now()
            var length = 0
            defer {
                readTimings.recordPhases(
                    header: 0, pread: MonotonicClock.now() &- start, digest: 0)
                readTimings.endRead(bytes: length, demand: false)
            }
            length = try DeepSeekV41ExpertSlabPool.readFromContainer(
                fileAccess: fileAccess, request: request, wholeTile: wholeTile,
                membersPerSlot: members, packed: packed, scales: scales)
            return length
        }
    }

    /// The pool with its storage replaced, so the slot logic can be held to a
    /// source of bytes a test controls.
    init(
        slotsPerProjection: Int,
        membersPerTile: Int,
        queueDepth: Int,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        fill: @escaping Fill
    ) throws {
        guard slotsPerProjection >= 1, queueDepth >= 1, membersPerTile >= 1 else {
            throw DeepSeekV41Error.experts(
                "an expert slab needs at least one slot, one worker and one expert a tile; "
                    + "got \(slotsPerProjection), \(queueDepth) and \(membersPerTile)")
        }
        self.slotsPerProjection = slotsPerProjection
        self.membersPerSlot = verifiesTileDigests ? membersPerTile : 1
        self.verifiesTileDigests = verifiesTileDigests
        self.fill = fill
        self.readAccounting = readAccounting
        self.phaseAccounting = phaseAccounting
        self.queue = DispatchQueue(
            label: "minirun.v41-expert-slab", qos: .userInitiated, attributes: .concurrent)
        self.semaphore = DispatchSemaphore(value: queueDepth)
    }

    // MARK: - Pricing

    /// Bytes one projection's slab reserves, as MLX's Metal allocator rounds
    /// them: an allocation larger than one page is rounded up to whole pages,
    /// a smaller one is not (`MetalAllocator::malloc`, mlx 0.31.4).
    ///
    /// Two allocations a projection, the packed array and the scale array. At
    /// the published geometry one expert is 5,898,240 + 368,640 B, the scale
    /// run is 22.5 pages, so an even slot count prices to exactly
    /// `slots x 6,266,880` and an odd one to half a page more.
    public static func reservedBytes(
        slotsPerProjection: Int, membersPerSlot: Int, packedBytes: Int, scaleBytes: Int,
        pageSize: Int = AlignedBuffer.pageSize
    ) -> UInt64? {
        guard slotsPerProjection >= 0, membersPerSlot >= 0, packedBytes >= 0,
            scaleBytes >= 0, pageSize > 0
        else { return nil }
        func rounded(_ perExpert: Int) -> UInt64? {
            let rows = slotsPerProjection.multipliedReportingOverflow(by: membersPerSlot)
            guard !rows.overflow else { return nil }
            let bytes = rows.partialValue.multipliedReportingOverflow(by: perExpert)
            guard !bytes.overflow else { return nil }
            let size = UInt64(bytes.partialValue)
            let page = UInt64(pageSize)
            guard size > page else { return size }
            let pages = (size + page - 1) / page
            let total = pages.multipliedReportingOverflow(by: page)
            return total.overflow ? nil : total.partialValue
        }
        guard let packed = rounded(packedBytes), let scales = rounded(scaleBytes) else {
            return nil
        }
        let total = packed.addingReportingOverflow(scales)
        return total.overflow ? nil : total.partialValue
    }

    /// What the slabs created so far reserve. Equal to the priced reservation
    /// once all three projections have been asked for.
    public var allocatedBytes: UInt64 {
        condition.lock()
        defer { condition.unlock() }
        return slabs.values.reduce(UInt64(0)) { $0 &+ $1.reservedBytes }
    }

    // MARK: - Reading ahead

    /// Assign slots to experts that are neither resident nor being read, and
    /// queue their reads without waiting for any.
    ///
    /// Best effort, like the copying pool's: a request for which no slot can be
    /// reclaimed — every slot is held by a live operand or already being
    /// filled — is skipped, and the gather that wants it reads it itself. A
    /// slot holding one of these requests' experts is never the victim of
    /// another of them.
    public func prefetch(_ requests: [Request]) {
        var queued = [(slab: Slab, slot: Int, request: Request)]()
        var protected = [DeepSeekV41ExpertProjection: Set<Int>]()
        var seen = Set<Key>()
        let ordered = requests.sorted {
            ($0.placement.tile, $0.placement.half) < ($1.placement.tile, $1.placement.half)
        }
        // A slot already holding one of the requests is protected before any
        // victim is chosen, so the walk below cannot evict what it is about to
        // need.
        condition.lock()
        for request in ordered {
            guard let slab = slabs[request.key.projection],
                let slot = slab.slotOfKey[request.key]
            else { continue }
            protected[request.key.projection, default: []].insert(slot)
            clock &+= 1
            slab.slots[slot].stamp = clock
        }
        condition.unlock()

        for request in ordered where seen.insert(request.key).inserted {
            // Geometry is checked again, and refused by name, by `acquire`.
            guard let slab = try? slabFor(request.placement) else { continue }
            condition.lock()
            if shuttingDown {
                condition.unlock()
                break
            }
            if slab.slotOfKey[request.key] != nil {
                condition.unlock()
                continue
            }
            var ignored: UInt64 = 0
            guard let victim = claimVictim(
                in: slab, excluding: protected[slab.projection] ?? [],
                fenceNanoseconds: &ignored)
            else {
                condition.unlock()
                continue
            }
            if slab.slotOfKey[request.key] != nil {
                condition.unlock()
                continue
            }
            assign(victim, to: request.key, in: slab)
            slab.slots[victim].filling = true
            protected[slab.projection, default: []].insert(victim)
            condition.unlock()
            queued.append((slab: slab, slot: victim, request: request))
        }

        let wholeTile = verifiesTileDigests
        let members = membersPerSlot
        for (slab, slot, request) in queued {
            // The slab is captured strongly: a worker still writing when the
            // run shuts down must write into memory that still exists.
            queue.async { [weak self, slab] in
                guard let self else { return }
                self.semaphore.wait()
                defer { self.semaphore.signal() }
                let length: Int?
                do {
                    length = try self.fill(
                        request, wholeTile, members,
                        slab.packedPointer(slot: slot, members: members),
                        slab.scalePointer(slot: slot, members: members))
                } catch {
                    length = nil
                }
                self.condition.lock()
                slab.slots[slot].filling = false
                if let length {
                    self.tileReads += 1
                    self.phaseCounts[self.phase.rawValue].reads += 1
                    self.readAccounting?.recordExpert(UInt64(length), didOverflow: false)
                } else {
                    // The gather that wants it reads it again and meets the
                    // error itself.
                    self.evict(slot, in: slab)
                }
                self.condition.broadcast()
                self.condition.unlock()
            }
        }
    }

    // MARK: - Acquiring an operand

    /// Lease the slots holding these experts, reading any that are missing, and
    /// return the slab with each request's row in it.
    ///
    /// Every request must be of one projection. Leased slots cannot be
    /// reassigned until the returned lease is released, which happens when the
    /// ``DeepSeekV41GatherOperand`` holding it is.
    func acquire(_ requests: [Request]) throws -> (
        weights: MXFP4Weights, rows: [Int32], lease: Lease
    ) {
        guard let first = requests.first else {
            throw DeepSeekV41Error.experts("expert slab: asked for no experts")
        }
        guard requests.allSatisfy({ $0.key.projection == first.key.projection }) else {
            throw DeepSeekV41Error.experts(
                "expert slab: one operand asked for more than one projection")
        }
        let started = MonotonicClock.now()
        var fenceNanoseconds: UInt64 = 0
        let slab = try slabFor(first.placement)
        for request in requests { try slab.check(request.placement) }

        var slotOfKey = [Key: Int]()
        var leased = [Int]()
        let distinct = Dictionary(requests.map { ($0.key, $0) }, uniquingKeysWith: { a, _ in a })
            .values.sorted {
                ($0.placement.tile, $0.placement.half) < ($1.placement.tile, $1.placement.half)
            }
        condition.lock()
        do {
            for request in distinct {
                let slot = try leaseOne(
                    request, in: slab, alreadyLeased: leased,
                    fenceNanoseconds: &fenceNanoseconds)
                leased.append(slot)
                slotOfKey[request.key] = slot
            }
        } catch {
            for slot in leased {
                slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1)
            }
            condition.broadcast()
            condition.unlock()
            throw error
        }
        condition.unlock()

        let elapsed = MonotonicClock.now() &- started
        phaseAccounting?.recordExpertIOWait(
            nanoseconds: elapsed > fenceNanoseconds ? elapsed &- fenceNanoseconds : 0)

        let members = membersPerSlot
        let rows = requests.map { request -> Int32 in
            let slot = slotOfKey[request.key] ?? 0
            let member = holdsWholeTiles ? request.placement.half : 0
            return Int32(slot * members + member)
        }
        return (slab.weights, rows, Lease(pool: self, slab: slab, slots: leased))
    }

    /// One distinct request, with the lock held on entry and on return.
    private func leaseOne(
        _ request: Request, in slab: Slab, alreadyLeased: [Int],
        fenceNanoseconds: inout UInt64
    ) throws -> Int {
        while true {
            guard !shuttingDown else {
                throw DeepSeekV41Error.experts("expert slab: the pool has been shut down")
            }
            if let slot = slab.slotOfKey[request.key] {
                if slab.slots[slot].filling {
                    condition.wait()
                    continue
                }
                // Leased again for the same expert: the bytes are the ones the
                // earlier gathers read, so this is not about correctness. It
                // stops a slot that every token of a token-major prefill hits
                // from holding one evaluated output per token.
                let stale = slab.slots[slot].fences
                if !stale.isEmpty {
                    condition.unlock()
                    fenceNanoseconds &+= evaluate(stale)
                    condition.lock()
                    drop(stale, in: slab)
                    continue
                }
                slab.slots[slot].leases += 1
                clock &+= 1
                slab.slots[slot].stamp = clock
                tileHits += 1
                phaseCounts[phase.rawValue].hits += 1
                return slot
            }
            guard let victim = claimVictim(
                in: slab, excluding: Set(alreadyLeased), fenceNanoseconds: &fenceNanoseconds)
            else {
                if slab.slots.contains(where: { $0.filling }) {
                    // A read in flight will free a candidate when it lands.
                    condition.wait()
                    continue
                }
                let held = slab.slots.filter { $0.leases > 0 }.count
                throw DeepSeekV41Error.experts(
                    "expert slab: \(request.key.projection.rawValue) has "
                        + "\(slotsPerProjection) slots, \(held) of them held by operands "
                        + "still alive; one more expert does not fit. A gather needs at "
                        + "most expertsPerToken slots of one projection at a time")
            }
            // `claimVictim` may have dropped the lock to complete a fence.
            if slab.slotOfKey[request.key] != nil { continue }
            assign(victim, to: request.key, in: slab)
            slab.slots[victim].filling = true
            slab.slots[victim].leases = 1
            let members = membersPerSlot
            let wholeTile = verifiesTileDigests
            condition.unlock()
            let outcome: Result<Int, Error>
            do {
                outcome = .success(
                    try fill(
                        request, wholeTile, members,
                        slab.packedPointer(slot: victim, members: members),
                        slab.scalePointer(slot: victim, members: members)))
            } catch {
                outcome = .failure(error)
            }
            condition.lock()
            slab.slots[victim].filling = false
            switch outcome {
            case .success(let length):
                tileReads += 1
                phaseCounts[phase.rawValue].reads += 1
                readAccounting?.recordExpert(UInt64(length), didOverflow: false)
                condition.broadcast()
                return victim
            case .failure(let error):
                slab.slots[victim].leases = 0
                evict(victim, in: slab)
                condition.broadcast()
                throw error
            }
        }
    }

    // MARK: - Leases and fences

    /// The slots one operand holds, and the gathers it has built on them.
    ///
    /// Released when the operand is: a lease is what stops a slot being
    /// reassigned between the operand's creation and its first gather. After
    /// that the gather's own fence holds the slot, so a lease that outlives its
    /// last use by a few instructions costs nothing.
    final class Lease {
        private let pool: DeepSeekV41ExpertSlabPool
        private let slab: Slab
        private let slots: [Int]
        /// The gathers this operand built since it last completed its own.
        private var latest: [MLXArray] = []

        fileprivate init(pool: DeepSeekV41ExpertSlabPool, slab: Slab, slots: [Int]) {
            self.pool = pool
            self.slab = slab
            self.slots = slots
        }

        /// Complete this operand's previous gathers before it builds another.
        ///
        /// What this bounds is retention, not correctness: a fence holds an
        /// evaluated array's buffer until it is dropped, and an expert-major
        /// run builds one product per 256 rows from one operand. Each product
        /// is evaluated before the next is built, so this completes arrays that
        /// are already complete and holds at most one product's outputs.
        func willGather() {
            guard !latest.isEmpty else { return }
            let completed = latest
            latest.removeAll()
            pool.complete(completed, in: slab)
        }

        func fence(_ array: MLXArray) {
            latest.append(array)
            pool.addFence(array, in: slab, slots: slots)
        }

        /// Where slab row `row` (as ``DeepSeekV41ExpertSlabPool/acquire(_:)``
        /// returns it) lies, for a reader that binds the slab's memory itself
        /// (the native pass); nil for a row outside the slab.
        func run(row: Int32) -> ExpertSlabPool.ExpertSlabRun? {
            let row = Int(row)
            guard row >= 0, row < slab.rowCount else { return nil }
            return ExpertSlabPool.ExpertSlabRun(
                packedArray: UnsafeRawPointer(slab.packedBase),
                packedArrayBytes: slab.rowCount * slab.packedBytes,
                packedOffset: row * slab.packedBytes, packedBytes: slab.packedBytes,
                scaleArray: UnsafeRawPointer(slab.scaleBase),
                scaleArrayBytes: slab.rowCount * slab.scaleBytes,
                scaleOffset: row * slab.scaleBytes, scaleBytes: slab.scaleBytes,
                hasBiases: false)
        }

        /// A value made once and kept with the slab for its life, as
        /// ``ExpertSlabPool/Lease/attachment(_:make:)``.
        func attachment(_ key: String, make: () -> AnyObject?) -> AnyObject? {
            slab.attachmentLock.lock()
            defer { slab.attachmentLock.unlock() }
            if let made = slab.attachments[key] { return made }
            let made = make()
            if let made { slab.attachments[key] = made }
            return made
        }

        deinit { pool.release(slots, in: slab) }
    }

    fileprivate func addFence(_ array: MLXArray, in slab: Slab, slots: [Int]) {
        condition.lock()
        for slot in slots { slab.slots[slot].fences.append(array) }
        condition.unlock()
    }

    fileprivate func release(_ slots: [Int], in slab: Slab) {
        condition.lock()
        for slot in slots where slab.slots.indices.contains(slot) {
            slab.slots[slot].leases = max(0, slab.slots[slot].leases - 1)
        }
        condition.broadcast()
        condition.unlock()
    }

    /// Evaluate `arrays`, then drop them from every slot of `slab` that holds
    /// them. Called without the lock.
    fileprivate func complete(_ arrays: [MLXArray], in slab: Slab) {
        guard !arrays.isEmpty else { return }
        evaluate(arrays)
        condition.lock()
        drop(arrays, in: slab)
        condition.unlock()
    }

    /// Forget evaluated fences on every slot that holds them. Called with the
    /// lock held.
    private func drop(_ arrays: [MLXArray], in slab: Slab) {
        let done = Set(arrays.map { ObjectIdentifier($0) })
        for slot in slab.slots.indices {
            slab.slots[slot].fences.removeAll { done.contains(ObjectIdentifier($0)) }
        }
    }

    /// The one place the pool waits on the GPU. Charged as GPU wait, so the
    /// expert brackets around it exclude it.
    @discardableResult
    private func evaluate(_ arrays: [MLXArray]) -> UInt64 {
        let started = MonotonicClock.now()
        MLX.eval(arrays)
        let elapsed = MonotonicClock.now() &- started
        phaseAccounting?.recordGPUWait(nanoseconds: elapsed)
        condition.lock()
        fenceCompletions += 1
        condition.unlock()
        return elapsed
    }

    // MARK: - Slots

    /// A slot that may be given to a new expert, with its fences completed, or
    /// nil when every slot is leased, filling or protected.
    ///
    /// Called with the lock held, and may drop and retake it to evaluate a
    /// fence. Empty slots first, then least recently used.
    private func claimVictim(
        in slab: Slab, excluding protected: Set<Int>, fenceNanoseconds: inout UInt64
    ) -> Int? {
        while true {
            var best: Int?
            for index in slab.slots.indices {
                let slot = slab.slots[index]
                guard !protected.contains(index), slot.leases == 0, !slot.filling else {
                    continue
                }
                guard let current = best else {
                    best = index
                    continue
                }
                let incumbent = slab.slots[current]
                let candidateRank = (slot.key == nil ? 0 : 1, slot.stamp)
                let incumbentRank = (incumbent.key == nil ? 0 : 1, incumbent.stamp)
                if candidateRank < incumbentRank { best = index }
            }
            guard let victim = best else { return nil }
            let pending = slab.slots[victim].fences
            if pending.isEmpty { return victim }
            condition.unlock()
            fenceNanoseconds &+= evaluate(pending)
            condition.lock()
            drop(pending, in: slab)
            // Loop: the slot is re-examined under the lock it was chosen under.
        }
    }

    /// Called with the lock held.
    private func assign(_ slot: Int, to key: Key, in slab: Slab) {
        if let previous = slab.slots[slot].key { slab.slotOfKey[previous] = nil }
        slab.slots[slot].key = key
        slab.slotOfKey[key] = slot
        clock &+= 1
        slab.slots[slot].stamp = clock
    }

    /// Called with the lock held.
    private func evict(_ slot: Int, in slab: Slab) {
        if let key = slab.slots[slot].key, slab.slotOfKey[key] == slot {
            slab.slotOfKey[key] = nil
        }
        slab.slots[slot].key = nil
    }

    private func slabFor(_ placement: DeepSeekV41ExpertPlacement) throws -> Slab {
        condition.lock()
        if let existing = slabs[placement.projection] {
            condition.unlock()
            try existing.check(placement)
            return existing
        }
        let closed = shuttingDown
        condition.unlock()
        guard !closed else {
            throw DeepSeekV41Error.experts("expert slab: the pool has been shut down")
        }
        // Allocated outside the lock: this evaluates an MLX array, and the
        // workers that need the lock never need MLX.
        let made = try Slab(
            projection: placement.projection, placement: placement,
            rows: slotsPerProjection * membersPerSlot,
            slots: slotsPerProjection, membersPerSlot: membersPerSlot)
        condition.lock()
        defer { condition.unlock() }
        if let existing = slabs[placement.projection] { return existing }
        slabs[placement.projection] = made
        return made
    }

    /// Drop every slab. A pool that finished a run must not still hold them.
    ///
    /// A read in flight keeps its own slab alive until it lands, and a graph
    /// that still names a slab keeps that array alive until it is evaluated;
    /// neither can write to or read from memory that has been returned.
    public func shutdown() {
        condition.lock()
        shuttingDown = true
        slabs.removeAll(keepingCapacity: false)
        condition.broadcast()
        condition.unlock()
    }

    // MARK: - Test seams

    /// The bytes a resident slot holds for `request`, or nil when it is not
    /// resident. For tests: the copy is taken under the lock.
    func residentBytes(of request: Request) -> (packed: [UInt8], scales: [UInt8])? {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[request.key.projection],
            let slot = slab.slotOfKey[request.key], !slab.slots[slot].filling
        else { return nil }
        let member = holdsWholeTiles ? request.placement.half : 0
        let row = slot * membersPerSlot + member
        let packed = Array(
            UnsafeRawBufferPointer(
                start: slab.packedBase + row * slab.packedBytes, count: slab.packedBytes))
        let scales = Array(
            UnsafeRawBufferPointer(
                start: slab.scaleBase + row * slab.scaleBytes, count: slab.scaleBytes))
        return (packed, scales)
    }

    /// Overwrite a resident slot behind the pool's back. For the test that
    /// shows a pending gather really does read the slab at evaluation time.
    func overwriteUnprotected(_ request: Request, with byte: UInt8) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        guard let slab = slabs[request.key.projection],
            let slot = slab.slotOfKey[request.key]
        else { return false }
        let member = holdsWholeTiles ? request.placement.half : 0
        let row = slot * membersPerSlot + member
        (slab.packedBase + row * slab.packedBytes)
            .initializeMemory(as: UInt8.self, repeating: byte, count: slab.packedBytes)
        return true
    }

    /// Whether the key is resident, and the slot it is in.
    func slot(of key: Key) -> Int? {
        condition.lock()
        defer { condition.unlock() }
        return slabs[key.projection]?.slotOfKey[key]
    }

    /// Distinct arrays the pool holds as fences, across every slab.
    var retainedFenceCount: Int {
        condition.lock()
        defer { condition.unlock() }
        var distinct = Set<ObjectIdentifier>()
        for slab in slabs.values {
            for slot in slab.slots {
                for fence in slot.fences { distinct.insert(ObjectIdentifier(fence)) }
            }
        }
        return distinct.count
    }

    // MARK: - The slab

    struct Slot {
        var key: Key?
        var filling = false
        var leases = 0
        var fences: [MLXArray] = []
        var stamp: UInt64 = 0
    }

    /// One projection's two arrays, the pointers into MLX's storage for them,
    /// and the slots they are cut into. Mutated only under the pool's lock.
    final class Slab: @unchecked Sendable {
        let projection: DeepSeekV41ExpertProjection
        let outFeatures: Int
        let inFeatures: Int
        /// One expert's packed and scale runs.
        let packedBytes: Int
        let scaleBytes: Int
        let rowCount: Int
        let reservedBytes: UInt64
        let weights: MXFP4Weights
        let packedBase: UnsafeMutableRawPointer
        let scaleBase: UnsafeMutableRawPointer
        /// The `Data` views the pointers were taken from. Held so the pointers
        /// are never outlived by what produced them; the storage itself is
        /// owned by ``weights``' arrays.
        private let packedView: Data
        private let scaleView: Data
        var slots: [Slot]
        var slotOfKey: [Key: Int] = [:]
        /// ``Lease/attachment(_:make:)``'s values, released with the slab.
        var attachments: [String: AnyObject] = [:]
        let attachmentLock = NSLock()

        init(
            projection: DeepSeekV41ExpertProjection, placement: DeepSeekV41ExpertPlacement,
            rows: Int, slots: Int, membersPerSlot: Int
        ) throws {
            let out = placement.rows
            let columns = placement.columns
            guard out > 0, columns > 0, columns % MXFP4Weights.groupSize == 0,
                placement.scaleGroupSize == MXFP4Weights.groupSize,
                placement.packedBytes == out * columns / 2,
                placement.scaleBytes == out * columns / MXFP4Weights.groupSize
            else {
                throw DeepSeekV41Error.experts(
                    "expert slab: \(projection.rawValue) is [\(out), \(columns)] with "
                        + "\(placement.packedBytes) packed and \(placement.scaleBytes) scale "
                        + "bytes, which is not an MXFP4 expert a slab row can hold")
            }
            self.projection = projection
            self.outFeatures = out
            self.inFeatures = columns
            self.packedBytes = placement.packedBytes
            self.scaleBytes = placement.scaleBytes
            self.rowCount = rows
            guard let reserved = DeepSeekV41ExpertSlabPool.reservedBytes(
                slotsPerProjection: slots, membersPerSlot: membersPerSlot,
                packedBytes: placement.packedBytes, scaleBytes: placement.scaleBytes)
            else {
                throw DeepSeekV41Error.experts(
                    "expert slab: \(projection.rawValue)'s reservation exceeds UInt64.max")
            }
            self.reservedBytes = reserved

            let packed = MLXArray.zeros(
                [rows, out, columns / 8], dtype: .uint32)
            let scales = MLXArray.zeros(
                [rows, out, columns / MXFP4Weights.groupSize], dtype: .uint8)
            MLX.eval(packed, scales)
            let packedData = packed.asData(access: .noCopy)
            let scaleData = scales.asData(access: .noCopy)
            let packedStrides = [out * columns / 8, columns / 8, 1]
            let scaleStrides = [
                out * columns / MXFP4Weights.groupSize, columns / MXFP4Weights.groupSize, 1,
            ]
            guard packedData.data.count == rows * placement.packedBytes,
                scaleData.data.count == rows * placement.scaleBytes,
                packedData.strides == packedStrides, scaleData.strides == scaleStrides,
                let packedBase = packedData.data.withUnsafeBytes({ $0.baseAddress }),
                let scaleBase = scaleData.data.withUnsafeBytes({ $0.baseAddress })
            else {
                throw DeepSeekV41Error.experts(
                    "expert slab: MLX did not allocate \(projection.rawValue)'s slab as one "
                        + "contiguous row-major buffer")
            }
            self.packedView = packedData.data
            self.scaleView = scaleData.data
            self.packedBase = UnsafeMutableRawPointer(mutating: packedBase)
            self.scaleBase = UnsafeMutableRawPointer(mutating: scaleBase)
            self.weights = try MXFP4Weights(packed: packed, scales: scales)
            self.slots = Array(repeating: Slot(), count: slots)
            try Slab.checkOwnership(
                packed: packed, scales: scales,
                packedBase: self.packedBase, scaleBase: self.scaleBase,
                packedCount: rows * placement.packedBytes,
                scaleCount: rows * placement.scaleBytes)
        }

        /// Write through the pointers, read through MLX. If the two disagree
        /// the pointer is a copy, every write the pool makes would be invisible
        /// to the gather, and the run must not start.
        private static func checkOwnership(
            packed: MLXArray, scales: MLXArray,
            packedBase: UnsafeMutableRawPointer, scaleBase: UnsafeMutableRawPointer,
            packedCount: Int, scaleCount: Int
        ) throws {
            let packedWords = packedCount / 4
            let head: UInt32 = 0xA5C3_5A3C
            let tail: UInt32 = 0x3C5A_C3A5
            packedBase.storeBytes(of: head, toByteOffset: 0, as: UInt32.self)
            packedBase.storeBytes(
                of: tail, toByteOffset: (packedWords - 1) * 4, as: UInt32.self)
            scaleBase.storeBytes(of: 0x7E, toByteOffset: 0, as: UInt8.self)
            scaleBase.storeBytes(of: 0x81, toByteOffset: scaleCount - 1, as: UInt8.self)
            let flatPacked = packed.reshaped([-1])
            let flatScales = scales.reshaped([-1])
            let seen = (
                flatPacked[0].item(UInt32.self),
                flatPacked[packedWords - 1].item(UInt32.self),
                flatScales[0].item(UInt8.self),
                flatScales[scaleCount - 1].item(UInt8.self)
            )
            packedBase.storeBytes(of: UInt32(0), toByteOffset: 0, as: UInt32.self)
            packedBase.storeBytes(
                of: UInt32(0), toByteOffset: (packedWords - 1) * 4, as: UInt32.self)
            scaleBase.storeBytes(of: UInt8(0), toByteOffset: 0, as: UInt8.self)
            scaleBase.storeBytes(of: UInt8(0), toByteOffset: scaleCount - 1, as: UInt8.self)
            guard seen.0 == head, seen.1 == tail, seen.2 == 0x7E, seen.3 == 0x81 else {
                throw DeepSeekV41Error.experts(
                    "expert slab: a write through the slab's pointer was not visible to "
                        + "MLX, so the pointer is not the array's storage; refusing to run "
                        + "on a copy")
            }
        }

        /// One geometry a slab, refused by name otherwise.
        func check(_ placement: DeepSeekV41ExpertPlacement) throws {
            guard placement.projection == projection, placement.rows == outFeatures,
                placement.columns == inFeatures, placement.packedBytes == packedBytes,
                placement.scaleBytes == scaleBytes
            else {
                throw DeepSeekV41Error.experts(
                    "expert slab: \(projection.rawValue)'s slab is [\(outFeatures), "
                        + "\(inFeatures)]; expert \(placement.expert) is "
                        + "[\(placement.rows), \(placement.columns)]")
            }
        }

        func packedPointer(slot: Int, members: Int) -> UnsafeMutableRawPointer {
            packedBase + slot * members * packedBytes
        }

        func scalePointer(slot: Int, members: Int) -> UnsafeMutableRawPointer {
            scaleBase + slot * members * scaleBytes
        }
    }

    // MARK: - Reading a slot from its container

    /// The copying pool's two reads, with the destination moved into the slab.
    ///
    /// A pool that does not verify reads one expert's packed run and scale run
    /// with two `pread`s straight into the slot. A pool that verifies reads the
    /// whole pair tile, checks its recorded SHA-256 exactly as
    /// ``DeepSeekV41ExpertTilePool`` does — same range, same function, same
    /// refusal — and then copies the tile's packed region and scale region into
    /// the slot's two rows. The copy is the verifying path's only one, it
    /// happens once per read rather than once per gather, and the product path
    /// does not verify (ADR 0013, ADR 0021 §5).
    static func readFromContainer(
        fileAccess: ModelFileAccess, request: Request, wholeTile: Bool, membersPerSlot: Int,
        packed: UnsafeMutableRawPointer, scales: UnsafeMutableRawPointer
    ) throws -> Int {
        let placement = request.placement
        var length = 0
        try fileAccess.withDescriptor(placement.fileReference) { descriptor in
            let layout = try QuantizedTileContainer.open(
                fileDescriptor: descriptor, path: placement.fileReference)
            guard layout.tileStride == placement.tileStride else {
                throw DeepSeekV41Error.experts(
                    "\(placement.fileReference) no longer describes the tiles the manifest "
                        + "was reconciled against")
            }
            if wholeTile {
                guard layout.geometry.packedBytes == membersPerSlot * placement.packedBytes,
                    layout.geometry.scaleBytes == membersPerSlot * placement.scaleBytes
                else {
                    throw DeepSeekV41Error.experts(
                        "\(placement.fileReference) holds a tile of other than "
                            + "\(membersPerSlot) experts; a slab slot cannot hold it")
                }
                var tile = [UInt8](repeating: 0, count: placement.tileStride)
                try tile.withUnsafeMutableBytes { destination in
                    guard let base = destination.baseAddress else { return }
                    try DeepSeekV41ExpertTilePool.readExactly(
                        descriptor: descriptor, reference: placement.fileReference,
                        offset: placement.tileOffset, length: placement.tileStride,
                        destination: base)
                }
                try tile.withUnsafeBytes { bytes in
                    try TileDigestCheck.verify(
                        bytes, layout: layout, tile: placement.tile)
                    guard let base = bytes.baseAddress else { return }
                    let packedStart = placement.packedOffsetInTile
                        - placement.half * placement.packedBytes
                    let scaleStart = placement.scaleOffsetInTile
                        - placement.half * placement.scaleBytes
                    packed.copyMemory(
                        from: base + packedStart,
                        byteCount: membersPerSlot * placement.packedBytes)
                    scales.copyMemory(
                        from: base + scaleStart,
                        byteCount: membersPerSlot * placement.scaleBytes)
                }
                length = placement.tileStride
            } else {
                try DeepSeekV41ExpertTilePool.readExactly(
                    descriptor: descriptor, reference: placement.fileReference,
                    offset: placement.tileOffset + UInt64(placement.packedOffsetInTile),
                    length: placement.packedBytes, destination: packed)
                try DeepSeekV41ExpertTilePool.readExactly(
                    descriptor: descriptor, reference: placement.fileReference,
                    offset: placement.tileOffset + UInt64(placement.scaleOffsetInTile),
                    length: placement.scaleBytes, destination: scales)
                length = placement.packedBytes + placement.scaleBytes
            }
        }
        return length
    }
}

/// One block's routed experts, gathered straight out of the run's slab pool.
///
/// The slab counterpart of ``DeepSeekV41PooledExpertSource``: the same keys,
/// the same prefetch of all three projections, the same file-order runs and
/// the same routed-set record, and an operand that is the slab plus the rows
/// the experts sit in instead of a stack copied out of the pool.
public final class DeepSeekV41SlabExpertSource: DeepSeekV41RoutedExpertSource {
    private let unitID: String
    private let pool: DeepSeekV41ExpertSlabPool
    private let placement: (Int, DeepSeekV41ExpertProjection) throws -> DeepSeekV41ExpertPlacement
    /// The budget check, before each operand, for the reason
    /// ``DeepSeekV41PooledExpertSource`` gives. A slab operand allocates
    /// nothing, so here it is a cancellation point and nothing more.
    private let operandGuard: (() throws -> Void)?

    public convenience init(
        artifact: DeepSeekV41BlockArtifact, pool: DeepSeekV41ExpertSlabPool,
        operandGuard: (() throws -> Void)? = nil
    ) {
        self.init(unitID: artifact.unitID, pool: pool, operandGuard: operandGuard) {
            try artifact.expert($0, projection: $1)
        }
    }

    /// Over any placement function, so the slot logic can be held to the
    /// whole-model fixture, whose experts are not in a container.
    public init(
        unitID: String, pool: DeepSeekV41ExpertSlabPool,
        operandGuard: (() throws -> Void)? = nil,
        placement: @escaping (Int, DeepSeekV41ExpertProjection) throws
            -> DeepSeekV41ExpertPlacement
    ) {
        self.unitID = unitID
        self.pool = pool
        self.operandGuard = operandGuard
        self.placement = placement
    }

    private func request(
        _ expert: Int, projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41ExpertSlabPool.Request {
        let placed = try placement(expert, projection)
        return .init(
            key: .init(
                unit: unitID, projection: projection, tile: placed.tile,
                half: pool.holdsWholeTiles ? nil : placed.half),
            placement: placed)
    }

    /// The projections this source serves and ``prefetch(_:)`` queues. See
    /// ``DeepSeekV41PooledExpertSource/prefetchProjections``.
    public var prefetchProjections: [DeepSeekV41ExpertProjection] =
        DeepSeekV41ExpertProjection.allCases

    public func prefetch(_ experts: [Int]) throws {
        var requests = [DeepSeekV41ExpertSlabPool.Request]()
        for projection in prefetchProjections {
            for expert in experts {
                requests.append(try request(expert, projection: projection))
            }
        }
        measuringPhase(
            pool.phaseAccounting,
            excludingGPUBoundaryFrom: pool.phaseAccounting?.recordExpertPrefetch(nanoseconds:)
        ) {
            pool.prefetch(requests)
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

    /// The experts' own stack, copied out of the slab and evaluated. Not the
    /// operator's path; it exists because the protocol promises bytes.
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
        let requests = try experts.map { try request($0, projection: projection) }
        // The routed-set record, exactly where the copying source takes it.
        let accounting = pool.phaseAccounting
        if isRoutedSet, projection == .gate, let accounting {
            var members = [Int: Int]()
            for request in requests { members[request.placement.tile, default: 0] += 1 }
            accounting.recordExpertRoutedSet(
                collisions: members.values.filter { $0 > 1 }.count)
        }
        let acquired = try pool.acquire(requests)
        let buildStart = MonotonicClock.now()
        defer {
            accounting?.recordExpertOperandBuild(
                nanoseconds: MonotonicClock.now() &- buildStart, adopted: false)
        }
        return DeepSeekV41GatherOperand(
            slab: acquired.weights, leadingIndex: acquired.rows, lease: acquired.lease)
    }
}

// MARK: - Read in place by the native pass

extension DeepSeekV41SlabExpertSource: DeepSeekV41NativeExpertSource {
    /// One acquire leases one projection's slots, so the bound is a slab's
    /// slots for each of the three, less the one a read claims.
    var nativePinCapacity: Int { 3 * Swift.max(0, pool.slotsPerProjection - 1) }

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

    /// One acquire a projection, as the MLX path's operands. The pool has no
    /// acquire that does not read, so an entry not asked to wait is not taken.
    func nativeTake(
        _ entries: [DeepSeekV41NativeEntry], waiting: Bool, wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?] {
        var taken = [DeepSeekV41NativeExpertBytes?](repeating: nil, count: entries.count)
        guard waiting else { return taken }
        do {
            for projection in DeepSeekV41ExpertProjection.allCases {
                let indices = entries.indices.filter { entries[$0].projection == projection }
                guard !indices.isEmpty else { continue }
                let requests = try indices.map {
                    try request(entries[$0].expert, projection: projection)
                }
                let acquired = try pool.acquire(requests)
                let lease = acquired.lease
                let share = DeepSeekV41NativeSharedRelease(count: indices.count) {
                    // The lease gives its slots back when it goes.
                    _ = lease
                }
                var made = 0
                do {
                    for (position, index) in indices.enumerated() {
                        let entry = entries[index]
                        let layout = try nativeLayout(entry.expert, projection: projection)
                        made += 1
                        guard let run = lease.run(row: acquired.rows[position]) else {
                            share.releaseOne()
                            throw DeepSeekV41Error.experts(
                                "\(unitID): expert \(entry.expert) lies outside its slab")
                        }
                        taken[index] = try DeepSeekV41NativeSlabView.bytes(
                            run, layout: layout, projection: projection,
                            attachment: lease.attachment(_:make:), wrap: wrap,
                            release: { share.releaseOne() })
                    }
                } catch {
                    for _ in made..<indices.count { share.releaseOne() }
                    throw error
                }
            }
        } catch {
            for bytes in taken { bytes?.release() }
            throw error
        }
        return taken
    }
}


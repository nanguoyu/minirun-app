import Darwin
import Foundation
import MLX
import MLXBridge
import Metal
import StorageCore

/// The part of a run an expert pool counts its reads and hits against.
///
/// Set by the run between passes, never inside one: a pass leaves no read in
/// flight (every entry its read-ahead queues is one of its own gathers'), so
/// the phase in force when a counter moves is the phase of the pass that caused
/// it. A pool nobody tells counts everything as prefill.
public enum DeepSeekV41ExpertCountingPhase: Int, Sendable, CaseIterable {
    case prefill
    case decode
}

/// Entries one pool read from storage and entries a caller found resident, in
/// one ``DeepSeekV41ExpertCountingPhase``.
public struct DeepSeekV41ExpertTileCounts: Codable, Equatable, Sendable {
    public var reads: Int
    public var hits: Int

    public init(reads: Int = 0, hits: Int = 0) {
        self.reads = reads
        self.hits = hits
    }
}

/// A bounded, run-scoped residency for V4.1 routed-expert **pair tiles**.
///
/// ## Why a slot is a tile and not an expert
///
/// A V4.1 routed expert is *half* a published tile: `w1` is `[2304, 5120]` FP4,
/// whose scale region is 22.5 alignment units, so the container pairs two
/// experts per tile and `expert_order` maps an id to its tile and half
/// (ADR 0020). The read granularity, the recorded SHA-256 and therefore the
/// unit of residency are all the pair. A pool that held experts would pay for a
/// half it did not use, and a read-ahead that counted experts would issue one
/// read too many on the 3.92% of decode tokens whose routed set collides in a
/// tile (`docs/experiments/2026-09-11-v41-phase2-moe.md` §7).
///
/// So the key is `(unit, projection, tile)`, exactly as that record's first
/// open item asks, and the value is one `tileStride` byte image.
///
/// ## What it does with time
///
/// ``prefetch(unit:placements:)`` submits the reads a block is *certain* to
/// need — all three projections read the same experts, so every queued byte is
/// a byte the block will ask for — onto `queueDepth` workers, and returns
/// without waiting. ``withTile(_:_:)`` then either finds the tile resident,
/// waits for the read already in flight, or reads it on the calling thread.
/// The wait is bracketed as ``DeepSeekV4PhaseAccounting`` expert I/O wait, so a
/// pass can say how much of it the prefetch hid.
///
/// ## What it does with memory
///
/// `slots` tiles, never more. Eviction is least-recently-used among tiles no
/// caller is inside, which is what makes the residency a *stated* number the
/// memory dial can price rather than a cache that grows to the working set.
public final class DeepSeekV41ExpertTilePool: @unchecked Sendable {
    /// One residency, addressed the way the container addresses it.
    ///
    /// `half` is nil when the entry is a whole pair tile and the half's index
    /// when it is one expert's two byte runs. Which of the two a pool holds is
    /// decided once, by ``verifiesTileDigests``, and is a property of the pool
    /// rather than of a request — see ``Request``.
    public struct Key: Hashable, Sendable {
        public let unit: String
        public let projection: DeepSeekV41ExpertProjection
        public let tile: Int
        public let half: Int?

        public init(
            unit: String, projection: DeepSeekV41ExpertProjection, tile: Int,
            half: Int? = nil
        ) {
            self.unit = unit
            self.projection = projection
            self.tile = tile
            self.half = half
        }
    }

    /// What one read needs, taken from a ``DeepSeekV41ExpertPlacement`` so the
    /// pool never derives an offset of its own.
    ///
    /// ## Why a half is worth reading on its own
    ///
    /// A pair tile is two experts and a decode token draws six of 384, so it
    /// wants *both* halves of a tile only 3.92% of the time
    /// (`docs/experiments/2026-09-11-v41-phase2-moe.md` §7). Reading the pair
    /// therefore costs **twice** the expert bandwidth on 96% of draws: 9.0 GB a
    /// token against the 4.5 GB the design note priced.
    ///
    /// The pair is the read granularity for one reason only — the container's
    /// recorded SHA-256 covers the pair, so a half cannot be checked against
    /// it. A run holding a completed verification authority is not checking it
    /// (ADR 0013, and ADR 0021 §5 for V4.1), and for that run the two byte runs
    /// of one half are contiguous inside the packed region and inside the scale
    /// region, so a half is two `pread`s rather than one. A run that *is*
    /// verifying reads the pair, because that is what the digest covers.
    public struct Request: Sendable {
        public let key: Key
        public let fileReference: String
        /// The whole pair tile.
        public let tileOffset: UInt64
        public let tileStride: Int
        /// This expert's two byte runs inside it.
        public let packedOffsetInTile: Int
        public let packedBytes: Int
        public let scaleOffsetInTile: Int
        public let scaleBytes: Int

        public init(key: Key, placement: DeepSeekV41ExpertPlacement) {
            self.key = key
            self.fileReference = placement.fileReference
            self.tileOffset = placement.tileOffset
            self.tileStride = placement.tileStride
            self.packedOffsetInTile = placement.packedOffsetInTile
            self.packedBytes = placement.packedBytes
            self.scaleOffsetInTile = placement.scaleOffsetInTile
            self.scaleBytes = placement.scaleBytes
        }

        /// Bytes this request reads: the pair, or the half's two runs.
        func byteCount(wholeTile: Bool) -> Int {
            wholeTile ? tileStride : packedBytes + scaleBytes
        }
    }

    /// Writes one request's bytes into `destination`, which is exactly
    /// `request.byteCount(wholeTile:)` long, and must fill every byte of it or
    /// throw. The pool's own reads are ``readFromContainer(fileAccess:request:wholeTile:destination:)``;
    /// a test supplies its own so the buffer logic can be held to bytes it
    /// controls.
    typealias Read = (
        _ request: Request, _ wholeTile: Bool, _ destination: UnsafeMutableRawBufferPointer
    ) throws -> Void

    /// The host memory one entry's bytes live in.
    ///
    /// ## The lifetime rule
    ///
    /// A buffer is always in exactly one state, changed only under the pool's
    /// lock:
    ///
    /// - **reading**: owned by the one read that took it;
    /// - **resident**: owned by its ``Entry``, and read by ``withTile(_:_:)``
    ///   bodies while the entry's `readers` is above zero;
    /// - **spare**: owned by the pool's free list, and read by nobody.
    ///
    /// It becomes spare only when its entry is evicted, which requires
    /// `readers == 0`, or when the read or the one call that used an
    /// unpublished buffer has finished with it. A spare is handed to the next
    /// read, which writes every byte before any reader can see it (the read
    /// fills its whole destination or throws, and a throw sends the buffer
    /// back). So no body ever sees bytes another entry left behind; the poison
    /// test in `DeepSeekV41HostReuseTests` holds that. Each transition checks
    /// the state it leaves, so a buffer recycled twice or published while
    /// resident stops the process rather than aliasing two entries.
    ///
    /// The allocation is uninitialised: every byte is the read's to write.
    final class TileBuffer {
        enum State { case reading, resident, spare }

        let pointer: UnsafeMutableRawPointer
        let count: Int
        var state = State.reading
        /// This buffer's bytes as a Metal buffer, made the first time the
        /// native pass reads an entry here and kept for the buffer's life, so
        /// a recycled buffer is not wrapped again. Touched only by a caller
        /// holding a ``Lease`` on the entry.
        var nativeWrapper: AnyObject?
        var nativeWrapperOffset = 0

        init(count: Int) {
            self.count = count
            self.pointer = UnsafeMutableRawPointer.allocate(
                byteCount: Swift.max(1, count), alignment: 16)
        }

        deinit {
            nativeWrapper = nil
            pointer.deallocate()
        }

        var bytes: UnsafeRawBufferPointer { UnsafeRawBufferPointer(start: pointer, count: count) }
    }

    private final class Entry {
        let buffer: TileBuffer
        var readers = 0
        var stamp: UInt64
        init(buffer: TileBuffer, stamp: UInt64) {
            self.buffer = buffer
            self.stamp = stamp
        }
    }

    public let slots: Int
    /// Bytes one slot holds — a whole pair tile, or one expert's half of one,
    /// depending on ``verifiesTileDigests``. Zero until the first read, because
    /// the width is a property of the unit and not of the pool's configuration.
    public private(set) var tileStrideBytes: Int = 0

    /// Whether an entry is a whole pair tile. False halves both the residency a
    /// slot costs and the bytes a token reads.
    public var holdsWholeTiles: Bool { verifiesTileDigests }

    private let read: Read
    private let fileCache: OpenTileFileCache?
    private let verifiesTileDigests: Bool
    /// Reads that can hold a buffer at once: `queueDepth` workers and the
    /// gather's own thread.
    private let readConcurrency: Int
    private let readAccounting: DeepSeekV4ReadAccounting?
    /// Where reads are timed, when a profile asked; nil takes no timestamps.
    let readTimings: DeepSeekV41ExpertReadTimings?
    /// Not private: ``DeepSeekV41PooledExpertSource`` brackets the gather's own
    /// host work against the same accounting the pool charges its waits to, and
    /// a second reference threaded through the initializer could drift from it.
    let phaseAccounting: DeepSeekV4PhaseAccounting?
    private let condition = NSCondition()
    private var resident: [Key: Entry] = [:]
    private var inFlight: Set<Key> = []
    private var clock: UInt64 = 0
    private let queue: DispatchQueue
    private let semaphore: DispatchSemaphore
    private var shuttingDown = false

    /// Tiles read since the pool was opened, and tiles a caller found resident.
    public private(set) var tileReads = 0
    public private(set) var tileHits = 0
    /// Underlying tile files opened through the pool's descriptor cache.
    public var fileOpens: Int { fileCache?.fileOpens ?? 0 }
    /// Whether the pool opens tile descriptors with `F_NOCACHE`.
    public var bypassesFileCache: Bool { fileCache?.bypassesFileCache ?? false }
    /// Descriptors on which `fcntl(F_NOCACHE, 1)` succeeded.
    var fileCacheBypassedDescriptors: Int { fileCache?.bypassedDescriptors ?? 0 }
    /// Descriptors currently cached by the pool.
    var openDescriptorCount: Int { fileCache?.cachedDescriptorCount ?? 0 }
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

    // MARK: Host buffer reuse

    /// Buffers spare after an eviction, by width, waiting for the next read.
    private var spareTileBuffers: [Int: [TileBuffer]] = [:]
    /// How many buffers ``spareTileBuffers`` holds, over every width, and
    /// their bytes. Kept beside it so the cap is checked without a walk.
    private var spareTileBufferCount = 0
    private var spareTileBufferBytes = 0
    /// Buffers the pool owns, in every state: resident, spare, being read, or
    /// lent to one call unpublished. Exact at every moment, shutdown included:
    /// ``shutdown()`` subtracts the resident and spare buffers it drops, and a
    /// read or call still holding a buffer subtracts its own when it hands the
    /// buffer back. A pool with nothing in flight after shutdown is at zero.
    public var liveTileBuffers: Int {
        condition.lock()
        defer { condition.unlock() }
        return liveTileBufferCount
    }
    private var liveTileBufferCount = 0
    /// Entry buffers a read had to allocate, and buffers it took from the
    /// free list instead. Their sum is ``tileReads`` plus failed reads.
    public private(set) var tileBufferAllocations = 0
    public private(set) var tileBufferReuses = 0

    /// The most spare entry buffers the pool keeps between reads, over every
    /// width. A buffer that would make one more is freed instead.
    ///
    /// The run states it, because each one is a whole entry of host memory
    /// that the memory plan has to price (`DeepSeekV41HostRetainedMemory`).
    /// Without a stated number it is one for each read that can be in flight,
    /// `queueDepth + 1`: that is the widest the pool already is while it reads,
    /// so it is the count at which no steady-state read allocates.
    public let spareTileBufferLimit: Int

    /// The widest copied-stack scratch the pool keeps between stacks. A stack
    /// wider than this is assembled in an allocation that is freed when the
    /// stack call returns. `Int.max` only for a pool built without a plan.
    public let stackScratchLimitBytes: Int

    /// The retained host buffer one copied stack is assembled in, and whether
    /// a `stack` call holds it. See ``withStackScratch(byteCount:_:)``.
    private var stackScratch: StackScratch?
    private var stackScratchLeased = false
    /// Copied stacks that had to allocate their host buffer, and stacks that
    /// reused the retained one.
    public private(set) var stackScratchAllocations = 0
    public private(set) var stackScratchReuses = 0

    /// The high-water mark of each retained pool, since the pool was opened.
    /// Each is checked against its cap whenever it moves.
    private var peakSpares = 0
    private var peakSpareBytes = 0
    private var peakStackScratch = 0
    private var peakOperandSpareBytes = 0

    /// Bytes the pool holds outside its stated slots between reads: spare
    /// entry buffers, the retained stack scratch and the spare gather-operand
    /// allocations.
    public var retainedHostBytes: Int {
        let retained = retainedHost
        return retained.spareEntryBytes + retained.stackScratchBytes
            + retained.operandSpareBytes
    }

    /// What the pool keeps between reads, pool by pool.
    public struct RetainedHost: Equatable, Sendable {
        public var spareEntryBuffers: Int
        public var spareEntryBytes: Int
        public var stackScratchBytes: Int
        public var operandSpareBuffers: Int
        public var operandSpareBytes: Int
    }

    /// What the pool keeps now.
    public var retainedHost: RetainedHost {
        condition.lock()
        defer { condition.unlock() }
        return RetainedHost(
            spareEntryBuffers: spareTileBufferCount,
            spareEntryBytes: spareTileBufferBytes,
            stackScratchBytes: stackScratch?.count ?? 0,
            operandSpareBuffers: spareOperandCount,
            operandSpareBytes: spareOperandBytes)
    }

    /// The most each retained pool has held at once, since the pool was
    /// opened. ``RetainedHost/operandSpareBuffers`` is not tracked and reads
    /// zero.
    public var peakRetainedHost: RetainedHost {
        condition.lock()
        defer { condition.unlock() }
        return RetainedHost(
            spareEntryBuffers: peakSpares, spareEntryBytes: peakSpareBytes,
            stackScratchBytes: peakStackScratch, operandSpareBuffers: 0,
            operandSpareBytes: peakOperandSpareBytes)
    }

    /// Fill every reused buffer with ``poisonByte`` before handing it out.
    /// Off in a run; the poison tests switch it on to show that no caller ever
    /// sees what the buffer held before.
    var poisonsReusedBuffers = false
    static let poisonByte: UInt8 = 0xA5

    public convenience init(
        slots: Int,
        queueDepth: Int,
        fileAccess: ModelFileAccess,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        spareTileBufferLimit: Int? = nil,
        stackScratchLimitBytes: Int = .max,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        maxOpenDescriptors: Int? = nil,
        bypassesFileCache: Bool = false
    ) throws {
        let cache = OpenTileFileCache(
            fileAccess: fileAccess, maxOpenDescriptors: maxOpenDescriptors,
            bypassesFileCache: bypassesFileCache)
        try self.init(
            slots: slots, queueDepth: queueDepth, verifiesTileDigests: verifiesTileDigests,
            readAccounting: readAccounting, phaseAccounting: phaseAccounting,
            spareTileBufferLimit: spareTileBufferLimit,
            stackScratchLimitBytes: stackScratchLimitBytes, readTimings: readTimings,
            fileCache: cache
        ) { request, wholeTile, destination in
            try DeepSeekV41ExpertTilePool.readFromContainer(
                fileCache: cache, request: request, wholeTile: wholeTile,
                destination: destination, timings: readTimings)
        }
    }

    /// The pool with its storage replaced, so the buffer logic can be held to
    /// a source of bytes a test controls.
    init(
        slots: Int,
        queueDepth: Int,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting? = nil,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        spareTileBufferLimit: Int? = nil,
        stackScratchLimitBytes: Int = .max,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        fileCache: OpenTileFileCache? = nil,
        read: @escaping Read
    ) throws {
        guard slots >= 1, queueDepth >= 1 else {
            throw DeepSeekV41Error.experts(
                "an expert tile pool needs at least one slot and one worker; got "
                    + "\(slots) and \(queueDepth)")
        }
        let spareLimit = spareTileBufferLimit ?? queueDepth + 1
        guard (0...(queueDepth + 1)).contains(spareLimit), stackScratchLimitBytes >= 0 else {
            throw DeepSeekV41Error.experts(
                "an expert tile pool keeps 0...\(queueDepth + 1) spare entries and a "
                    + "non-negative stack scratch; got \(spareLimit) and "
                    + "\(stackScratchLimitBytes) bytes")
        }
        self.spareTileBufferLimit = spareLimit
        self.stackScratchLimitBytes = stackScratchLimitBytes
        self.slots = slots
        self.read = read
        self.fileCache = fileCache
        self.verifiesTileDigests = verifiesTileDigests
        self.readConcurrency = queueDepth + 1
        self.readAccounting = readAccounting
        self.readTimings = readTimings
        self.phaseAccounting = phaseAccounting
        self.queue = DispatchQueue(
            label: "minirun.v41-expert-pool", qos: .userInitiated, attributes: .concurrent)
        self.semaphore = DispatchSemaphore(value: queueDepth)
    }

    /// The residency this pool reserves once it knows its stride.
    public var budgetBytes: UInt64 {
        UInt64(max(0, tileStrideBytes)).multipliedReportingOverflow(
            by: UInt64(slots)
        ).partialValue
    }

    /// Queue reads for tiles that are neither resident nor already in flight.
    ///
    /// Returns without waiting for any of them. Never queues more than the pool
    /// can hold: a read-ahead deeper than the residency would evict the tile the
    /// consumer is about to ask for, which is slower than not prefetching.
    public func prefetch(_ requests: [Request]) {
        condition.lock()
        guard !shuttingDown else {
            condition.unlock()
            return
        }
        var queued = [Request]()
        var budget = slots - 1
        for request in requests where budget > 0 {
            if resident[request.key] != nil || inFlight.contains(request.key) { continue }
            inFlight.insert(request.key)
            queued.append(request)
            budget -= 1
        }
        condition.unlock()

        if let readTimings {
            var tiles = Set<String>()
            for request in queued { tiles.insert("\(request.fileReference)#\(request.key.tile)") }
            let adjacent = queued.filter {
                tiles.contains("\($0.fileReference)#\($0.key.tile - 1)")
                    || tiles.contains("\($0.fileReference)#\($0.key.tile + 1)")
            }.count
            readTimings.recordBatch(requests: queued.count, adjacent: adjacent)
        }
        for request in queued {
            let submitted = readTimings == nil ? 0 : MonotonicClock.now()
            queue.async { [weak self] in
                guard let self else { return }
                self.semaphore.wait()
                defer { self.semaphore.signal() }
                self.readTimings?.recordQueueWait(nanoseconds: MonotonicClock.now() &- submitted)
                let buffer = try? self.readTile(request)
                self.condition.lock()
                self.inFlight.remove(request.key)
                if let buffer, !self.publish(request.key, buffer: buffer) {
                    self.recycle(buffer)
                }
                self.condition.broadcast()
                self.condition.unlock()
            }
        }
    }

    /// Run `body` with the tile's bytes, reading or waiting as needed.
    ///
    /// The tile is pinned for the duration, so a concurrent prefetch cannot
    /// evict what a gather is reading out of.
    public func withTile<R>(
        _ request: Request, _ body: (UnsafeRawBufferPointer) throws -> R
    ) throws -> R {
        let started = MonotonicClock.now()
        condition.lock()
        while inFlight.contains(request.key), resident[request.key] == nil {
            condition.wait()
        }
        if let entry = resident[request.key] {
            entry.readers += 1
            clock &+= 1
            entry.stamp = clock
            tileHits += 1
            phaseCounts[phase.rawValue].hits += 1
            condition.unlock()
            phaseAccounting?.recordExpertIOWait(
                nanoseconds: MonotonicClock.nanoseconds(MonotonicClock.seconds(since: started)))
            defer { release(request.key) }
            return try body(entry.buffer.bytes)
        }
        inFlight.insert(request.key)
        condition.unlock()

        let buffer: TileBuffer
        do {
            buffer = try readTile(request, demand: true)
        } catch {
            condition.lock()
            inFlight.remove(request.key)
            condition.broadcast()
            condition.unlock()
            throw error
        }
        condition.lock()
        inFlight.remove(request.key)
        let published = publish(request.key, buffer: buffer)
        if published { resident[request.key]?.readers += 1 }
        condition.broadcast()
        condition.unlock()
        phaseAccounting?.recordExpertIOWait(
            nanoseconds: MonotonicClock.nanoseconds(MonotonicClock.seconds(since: started)))
        defer {
            if published {
                release(request.key)
            } else {
                // `publish` refused to keep the tile (a pool of one whose single
                // slot is held). The bytes were this call's alone, and the body
                // has returned, so the buffer goes back now.
                condition.lock()
                recycle(buffer)
                condition.unlock()
            }
        }
        return try body(buffer.bytes)
    }

    /// One entry held for a reader that outlives a call: the native pass,
    /// whose GPU reads the entry after the call that asked for it returns.
    ///
    /// The same pin ``withTile(_:_:)`` holds for its body, held until
    /// ``release()``: the entry cannot be evicted, so its buffer cannot be
    /// recycled into another read, while the lease is live. A lease on an entry
    /// the pool could not publish owns its buffer and hands it back on release.
    /// The lease keeps the buffer itself alive, so a ``shutdown()`` while it is
    /// held frees the bytes only after it is released.
    final class Lease: @unchecked Sendable {
        let buffer: TileBuffer
        private let key: Key
        private let published: Bool
        private let pool: DeepSeekV41ExpertTilePool
        private let lock = NSLock()
        private var released = false

        fileprivate init(
            buffer: TileBuffer, key: Key, published: Bool, pool: DeepSeekV41ExpertTilePool
        ) {
            self.buffer = buffer
            self.key = key
            self.published = published
            self.pool = pool
        }

        var bytes: UnsafeRawBufferPointer { buffer.bytes }

        /// Idempotent, and callable from any thread.
        func release() {
            lock.lock()
            let first = !released
            released = true
            lock.unlock()
            guard first else { return }
            if published {
                pool.release(key)
            } else {
                pool.condition.lock()
                pool.recycle(buffer)
                pool.condition.unlock()
            }
        }

        deinit { release() }
    }

    /// Resident entries a reader holds now: zero between gathers.
    var pinnedEntryCount: Int {
        condition.lock()
        defer { condition.unlock() }
        return resident.values.filter { $0.readers > 0 }.count
    }

    /// The entry's lease if it is resident now, counted as the hit
    /// ``acquire(_:)`` would count; nil, with nothing read, waited for or
    /// counted, if it is not.
    func leaseIfResident(_ request: Request) -> Lease? {
        condition.lock()
        defer { condition.unlock() }
        guard let entry = resident[request.key] else { return nil }
        entry.readers += 1
        clock &+= 1
        entry.stamp = clock
        tileHits += 1
        phaseCounts[phase.rawValue].hits += 1
        return Lease(buffer: entry.buffer, key: request.key, published: true, pool: self)
    }

    /// ``withTile(_:_:)`` without the body: the entry's bytes, read or waited
    /// for as needed, pinned until the lease is released. Counts the same hit
    /// or read and charges the same wait.
    func acquire(_ request: Request) throws -> Lease {
        let started = MonotonicClock.now()
        condition.lock()
        while inFlight.contains(request.key), resident[request.key] == nil {
            condition.wait()
        }
        if let entry = resident[request.key] {
            entry.readers += 1
            clock &+= 1
            entry.stamp = clock
            tileHits += 1
            phaseCounts[phase.rawValue].hits += 1
            condition.unlock()
            phaseAccounting?.recordExpertIOWait(
                nanoseconds: MonotonicClock.nanoseconds(MonotonicClock.seconds(since: started)))
            return Lease(buffer: entry.buffer, key: request.key, published: true, pool: self)
        }
        inFlight.insert(request.key)
        condition.unlock()

        let buffer: TileBuffer
        do {
            buffer = try readTile(request, demand: true)
        } catch {
            condition.lock()
            inFlight.remove(request.key)
            condition.broadcast()
            condition.unlock()
            throw error
        }
        condition.lock()
        inFlight.remove(request.key)
        let published = publish(request.key, buffer: buffer)
        if published { resident[request.key]?.readers += 1 }
        condition.broadcast()
        condition.unlock()
        phaseAccounting?.recordExpertIOWait(
            nanoseconds: MonotonicClock.nanoseconds(MonotonicClock.seconds(since: started)))
        return Lease(buffer: buffer, key: request.key, published: published, pool: self)
    }

    /// Drop every resident tile and every retained host buffer. A pool that
    /// finished a run must not still hold its slots — the same rule V4's
    /// expert residency follows at teardown.
    ///
    /// The live count stays exact. The resident and spare buffers dropped here
    /// leave it now; a buffer a read or an unpublished call still holds leaves
    /// it when that read or call hands it back, which after shutdown always
    /// frees it. A resident entry a reader is inside is dropped from the pool
    /// here and freed when the reader's body returns.
    public func shutdown() {
        condition.lock()
        shuttingDown = true
        let dropped = resident.count + spareTileBufferCount
        precondition(
            liveTileBufferCount >= dropped,
            "the pool counted \(liveTileBufferCount) live entry buffers and holds \(dropped)")
        liveTileBufferCount -= dropped
        resident.removeAll(keepingCapacity: false)
        spareTileBuffers.removeAll(keepingCapacity: false)
        spareTileBufferCount = 0
        spareTileBufferBytes = 0
        stackScratch = nil
        spareOperandBuffers.removeAll(keepingCapacity: false)
        spareOperandCount = 0
        spareOperandBytes = 0
        condition.broadcast()
        condition.unlock()
        fileCache?.closeAll()
    }

    // MARK: - Copied-stack scratch

    /// One copied stack's host buffer, uninitialised: the `stack` call that
    /// holds it writes every byte it hands to MLX.
    final class StackScratch {
        let pointer: UnsafeMutableRawPointer
        let count: Int

        init(count: Int) {
            self.count = count
            self.pointer = UnsafeMutableRawPointer.allocate(
                byteCount: Swift.max(1, count), alignment: 16)
        }

        deinit { pointer.deallocate() }
    }

    /// Lend `body` a host buffer of at least `byteCount` bytes to assemble one
    /// copied stack in.
    ///
    /// ## The lifetime rule
    ///
    /// The buffer is lent for the duration of `body` and nothing else. `body`
    /// copies the experts' bytes into it and hands it to
    /// ``MXFP4Weights/init(packedBytes:scaleBytes:experts:outFeatures:inFeatures:)``,
    /// whose `MLXArray`s copy the bytes into MLX's own storage before the
    /// initializer returns (`mlx_array_new_data`, mlx 0.31.4). So when `body`
    /// returns, nothing — no array, no graph — refers to the buffer, and the
    /// next stack may overwrite it. The pointer never escapes `body`.
    ///
    /// One buffer is retained, so a pass allocates once rather than once per
    /// stack. A second `stack` call while the first holds it is given an
    /// allocation of its own and that one is not kept, so the lease is never
    /// shared and nothing blocks. Neither is a stack wider than
    /// ``stackScratchLimitBytes``, so the retained buffer never exceeds what
    /// the memory plan priced. `fresh` says whether `body`'s buffer was newly
    /// allocated, which the phase record counts.
    func withStackScratch<R>(
        byteCount: Int, _ body: (UnsafeMutableRawPointer, _ fresh: Bool) throws -> R
    ) rethrows -> R {
        condition.lock()
        let scratch: StackScratch
        let fresh: Bool
        let keeps: Bool
        if !stackScratchLeased, let retained = stackScratch, retained.count >= byteCount {
            scratch = retained
            fresh = false
            keeps = true
            stackScratchLeased = true
            stackScratchReuses += 1
        } else if !stackScratchLeased, byteCount <= stackScratchLimitBytes {
            // Too small or not yet allocated: replace it, so the retained
            // buffer is the widest stack the run has built.
            stackScratch = nil
            scratch = StackScratch(count: byteCount)
            fresh = true
            keeps = true
            stackScratchLeased = true
            stackScratchAllocations += 1
        } else {
            scratch = StackScratch(count: byteCount)
            fresh = true
            keeps = false
            stackScratchAllocations += 1
        }
        let poison = poisonsReusedBuffers && !fresh
        condition.unlock()
        if poison { _ = memset(scratch.pointer, Int32(Self.poisonByte), scratch.count) }
        defer {
            if keeps {
                condition.lock()
                stackScratchLeased = false
                if !shuttingDown {
                    precondition(
                        scratch.count <= stackScratchLimitBytes,
                        "the stack scratch kept \(scratch.count) bytes against a stated "
                            + "\(stackScratchLimitBytes)")
                    stackScratch = scratch
                    peakStackScratch = Swift.max(peakStackScratch, scratch.count)
                }
                condition.unlock()
            }
        }
        return try body(scratch.pointer, fresh)
    }

    // MARK: - Gather operand buffers

    /// Page-aligned allocations a gather operand adopted and MLX has since
    /// finalized, kept for the next operand of the same width.
    ///
    /// ## Why a free list and not a ring
    ///
    /// A fresh 37.6 MB allocation is `mmap`'d, so the `memcpy` that fills it
    /// faults in every one of its 2,304 pages — which is most of what filling
    /// it costs. Reusing the allocation pays that once.
    ///
    /// It is a *free list* and never a bounded ring, deliberately. MLX graphs
    /// are lazy and an operand lives until the graph that used it is evaluated,
    /// so the number alive at once is a property of where the run's evals fall
    /// and not of this pool. A ring would have to block when it ran out, which
    /// is the deadlock class ``PagedReadPlan`` exists to refuse for V4; this
    /// list simply allocates when it is empty. What it bounds is only how many
    /// allocations are *retained* after their arrays died — ``operandSpareCap``
    /// of them over every width, so the residency this adds is stated and
    /// small rather than the high-water mark of a lazy graph.
    private var spareOperandBuffers: [Int: [AlignedBuffer]] = [:]
    private var spareOperandCount = 0
    private var spareOperandBytes = 0

    /// Retained spare allocations, over every width together. Four is three
    /// projections of one token plus one, which is the concurrency a decode
    /// step actually reaches; a run whose graph holds more allocates them and
    /// hands them back.
    ///
    /// Over every width, not per width: an expert-major prefill stacks runs of
    /// one to `expertsPerToken` experts, each run length its own width, and a
    /// per-width cap would keep four of each, 526,516,224 B at the published
    /// geometry against the 150,405,120 B four of the widest cost.
    public static let operandSpareCap = 4

    /// Gather-operand buffers freshly allocated vs reused from the free list.
    public private(set) var operandBufferAllocations = 0
    public private(set) var operandBufferReuses = 0

    /// An allocation of `count` page-aligned bytes, reused when one is spare.
    func takeOperandBuffer(count: Int) throws -> AlignedBuffer {
        condition.lock()
        if var spares = spareOperandBuffers[count], let buffer = spares.popLast() {
            if spares.isEmpty {
                spareOperandBuffers.removeValue(forKey: count)
            } else {
                spareOperandBuffers[count] = spares
            }
            spareOperandCount -= 1
            spareOperandBytes -= buffer.count
            operandBufferReuses += 1
            let poison = poisonsReusedBuffers
            condition.unlock()
            if poison { _ = memset(buffer.pointer, Int32(Self.poisonByte), buffer.count) }
            return buffer
        }
        operandBufferAllocations += 1
        condition.unlock()
        return try AlignedBuffer(count: count)
    }

    /// An allocation of at least `count` page-aligned bytes, reusing an exact
    /// match first or otherwise the smallest spare within `count ... 2 * count`.
    /// Lets verify passes whose union width varies per layer reuse pre-faulted
    /// buffers without growing the retained cap.
    func takeOperandBuffer(atLeast count: Int) throws -> AlignedBuffer {
        condition.lock()
        var chosenKey: Int?
        if let spares = spareOperandBuffers[count], !spares.isEmpty {
            chosenKey = count
        } else {
            let maxReusable = count.multipliedReportingOverflow(by: 2).overflow ? Int.max : count * 2
            var best: Int?
            for (key, spares) in spareOperandBuffers where !spares.isEmpty && key >= count && key <= maxReusable {
                if best == nil || key < best! { best = key }
            }
            chosenKey = best
        }
        if let key = chosenKey, var spares = spareOperandBuffers[key], let buffer = spares.popLast() {
            if spares.isEmpty {
                spareOperandBuffers.removeValue(forKey: key)
            } else {
                spareOperandBuffers[key] = spares
            }
            spareOperandCount -= 1
            spareOperandBytes -= buffer.count
            operandBufferReuses += 1
            let poison = poisonsReusedBuffers
            condition.unlock()
            if poison { _ = memset(buffer.pointer, Int32(Self.poisonByte), buffer.count) }
            return buffer
        }
        operandBufferAllocations += 1
        condition.unlock()
        return try AlignedBuffer(count: count)
    }

    /// Hand one back. Called from an MLX finalizer, which may be any thread.
    func returnOperandBuffer(_ buffer: AlignedBuffer) {
        condition.lock()
        defer { condition.unlock() }
        guard !shuttingDown, spareOperandCount < Self.operandSpareCap else { return }
        spareOperandBuffers[buffer.count, default: []].append(buffer)
        spareOperandCount += 1
        spareOperandBytes += buffer.count
        precondition(
            spareOperandCount <= Self.operandSpareCap,
            "the pool kept \(spareOperandCount) gather operands against a cap of "
                + "\(Self.operandSpareCap)")
        peakOperandSpareBytes = Swift.max(peakOperandSpareBytes, spareOperandBytes)
    }

    // MARK: - Internals

    private func release(_ key: Key) {
        condition.lock()
        if let entry = resident[key] { entry.readers = max(0, entry.readers - 1) }
        condition.broadcast()
        condition.unlock()
    }

    /// Make `buffer` the entry for `key`, evicting the least recently used
    /// unread entry if the pool is full. Returns false, and keeps nothing, when
    /// the key is already resident, every slot is being read, or the pool has
    /// shut down; the caller still owns `buffer` then. Called with the lock
    /// held.
    private func publish(_ key: Key, buffer: TileBuffer) -> Bool {
        precondition(buffer.state == .reading, "a tile buffer was published twice")
        if tileStrideBytes == 0 { tileStrideBytes = buffer.count }
        guard !shuttingDown, resident[key] == nil else { return false }
        while resident.count >= slots {
            guard let victim = resident
                .filter({ $0.value.readers == 0 })
                .min(by: { $0.value.stamp < $1.value.stamp })?.key
            else { return false }
            if let evicted = resident.removeValue(forKey: victim) {
                precondition(evicted.readers == 0, "evicted a tile a gather is reading")
                precondition(evicted.buffer.state == .resident)
                recycle(evicted.buffer)
            }
        }
        clock &+= 1
        buffer.state = .resident
        resident[key] = Entry(buffer: buffer, stamp: clock)
        return true
    }

    /// A buffer nobody reads any more: onto the free list while it holds fewer
    /// than ``spareTileBufferLimit``, and freed otherwise. Called with the lock
    /// held.
    private func recycle(_ buffer: TileBuffer) {
        precondition(buffer.state != .spare, "a tile buffer was recycled twice")
        buffer.state = .spare
        guard !shuttingDown, spareTileBufferCount < spareTileBufferLimit else {
            precondition(liveTileBufferCount >= 1, "the pool freed a buffer it did not count")
            liveTileBufferCount -= 1
            return
        }
        spareTileBuffers[buffer.count, default: []].append(buffer)
        spareTileBufferCount += 1
        spareTileBufferBytes += buffer.count
        precondition(
            spareTileBufferCount <= spareTileBufferLimit,
            "the pool kept \(spareTileBufferCount) spare entries against a stated "
                + "\(spareTileBufferLimit)")
        peakSpares = Swift.max(peakSpares, spareTileBufferCount)
        peakSpareBytes = Swift.max(peakSpareBytes, spareTileBufferBytes)
    }

    /// A buffer for one read: a spare of the right width if there is one, a
    /// new uninitialised allocation if not.
    private func takeTileBuffer(count: Int) -> TileBuffer {
        condition.lock()
        if var spares = spareTileBuffers[count], let buffer = spares.popLast() {
            spareTileBuffers[count] = spares
            spareTileBufferCount -= 1
            spareTileBufferBytes -= buffer.count
            precondition(buffer.state == .spare, "a spare tile buffer was in use")
            buffer.state = .reading
            tileBufferReuses += 1
            let poison = poisonsReusedBuffers
            condition.unlock()
            if poison { _ = memset(buffer.pointer, Int32(Self.poisonByte), buffer.count) }
            return buffer
        }
        tileBufferAllocations += 1
        liveTileBufferCount += 1
        condition.unlock()
        return TileBuffer(count: count)
    }

    /// The bytes one entry holds: a whole pair tile when this pool verifies
    /// digests, and one expert's packed run followed by its scale run when it
    /// does not. The buffer is the read's until the caller publishes or
    /// recycles it.
    private func readTile(_ request: Request, demand: Bool = false) throws -> TileBuffer {
        let length = request.byteCount(wholeTile: verifiesTileDigests)
        let buffer = takeTileBuffer(count: length)
        readTimings?.beginRead()
        defer { readTimings?.endRead(bytes: length, demand: demand) }
        do {
            try read(
                request, verifiesTileDigests,
                UnsafeMutableRawBufferPointer(start: buffer.pointer, count: length))
        } catch {
            condition.lock()
            recycle(buffer)
            condition.unlock()
            throw error
        }
        condition.lock()
        tileReads += 1
        phaseCounts[phase.rawValue].reads += 1
        condition.unlock()
        readAccounting?.recordExpert(UInt64(length), didOverflow: false)
        return buffer
    }

    /// Cached open tile files (descriptor + parsed container layout), bounded
    /// below `RLIMIT_NOFILE` with ref-counted descriptors so eviction or
    /// `shutdown()` never closes a descriptor while an in-flight `pread` uses it.
    final class OpenTileFileCache: @unchecked Sendable {
        final class OpenFile {
            let descriptor: Int32
            let layout: QuantizedTileContainer.Layout

            init(descriptor: Int32, layout: QuantizedTileContainer.Layout) {
                self.descriptor = descriptor
                self.layout = layout
            }

            deinit { Darwin.close(descriptor) }
        }

        private let fileAccess: ModelFileAccess
        private let maxOpenDescriptors: Int
        let bypassesFileCache: Bool
        private let lock = NSLock()
        private var entries: [String: (file: OpenFile, stamp: UInt64)] = [:]
        private var clock: UInt64 = 0
        private var closed = false
        private var openCount = 0
        private var bypassedCount = 0

        init(
            fileAccess: ModelFileAccess, maxOpenDescriptors: Int? = nil,
            bypassesFileCache: Bool = false
        ) {
            self.fileAccess = fileAccess
            self.bypassesFileCache = bypassesFileCache
            if let maxOpenDescriptors {
                self.maxOpenDescriptors = Swift.max(1, maxOpenDescriptors)
            } else {
                var limit = rlimit()
                if getrlimit(RLIMIT_NOFILE, &limit) == 0, limit.rlim_cur < rlim_t(Int64.max) {
                    let soft = Int(clamping: limit.rlim_cur)
                    self.maxOpenDescriptors = Swift.max(16, Swift.min(256, soft - 64))
                } else {
                    self.maxOpenDescriptors = 256
                }
            }
        }

        deinit { closeAll() }

        func file(for reference: String) throws -> OpenFile {
            lock.lock()
            if !closed, let existing = entries[reference] {
                clock &+= 1
                entries[reference] = (existing.file, clock)
                lock.unlock()
                return existing.file
            }
            lock.unlock()

            let fd = try fileAccess.open(reference)
            var didBypass = false
            if bypassesFileCache {
                if fcntl(fd, F_NOCACHE, 1) == -1 {
                    let code = errno
                    if code != ENOTSUP && code != EINVAL {
                        Darwin.close(fd)
                        throw StorageCoreError.posix(
                            operation: "fcntl(F_NOCACHE)", path: reference, code: code)
                    }
                } else {
                    didBypass = true
                }
            }
            let layout: QuantizedTileContainer.Layout
            do {
                layout = try QuantizedTileContainer.open(fileDescriptor: fd, path: reference)
            } catch {
                Darwin.close(fd)
                throw error
            }
            let opened = OpenFile(descriptor: fd, layout: layout)

            lock.lock()
            openCount += 1
            if didBypass { bypassedCount += 1 }
            if closed {
                lock.unlock()
                return opened
            }
            if let existing = entries[reference] {
                clock &+= 1
                entries[reference] = (existing.file, clock)
                lock.unlock()
                return existing.file
            }
            var evicted = [OpenFile]()
            while entries.count >= maxOpenDescriptors {
                guard let victim = entries.min(by: { $0.value.stamp < $1.value.stamp })?.key else {
                    break
                }
                if let removed = entries.removeValue(forKey: victim) {
                    evicted.append(removed.file)
                }
            }
            clock &+= 1
            entries[reference] = (opened, clock)
            lock.unlock()
            _ = evicted
            return opened
        }

        var cachedDescriptorCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return entries.count
        }

        var fileOpens: Int {
            lock.lock()
            defer { lock.unlock() }
            return openCount
        }

        var bypassedDescriptors: Int {
            lock.lock()
            defer { lock.unlock() }
            return bypassedCount
        }

        func closeAll() {
            lock.lock()
            closed = true
            let dropped = entries
            entries.removeAll(keepingCapacity: false)
            lock.unlock()
            _ = dropped
        }
    }

    /// The pool's own read using cached descriptors and parsed container layouts:
    /// avoids `open`, header `pread`, digest-table parse, and `close` on every
    /// tile read.
    static func readFromContainer(
        fileCache: OpenTileFileCache, request: Request, wholeTile: Bool,
        destination: UnsafeMutableRawBufferPointer,
        timings: DeepSeekV41ExpertReadTimings? = nil
    ) throws {
        guard let base = destination.baseAddress,
            destination.count == request.byteCount(wholeTile: wholeTile)
        else {
            throw DeepSeekV41Error.experts(
                "expert pool: a read of \(request.byteCount(wholeTile: wholeTile)) bytes was "
                    + "given a \(destination.count)-byte buffer")
        }
        let opened = timings == nil ? 0 : MonotonicClock.now()
        let openFile = try fileCache.file(for: request.fileReference)
        try readFromOpenFile(
            descriptor: openFile.descriptor, layout: openFile.layout, request: request,
            wholeTile: wholeTile, destination: destination, base: base, opened: opened,
            timings: timings)
    }

    /// The pool's own read: the pair tile, digest-checked, or the half's two
    /// byte runs, straight into `destination` with `pread`.
    static func readFromContainer(
        fileAccess: ModelFileAccess, request: Request, wholeTile: Bool,
        destination: UnsafeMutableRawBufferPointer,
        timings: DeepSeekV41ExpertReadTimings? = nil
    ) throws {
        guard let base = destination.baseAddress,
            destination.count == request.byteCount(wholeTile: wholeTile)
        else {
            throw DeepSeekV41Error.experts(
                "expert pool: a read of \(request.byteCount(wholeTile: wholeTile)) bytes was "
                    + "given a \(destination.count)-byte buffer")
        }
        let opened = timings == nil ? 0 : MonotonicClock.now()
        try fileAccess.withDescriptor(request.fileReference) { descriptor in
            let layout = try QuantizedTileContainer.open(
                fileDescriptor: descriptor, path: request.fileReference)
            try readFromOpenFile(
                descriptor: descriptor, layout: layout, request: request, wholeTile: wholeTile,
                destination: destination, base: base, opened: opened, timings: timings)
        }
    }

    private static func readFromOpenFile(
        descriptor: Int32, layout: QuantizedTileContainer.Layout, request: Request,
        wholeTile: Bool, destination: UnsafeMutableRawBufferPointer,
        base: UnsafeMutableRawPointer, opened: UInt64,
        timings: DeepSeekV41ExpertReadTimings?
    ) throws {
        guard layout.tileStride == request.tileStride else {
            throw DeepSeekV41Error.experts(
                "\(request.fileReference) no longer describes the tiles the manifest "
                    + "was reconciled against")
        }
        let headerRead = timings == nil ? 0 : MonotonicClock.now()
        if wholeTile {
            try Self.readExactly(
                descriptor: descriptor, reference: request.fileReference,
                offset: request.tileOffset, length: request.tileStride,
                destination: base)
            let tileRead = timings == nil ? 0 : MonotonicClock.now()
            try TileDigestCheck.verify(
                UnsafeRawBufferPointer(destination), layout: layout, tile: request.key.tile)
            if let timings {
                timings.recordPhases(
                    header: headerRead &- opened, pread: tileRead &- headerRead,
                    digest: MonotonicClock.now() &- tileRead)
            }
        } else {
            if request.packedOffsetInTile + request.packedBytes == request.scaleOffsetInTile {
                try Self.readExactly(
                    descriptor: descriptor, reference: request.fileReference,
                    offset: request.tileOffset + UInt64(request.packedOffsetInTile),
                    length: request.packedBytes + request.scaleBytes,
                    destination: base)
            } else {
                try Self.readExactly(
                    descriptor: descriptor, reference: request.fileReference,
                    offset: request.tileOffset + UInt64(request.packedOffsetInTile),
                    length: request.packedBytes, destination: base)
                try Self.readExactly(
                    descriptor: descriptor, reference: request.fileReference,
                    offset: request.tileOffset + UInt64(request.scaleOffsetInTile),
                    length: request.scaleBytes,
                    destination: base + request.packedBytes)
            }
            if let timings {
                timings.recordPhases(
                    header: headerRead &- opened, pread: MonotonicClock.now() &- headerRead,
                    digest: 0)
            }
        }
    }

    static func readExactly(
        descriptor: Int32, reference: String, offset: UInt64, length: Int,
        destination: UnsafeMutableRawPointer
    ) throws {
        guard length > 0, let start = off_t(exactly: offset) else {
            throw DeepSeekV41Error.experts(
                "\(reference) has an unrepresentable expert tile range")
        }
        var completed = 0
        while completed < length {
            let result = pread(
                descriptor, destination + completed, length - completed,
                start + off_t(completed))
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(
                    operation: "pread", path: reference, code: errno)
            }
            guard result > 0 else {
                throw StorageCoreError.shortTransfer(
                    operation: "pread", path: reference,
                    offset: offset + UInt64(completed),
                    expected: length - completed, actual: 0)
            }
            completed += result
        }
    }
}

/// One block's routed experts, served out of a shared pool.
///
/// The pool is the run's; this is the per-block view of it, which is what
/// ``DeepSeekV41MoE`` is handed. Every read goes through the pool, so a tile a
/// previous block or a previous token already brought in is not read again, and
/// the residency stays the pool's stated slots rather than the union of forty
/// blocks' working sets.
public final class DeepSeekV41PooledExpertSource: DeepSeekV41RoutedExpertSource {
    private let unitID: String
    private let placement: (Int, DeepSeekV41ExpertProjection) throws -> DeepSeekV41ExpertPlacement
    /// Which pair tile and half hold an expert: the unit's `expert_order`.
    private let pairOf: (Int) throws -> (tile: Int, half: Int)
    private let pool: DeepSeekV41ExpertTilePool
    private let adoptsOperands: Bool
    /// Called before each gather operand is allocated.
    ///
    /// The seam a memory budget needs and did not have. A V4.1 prefill's widest
    /// allocation is this one, it happens three times a token inside a block,
    /// and the runner's own footprint sampler runs at block *boundaries* — that
    /// is, after `withBlock`'s `autoreleasepool` and reclaim have already
    /// returned everything the block was holding. So the sampler saw the
    /// narrowest moment of every block and never the widest, and a run could
    /// grow past its declared ceiling and be killed by the OS without a single
    /// sample above the budget. Checking here is what makes the refusal fire
    /// inside a prefill; the most a run can add between two checks is one
    /// operand.
    private let operandGuard: (() throws -> Void)?

    public convenience init(
        artifact: DeepSeekV41BlockArtifact, pool: DeepSeekV41ExpertTilePool,
        adoptsOperands: Bool = true,
        operandGuard: (() throws -> Void)? = nil
    ) {
        self.init(
            unitID: artifact.unitID, pool: pool, adoptsOperands: adoptsOperands,
            operandGuard: operandGuard,
            placement: { try artifact.expert($0, projection: $1) },
            pairOf: { try artifact.expert($0) })
    }

    /// Over any placement function, so the pool can be held to the whole-model
    /// fixture, whose experts are not in a container. The pair an expert sits
    /// in is its `.gate` placement's, as ``DeepSeekV41SlabExpertSource`` takes
    /// it.
    convenience init(
        unitID: String, pool: DeepSeekV41ExpertTilePool,
        adoptsOperands: Bool = false,
        placement: @escaping (Int, DeepSeekV41ExpertProjection) throws
            -> DeepSeekV41ExpertPlacement
    ) {
        self.init(
            unitID: unitID, pool: pool, adoptsOperands: adoptsOperands, operandGuard: nil,
            placement: placement,
            pairOf: { expert in
                let placed = try placement(expert, .gate)
                return (placed.tile, placed.half)
            })
    }

    private init(
        unitID: String, pool: DeepSeekV41ExpertTilePool, adoptsOperands: Bool,
        operandGuard: (() throws -> Void)?,
        placement: @escaping (Int, DeepSeekV41ExpertProjection) throws
            -> DeepSeekV41ExpertPlacement,
        pairOf: @escaping (Int) throws -> (tile: Int, half: Int)
    ) {
        self.unitID = unitID
        self.pool = pool
        self.adoptsOperands = adoptsOperands
        self.operandGuard = operandGuard
        self.placement = placement
        self.pairOf = pairOf
    }

    /// The projections this source serves, and so the ones ``prefetch(_:)``
    /// queues. All three unless a ``DeepSeekV41SplitExpertSource`` holds some
    /// of them elsewhere, where reading them here would spend pool slots and
    /// bytes on experts nobody will gather from this pool.
    public var prefetchProjections: [DeepSeekV41ExpertProjection] =
        DeepSeekV41ExpertProjection.allCases

    public func prefetch(_ experts: [Int]) throws {
        var requests = [DeepSeekV41ExpertTilePool.Request]()
        // All three projections, because all three read the same experts and a
        // block asks for every one of them before it finishes.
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

    /// One expert's residency request, keyed the way this pool holds it: by the
    /// pair tile when it holds pairs, and by the half when it holds halves.
    private func request(
        _ expert: Int, projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41ExpertTilePool.Request {
        let placed = try placement(expert, projection)
        return .init(
            key: .init(
                unit: unitID, projection: projection, tile: placed.tile,
                half: pool.holdsWholeTiles ? nil : placed.half),
            placement: placed)
    }

    /// File order, from the unit's own `expert_order`, and one routed-set
    /// record per token.
    ///
    /// The record is taken here because an expert-major pass never stacks a
    /// token's own set: its stacks are runs of the block's union, and counting
    /// a run of adjacent halves as a routing decision would report pairs the
    /// file put together as collisions the router chose. Recorded per token
    /// here, the collision rate is the same number whichever schedule a pass
    /// took.
    public func expertMajorRuns(routedSets: [[Int]], width: Int) throws -> [[Int]] {
        if let accounting = pool.phaseAccounting {
            for routedSet in routedSets {
                var members = [Int: Int]()
                for expert in routedSet {
                    let tile = try pairOf(expert).tile
                    members[tile, default: 0] += 1
                }
                accounting.recordExpertRoutedSet(
                    collisions: members.values.filter { $0 > 1 }.count)
            }
        }
        return try DeepSeekV41ExpertStaging.expertMajorRuns(
            experts: routedSets.flatMap { $0 }, width: width
        ) { try self.pairOf($0) }
    }

    public func stack(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> MXFP4Weights {
        try stack(experts, projection: projection, isRoutedSet: true)
    }

    public func stackRun(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> MXFP4Weights {
        try stack(experts, projection: projection, isRoutedSet: false)
    }

    private func stack(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection, isRoutedSet: Bool
    ) throws -> MXFP4Weights {
        guard !experts.isEmpty else {
            throw DeepSeekV41Error.experts("expert source: asked for no experts")
        }
        try operandGuard?()
        let placements = try experts.map { try self.placement($0, projection) }
        let first = placements[0]
        guard placements.allSatisfy({
            $0.fileReference == first.fileReference && $0.rows == first.rows
                && $0.columns == first.columns && $0.packedBytes == first.packedBytes
                && $0.scaleBytes == first.scaleBytes && $0.tileStride == first.tileStride
        }) else {
            throw DeepSeekV41Error.experts(
                "expert source: one projection's experts do not share a container geometry")
        }

        // The collision rate, measured rather than drawn from a urn. One
        // record per token per block: `stack` is called with one token's own
        // routed set, and `.gate` is picked so the three projections of the
        // same set count once. Phase 3's eighth open item. A run of an
        // expert-major pass is not a routed set; its tokens were recorded by
        // ``expertMajorRuns(routedSets:width:)``.
        let accounting = pool.phaseAccounting
        if isRoutedSet, projection == .gate, let accounting {
            var members = [Int: Int]()
            for placement in placements { members[placement.tile, default: 0] += 1 }
            accounting.recordExpertRoutedSet(
                collisions: members.values.filter { $0 > 1 }.count)
        }

        // Ascending by tile, so the reads walk the file forward whatever order
        // the router named the experts in. A pair a token drew both halves of
        // is one entry when the pool holds pairs and two when it holds halves;
        // either way the pool decides, and this loop only asks.
        let order = placements.indices.sorted(by: {
            (placements[$0].tile, placements[$0].half)
                < (placements[$1].tile, placements[$1].half)
        })
        // Every nanosecond of the fill, charged once. A bracket per half would
        // be seven events for one operand and would say nothing the operand
        // count does not already say.
        var copyNanoseconds: UInt64 = 0

        if adoptsOperands {
            let layout = try StackLayout(experts: experts.count, placement: first)
            let buffer = try pool.takeOperandBuffer(count: layout.totalBytes)
            let base = buffer.pointer
            for slot in order {
                let placement = placements[slot]
                let whole = pool.holdsWholeTiles
                try pool.withTile(try request(experts[slot], projection: projection)) { bytes in
                    let start = MonotonicClock.now()
                    defer { copyNanoseconds &+= MonotonicClock.now() &- start }
                    let packedStart = whole ? placement.packedOffsetInTile : 0
                    let scaleStart = whole ? placement.scaleOffsetInTile : placement.packedBytes
                    guard let source = bytes.baseAddress else { return }
                    (base + slot * layout.packedStride).copyMemory(
                        from: source + packedStart, byteCount: placement.packedBytes)
                    (base + layout.scaleOffset + slot * layout.scaleStride).copyMemory(
                        from: source + scaleStart, byteCount: placement.scaleBytes)
                }
            }
            accounting?.recordExpertStackCopy(nanoseconds: copyNanoseconds)

            let buildStart = MonotonicClock.now()
            defer {
                accounting?.recordExpertOperandBuild(
                    nanoseconds: MonotonicClock.now() &- buildStart, adopted: true)
            }
            // Two arrays, one allocation, and the allocation lives exactly as
            // long as the two of them: MLX calls each finalizer exactly once
            // (ADR 0002), and the second call is what frees the buffer. This is
            // V4's `transferMode: .adopt` in the shape a *stack* can take —
            // see ``StackLayout`` for why a pool entry cannot be adopted
            // directly.
            let holder = AdoptedStack(buffer: buffer, holds: 2, pool: pool)
            return try MXFP4Weights.adopting(
                packedPointer: base,
                scalesPointer: base + layout.scaleOffset,
                experts: experts.count == 1 ? nil : experts.count,
                outFeatures: first.rows, inFeatures: first.columns,
                packedFinalizer: { holder.release() },
                scalesFinalizer: { holder.release() })
        }

        // One host buffer for the whole stack, packed runs first and scale
        // runs after them, lent by the pool for this call only (see
        // ``DeepSeekV41ExpertTilePool/withStackScratch(byteCount:_:)`` for the
        // lifetime rule). It is not zero-filled: the loop below writes every
        // byte of both regions, because each of the `experts.count` slots
        // writes exactly one packed run and one scale run of the shared width.
        let packedTotal = experts.count * first.packedBytes
        let scaleTotal = experts.count * first.scaleBytes
        let allocationStart = MonotonicClock.now()
        return try pool.withStackScratch(byteCount: packedTotal + scaleTotal) {
            (base: UnsafeMutableRawPointer, fresh: Bool) throws -> MXFP4Weights in
            accounting?.recordExpertStackAllocation(
                nanoseconds: MonotonicClock.now() &- allocationStart, fresh: fresh)
            let scaleBase = base + packedTotal
            for slot in order {
                let placement = placements[slot]
                let whole = pool.holdsWholeTiles
                try pool.withTile(try request(experts[slot], projection: projection)) { bytes in
                    // Inside the body, so the wait for the tile — which the
                    // pool charges to `expertIOWaitSeconds` before it calls
                    // this — is not in the copy's own bracket.
                    let copyStart = MonotonicClock.now()
                    defer { copyNanoseconds &+= MonotonicClock.now() &- copyStart }
                    let packedStart = whole ? placement.packedOffsetInTile : 0
                    let scaleStart = whole ? placement.scaleOffsetInTile : placement.packedBytes
                    // Checked once per expert rather than per byte: the two
                    // runs must lie inside the entry the pool handed over.
                    guard let source = bytes.baseAddress,
                        packedStart >= 0, scaleStart >= 0,
                        packedStart + placement.packedBytes <= bytes.count,
                        scaleStart + placement.scaleBytes <= bytes.count
                    else {
                        throw DeepSeekV41Error.experts(
                            "expert source: expert \(experts[slot]) does not lie inside its "
                                + "\(bytes.count)-byte pool entry")
                    }
                    (base + slot * first.packedBytes).copyMemory(
                        from: source + packedStart, byteCount: first.packedBytes)
                    (scaleBase + slot * first.scaleBytes).copyMemory(
                        from: source + scaleStart, byteCount: first.scaleBytes)
                }
            }
            accounting?.recordExpertStackCopy(nanoseconds: copyNanoseconds)

            let buildStart = MonotonicClock.now()
            defer {
                accounting?.recordExpertOperandBuild(
                    nanoseconds: MonotonicClock.now() &- buildStart, adopted: false)
            }
            // MLX copies both regions into its own storage before this
            // returns, which is what lets the pool lend the buffer again.
            return try MXFP4Weights(
                packedBytes: UnsafeRawBufferPointer(start: base, count: packedTotal),
                scaleBytes: UnsafeRawBufferPointer(start: scaleBase, count: scaleTotal),
                experts: experts.count == 1 ? nil : experts.count,
                outFeatures: first.rows, inFeatures: first.columns)
        }
    }

    /// Where one gather operand's two regions sit inside one page-aligned
    /// allocation.
    ///
    /// ## Why a pool entry cannot be adopted directly
    ///
    /// V4 adopts a pool slot because a V4 gather's operand *is* one slot: one
    /// tile, one matrix. A V4.1 gather's operand is a **stack** — `gather_qmm`
    /// indexes experts along a leading axis, so `packed` must be one array of
    /// `[experts, rows, cols / 8]` and the six experts must be contiguous in
    /// it. The six halves a token routes to live in six independent pool
    /// entries that the router chose at this token and nothing can make
    /// adjacent. So the half's own two byte runs, which *are* contiguous inside
    /// the entry, still cannot be the array MLX multiplies.
    ///
    /// The cheapest correct shape is therefore one adopted allocation per
    /// stack, filled by six `memcpy`s out of the entries. Against the copying
    /// path that removes three of the four passes over the bytes — the Swift
    /// array's zero-fill, its bounds-checked fill, and MLX's own copy into
    /// array storage — and leaves one.
    ///
    /// Both regions start on a page boundary because MLX wraps an adopted
    /// pointer for the Metal backend, which requires page alignment
    /// (``AffineWeights/adopting(...)`` states the same requirement for the
    /// tile container's three sub-regions).
    struct StackLayout {
        let packedStride: Int
        let scaleStride: Int
        let scaleOffset: Int
        let totalBytes: Int

        init(experts: Int, placement: DeepSeekV41ExpertPlacement) throws {
            guard experts >= 1, placement.packedBytes > 0, placement.scaleBytes > 0 else {
                throw DeepSeekV41Error.experts(
                    "expert source: a gather operand needs at least one expert with "
                        + "a non-empty packed and scale run")
            }
            packedStride = placement.packedBytes
            scaleStride = placement.scaleBytes
            let page = AlignedBuffer.pageSize
            func roundUp(_ value: Int) -> Int { (value + page - 1) / page * page }
            scaleOffset = roundUp(experts * packedStride)
            totalBytes = scaleOffset + roundUp(experts * scaleStride)
        }
    }

    /// One allocation, two `MLXArray`s, freed when both finalizers have fired.
    ///
    /// The counter is V4's `SlotLease` retain/release in miniature and exists
    /// for the same reason (ADR 0016's lifetime rule): a finalizer can run on a
    /// Metal completion thread after `eval` returns, the two can run in either
    /// order, and the buffer must outlive both.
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
            // Outside the lock: the pool takes its own, and a finalizer can be
            // on a Metal completion thread that must not wait on this one.
            if let spare { pool?.returnOperandBuffer(spare) }
        }
    }
}

// MARK: - Read in place by the native pass

extension DeepSeekV41PooledExpertSource: DeepSeekV41NativeExpertSource {
    /// One slot stays free for the read the next pin waits on.
    var nativePinCapacity: Int { pool.slots - 1 }

    func nativeLayout(
        _ expert: Int, projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41NativeExpertLayout {
        let placed = try placement(expert, projection)
        return DeepSeekV41NativeExpertLayout(
            rows: placed.rows, columns: placed.columns, packedBytes: placed.packedBytes,
            scaleBytes: placed.scaleBytes)
    }

    func nativeTake(
        _ entries: [DeepSeekV41NativeEntry], waiting: Bool, wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?] {
        var taken = [DeepSeekV41NativeExpertBytes?]()
        taken.reserveCapacity(entries.count)
        do {
            for entry in entries {
                let placed = try placement(entry.expert, entry.projection)
                let request = try request(entry.expert, projection: entry.projection)
                let lease: DeepSeekV41ExpertTilePool.Lease?
                if waiting {
                    lease = try pool.acquire(request)
                } else {
                    lease = pool.leaseIfResident(request)
                }
                guard let lease else {
                    taken.append(nil)
                    continue
                }
                taken.append(try bytes(lease, placed: placed, wrap: wrap))
            }
        } catch {
            for bytes in taken { bytes?.release() }
            throw error
        }
        return taken
    }

    /// An entry is the whole pair tile, or this expert's packed run followed
    /// by its scale run: the same offsets the copying stack uses.
    private func bytes(
        _ lease: DeepSeekV41ExpertTilePool.Lease, placed: DeepSeekV41ExpertPlacement,
        wrap: DeepSeekV41NativeWrap
    ) throws -> DeepSeekV41NativeExpertBytes {
        let whole = pool.holdsWholeTiles
        let packedOffset = whole ? placed.packedOffsetInTile : 0
        let scaleOffset = whole ? placed.scaleOffsetInTile : placed.packedBytes
        let entry = lease.buffer
        guard packedOffset >= 0, scaleOffset >= 0,
            packedOffset + placed.packedBytes <= entry.count,
            scaleOffset + placed.scaleBytes <= entry.count
        else {
            lease.release()
            throw DeepSeekV41Error.experts(
                "expert source: expert \(placed.expert) does not lie inside its "
                    + "\(entry.count)-byte pool entry")
        }
        // Wrapped once for the buffer's life: a recycled buffer keeps its
        // wrapper, and every read writes the same bytes the wrapper maps.
        if entry.nativeWrapper == nil,
            let wrapped = wrap(UnsafeRawPointer(entry.pointer), entry.count)
        {
            entry.nativeWrapper = wrapped.buffer
            entry.nativeWrapperOffset = wrapped.offset
        }
        guard let buffer = entry.nativeWrapper as? MTLBuffer else {
            lease.release()
            throw NativeMetalRuntimeError.wrap(
                "a \(entry.count)-byte expert pool entry could not be mapped for Metal")
        }
        let base = entry.nativeWrapperOffset
        return DeepSeekV41NativeExpertBytes(
            packed: buffer, packedOffset: base + packedOffset, scales: buffer,
            scaleOffset: base + scaleOffset, release: { lease.release() })
    }

    func willServeNatively(_ experts: [Int], recordsRoutedSet: Bool) throws {
        try operandGuard?()
        // The record the `.gate` stack of a routed set makes on the MLX path.
        guard recordsRoutedSet, let accounting = pool.phaseAccounting else { return }
        var members = [Int: Int]()
        for expert in experts { members[try placement(expert, .gate).tile, default: 0] += 1 }
        accounting.recordExpertRoutedSet(collisions: members.values.filter { $0 > 1 }.count)
    }
}

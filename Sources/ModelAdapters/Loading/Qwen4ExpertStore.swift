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
    /// The streaming pool; nil when experts are held or every expert is
    /// resident.
    public private(set) var pool: DeepSeekV41ExpertTilePool?
    /// The pool that holds experts across tokens; nil otherwise.
    public private(set) var held: Qwen4ExpertSlabPool?
    private var layerOfUnit: [String: Int] = [:]
    private let streamingSlots: Int
    private let queueDepth: Int
    private let verifiesTileDigests: Bool
    /// The pool's own count of expert bytes read.
    public let readAccounting: DeepSeekV4ReadAccounting
    /// The pool's read timings, when a profile asked for them.
    public let readTimings: DeepSeekV41ExpertReadTimings?
    /// `[unit]` stacks of every expert, when pinned.
    private var resident: [String: Qwen4MoE.ExpertStacks] = [:]

    /// - Parameters:
    ///   - slots: pool slots, in tiles; at least three, one projection each.
    ///   - verifiesTileDigests: read whole tiles and check each tile's SHA-256.
    ///   - readTimings: time the pool's reads (profiling only).
    public init(
        container: Qwen4Container, slots: Int, queueDepth: Int, verifiesTileDigests: Bool,
        readTimings: DeepSeekV41ExpertReadTimings? = nil
    ) throws {
        guard slots >= 3 else {
            throw Qwen4Error.configuration("an expert pool needs at least three slots, got \(slots)")
        }
        let accounting = DeepSeekV4ReadAccounting()
        self.container = container
        self.streamingSlots = slots
        self.queueDepth = queueDepth
        self.verifiesTileDigests = verifiesTileDigests
        readAccounting = accounting
        self.readTimings = readTimings
        pool = try DeepSeekV41ExpertTilePool(
            slots: slots, queueDepth: queueDepth, fileAccess: container.fileAccess,
            verifiesTileDigests: verifiesTileDigests, readAccounting: accounting,
            readTimings: readTimings)
        held = nil
        for layer in 0..<container.config.numberOfLayers {
            layerOfUnit[Qwen4Manifest.layerUnit(layer)] = layer
        }
    }

    /// Each layer's `heldExpertsPerLayer` most recently routed experts held
    /// across tokens, in slabs a gather reads in place.
    public init(
        container: Qwen4Container, heldExpertsPerLayer: Int, streamingSlots: Int? = nil,
        queueDepth: Int, verifiesTileDigests: Bool, readTimings: DeepSeekV41ExpertReadTimings? = nil
    ) throws {
        let accounting = DeepSeekV4ReadAccounting()
        self.container = container
        self.streamingSlots = streamingSlots ?? 3 * container.config.expertsPerToken
        self.queueDepth = queueDepth
        self.verifiesTileDigests = verifiesTileDigests
        readAccounting = accounting
        self.readTimings = readTimings
        pool = nil
        held = try Qwen4ExpertSlabPool(
            container: container, width: heldExpertsPerLayer, queueDepth: queueDepth,
            verifiesTileDigests: verifiesTileDigests, readAccounting: accounting,
            readTimings: readTimings)
        for layer in 0..<container.config.numberOfLayers {
            layerOfUnit[Qwen4Manifest.layerUnit(layer)] = layer
        }
    }

    /// Every routed expert of every layer resident, read once now.
    public init(residentFrom container: Qwen4Container) throws {
        self.container = container
        self.streamingSlots = 0
        self.queueDepth = 0
        self.verifiesTileDigests = true
        readAccounting = DeepSeekV4ReadAccounting()
        readTimings = nil
        pool = nil
        held = nil
        for layer in 0..<container.config.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(layer)
            resident[unit] = try Self.wholeStacks(container: container, unit: unit)
        }
    }

    deinit {
        pool?.shutdown()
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

    public var isResident: Bool { pool == nil && held == nil }

    /// Experts each layer holds across tokens; 0 without a held pool.
    public var heldExpertsPerLayer: Int { held?.width ?? 0 }

    /// What the held pool's slabs reserve so far.
    public var heldBytes: UInt64 { held?.allocatedBytes ?? 0 }

    /// The phase the pool counts reads and hits against.
    public var countingPhase: DeepSeekV41ExpertCountingPhase {
        get { held?.countingPhase ?? pool?.countingPhase ?? .prefill }
        set {
            pool?.countingPhase = newValue
            held?.countingPhase = newValue
        }
    }

    /// Tiles read and found resident in `phase`; nil when every expert is
    /// resident.
    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts? {
        held?.tileCounts(phase) ?? pool?.tileCounts(phase)
    }

    /// Tiles evicted from the held pool so far; 0 without one.
    public var tileEvictions: Int { held?.tileEvictions ?? 0 }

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
            if held == nil, let existingPool = pool, existingPool.slots == slots {
                return
            }
            held?.shutdown()
            held = nil
            pool?.shutdown()
            pool = nil
            MLX.Memory.clearCache()
            let made = try DeepSeekV41ExpertTilePool(
                slots: slots, queueDepth: queueDepth, fileAccess: container.fileAccess,
                verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
                readTimings: readTimings)
            made.countingPhase = phase
            pool = made
            return
        }
        if let existingHeld = held {
            try existingHeld.resize(width: newWidth)
            return
        }
        pool?.shutdown()
        pool = nil
        MLX.Memory.clearCache()
        let made = try Qwen4ExpertSlabPool(
            container: container, width: newWidth, queueDepth: queueDepth,
            verifiesTileDigests: verifiesTileDigests, readAccounting: readAccounting,
            readTimings: readTimings)
        made.countingPhase = phase
        held = made
    }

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

    /// Queue the reads of `experts`' three projections; returns at once.
    public func prefetch(unit: String, experts: [Int]) throws {
        if let held {
            try held.prefetch(layer: try layer(of: unit), experts: experts)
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
    /// Pooled: a stack of exactly `experts`, in the order given, copied out of
    /// the pool's entries into arrays MLX owns, so the pool may evict the
    /// tiles as soon as this returns. Resident: the unit's whole stacks, where
    /// an expert's slot is its id.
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
        clock: Qwen4PassClock?
    ) throws -> Qwen4ExpertOperand {
        guard let held else {
            let built = try stacks(unit: unit, experts: experts, profile: profile, clock: clock)
            return Qwen4ExpertOperand(stacks: built.stacks, slot: built.slot, lease: nil)
        }
        let timed = profile != nil || clock != nil
        let asked = timed ? MonotonicClock.now() : 0
        let lease = try held.acquire(layer: try layer(of: unit), experts: experts)
        let waitNanoseconds = timed ? MonotonicClock.now() &- asked : 0
        if let profile {
            profile.countTileRequests(Qwen4ExpertProjection.allCases.count * experts.count)
            profile.carve(.expertWait, nanoseconds: waitNanoseconds)
        }
        clock?.add(\.expertWaitSeconds, nanoseconds: waitNanoseconds)
        return Qwen4ExpertOperand(stacks: lease.stacks, slot: lease.slotOfExpert, lease: lease)
    }

    private func layer(of unit: String) throws -> Int {
        guard let layer = layerOfUnit[unit] else {
            throw Qwen4Error.operatorInput("\(unit) is not a layer with routed experts")
        }
        return layer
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
        let allocated = timed ? MonotonicClock.now() : 0
        var packed = [UInt8](repeating: 0, count: count * g.packedBytes)
        var scales = [UInt8](repeating: 0, count: count * g.scaleBytes)
        var biases = [UInt8](repeating: 0, count: count * g.scaleBytes)
        var copyNanoseconds: UInt64 = 0
        var waitNanoseconds: UInt64 = 0
        if timed { copyNanoseconds = MonotonicClock.now() &- allocated }
        profile?.countTileRequests(count)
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
                guard let base = bytes.baseAddress, bytes.count == layout.tileStride else {
                    throw Qwen4Error.artifact(
                        "the pool handed \(bytes.count) bytes for a \(layout.tileStride)-byte tile")
                }
                packed.withUnsafeMutableBytes {
                    ($0.baseAddress! + slot * g.packedBytes).copyMemory(
                        from: base, byteCount: g.packedBytes)
                }
                scales.withUnsafeMutableBytes {
                    ($0.baseAddress! + slot * g.scaleBytes).copyMemory(
                        from: base + g.packedBytes, byteCount: g.scaleBytes)
                }
                biases.withUnsafeMutableBytes {
                    ($0.baseAddress! + slot * g.scaleBytes).copyMemory(
                        from: base + g.packedBytes + g.scaleBytes, byteCount: g.scaleBytes)
                }
            }
        }
        if let profile {
            profile.carve(.expertWait, nanoseconds: waitNanoseconds)
            profile.carve(.expertCopy, nanoseconds: copyNanoseconds)
        }
        clock?.add(\.expertWaitSeconds, nanoseconds: waitNanoseconds)
        // The arrays MLX owns are one more copy of the same bytes; the clock
        // counts it with the copies above (the profile charges it as its own
        // phase).
        let arrays = clock == nil ? 0 : MonotonicClock.now()
        let weights = try Self.affine(
            packed: packed, scales: scales, biases: biases, count: count, g)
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

    /// A unit's three tile files read whole and laid out as stacks.
    private static func wholeStacks(container: Qwen4Container, unit: String) throws
        -> Qwen4MoE.ExpertStacks
    {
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
    public let lease: Qwen4ExpertSlabPool.Lease?

    public func fence(_ arrays: [MLXArray]) { lease?.fence(arrays) }
    public func complete() { lease?.complete() }
}

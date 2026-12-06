import Foundation
import MLX
import MLXBridge
import StorageCore

/// Where a run's routed experts come from: a bounded pool of tiles read on
/// demand, or every expert resident (the memory dial's last rung).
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
    /// Nil when every expert is resident.
    public let pool: DeepSeekV41ExpertTilePool?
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
        readAccounting = accounting
        self.readTimings = readTimings
        pool = try DeepSeekV41ExpertTilePool(
            slots: slots, queueDepth: queueDepth, fileAccess: container.fileAccess,
            verifiesTileDigests: verifiesTileDigests, readAccounting: accounting,
            readTimings: readTimings)
    }

    /// Every routed expert of every layer resident, read once now.
    public init(residentFrom container: Qwen4Container) throws {
        self.container = container
        readAccounting = DeepSeekV4ReadAccounting()
        readTimings = nil
        pool = nil
        for layer in 0..<container.config.numberOfLayers {
            let unit = Qwen4Manifest.layerUnit(layer)
            resident[unit] = try Self.wholeStacks(container: container, unit: unit)
        }
    }

    deinit { pool?.shutdown() }

    /// Bytes the resident stacks hold.
    public var residentBytes: Int {
        resident.values.reduce(0) { total, stacks in
            total + [stacks.gate, stacks.up, stacks.down].reduce(0) {
                $0 + $1.packed.nbytes + $1.scales.nbytes + $1.biases.nbytes
            }
        }
    }

    public var isResident: Bool { pool == nil }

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
    public func stacks(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil
    ) throws -> (stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32]) {
        guard !experts.isEmpty else { throw Qwen4Error.operatorInput("no experts to stack") }
        if let whole = resident[unit] {
            return (whole, Dictionary(uniqueKeysWithValues: experts.map { ($0, Int32($0)) }))
        }
        var projections = [Qwen4ExpertProjection: AffineWeights]()
        for projection in Qwen4ExpertProjection.allCases {
            projections[projection] = try stack(
                unit: unit, projection: projection, experts: experts, profile: profile)
        }
        let stacks = try Qwen4MoE.ExpertStacks(
            gate: projections[.gate]!, up: projections[.up]!, down: projections[.down]!)
        var slot = [Int: Int32]()
        for (index, expert) in experts.enumerated() { slot[expert] = Int32(index) }
        return (stacks, slot)
    }

    private func stack(
        unit: String, projection: Qwen4ExpertProjection, experts: [Int],
        profile: Qwen4DecodeProfile? = nil
    ) throws -> AffineWeights {
        guard let pool, let layout = container.expertLayouts[unit]?[projection] else {
            throw Qwen4Error.artifact("\(unit) has no \(projection.rawValue) tiles")
        }
        let g = layout.geometry
        let count = experts.count
        let allocated = profile == nil ? 0 : MonotonicClock.now()
        var packed = [UInt8](repeating: 0, count: count * g.packedBytes)
        var scales = [UInt8](repeating: 0, count: count * g.scaleBytes)
        var biases = [UInt8](repeating: 0, count: count * g.scaleBytes)
        var copyNanoseconds: UInt64 = 0
        var waitNanoseconds: UInt64 = 0
        if let profile {
            copyNanoseconds = MonotonicClock.now() &- allocated
            profile.countTileRequests(count)
        }
        // Ascending by tile, so the reads walk the file forward.
        for slot in experts.indices.sorted(by: { experts[$0] < experts[$1] }) {
            let asked = profile == nil ? 0 : MonotonicClock.now()
            var bodyStart: UInt64 = 0
            var bodyEnd: UInt64 = 0
            defer {
                if profile != nil, bodyStart != 0 {
                    copyNanoseconds &+= bodyEnd &- bodyStart
                    waitNanoseconds &+= bodyStart &- asked
                }
            }
            try pool.withTile(try request(unit: unit, projection: projection, expert: experts[slot])) {
                bytes in
                if profile != nil { bodyStart = MonotonicClock.now() }
                defer { if profile != nil { bodyEnd = MonotonicClock.now() } }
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
        return try Self.affine(packed: packed, scales: scales, biases: biases, count: count, g)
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

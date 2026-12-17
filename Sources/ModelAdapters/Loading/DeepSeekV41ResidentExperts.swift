import Foundation
import Metal
import MLX
import MLXBridge
import StorageCore

/// A routed-expert source whose ``prefetch(_:)`` can be told which projections
/// it serves. Both run-scoped sources are; a
/// ``DeepSeekV41SplitExpertSource`` narrows the shared one to the projections
/// the block does not hold whole.
public protocol DeepSeekV41ProjectionScopedSource: DeepSeekV41RoutedExpertSource {
    var prefetchProjections: [DeepSeekV41ExpertProjection] { get set }
}

extension DeepSeekV41PooledExpertSource: DeepSeekV41ProjectionScopedSource {}
extension DeepSeekV41SlabExpertSource: DeepSeekV41ProjectionScopedSource {}

/// One block's routed experts with some projections held whole for the run
/// and the rest read through the run's shared pool.
///
/// ## Why a projection held whole needs no hit rate
///
/// The held projections live in the block's own ``DeepSeekV41ExpertSlabPool``
/// with one slot for every key the block can name: one per expert when the
/// pool reads halves, one per pair tile when it verifies whole tiles. A pool
/// with as many slots as keys never evicts, because a claim takes an empty
/// slot before it considers a used one and an empty slot exists until every
/// key is resident. So each expert is read once, the first time a pass routes
/// to it, and every later gather of it is a hit. That is the whole of the
/// memory dial's routed-expert rung (``DeepSeekV4MemoryDial/RoutedExpertPart``),
/// and why it needs no trace.
///
/// ## Why it changes no id
///
/// A held projection's gather reads the slab in place, exactly as a slab run
/// does, from the same bytes a streamed read would have produced: the fill is
/// ``DeepSeekV41ExpertSlabPool/readFromContainer(fileAccess:request:wholeTile:membersPerSlot:packed:scales:)``,
/// the slab pool's own reader. The kernel and its operands are the ones the
/// slab pool is already held to the copying pool with
/// (`DeepSeekV41ExpertSlabPoolTests`). Residency moves where bytes come from,
/// never which bytes they are.
public final class DeepSeekV41SplitExpertSource: DeepSeekV41RoutedExpertSource {
    private let resident: DeepSeekV41SlabExpertSource
    private let streamed: any DeepSeekV41ProjectionScopedSource
    public let residentProjections: Set<DeepSeekV41ExpertProjection>

    /// - Parameters:
    ///   - resident: a slab source over the block's own whole-projection pool.
    ///   - residentProjections: what it serves; at least one.
    ///   - streamed: the block's source over the run's shared pool, which
    ///     serves every other projection.
    public init(
        resident: DeepSeekV41SlabExpertSource,
        residentProjections: Set<DeepSeekV41ExpertProjection>,
        streamed: any DeepSeekV41ProjectionScopedSource
    ) {
        precondition(!residentProjections.isEmpty, "a split source holds at least one projection")
        self.resident = resident
        self.streamed = streamed
        self.residentProjections = residentProjections
        resident.prefetchProjections = DeepSeekV41ExpertProjection.allCases.filter {
            residentProjections.contains($0)
        }
        streamed.prefetchProjections = DeepSeekV41ExpertProjection.allCases.filter {
            !residentProjections.contains($0)
        }
    }

    private func source(
        for projection: DeepSeekV41ExpertProjection
    ) -> any DeepSeekV41RoutedExpertSource {
        residentProjections.contains(projection) ? resident : streamed
    }

    public func stack(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> MXFP4Weights {
        try source(for: projection).stack(experts, projection: projection)
    }

    public func prefetch(_ experts: [Int]) throws {
        try resident.prefetch(experts)
        if !streamed.prefetchProjections.isEmpty { try streamed.prefetch(experts) }
    }

    /// The order is the file order of the experts' `.gate` placements in
    /// either source, so asking the one that serves `.gate` is asking both;
    /// it is also the one that records the routed sets, so they are recorded
    /// once.
    public func expertMajorRuns(routedSets: [[Int]], width: Int) throws -> [[Int]] {
        try source(for: .gate).expertMajorRuns(routedSets: routedSets, width: width)
    }

    public func stackRun(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> MXFP4Weights {
        try source(for: projection).stackRun(experts, projection: projection)
    }

    public func gatherOperand(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41GatherOperand {
        try source(for: projection).gatherOperand(experts, projection: projection)
    }

    public func gatherOperandForRun(
        _ experts: [Int], projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41GatherOperand {
        try source(for: projection).gatherOperandForRun(experts, projection: projection)
    }
}

// MARK: - Read in place by the native pass

extension DeepSeekV41SplitExpertSource: DeepSeekV41NativeExpertSource {
    private func nativeSource(
        for projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41NativeExpertSource {
        guard let native = source(for: projection) as? DeepSeekV41NativeExpertSource else {
            throw NativeMetalRuntimeError.wrap(
                "the split source's \(projection.rawValue) side is not read in place")
        }
        return native
    }

    /// The narrower side bounds the pass: a slot pins entries in both.
    var nativePinCapacity: Int {
        let resident = (self.resident as DeepSeekV41NativeExpertSource).nativePinCapacity
        guard let streamed = streamed as? DeepSeekV41NativeExpertSource else { return 0 }
        return Swift.min(resident, streamed.nativePinCapacity)
    }

    func nativeLayout(
        _ expert: Int, projection: DeepSeekV41ExpertProjection
    ) throws -> DeepSeekV41NativeExpertLayout {
        try nativeSource(for: projection).nativeLayout(expert, projection: projection)
    }

    /// The side that serves `.gate` records the routed set, as
    /// ``expertMajorRuns(routedSets:width:)`` has it; the other side runs its
    /// check, as its own operands would.
    func willServeNatively(_ experts: [Int], recordsRoutedSet: Bool) throws {
        try nativeSource(for: .gate).willServeNatively(
            experts, recordsRoutedSet: recordsRoutedSet)
        if let other = DeepSeekV41ExpertProjection.allCases.first(where: {
            residentProjections.contains($0) != residentProjections.contains(.gate)
        }) {
            try nativeSource(for: other).willServeNatively(experts, recordsRoutedSet: false)
        }
    }

    func nativeTake(
        _ entries: [DeepSeekV41NativeEntry], waiting: Bool, wrap: DeepSeekV41NativeWrap
    ) throws -> [DeepSeekV41NativeExpertBytes?] {
        var taken = [DeepSeekV41NativeExpertBytes?](repeating: nil, count: entries.count)
        do {
            for resident in [true, false] {
                let indices = entries.indices.filter {
                    residentProjections.contains(entries[$0].projection) == resident
                }
                guard !indices.isEmpty else { continue }
                let side = try nativeSource(for: entries[indices[0]].projection)
                let part = try side.nativeTake(
                    indices.map { entries[$0] }, waiting: waiting, wrap: wrap)
                for (position, index) in indices.enumerated() { taken[index] = part[position] }
            }
        } catch {
            for bytes in taken { bytes?.release() }
            throw error
        }
        return taken
    }
}

/// The slots a whole-projection pool needs, and what it reserves.
public enum DeepSeekV41ResidentExperts {
    /// One slot per key the block can name: every expert when the pool reads
    /// halves, every pair tile when it verifies whole tiles.
    public static func slots(
        routedExpertCount: Int, membersPerTile: Int, verifiesTileDigests: Bool
    ) -> Int {
        guard verifiesTileDigests else { return routedExpertCount }
        let members = max(1, membersPerTile)
        return (routedExpertCount + members - 1) / members
    }

    /// What holding one projection of one block whole reserves, as MLX's
    /// allocator rounds it: ``DeepSeekV41ExpertSlabPool/reservedBytes(slotsPerProjection:membersPerSlot:packedBytes:scaleBytes:pageSize:)``
    /// at ``slots(routedExpertCount:membersPerTile:verifiesTileDigests:)``.
    /// At the published geometry, 384 experts of 5,898,240 + 368,640 B with no
    /// rounding: 2,406,481,920 B a projection, 7,219,445,760 B a block.
    public static func reservedBytes(
        routedExpertCount: Int, membersPerTile: Int, verifiesTileDigests: Bool,
        packedBytes: Int, scaleBytes: Int
    ) -> UInt64? {
        let members = verifiesTileDigests ? max(1, membersPerTile) : 1
        return DeepSeekV41ExpertSlabPool.reservedBytes(
            slotsPerProjection: slots(
                routedExpertCount: routedExpertCount, membersPerTile: membersPerTile,
                verifiesTileDigests: verifiesTileDigests),
            membersPerSlot: members, packedBytes: packedBytes, scaleBytes: scaleBytes)
    }

    /// The largest single array one projection's slab allocates: its packed
    /// array, which must fit in one Metal buffer (`maxBufferLength`), or MLX
    /// refuses the allocation.
    public static func largestArrayBytes(
        routedExpertCount: Int, membersPerTile: Int, verifiesTileDigests: Bool,
        packedBytes: Int
    ) -> UInt64? {
        DeepSeekV41ExpertSlabPool.reservedBytes(
            slotsPerProjection: slots(
                routedExpertCount: routedExpertCount, membersPerTile: membersPerTile,
                verifiesTileDigests: verifiesTileDigests),
            membersPerSlot: verifiesTileDigests ? max(1, membersPerTile) : 1,
            packedBytes: packedBytes, scaleBytes: 0)
    }
}

/// What the device lets MLX keep resident, read on the device.
///
/// The routed-expert rungs are the only part of a plan sized here by the GPU:
/// they are MLX arrays, and a plan that held more than the device keeps
/// resident would page or be refused by MLX. So the dial is given the smaller
/// of Metal's `recommendedMaxWorkingSetSize` and MLX's memory limit as a
/// ceiling the expert rungs stay under, and every slab array must fit in one
/// Metal buffer (`maxBufferLength`). None of the three is a constant: each is
/// asked of the device the run is on.
public struct GPUResidencyLimits: Sendable, Equatable {
    /// `MTLDevice.recommendedMaxWorkingSetSize`; nil without a Metal device.
    public let recommendedWorkingSetBytes: UInt64?
    /// MLX's memory limit (`Memory.memoryLimit`), which MLX sets to the
    /// smaller of 1.5 x the recommended working set and 0.95 x physical
    /// memory unless the process states another.
    public let mlxMemoryLimitBytes: UInt64?
    /// `MTLDevice.maxBufferLength`: the largest one array may be.
    public let maximumBufferBytes: UInt64?

    public init(
        recommendedWorkingSetBytes: UInt64?, mlxMemoryLimitBytes: UInt64?,
        maximumBufferBytes: UInt64?
    ) {
        self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
        self.mlxMemoryLimitBytes = mlxMemoryLimitBytes
        self.maximumBufferBytes = maximumBufferBytes
    }

    /// The ceiling the expert rungs are planned under: the smaller of the two
    /// limits the device states, or nil when it states neither.
    public var residencyCeilingBytes: UInt64? {
        switch (recommendedWorkingSetBytes, mlxMemoryLimitBytes) {
        case (let a?, let b?): return min(a, b)
        case (let a?, nil): return a
        case (nil, let b?): return b
        case (nil, nil): return nil
        }
    }

    /// Limits that hold no routed expert: a zero residency ceiling and a
    /// zero largest buffer, so no expert part fits and the dial offers none.
    /// What a process without a usable GPU gets.
    public static let withoutResidency = GPUResidencyLimits(
        recommendedWorkingSetBytes: 0, mlxMemoryLimitBytes: 0, maximumBufferBytes: 0)

    /// This device's limits, as Metal and MLX report them now.
    ///
    /// Reading them starts MLX's Metal device, and MLX aborts the process
    /// when it cannot start one, which is what it does in the iOS Simulator.
    /// So a process with no Metal device, and every simulator, gets
    /// ``withoutResidency`` instead of a read; a Mac, iPhone or iPad reads.
    public static func current() -> GPUResidencyLimits {
        #if targetEnvironment(simulator)
            return withoutResidency
        #else
            guard MTLCreateSystemDefaultDevice() != nil else { return withoutResidency }
            return measured()
        #endif
    }

    private static func measured() -> GPUResidencyLimits {
        let info = GPU.deviceInfo()
        let limit = Memory.memoryLimit
        return GPUResidencyLimits(
            recommendedWorkingSetBytes: info.maxRecommendedWorkingSetSize > 0
                ? info.maxRecommendedWorkingSetSize : nil,
            mlxMemoryLimitBytes: limit > 0 ? UInt64(limit) : nil,
            maximumBufferBytes: info.maxBufferSize > 0 ? UInt64(info.maxBufferSize) : nil)
    }
}

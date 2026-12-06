import Foundation
import MLXBridge
import StorageCore

/// Host memory a V4.1 run keeps between reads, pool by pool: what it may keep
/// at most, which is what its memory plan prices, or what it kept.
///
/// ## Why this is a term of its own
///
/// Until 2026-12-04 the decode path allocated these buffers for each read and
/// freed them after it, so they were inside the transient envelope the floor
/// arm measured. Since the host-dispatch work they are kept for the whole run:
///
/// - **spare entry buffers**: the copying pool keeps an evicted entry's buffer
///   for the next read rather than freeing it, up to
///   ``DeepSeekV41ExpertTilePool/spareTileBufferLimit`` of them;
/// - **the copied-stack scratch**: one host buffer, as wide as the widest stack
///   the run builds, that each copied stack is assembled in before MLX copies
///   it;
/// - **the gather-operand spares**: on a run that adopts its operands instead,
///   up to ``DeepSeekV41ExpertTilePool/operandSpareCap`` page-aligned operand
///   allocations kept after MLX has finished with them;
/// - **the scale scratch**: one host buffer, as wide as the artifact's widest
///   block-FP8 scale grid, that each grid is expanded into before MLX copies
///   it (``ScaleExpansionScratch``).
///
/// Peak is unchanged by keeping them, because each is the size the pass was
/// already at its widest moment. What changed is the steady state, and a byte
/// the run holds for its whole life is exactly derivable from the geometry, so
/// ADR 0015's rule says it is added as its own term rather than assumed to be
/// inside a measured envelope. Every number here is also a cap the pool
/// checks with a precondition whenever it keeps a buffer.
public struct DeepSeekV41HostRetainedMemory: Codable, Equatable, Sendable {
    /// Spare entry buffers, and their bytes: the count times the widest entry.
    public let spareEntryBuffers: Int
    public let spareEntryBytes: UInt64
    /// The copied-stack scratch: the widest stack.
    public let stackScratchBytes: UInt64
    /// The adopted gather operands kept spare: the cap times the widest
    /// operand allocation. Zero on a run that copies its stacks.
    public let operandSpareBytes: UInt64
    /// The scale-expansion scratch: the widest expanded grid.
    public let scaleScratchBytes: UInt64
    /// The four byte terms above.
    public let totalBytes: UInt64

    public init(
        spareEntryBuffers: Int, spareEntryBytes: UInt64, stackScratchBytes: UInt64,
        operandSpareBytes: UInt64, scaleScratchBytes: UInt64
    ) {
        self.spareEntryBuffers = spareEntryBuffers
        self.spareEntryBytes = spareEntryBytes
        self.stackScratchBytes = stackScratchBytes
        self.operandSpareBytes = operandSpareBytes
        self.scaleScratchBytes = scaleScratchBytes
        var total = UInt64Accounting.SaturatingSum()
        for term in [spareEntryBytes, stackScratchBytes, operandSpareBytes, scaleScratchBytes] {
            total.add(term)
        }
        self.totalBytes = total.value
    }

    public static let none = DeepSeekV41HostRetainedMemory(
        spareEntryBuffers: 0, spareEntryBytes: 0, stackScratchBytes: 0,
        operandSpareBytes: 0, scaleScratchBytes: 0)

    /// How a run's experts reach the gather, which decides which pools exist.
    public enum ExpertPath: String, Codable, Sendable {
        /// The copying pool: entries, spares, and stacks copied into a scratch.
        case copiedStacks
        /// The copying pool, with each stack adopted from its own allocation.
        case adoptedStacks
        /// The slab, which the gather reads in place: no entries, no stacks.
        case slab
    }

    /// The most a run keeps, from its geometry.
    ///
    /// - Parameters:
    ///   - spareEntryBuffers: the pool's ``DeepSeekV41ExpertTilePool/spareTileBufferLimit``.
    ///   - entryBytes: one pool entry, the widest any block publishes: a half
    ///     when the pool reads halves and a pair when it verifies digests.
    ///   - expertsPerStack: the widest routed set, which is the widest stack
    ///     either schedule builds (an expert-major run is at most one set).
    ///   - expertBytes: one expert's packed and scale runs, the widest
    ///     projection's. What one slot of a stack is.
    ///   - scaleGridBytes: the widest expanded block-FP8 scale grid the run
    ///     loads.
    public static func capped(
        path: ExpertPath, spareEntryBuffers: Int, entryBytes: Int, expertsPerStack: Int,
        expertBytes: Int, operandBytes: Int, scaleGridBytes: Int
    ) -> DeepSeekV41HostRetainedMemory {
        func product(_ count: Int, _ width: Int) -> UInt64 {
            UInt64(max(0, count)).multipliedReportingOverflow(by: UInt64(max(0, width)))
                .partialValue
        }
        let scale = UInt64(max(0, scaleGridBytes))
        switch path {
        case .slab:
            return DeepSeekV41HostRetainedMemory(
                spareEntryBuffers: 0, spareEntryBytes: 0, stackScratchBytes: 0,
                operandSpareBytes: 0, scaleScratchBytes: scale)
        case .copiedStacks:
            return DeepSeekV41HostRetainedMemory(
                spareEntryBuffers: spareEntryBuffers,
                spareEntryBytes: product(spareEntryBuffers, entryBytes),
                stackScratchBytes: product(expertsPerStack, expertBytes),
                operandSpareBytes: 0, scaleScratchBytes: scale)
        case .adoptedStacks:
            return DeepSeekV41HostRetainedMemory(
                spareEntryBuffers: spareEntryBuffers,
                spareEntryBytes: product(spareEntryBuffers, entryBytes),
                stackScratchBytes: 0,
                operandSpareBytes: product(
                    DeepSeekV41ExpertTilePool.operandSpareCap, operandBytes),
                scaleScratchBytes: scale)
        }
    }

    /// What a copying pool and a scale scratch keep now, or have kept at most.
    public static func measured(
        _ pool: DeepSeekV41ExpertTilePool.RetainedHost, scaleScratchBytes: Int
    ) -> DeepSeekV41HostRetainedMemory {
        DeepSeekV41HostRetainedMemory(
            spareEntryBuffers: pool.spareEntryBuffers,
            spareEntryBytes: UInt64(max(0, pool.spareEntryBytes)),
            stackScratchBytes: UInt64(max(0, pool.stackScratchBytes)),
            operandSpareBytes: UInt64(max(0, pool.operandSpareBytes)),
            scaleScratchBytes: UInt64(max(0, scaleScratchBytes)))
    }

    /// One line for a run's log: the four terms and their total.
    public var description: String {
        "\(spareEntryBuffers) spare entries \(spareEntryBytes) B, stack scratch "
            + "\(stackScratchBytes) B, operand spares \(operandSpareBytes) B, scale scratch "
            + "\(scaleScratchBytes) B, total \(totalBytes) B"
    }
}

import Darwin
import Foundation
import StorageCore

/// Thin compatibility aliases for Layer 1 ``StorageCore/MemoryLock`` types.
public typealias Qwen4FileAdviseRange = FileAdviseRange
public typealias Qwen4ReadAdviseOutcome = ReadAdviseOutcome
public typealias Qwen4MemoryLockCalls = MemoryLockCalls
public typealias Qwen4WeightLockOutcome = MemoryLockOutcome
typealias Qwen4LockableRegion = LockableRegion
typealias Qwen4RegionCollector = RegionCollector

extension RegionCollector {
    /// `pointer`'s region, freed as ``Qwen4HostAllocation`` made it.
    func add(
        _ pointer: UnsafeMutableRawPointer, byteCount: Int, resident: Bool
    ) -> LockableRegion {
        add(pointer, byteCount: byteCount) {
            Qwen4HostAllocation.free($0, byteCount: $1, resident: resident)
        }
    }
}

extension MemoryLockOutcome {
    /// Submits `F_RDADVISE` across `ranges` in parallel using `fileAccess`.
    @discardableResult
    public static func readAdvise(
        ranges: [FileAdviseRange],
        fileAccess: ModelFileAccess,
        maxBytes: Int? = nil,
        maxConcurrency: Int = defaultConcurrency,
        advise: @escaping @Sendable (Int32, UInt64, Int) -> Int32 = {
            MemoryLockOutcome.systemReadAdvise(descriptor: $0, offset: $1, byteCount: $2)
        }
    ) -> ReadAdviseOutcome {
        readAdvise(
            ranges: ranges,
            withDescriptor: { reference, body in
                try fileAccess.withDescriptor(reference, body)
            },
            maxBytes: maxBytes,
            maxConcurrency: maxConcurrency,
            advise: advise)
    }

    /// Wires live regions with `calls`, issuing parallel `F_RDADVISE` through
    /// `fileAccess` when supplied.
    static func lock(
        _ regions: [LockableRegion], calls: MemoryLockCalls,
        alreadyLockedBytes: Int = 0,
        adviseRanges: [FileAdviseRange] = [],
        fileAccess: ModelFileAccess?,
        maxConcurrency: Int = defaultConcurrency
    ) -> MemoryLockOutcome {
        let opener: (@Sendable (String, (Int32) throws -> Void) throws -> Void)? = fileAccess.map {
            access in
            { reference, body in try access.withDescriptor(reference, body) }
        }
        return lock(
            regions, calls: calls, alreadyLockedBytes: alreadyLockedBytes,
            adviseRanges: adviseRanges, withDescriptor: opener,
            maxConcurrency: maxConcurrency)
    }
}

import Darwin
import Foundation

/// The calls that keep a range of pages in physical memory, so the system
/// neither pages them out nor compresses them. The product uses the system's
/// `mlock(2)` and `munlock(2)`; a test states its own, to see a refusal.
///
/// What the documentation and the kernel source say of it on an iPhone:
/// `mlock` wires the pages of the range, and a wired page is neither paged
/// out nor taken by the memory compressor. XNU checks a wire against the
/// process's `RLIMIT_MEMLOCK` (unlimited by default) and against
/// `vm_per_task_user_wire_limit` and `vm_global_user_wire_limit`, which a
/// device with jetsam sets to 80 % of its memory, counting what the system
/// already holds wired (`kmem_set_user_wire_limits`, `vm_map_wire_nested`);
/// over either, the call fails with `ENOMEM` or `EAGAIN` and nothing is
/// wired.
public struct Qwen4MemoryLockCalls: Sendable {
    /// Wires `count` bytes at `address`; 0, or the `errno` of the refusal.
    public var lock: @Sendable (UnsafeRawPointer, Int) -> Int32
    /// Unwires them; 0, or the `errno`.
    public var unlock: @Sendable (UnsafeRawPointer, Int) -> Int32
    /// `RLIMIT_MEMLOCK`'s soft and hard limits; nil for unlimited.
    public var memlockLimit: @Sendable () -> (current: UInt64?, maximum: UInt64?)
    /// Raises the soft limit to `bytes`; whether the system took it.
    public var raiseMemlockLimit: @Sendable (UInt64) -> Bool

    public init(
        lock: @escaping @Sendable (UnsafeRawPointer, Int) -> Int32,
        unlock: @escaping @Sendable (UnsafeRawPointer, Int) -> Int32,
        memlockLimit: @escaping @Sendable () -> (current: UInt64?, maximum: UInt64?) = {
            (nil, nil)
        },
        raiseMemlockLimit: @escaping @Sendable (UInt64) -> Bool = { _ in false }
    ) {
        self.lock = lock
        self.unlock = unlock
        self.memlockLimit = memlockLimit
        self.raiseMemlockLimit = raiseMemlockLimit
    }

    public static let system = Qwen4MemoryLockCalls(
        lock: { mlock($0, $1) == 0 ? 0 : errno },
        unlock: { munlock($0, $1) == 0 ? 0 : errno },
        memlockLimit: {
            var limit = rlimit()
            guard getrlimit(RLIMIT_MEMLOCK, &limit) == 0 else { return (nil, nil) }
            // `RLIM_INFINITY`, `((1 << 63) - 1)` in <sys/resource.h>, which
            // Swift does not import.
            func bytes(_ value: rlim_t) -> UInt64? {
                value >= rlim_t(Int64.max) ? nil : UInt64(value)
            }
            return (bytes(limit.rlim_cur), bytes(limit.rlim_max))
        },
        raiseMemlockLimit: { bytes in
            var limit = rlimit()
            guard getrlimit(RLIMIT_MEMLOCK, &limit) == 0 else { return false }
            limit.rlim_cur = rlim_t(bytes)
            return setrlimit(RLIMIT_MEMLOCK, &limit) == 0
        })
}

/// One host allocation an array adopted, which may be kept in memory. Its
/// array's finalizer frees it through ``free()``, which unwires it first, so
/// a freed allocation is never left wired.
final class Qwen4LockableRegion: @unchecked Sendable {
    let pointer: UnsafeMutableRawPointer
    let byteCount: Int
    let kind: String
    private let mutex = NSLock()
    private var lockedWith: Qwen4MemoryLockCalls?
    private var freed = false
    /// Gives the memory back: `deallocate()` for an allocation the container
    /// made, `munmap` for one ``anonymous(byteCount:kind:)`` mapped.
    private let release: (UnsafeMutableRawPointer, Int) -> Void

    init(
        pointer: UnsafeMutableRawPointer, byteCount: Int, kind: String,
        release: @escaping (UnsafeMutableRawPointer, Int) -> Void = { pointer, _ in
            pointer.deallocate()
        }
    ) {
        self.pointer = pointer
        self.byteCount = byteCount
        self.kind = kind
        self.release = release
    }

    /// `byteCount` bytes of zeroed anonymous memory, mapped whole pages, that
    /// take physical pages only as they are written (or wired). Nil when the
    /// system refuses the mapping.
    static func anonymous(byteCount: Int, kind: String) -> Qwen4LockableRegion? {
        let page = Int(vm_page_size)
        let length = Swift.max(page, (byteCount + page - 1) / page * page)
        guard
            let mapped = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
            mapped != MAP_FAILED
        else { return nil }
        return Qwen4LockableRegion(
            pointer: mapped, byteCount: length, kind: kind,
            release: { pointer, count in _ = munmap(pointer, count) })
    }

    var isFreed: Bool { mutex.withLock { freed } }
    var isLocked: Bool { mutex.withLock { lockedWith != nil } }

    /// Wires the allocation; 0 when it is wired (or already was), else the
    /// call's `errno`. A freed allocation is not asked for.
    func lock(_ calls: Qwen4MemoryLockCalls) -> Int32 {
        mutex.withLock {
            guard !freed else { return EINVAL }
            guard lockedWith == nil else { return 0 }
            let result = calls.lock(UnsafeRawPointer(pointer), byteCount)
            if result == 0 { lockedWith = calls }
            return result
        }
    }

    func unlock() {
        mutex.withLock {
            if let calls = lockedWith, !freed { _ = calls.unlock(UnsafeRawPointer(pointer), byteCount) }
            lockedWith = nil
        }
    }

    /// Unwires and deallocates: the adopting array's finalizer. A second
    /// call does nothing.
    func free() {
        let first: Bool = mutex.withLock {
            guard !freed else { return false }
            if let calls = lockedWith { _ = calls.unlock(UnsafeRawPointer(pointer), byteCount) }
            lockedWith = nil
            freed = true
            return true
        }
        if first { release(pointer, byteCount) }
    }
}

/// The allocations a model's resident weights were adopted from, collected
/// as they are read.
final class Qwen4RegionCollector: @unchecked Sendable {
    let kind: String
    private let mutex = NSLock()
    private var collected = [Qwen4LockableRegion]()

    init(kind: String) { self.kind = kind }

    /// `pointer`'s region, freed as ``Qwen4HostAllocation`` made it.
    func add(
        _ pointer: UnsafeMutableRawPointer, byteCount: Int, resident: Bool
    ) -> Qwen4LockableRegion {
        let region = Qwen4LockableRegion(
            pointer: pointer, byteCount: byteCount, kind: kind,
            release: { Qwen4HostAllocation.free($0, byteCount: $1, resident: resident) })
        mutex.withLock { collected.append(region) }
        return region
    }

    /// Collects a region already constructed (for example, a read-only
    /// file-backed mapping whose finalizer calls `munmap`).
    func add(_ region: Qwen4LockableRegion) {
        mutex.withLock { collected.append(region) }
    }

    var regions: [Qwen4LockableRegion] { mutex.withLock { collected } }
}

/// What a model asked to keep in memory of its resident weights, and what the
/// system granted.
public struct Qwen4WeightLockOutcome: Sendable, Equatable {
    /// The kinds asked for, in the dial's order: `layerDense`, `finalMixer`,
    /// `head`, then `heldExperts` (the held pool's slabs).
    public let kinds: [String]
    public let requestedBytes: Int
    public let requestedRegions: Int
    public let lockedBytes: Int
    public let lockedRegions: Int
    /// The bytes kept, by kind.
    public let lockedBytesByKind: [String: Int]
    /// The first refusal, `NAME (errno): description`; nil when none.
    public let error: String?
    /// `RLIMIT_MEMLOCK`'s soft limit after any raise; nil for unlimited.
    public let memlockLimitBytes: UInt64?

    public init(
        kinds: [String], requestedBytes: Int, requestedRegions: Int, lockedBytes: Int,
        lockedRegions: Int, lockedBytesByKind: [String: Int] = [:], error: String?,
        memlockLimitBytes: UInt64?
    ) {
        self.kinds = kinds
        self.requestedBytes = requestedBytes
        self.requestedRegions = requestedRegions
        self.lockedBytes = lockedBytes
        self.lockedRegions = lockedRegions
        self.lockedBytesByKind = lockedBytesByKind
        self.error = error
        self.memlockLimitBytes = memlockLimitBytes
    }

    public var isComplete: Bool { requestedRegions > 0 && lockedRegions == requestedRegions }

    /// Wires every live region of `regions` with `calls`, after raising the
    /// soft `RLIMIT_MEMLOCK` to what it needs (these regions and
    /// `alreadyLockedBytes` the process keeps wired by an earlier request)
    /// where the hard limit allows. A refusal is recorded and the rest are
    /// still asked for: each region is granted or refused on its own.
    static func lock(
        _ regions: [Qwen4LockableRegion], calls: Qwen4MemoryLockCalls,
        alreadyLockedBytes: Int = 0
    ) -> Qwen4WeightLockOutcome {
        let live = regions.filter { !$0.isFreed }
        let requested = live.reduce(0) { $0 + $1.byteCount }
        let needed = UInt64(requested + Swift.max(0, alreadyLockedBytes))
        var limit = calls.memlockLimit()
        if let current = limit.current, current < needed {
            let wanted = limit.maximum.map { Swift.min($0, needed) } ?? needed
            if wanted > current, calls.raiseMemlockLimit(wanted) { limit = calls.memlockLimit() }
        }
        var firstError: String?
        for region in live {
            let result = region.lock(calls)
            if result != 0, firstError == nil { firstError = describe(result) }
        }
        return state(of: live, error: firstError, memlockLimitBytes: limit.current)
    }

    /// What `regions` ask and hold now, live ones only: the outcome of a
    /// request still in force, after some of its regions were freed or new
    /// ones joined it. `error` is the first refusal the request met.
    static func state(
        of regions: [Qwen4LockableRegion], error: String?, memlockLimitBytes: UInt64?
    ) -> Qwen4WeightLockOutcome {
        let live = regions.filter { !$0.isFreed }
        var kinds = [String]()
        var byKind = [String: Int]()
        var locked = 0
        var lockedRegions = 0
        for region in live {
            if !kinds.contains(region.kind) { kinds.append(region.kind) }
            if region.isLocked {
                locked += region.byteCount
                lockedRegions += 1
                byKind[region.kind, default: 0] += region.byteCount
            }
        }
        return Qwen4WeightLockOutcome(
            kinds: kinds, requestedBytes: live.reduce(0) { $0 + $1.byteCount },
            requestedRegions: live.count, lockedBytes: locked, lockedRegions: lockedRegions,
            lockedBytesByKind: byKind, error: error, memlockLimitBytes: memlockLimitBytes)
    }

    /// Two requests as one: the resident weights' and the held pool's.
    public static func merged(
        _ first: Qwen4WeightLockOutcome?, _ second: Qwen4WeightLockOutcome?
    ) -> Qwen4WeightLockOutcome? {
        guard let first else { return second }
        guard let second else { return first }
        var kinds = first.kinds
        for kind in second.kinds where !kinds.contains(kind) { kinds.append(kind) }
        return Qwen4WeightLockOutcome(
            kinds: kinds, requestedBytes: first.requestedBytes + second.requestedBytes,
            requestedRegions: first.requestedRegions + second.requestedRegions,
            lockedBytes: first.lockedBytes + second.lockedBytes,
            lockedRegions: first.lockedRegions + second.lockedRegions,
            lockedBytesByKind: first.lockedBytesByKind.merging(
                second.lockedBytesByKind, uniquingKeysWith: +),
            error: first.error ?? second.error,
            memlockLimitBytes: second.memlockLimitBytes ?? first.memlockLimitBytes)
    }

    static func describe(_ code: Int32) -> String {
        let names: [Int32: String] = [
            ENOMEM: "ENOMEM", EAGAIN: "EAGAIN", EPERM: "EPERM", EINVAL: "EINVAL",
            ENOTSUP: "ENOTSUP",
        ]
        let name = names[code] ?? "errno"
        return "\(name) (\(code)): \(String(cString: strerror(code)))"
    }
}

import Darwin
import Foundation

/// One file byte range to prefetch into the OS buffer cache via `F_RDADVISE`
/// before wiring mapped weight pages.
public struct FileAdviseRange: Sendable, Equatable {
    public var reference: String
    public var offset: UInt64
    public var byteCount: Int

    public init(reference: String, offset: UInt64, byteCount: Int) {
        self.reference = reference
        self.offset = offset
        self.byteCount = byteCount
    }
}

/// What a parallel `F_RDADVISE` pass submitted to the kernel.
public struct ReadAdviseOutcome: Sendable, Equatable {
    public let filesAdvised: Int
    public let rangesAdvised: Int
    public let advisedBytes: Int
    public let errors: Int

    public init(filesAdvised: Int, rangesAdvised: Int, advisedBytes: Int, errors: Int) {
        self.filesAdvised = filesAdvised
        self.rangesAdvised = rangesAdvised
        self.advisedBytes = advisedBytes
        self.errors = errors
    }
}

/// The calls that keep a range of pages in physical memory, so the system
/// neither pages them out nor compresses them. The product uses the system's
/// `mlock(2)` and `munlock(2)`; a test states its own, to see a refusal.
///
/// On Apple silicon / XNU, `mlock` wires the pages of the range, and a wired
/// page is neither paged out nor taken by the memory compressor. XNU checks a
/// wire against `RLIMIT_MEMLOCK` and against `vm_per_task_user_wire_limit` and
/// `vm_global_user_wire_limit`; over either, the call fails with `ENOMEM` or
/// `EAGAIN` and nothing is wired.
public struct MemoryLockCalls: Sendable {
    /// Wires `count` bytes at `address`; 0, or the `errno` of the refusal.
    public var lock: @Sendable (UnsafeRawPointer, Int) -> Int32
    /// Unwires them; 0, or the `errno`.
    public var unlock: @Sendable (UnsafeRawPointer, Int) -> Int32
    /// `RLIMIT_MEMLOCK`'s soft and hard limits; nil for unlimited.
    public var memlockLimit: @Sendable () -> (current: UInt64?, maximum: UInt64?)
    /// Raises the soft limit to `bytes`; whether the system took it.
    public var raiseMemlockLimit: @Sendable (UInt64) -> Bool
    /// Whether `lock` may be invoked concurrently across worker threads.
    /// `true` for ``system``; `false` by default for custom test hooks whose
    /// closures expect sequential invocation.
    public var supportsConcurrentLock: Bool

    public init(
        lock: @escaping @Sendable (UnsafeRawPointer, Int) -> Int32,
        unlock: @escaping @Sendable (UnsafeRawPointer, Int) -> Int32,
        memlockLimit: @escaping @Sendable () -> (current: UInt64?, maximum: UInt64?) = {
            (nil, nil)
        },
        raiseMemlockLimit: @escaping @Sendable (UInt64) -> Bool = { _ in false },
        supportsConcurrentLock: Bool = false
    ) {
        self.lock = lock
        self.unlock = unlock
        self.memlockLimit = memlockLimit
        self.raiseMemlockLimit = raiseMemlockLimit
        self.supportsConcurrentLock = supportsConcurrentLock
    }

    public static let system = MemoryLockCalls(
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
        },
        supportsConcurrentLock: true)
}

/// One host allocation an array adopted, which may be kept in memory. Its
/// array's finalizer frees it through ``free()``, which unwires it first, so
/// a freed allocation is never left wired.
public final class LockableRegion: @unchecked Sendable {
    public let pointer: UnsafeMutableRawPointer
    public let byteCount: Int
    public let kind: String
    private let mutex = NSLock()
    private var lockedWith: MemoryLockCalls?
    private var freed = false
    /// Gives the memory back: `deallocate()` for an allocation the caller
    /// made, `munmap` for one ``anonymous(byteCount:kind:)`` mapped.
    private let release: (UnsafeMutableRawPointer, Int) -> Void

    public init(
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
    public static func anonymous(byteCount: Int, kind: String) -> LockableRegion? {
        let page = Int(vm_page_size)
        let clamped = Swift.max(0, byteCount)
        let padded = clamped.addingReportingOverflow(page - 1)
        guard !padded.overflow else { return nil }
        let length = Swift.max(page, (padded.partialValue / page) * page)
        guard
            let mapped = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0),
            mapped != MAP_FAILED
        else { return nil }
        return LockableRegion(
            pointer: mapped, byteCount: length, kind: kind,
            release: { pointer, count in _ = munmap(pointer, count) })
    }

    public var isFreed: Bool { mutex.withLock { freed } }
    public var isLocked: Bool { mutex.withLock { lockedWith != nil } }

    /// Wires the allocation; 0 when it is wired (or already was), else the
    /// call's `errno`. A freed allocation is not asked for.
    @discardableResult
    public func lock(_ calls: MemoryLockCalls) -> Int32 {
        mutex.withLock {
            guard !freed else { return EINVAL }
            guard lockedWith == nil else { return 0 }
            let result = calls.lock(UnsafeRawPointer(pointer), byteCount)
            if result == 0 { lockedWith = calls }
            return result
        }
    }

    public func unlock() {
        mutex.withLock {
            if let calls = lockedWith, !freed {
                _ = calls.unlock(UnsafeRawPointer(pointer), byteCount)
            }
            lockedWith = nil
        }
    }

    /// Unwires and deallocates: the adopting array's finalizer. A second
    /// call does nothing.
    public func free() {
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
public final class RegionCollector: @unchecked Sendable {
    public let kind: String
    private let mutex = NSLock()
    private var collected = [LockableRegion]()

    public init(kind: String) { self.kind = kind }

    /// Collects a new region with a custom release handler.
    public func add(
        _ pointer: UnsafeMutableRawPointer, byteCount: Int,
        release: @escaping (UnsafeMutableRawPointer, Int) -> Void
    ) -> LockableRegion {
        let region = LockableRegion(
            pointer: pointer, byteCount: byteCount, kind: kind, release: release)
        mutex.withLock { collected.append(region) }
        return region
    }

    /// Collects a region already constructed (for example, a read-only
    /// file-backed mapping whose finalizer calls `munmap`).
    public func add(_ region: LockableRegion) {
        mutex.withLock { collected.append(region) }
    }

    public var regions: [LockableRegion] { mutex.withLock { collected } }

    public func removeAll() {
        mutex.withLock { collected.removeAll(keepingCapacity: false) }
    }
}

/// What a model asked to keep in memory of its resident weights, and what the
/// system granted.
public struct MemoryLockOutcome: Sendable, Equatable {
    /// The kinds asked for, in priority order (for example `layerDense`,
    /// `finalMixer`, `head`, then `heldExperts`).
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

    /// Default upper bound on worker threads for parallel `F_RDADVISE` and
    /// concurrent `mlock`.
    public static var defaultConcurrency: Int {
        Swift.max(1, Swift.min(8, ProcessInfo.processInfo.activeProcessorCount))
    }

    /// Maximum single `radvisory.ra_count` chunk (1 GiB, well within `Int32.max`).
    static let maxAdviseChunkBytes = 1 << 30

    /// Issues `fcntl(F_RDADVISE)` for `byteCount` bytes at `offset` on `descriptor`,
    /// chunking to `maxAdviseChunkBytes`. Returns `0` on success or `errno`.
    public static func systemReadAdvise(
        descriptor: Int32, offset: UInt64, byteCount: Int
    ) -> Int32 {
        guard byteCount > 0 else { return 0 }
        var remaining = byteCount
        var currentOffset = offset
        while remaining > 0 {
            let chunk = Swift.min(remaining, maxAdviseChunkBytes)
            guard let off = off_t(exactly: currentOffset) else { return EINVAL }
            var advisory = radvisory(ra_offset: off, ra_count: Int32(chunk))
            if fcntl(descriptor, F_RDADVISE, &advisory) == -1 {
                return errno
            }
            currentOffset += UInt64(chunk)
            remaining -= chunk
        }
        return 0
    }

    /// Groups `ranges` by file reference, merges adjacent/overlapping spans,
    /// and optionally caps total advised bytes to `maxBytes` (to stay within a
    /// finite `RLIMIT_MEMLOCK`).
    public static func coalesceAdviseRanges(
        _ ranges: [FileAdviseRange], maxBytes: Int? = nil
    ) -> [(reference: String, spans: [(offset: UInt64, byteCount: Int)])] {
        var order = [String]()
        var byFile = [String: [(offset: UInt64, byteCount: Int)]]()
        for range in ranges where range.byteCount > 0 {
            if byFile[range.reference] == nil { order.append(range.reference) }
            byFile[range.reference, default: []].append((range.offset, range.byteCount))
        }
        var budget = maxBytes
        var grouped = [(reference: String, spans: [(offset: UInt64, byteCount: Int)])]()
        grouped.reserveCapacity(order.count)
        for reference in order {
            if let remaining = budget, remaining <= 0 { break }
            let sorted = byFile[reference]!.sorted {
                $0.offset == $1.offset ? $0.byteCount < $1.byteCount : $0.offset < $1.offset
            }
            var merged = [(offset: UInt64, byteCount: Int)]()
            for span in sorted {
                let end = span.offset &+ UInt64(span.byteCount)
                if let last = merged.last {
                    let lastEnd = last.offset &+ UInt64(last.byteCount)
                    if span.offset <= lastEnd {
                        let newEnd = Swift.max(lastEnd, end)
                        let diff = newEnd &- last.offset
                        if let clamped = Int(exactly: diff) {
                            merged[merged.count - 1].byteCount = clamped
                            continue
                        }
                    }
                }
                merged.append(span)
            }
            var bounded = [(offset: UInt64, byteCount: Int)]()
            for span in merged {
                if let remaining = budget {
                    guard remaining > 0 else { break }
                    let take = Swift.min(remaining, span.byteCount)
                    bounded.append((span.offset, take))
                    budget = remaining - take
                } else {
                    bounded.append(span)
                }
            }
            if !bounded.isEmpty {
                grouped.append((reference, bounded))
            }
        }
        return grouped
    }

    /// Runs `body(index)` for every index in `0..<count` using at most
    /// `maxConcurrency` concurrent worker threads.
    private static func runBounded(
        count: Int, maxConcurrency: Int, _ body: @escaping @Sendable (Int) -> Void
    ) {
        guard count > 0 else { return }
        let workers = Swift.max(1, Swift.min(maxConcurrency, count))
        if workers == 1 {
            for index in 0..<count { body(index) }
            return
        }
        final class Cursor: @unchecked Sendable {
            private let lock = NSLock()
            private var next = 0
            private let limit: Int
            init(limit: Int) { self.limit = limit }
            func take() -> Int? {
                lock.lock()
                defer { lock.unlock() }
                guard next < limit else { return nil }
                let value = next
                next += 1
                return value
            }
        }
        let cursor = Cursor(limit: count)
        let group = DispatchGroup()
        let queue = DispatchQueue.global(qos: .userInitiated)
        for _ in 0..<workers {
            group.enter()
            queue.async {
                defer { group.leave() }
                while let index = cursor.take() {
                    body(index)
                }
            }
        }
        group.wait()
    }

    /// Submits `F_RDADVISE` across `ranges` in parallel with bounded concurrency.
    /// `withDescriptor` opens a descriptor for a file reference, passes it to the
    /// body, and closes it on return. Advisory only: errors are recorded in the
    /// returned outcome and never thrown.
    @discardableResult
    public static func readAdvise(
        ranges: [FileAdviseRange],
        withDescriptor: @escaping @Sendable (String, (Int32) throws -> Void) throws -> Void,
        maxBytes: Int? = nil,
        maxConcurrency: Int = defaultConcurrency,
        advise: @escaping @Sendable (Int32, UInt64, Int) -> Int32 = {
            MemoryLockOutcome.systemReadAdvise(descriptor: $0, offset: $1, byteCount: $2)
        }
    ) -> ReadAdviseOutcome {
        let grouped = coalesceAdviseRanges(ranges, maxBytes: maxBytes)
        guard !grouped.isEmpty else {
            return ReadAdviseOutcome(filesAdvised: 0, rangesAdvised: 0, advisedBytes: 0, errors: 0)
        }
        final class Accumulator: @unchecked Sendable {
            let lock = NSLock()
            var files = 0
            var spans = 0
            var bytes = 0
            var errors = 0
        }
        let acc = Accumulator()
        runBounded(count: grouped.count, maxConcurrency: maxConcurrency) { fileIndex in
            let item = grouped[fileIndex]
            var fileSpans = 0
            var fileBytes = 0
            var fileErrors = 0
            var opened = false
            do {
                try withDescriptor(item.reference) { descriptor in
                    opened = true
                    for span in item.spans {
                        let rc = advise(descriptor, span.offset, span.byteCount)
                        if rc == 0 {
                            fileSpans += 1
                            fileBytes += span.byteCount
                        } else {
                            fileErrors += 1
                        }
                    }
                }
            } catch {
                fileErrors += 1
            }
            acc.lock.lock()
            if opened && fileSpans > 0 { acc.files += 1 }
            acc.spans += fileSpans
            acc.bytes += fileBytes
            acc.errors += fileErrors
            acc.lock.unlock()
        }
        return ReadAdviseOutcome(
            filesAdvised: acc.files, rangesAdvised: acc.spans, advisedBytes: acc.bytes,
            errors: acc.errors)
    }

    /// Wires every live region of `regions` with `calls`, after raising the
    /// soft `RLIMIT_MEMLOCK` to what it needs (these regions and
    /// `alreadyLockedBytes` the process keeps wired by an earlier request)
    /// where the hard limit allows. When `adviseRanges` and `withDescriptor`
    /// are supplied, issues parallel `F_RDADVISE` ahead of wiring. Regions that
    /// fit within the effective `RLIMIT_MEMLOCK` are wired concurrently with
    /// bounded concurrency when `calls.supportsConcurrentLock` is true; any
    /// tail beyond a finite `lockLimit` runs sequentially in priority order so
    /// earlier kinds claim budget first and the first refusal matches input
    /// order deterministically.
    public static func lock(
        _ regions: [LockableRegion], calls: MemoryLockCalls,
        alreadyLockedBytes: Int = 0,
        adviseRanges: [FileAdviseRange] = [],
        withDescriptor: (@Sendable (String, (Int32) throws -> Void) throws -> Void)? = nil,
        maxConcurrency: Int = defaultConcurrency
    ) -> MemoryLockOutcome {
        let live = regions.filter { !$0.isFreed }
        let requested = live.reduce(0) { $0 + $1.byteCount }
        let already = UInt64(Swift.max(0, alreadyLockedBytes))
        let needed = UInt64(requested) &+ already
        var limit = calls.memlockLimit()
        if let current = limit.current, current < needed {
            let wanted = limit.maximum.map { Swift.min($0, needed) } ?? needed
            if wanted > current, calls.raiseMemlockLimit(wanted) { limit = calls.memlockLimit() }
        }
        let workers = calls.supportsConcurrentLock ? Swift.max(1, maxConcurrency) : 1
        if !adviseRanges.isEmpty, let withDescriptor {
            let advisableBytes: Int?
            if let current = limit.current {
                advisableBytes = current > already ? Int(clamping: current - already) : 0
            } else {
                advisableBytes = nil
            }
            _ = readAdvise(
                ranges: adviseRanges, withDescriptor: withDescriptor, maxBytes: advisableBytes,
                maxConcurrency: Swift.max(1, maxConcurrency))
        }
        // Only regions guaranteed to fit within a finite `RLIMIT_MEMLOCK` run
        // concurrently so earlier priority kinds never lose budget to later
        // ones; any tail beyond a finite limit runs sequentially in order.
        let concurrentCount: Int
        if workers <= 1 || live.count <= 1 {
            concurrentCount = 0
        } else if let current = limit.current, current < needed {
            var cumulative = already
            var prefix = 0
            for region in live {
                if region.isLocked {
                    prefix += 1
                    continue
                }
                let next = cumulative.addingReportingOverflow(UInt64(region.byteCount))
                guard !next.overflow, next.partialValue <= current else { break }
                cumulative = next.partialValue
                prefix += 1
            }
            concurrentCount = prefix
        } else {
            concurrentCount = live.count
        }

        final class ResultsBox: @unchecked Sendable {
            let lock = NSLock()
            var codes: [Int32]
            init(count: Int) { self.codes = [Int32](repeating: 0, count: count) }
            func set(_ index: Int, _ code: Int32) {
                guard code != 0 else { return }
                lock.lock()
                codes[index] = code
                lock.unlock()
            }
        }
        let results = ResultsBox(count: live.count)
        if concurrentCount > 1 {
            runBounded(count: concurrentCount, maxConcurrency: workers) { index in
                results.set(index, live[index].lock(calls))
            }
        } else if concurrentCount == 1 {
            results.set(0, live[0].lock(calls))
        }
        if concurrentCount < live.count {
            for index in concurrentCount..<live.count {
                results.set(index, live[index].lock(calls))
            }
        }
        var firstError: String?
        for code in results.codes where code != 0 {
            firstError = describe(code)
            break
        }
        return state(of: live, error: firstError, memlockLimitBytes: limit.current)
    }

    /// What `regions` ask and hold now, live ones only: the outcome of a
    /// request still in force, after some of its regions were freed or new
    /// ones joined it. `error` is the first refusal the request met.
    public static func state(
        of regions: [LockableRegion], error: String?, memlockLimitBytes: UInt64?
    ) -> MemoryLockOutcome {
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
        return MemoryLockOutcome(
            kinds: kinds, requestedBytes: live.reduce(0) { $0 + $1.byteCount },
            requestedRegions: live.count, lockedBytes: locked, lockedRegions: lockedRegions,
            lockedBytesByKind: byKind, error: error, memlockLimitBytes: memlockLimitBytes)
    }

    /// Two requests as one: for example resident weights and an expert slab pool.
    public static func merged(
        _ first: MemoryLockOutcome?, _ second: MemoryLockOutcome?
    ) -> MemoryLockOutcome? {
        guard let first else { return second }
        guard let second else { return first }
        var kinds = first.kinds
        for kind in second.kinds where !kinds.contains(kind) { kinds.append(kind) }
        return MemoryLockOutcome(
            kinds: kinds, requestedBytes: first.requestedBytes + second.requestedBytes,
            requestedRegions: first.requestedRegions + second.requestedRegions,
            lockedBytes: first.lockedBytes + second.lockedBytes,
            lockedRegions: first.lockedRegions + second.lockedRegions,
            lockedBytesByKind: first.lockedBytesByKind.merging(
                second.lockedBytesByKind, uniquingKeysWith: +),
            error: first.error ?? second.error,
            memlockLimitBytes: second.memlockLimitBytes ?? first.memlockLimitBytes)
    }

    public static func describe(_ code: Int32) -> String {
        let names: [Int32: String] = [
            ENOMEM: "ENOMEM", EAGAIN: "EAGAIN", EPERM: "EPERM", EINVAL: "EINVAL",
            ENOTSUP: "ENOTSUP",
        ]
        let name = names[code] ?? "errno"
        return "\(name) (\(code)): \(String(cString: strerror(code)))"
    }
}

/// Namespace facade for Layer 1 physical-memory wiring (`mlock(2)` / `F_RDADVISE`).
public enum MemoryLock {
    public typealias Calls = MemoryLockCalls
    public typealias Region = LockableRegion
    public typealias Collector = RegionCollector
    public typealias Outcome = MemoryLockOutcome
    public typealias AdviseRange = FileAdviseRange
    public typealias AdviseOutcome = ReadAdviseOutcome

    public static var defaultConcurrency: Int { MemoryLockOutcome.defaultConcurrency }

    public static func systemReadAdvise(
        descriptor: Int32, offset: UInt64, byteCount: Int
    ) -> Int32 {
        MemoryLockOutcome.systemReadAdvise(
            descriptor: descriptor, offset: offset, byteCount: byteCount)
    }

    public static func coalesceAdviseRanges(
        _ ranges: [FileAdviseRange], maxBytes: Int? = nil
    ) -> [(reference: String, spans: [(offset: UInt64, byteCount: Int)])] {
        MemoryLockOutcome.coalesceAdviseRanges(ranges, maxBytes: maxBytes)
    }

    @discardableResult
    public static func readAdvise(
        ranges: [FileAdviseRange],
        withDescriptor: @escaping @Sendable (String, (Int32) throws -> Void) throws -> Void,
        maxBytes: Int? = nil,
        maxConcurrency: Int = defaultConcurrency,
        advise: @escaping @Sendable (Int32, UInt64, Int) -> Int32 = {
            MemoryLockOutcome.systemReadAdvise(descriptor: $0, offset: $1, byteCount: $2)
        }
    ) -> ReadAdviseOutcome {
        MemoryLockOutcome.readAdvise(
            ranges: ranges, withDescriptor: withDescriptor, maxBytes: maxBytes,
            maxConcurrency: maxConcurrency, advise: advise)
    }

    public static func lock(
        _ regions: [LockableRegion], calls: MemoryLockCalls = .system,
        alreadyLockedBytes: Int = 0,
        adviseRanges: [FileAdviseRange] = [],
        withDescriptor: (@Sendable (String, (Int32) throws -> Void) throws -> Void)? = nil,
        maxConcurrency: Int = defaultConcurrency
    ) -> MemoryLockOutcome {
        MemoryLockOutcome.lock(
            regions, calls: calls, alreadyLockedBytes: alreadyLockedBytes,
            adviseRanges: adviseRanges, withDescriptor: withDescriptor,
            maxConcurrency: maxConcurrency)
    }

    public static func state(
        of regions: [LockableRegion], error: String?, memlockLimitBytes: UInt64?
    ) -> MemoryLockOutcome {
        MemoryLockOutcome.state(of: regions, error: error, memlockLimitBytes: memlockLimitBytes)
    }

    public static func merged(
        _ first: MemoryLockOutcome?, _ second: MemoryLockOutcome?
    ) -> MemoryLockOutcome? {
        MemoryLockOutcome.merged(first, second)
    }
}

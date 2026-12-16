import Foundation
import Metal
import StorageCore

/// Configuration for the native Qwen4 Metal driver primitives:
///
/// 1. `unretainedCommandBuffers`: `makeCommandBufferWithUnretainedReferences()`,
///    skipping per-resource Objective-C retain/release on every dispatch. Every
///    bound buffer, pipeline, and event MUST stay strongly referenced in Swift
///    until GPU completion.
/// 2. `untrackedBuffers`: `.hazardTrackingModeUntracked` on native workspaces,
///    weight wrappers, state buffers, and scratch buffers, skipping per-buffer
///    driver hazard tables. All intra-encoder and cross-command-buffer ordering
///    is explicit (`memoryBarrier(scope: .buffers)` and `MTLEvent`).
/// 3. `concurrentEncoders`: `makeComputeCommandEncoder(dispatchType: .concurrent)`
///    with explicit `memoryBarrier(scope: .buffers)` between dependent dispatches,
///    overlapping independent dispatches (split-back gate/up runs, multi-row QSA
///    combines, MTP input norms, and rollback GDN recurrences).
/// 4. `staticResidencySet`: a single queue-level `MTLResidencySet` (macOS 15+ /
///    iOS 18+, Metal 3) holding permanent weights, workspaces, and bound slabs,
///    attached to `Kernels.queue` and committed only on load,
///    `makeRows()`/`releaseRows()`, or slab-pointer changes -- never per token.
///    Defaults to queue-only (`requestResidency == false`) so native weight
///    wrappers do not hard-wire across MLX's own prefill or `mtpCatchUp`
///    command buffers; opt-in `requestResidency == true` enables explicit
///    `requestResidency()` and lazy idle-refresh (MLX `#4609`), called outside
///    locks (MLX `#5130`).
/// Selection of dense multi-row matrix multiply kernel path for `M = 5...8`
/// verify passes (`M = 1...4` always uses the bit-identical scalar `qmv` path
/// per `DECISIONS.md` entry 4).
enum Qwen4NativeRowsMatmulMode: String, Sendable, Equatable {
    /// Read-once scalar `qmv` (`q4n_rows_t`), bit-identical to single-row decode.
    case qmv
    /// `simdgroup_float8x8` (`q4n_rows_mma`) for `M = 5...8`.
    case mma
    /// Metal 4.0 `mpp::tensor_ops::matmul2d` NAX path for `M = 5...8` on
    /// `.apple10` GPUs (cleanly falls back to `mma`/`qmv` on non-Apple10 GPUs
    /// unless forced in tests).
    case nax
    /// Runtime selection (`MINIRUN_QWEN4_NATIVE_ROWS_MATMUL=auto`): NAX on
    /// `.apple10` (macOS 26+ / iOS 26+), read-once `qmv` on earlier GPUs.
    case auto
}

struct Qwen4NativeDriverConfig: Sendable, Equatable {
    var unretainedCommandBuffers: Bool
    var untrackedBuffers: Bool
    var concurrentEncoders: Bool
    var staticResidencySet: Bool
    var requestResidency: Bool
    /// Seconds of inactivity before ``Qwen4NativeResidency/refreshIfIdle(now:)``
    /// renews residency via `requestResidency()` (macOS drops residency after
    /// ~2 s of GPU idle, MLX `#4609`).
    var idleRefreshSeconds: Double
    /// Dense matmul kernel path for `M = 5...8` verify passes (`MINIRUN_QWEN4_NATIVE_ROWS_MATMUL`).
    var rowsMatmulMode: Qwen4NativeRowsMatmulMode

    /// Proven-safe default: untracked buffers + explicit `MTLEvent` ordering,
    /// concurrent compute encoders + explicit `memoryBarrier(scope: .buffers)`,
    /// and a static queue-only `MTLResidencySet` attached to `Kernels.queue`.
    ///
    /// `requestResidency` is default off (`queue-only`): attaching the
    /// residency set to `Kernels.queue` keeps buffers resident for native
    /// command buffers without hard-wiring ~8 GB of `bytesNoCopy` wrappers
    /// across MLX's own prefill and `mtpCatchUp` command buffers, preventing
    /// Metal GPU working-set starvation on memory-constrained devices (such as
    /// the 12 GB iPad mini `0C22DC76` / `CF5DCB29` crashes).
    /// `MINIRUN_QWEN4_NATIVE_RESIDENCY=1` still opts in to explicit
    /// `requestResidency()` and lazy idle-refresh for ablation.
    ///
    /// `unretainedCommandBuffers` stays default off: on M1 Max (macOS 27.2.1)
    /// under `held = 18` with hit-while-miss overlap (`ov = 1`), retained
    /// command buffers match throughput within spread without unretained
    /// lifetime risk.
    static let `default` = Qwen4NativeDriverConfig(
        unretainedCommandBuffers: false,
        untrackedBuffers: true,
        concurrentEncoders: true,
        staticResidencySet: true,
        requestResidency: false,
        idleRefreshSeconds: 1.5,
        rowsMatmulMode: .qmv)

    /// Pre-change driver behavior (retained CBs, tracked buffers, serial
    /// encoders, no residency set), used in differential parity tests.
    static let legacy = Qwen4NativeDriverConfig(
        unretainedCommandBuffers: false,
        untrackedBuffers: false,
        concurrentEncoders: false,
        staticResidencySet: false,
        requestResidency: false,
        idleRefreshSeconds: 1.5,
        rowsMatmulMode: .qmv)

    /// Resolves ``default`` with optional `MINIRUN_QWEN4_NATIVE_*` overrides
    /// for controlled ablation (`0`/`1`; `MINIRUN_QWEN4_NATIVE_RESIDENCY` also
    /// accepts `queue-only` to attach the residency set without
    /// `requestResidency()`).
    static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen4NativeDriverConfig {
        var config = Self.default
        func flag(_ key: String) -> Bool? {
            guard let raw = env[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                !raw.isEmpty
            else { return nil }
            switch raw {
            case "1", "true", "yes", "on": return true
            case "0", "false", "no", "off": return false
            default: return nil
            }
        }
        if let v = flag("MINIRUN_QWEN4_NATIVE_UNRETAINED") { config.unretainedCommandBuffers = v }
        if let v = flag("MINIRUN_QWEN4_NATIVE_UNTRACKED") { config.untrackedBuffers = v }
        if let v = flag("MINIRUN_QWEN4_NATIVE_CONCURRENT") { config.concurrentEncoders = v }
        if let raw = env["MINIRUN_QWEN4_NATIVE_RESIDENCY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        {
            if raw == "queue-only" || raw == "queue_only" {
                config.staticResidencySet = true
                config.requestResidency = false
            } else if let v = flag("MINIRUN_QWEN4_NATIVE_RESIDENCY") {
                config.staticResidencySet = v
                config.requestResidency = v
            }
        }
        if let raw = env["MINIRUN_QWEN4_NATIVE_ROWS_MATMUL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            let parsed = Qwen4NativeRowsMatmulMode(rawValue: raw)
        {
            config.rowsMatmulMode = parsed
        }
        return config
    }
}

/// Queue-level static `MTLResidencySet` manager for ``Qwen4NativeLayer/Kernels``.
///
/// Tracks permanent Metal buffers with reference counts so shared buffers
/// (e.g. a shared `Workspace` or deduplicated weight wrappers) are added once
/// and removed only when their last owner unregisters. Mutations are batched
/// and committed only on structural lifecycle events (pass/head/MTP init,
/// `makeRows()`, `releaseRows()`, slab-pointer replacement, or teardown), never
/// per decode or verify step.
final class Qwen4NativeResidency: @unchecked Sendable {
    private struct Entry {
        let buffer: MTLBuffer
        let allocatedSize: UInt64
        var count: Int
        var resident: Bool
    }

    private let lock = NSLock()
    /// Holds `MTLResidencySet` on macOS 15+ / iOS 18+ when the device supports
    /// Metal 3 and reports a non-zero working set limit; nil otherwise.
    private var storage: AnyObject?
    private let requestResidencyEnabled: Bool
    private let capacityBytes: UInt64
    private let idleRefreshNanos: UInt64
    private var entries: [ObjectIdentifier: Entry] = [:]
    private var residentBytes: UInt64 = 0
    private var lastActivityNanos: UInt64 = 0
    private var dirty = false
    private var tornDown = false

    // Telemetry for tests and diagnostics.
    private var _commitCount = 0
    private var _refreshCount = 0
    private var _requestResidencyCount = 0

    var isActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return storage != nil && !tornDown
    }

    var commitCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _commitCount
    }

    var refreshCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _refreshCount
    }

    var requestResidencyCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _requestResidencyCount
    }

    var allocationCount: Int {
        lock.lock()
        defer { lock.unlock() }
        if #available(macOS 15.0, iOS 18.0, *), let set = storage as? MTLResidencySet {
            return set.allocationCount
        }
        return 0
    }

    var trackedResidentBytes: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return residentBytes
    }

    init?(
        device: MTLDevice,
        queue: MTLCommandQueue,
        requestResidency: Bool,
        idleRefreshSeconds: Double,
        initialCapacity: Int = 256
    ) {
        guard #available(macOS 15.0, iOS 18.0, *) else { return nil }
        guard device.supportsFamily(.metal3) else { return nil }
        let ceiling = device.recommendedMaxWorkingSetSize
        guard ceiling > 0 else { return nil }
        let descriptor = MTLResidencySetDescriptor()
        descriptor.initialCapacity = Swift.max(16, initialCapacity)
        guard let set = try? device.makeResidencySet(descriptor: descriptor) else {
            return nil
        }
        queue.addResidencySet(set)
        self.storage = set
        self.requestResidencyEnabled = requestResidency
        self.capacityBytes = ceiling
        self.idleRefreshNanos = UInt64(Swift.max(0.0, idleRefreshSeconds) * 1e9)
        self.lastActivityNanos = MonotonicClock.now()
    }

    /// Adds `buffers` (deduplicated and reference-counted) and commits once
    /// if `commit` is true and the set changed.
    func add(_ buffers: [MTLBuffer], commit: Bool = true) {
        replace(removing: [], adding: buffers, commit: commit)
    }

    /// Decrements reference counts for `buffers`, removing those reaching zero,
    /// and commits once if `commit` is true and the set changed.
    func remove(_ buffers: [MTLBuffer], commit: Bool = true) {
        replace(removing: buffers, adding: [], commit: commit)
    }

    /// Atomically applies removals and additions in a single residency set
    /// update, calling `commit()` at most once and calling `requestResidency()`
    /// outside the lock.
    func replace(removing: [MTLBuffer], adding: [MTLBuffer], commit: Bool = true) {
        guard #available(macOS 15.0, iOS 18.0, *) else { return }
        var setToRequest: MTLResidencySet?
        var setToEnd: MTLResidencySet?
        lock.lock()
        guard !tornDown, let set = storage as? MTLResidencySet else {
            lock.unlock()
            return
        }
        for buffer in removing {
            let key = ObjectIdentifier(buffer)
            guard var entry = entries[key] else { continue }
            entry.count -= 1
            if entry.count <= 0 {
                entries.removeValue(forKey: key)
                if entry.resident {
                    set.removeAllocation(entry.buffer)
                    residentBytes = residentBytes >= entry.allocatedSize
                        ? residentBytes - entry.allocatedSize : 0
                    dirty = true
                }
            } else {
                entries[key] = entry
            }
        }
        for buffer in adding {
            let key = ObjectIdentifier(buffer)
            if var existing = entries[key] {
                existing.count += 1
                entries[key] = existing
                continue
            }
            let size = UInt64(Swift.max(0, buffer.allocatedSize))
            let fits: Bool
            if size == 0 {
                fits = true
            } else {
                let (next, overflow) = residentBytes.addingReportingOverflow(size)
                fits = !overflow && next <= capacityBytes
            }
            if fits {
                set.addAllocation(buffer)
                residentBytes &+= size
                dirty = true
            }
            entries[key] = Entry(buffer: buffer, allocatedSize: size, count: 1, resident: fits)
        }
        if commit && dirty {
            set.commit()
            dirty = false
            _commitCount += 1
            lastActivityNanos = MonotonicClock.now()
            if requestResidencyEnabled {
                if !entries.isEmpty {
                    setToRequest = set
                } else {
                    setToEnd = set
                }
            }
        }
        lock.unlock()
        // Call `requestResidency()` / `endResidency()` outside `lock` (MLX #5130).
        if let setToRequest {
            setToRequest.requestResidency()
            lock.lock()
            if !tornDown { _requestResidencyCount += 1 }
            lock.unlock()
        }
        setToEnd?.endResidency()
    }

    /// Lazily renews residency at pass entry if GPU activity has been idle for
    /// at least `idleRefreshSeconds` (MLX `#4609`), without background threads
    /// or lock-held Metal calls (MLX `#5130`).
    func refreshIfIdle(now: UInt64 = MonotonicClock.now()) {
        guard #available(macOS 15.0, iOS 18.0, *) else { return }
        guard requestResidencyEnabled else { return }
        var setToRefresh: MTLResidencySet?
        lock.lock()
        if !tornDown, let set = storage as? MTLResidencySet, !entries.isEmpty {
            if now >= lastActivityNanos, (now &- lastActivityNanos) >= idleRefreshNanos {
                setToRefresh = set
            }
            lastActivityNanos = now
        }
        lock.unlock()
        if let setToRefresh {
            setToRefresh.requestResidency()
            lock.lock()
            if !tornDown {
                _refreshCount += 1
                _requestResidencyCount += 1
            }
            lock.unlock()
        }
    }

    /// Detaches the residency set from `queue`, ends residency if it was
    /// explicitly requested, and releases all allocation references. Idempotent.
    func teardown(from queue: MTLCommandQueue) {
        guard #available(macOS 15.0, iOS 18.0, *) else { return }
        let set: MTLResidencySet?
        lock.lock()
        guard !tornDown else {
            lock.unlock()
            return
        }
        tornDown = true
        set = storage as? MTLResidencySet
        storage = nil
        entries.removeAll(keepingCapacity: false)
        residentBytes = 0
        lock.unlock()
        if let set {
            queue.removeResidencySet(set)
            if requestResidencyEnabled {
                set.endResidency()
            }
            set.removeAllAllocations()
            set.commit()
        }
    }
}

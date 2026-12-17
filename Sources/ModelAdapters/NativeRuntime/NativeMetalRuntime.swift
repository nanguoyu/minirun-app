import CryptoKit
import Darwin
import Foundation
import Metal
import StorageCore

// Layer 3 of the cross-model engine: the Metal driver primitives a native
// decode pass of any model is built on. Layer 1 is `StorageCore` (files,
// reads, memory), Layer 2 is `ModelAdapters/ExpertCache` (routed-expert
// residency), and this layer owns what talks to Metal: the working-set
// accounting a residency set is sized by, the queue-level residency set, the
// binary-archive pipeline cache, and ``NativeMetalRuntime``, which holds one
// queue and its library for a model's native kernels.
//
// Qwen4's native layer was the first user of these and still names them by
// their Qwen4 aliases (`Qwen4NativeDriverPrimitives.swift`); the types are the
// same, so nothing it computes moved.

/// First-principles physical-item GPU working-set accounting shared by the
/// memory planners (`Qwen4DecodeRunner.effectiveResidencyCeilingBytes`) and the
/// native queue residency set (``NativeResidencySet``).
///
/// Every byte deducted from `MTLDevice.recommendedMaxWorkingSetSize` represents
/// a bounded, named physical runtime item rather than an arbitrary percentage
/// of working set or a device-model constant (`DECISIONS.md` entry 3):
///
/// 1. Live baseline before model load: `max(entryFootprintBytes, entryGPUAllocatedBytes)`
///    (process footprint and pre-existing Metal/UI/CoreAnimation GPU allocations).
/// 2. `metalPipelineAndQueueBytes` (`64 MiB`): compiled Metal shader libraries
///    and `MTLComputePipelineState`s (native layers, multi-row verify, head,
///    MTP, embed/PLE, read probe, MLX `metallib`), plus three concurrent
///    `MTLCommandQueue` ring buffers (`Kernels.queue`, MLX queue, `PassSample`)
///    and residency page-table metadata.
/// 3. `gpuQueueAndCompositorHeadroomBytes` (`192 MiB`): concurrent MLX `eval()`
///    and `PassSample` command-buffer execution scratch alongside native decode
///    and interactive foreground UI/CoreAnimation triple-buffered drawables and
///    Instruments surfaces sharing the GPU working set.
public enum NativeGPUResidencyAccounting {
    /// Compiled Metal shader libraries, pipeline states, and concurrent command
    /// queue ring-buffer / residency-table metadata (`64 MiB`).
    public static let metalPipelineAndQueueBytes: UInt64 = 64 << 20
    /// Concurrent non-native Metal command-buffer scratch (MLX + `PassSample`)
    /// and interactive UI/CoreAnimation compositor drawable headroom (`192 MiB`).
    public static let gpuQueueAndCompositorHeadroomBytes: UInt64 = 192 << 20
    /// Total fixed physical non-weight GPU working-set reserve (`256 MiB`).
    public static let nonWeightWorkingSetReserveBytes: UInt64 =
        metalPipelineAndQueueBytes + gpuQueueAndCompositorHeadroomBytes

    /// Live `MTLDevice.currentAllocatedSize` for `device` (or the default Metal
    /// device when nil), returning `0` in simulators or when no Metal device is
    /// available. Must be sampled *before* opening a model so model weights and
    /// `bytesNoCopy` wrappers are never double-counted.
    public static func currentGPUAllocatedBytes(device: MTLDevice? = nil) -> UInt64 {
        #if targetEnvironment(simulator)
            guard let device else { return 0 }
            return UInt64(Swift.max(0, device.currentAllocatedSize))
        #else
            guard let resolved = device ?? MTLCreateSystemDefaultDevice() else { return 0 }
            return UInt64(Swift.max(0, resolved.currentAllocatedSize))
        #endif
    }

    /// Total physical non-weight GPU working-set headroom deducted from
    /// `recommendedMaxWorkingSetSize`: live baseline (`max(entryFootprintBytes,
    /// entryGPUAllocatedBytes)`) plus the bounded runtime reserve
    /// (`nonWeightReserveBytes`). Saturates at `UInt64.max`.
    public static func totalReservedHeadroomBytes(
        entryFootprintBytes: UInt64,
        entryGPUAllocatedBytes: UInt64 = 0,
        nonWeightReserveBytes: UInt64 = nonWeightWorkingSetReserveBytes
    ) -> UInt64 {
        let baseline = Swift.max(entryFootprintBytes, entryGPUAllocatedBytes)
        let (total, overflow) = baseline.addingReportingOverflow(nonWeightReserveBytes)
        return overflow ? .max : total
    }

    /// What a GPU's `recommendedMaxWorkingSetSize` leaves for a turn's model
    /// weights, KV caches, and native buffers after deducting the live entry
    /// baseline (`max(entryFootprintBytes, entryGPUAllocatedBytes)`) and the
    /// bounded non-weight GPU working-set reserve. Preserves `nil` as `nil` and
    /// saturates at `0`.
    public static func effectiveResidencyCeilingBytes(
        _ residencyCeilingBytes: UInt64?,
        entryFootprintBytes: UInt64,
        entryGPUAllocatedBytes: UInt64 = 0,
        nonWeightReserveBytes: UInt64 = nonWeightWorkingSetReserveBytes
    ) -> UInt64? {
        guard let ceiling = residencyCeilingBytes else { return nil }
        let deduction = totalReservedHeadroomBytes(
            entryFootprintBytes: entryFootprintBytes,
            entryGPUAllocatedBytes: entryGPUAllocatedBytes,
            nonWeightReserveBytes: nonWeightReserveBytes)
        return residencySetCapacityBytes(
            recommendedWorkingSetBytes: ceiling,
            reservedHeadroomBytes: deduction)
    }

    /// Maximum bytes `NativeResidencySet` may pin in `Kernels.queue`'s
    /// `MTLResidencySet`, keeping `reservedHeadroomBytes` explicitly unpinned
    /// inside `recommendedWorkingSetBytes` for MLX's command queue,
    /// `PassSample`, compiled Metal pipelines, and system compositor surfaces.
    public static func residencySetCapacityBytes(
        recommendedWorkingSetBytes: UInt64,
        reservedHeadroomBytes: UInt64 = nonWeightWorkingSetReserveBytes
    ) -> UInt64 {
        recommendedWorkingSetBytes > reservedHeadroomBytes
            ? recommendedWorkingSetBytes - reservedHeadroomBytes
            : 0
    }
}

/// Queue-level static `MTLResidencySet` manager for a native pass's queue
/// (``NativeMetalRuntime``, and Qwen4's `Qwen4NativeLayer.Kernels`).
///
/// Tracks permanent Metal buffers with reference counts so shared buffers
/// (e.g. a shared `Workspace` or deduplicated weight wrappers) are added once
/// and removed only when their last owner unregisters. Mutations are batched
/// and committed only on structural lifecycle events (pass/head/MTP init,
/// `makeRows()`, `releaseRows()`, slab-pointer replacement, or teardown), never
/// per decode or verify step.
final class NativeResidencySet: @unchecked Sendable {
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

    var capacityLimitBytes: UInt64 {
        capacityBytes
    }

    init?(
        device: MTLDevice,
        queue: MTLCommandQueue,
        requestResidency: Bool,
        idleRefreshSeconds: Double,
        initialCapacity: Int = 256,
        reservedHeadroomBytes: UInt64 = NativeGPUResidencyAccounting.nonWeightWorkingSetReserveBytes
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
        self.capacityBytes = NativeGPUResidencyAccounting.residencySetCapacityBytes(
            recommendedWorkingSetBytes: ceiling,
            reservedHeadroomBytes: reservedHeadroomBytes)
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

/// Disk-backed `MTLBinaryArchive` cache for compiled native Metal compute
/// pipelines, keyed by MSL source SHA-256, compile options signature, Metal
/// device name, and OS build (`kern.osversion`).
///
/// Cache misses compile normally and add the pipeline to the archive; calling
/// ``flush()`` atomically serializes dirty archives to disk via a sibling temp
/// file and `rename(2)`. Corrupt archives are deleted and rebuilt transparently,
/// and read-only or sandboxed cache paths degrade cleanly to in-memory
/// compilation without throwing.
final class NativePipelineCache: @unchecked Sendable {
    let device: MTLDevice
    let label: String
    let cacheKey: String
    let archiveURL: URL?

    private let lock = NSLock()
    private let archive: MTLBinaryArchive?
    private let loadedFromDiskFlag: Bool
    private let corruptRecoveredFlag: Bool
    private var dirty = false
    private var addedCount = 0
    private var hitCount = 0
    private var missCount = 0
    private var serializedFlag = false

    struct Stats: Equatable, Sendable {
        let cacheKey: String
        let loadedFromDisk: Bool
        let corruptRecovered: Bool
        let serializedToDisk: Bool
        let hits: Int
        let misses: Int
    }

    var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return Stats(
            cacheKey: cacheKey,
            loadedFromDisk: loadedFromDiskFlag,
            corruptRecovered: corruptRecoveredFlag,
            serializedToDisk: serializedFlag,
            hits: hitCount,
            misses: missCount)
    }

    /// Default cache directory under the user's Caches directory.
    static func defaultDirectory() -> URL? {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("minirun-metal-pipelines", isDirectory: true)
    }

    /// Current OS build identifier (`kern.osversion`), falling back to
    /// `ProcessInfo.processInfo.operatingSystemVersionString`.
    static func currentOSBuild() -> String {
        if let build = Sysctl.string("kern.osversion"), !build.isEmpty {
            return build
        }
        return ProcessInfo.processInfo.operatingSystemVersionString
    }

    /// Computes a deterministic SHA-256 key over the MSL source, compile
    /// signature, Metal device name, and OS build.
    static func computeKey(
        source: String,
        compileSignature: String,
        deviceName: String,
        osBuild: String = currentOSBuild()
    ) -> String {
        var hasher = CryptoKit.SHA256()
        func feed(_ value: String) {
            var length = UInt64(value.utf8.count).littleEndian
            withUnsafeBytes(of: &length) { hasher.update(bufferPointer: $0) }
            hasher.update(data: Data(value.utf8))
        }
        // The archive format's tag. It predates the move out of Qwen4 and is
        // kept, so archives already on a device still hit.
        feed("qwen4-mtl-binarchive-v1")
        feed(source)
        feed(compileSignature)
        feed(deviceName)
        feed(osBuild)
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    init(
        device: MTLDevice,
        label: String,
        source: String,
        compileSignature: String,
        cacheDirectory: URL? = nil,
        osBuild: String = currentOSBuild()
    ) {
        self.device = device
        self.label = label
        let key = Self.computeKey(
            source: source,
            compileSignature: compileSignature,
            deviceName: device.name,
            osBuild: osBuild)
        self.cacheKey = key

        let baseDir = cacheDirectory ?? Self.defaultDirectory()
        let url = baseDir?.appendingPathComponent("\(label)-\(key.prefix(24)).binarchive")
        self.archiveURL = url

        var opened: MTLBinaryArchive?
        var fromDisk = false
        var recovered = false

        if let url, FileManager.default.fileExists(atPath: url.path) {
            let desc = MTLBinaryArchiveDescriptor()
            desc.url = url
            if let existing = try? device.makeBinaryArchive(descriptor: desc) {
                opened = existing
                fromDisk = true
            } else {
                // Corrupt, truncated, or incompatible archive: drop it and rebuild.
                try? FileManager.default.removeItem(at: url)
                recovered = true
            }
        }
        if opened == nil {
            let emptyDesc = MTLBinaryArchiveDescriptor()
            emptyDesc.url = nil
            opened = try? device.makeBinaryArchive(descriptor: emptyDesc)
        }
        self.archive = opened
        self.loadedFromDiskFlag = fromDisk
        self.corruptRecoveredFlag = recovered
    }

    deinit {
        flush()
    }

    /// Creates a compute pipeline state for `function`, hitting the binary
    /// archive when present and recording misses into the archive for the next
    /// ``flush()``.
    func makeComputePipelineState(function: MTLFunction) throws -> MTLComputePipelineState {
        lock.lock()
        let archive = self.archive
        let canHit = archive != nil && (loadedFromDiskFlag || addedCount > 0)
        lock.unlock()

        guard let archive else {
            lock.lock()
            missCount += 1
            lock.unlock()
            return try device.makeComputePipelineState(function: function)
        }

        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = function
        desc.binaryArchives = [archive]

        if canHit,
            let pipeline = try? device.makeComputePipelineState(
                descriptor: desc, options: [.failOnBinaryArchiveMiss], reflection: nil)
        {
            lock.lock()
            hitCount += 1
            lock.unlock()
            return pipeline
        }

        let pipeline = try device.makeComputePipelineState(
            descriptor: desc, options: [], reflection: nil)

        lock.lock()
        missCount += 1
        do {
            try archive.addComputePipelineFunctions(descriptor: desc)
            addedCount += 1
            dirty = true
        } catch {
            // Non-fatal: pipeline compiled cleanly even if archive rejected it.
        }
        lock.unlock()
        return pipeline
    }

    /// Atomically serializes the binary archive to disk if new pipelines were
    /// added since it was loaded. Best-effort: never throws under read-only or
    /// sandboxed paths.
    func flush() {
        lock.lock()
        guard dirty, let archive, let url = archiveURL else {
            lock.unlock()
            return
        }
        let dir = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let tmpURL = dir.appendingPathComponent(".\(url.lastPathComponent).tmp.\(UUID().uuidString)")
            do {
                try archive.serialize(to: tmpURL)
                if Darwin.rename(tmpURL.path, url.path) == 0 {
                    dirty = false
                    serializedFlag = true
                } else {
                    try? FileManager.default.removeItem(at: tmpURL)
                }
            } catch {
                try? FileManager.default.removeItem(at: tmpURL)
            }
        } catch {
            // Read-only or unwritable cache directory: degrade gracefully.
        }
        lock.unlock()
    }
}

/// One Metal queue and the library of a model's native kernels.
///
/// The library is compiled with the options MLX 0.31.4 compiles its own
/// kernels with (`metal::Device::build_library_`: fast math off, the newest
/// language version the OS has), so a kernel ported from MLX's source computes
/// the bits MLX computes. Pipelines come through ``NativePipelineCache``, and
/// buffers that live as long as the runtime go into the queue's static
/// ``NativeResidencySet``. Buffers that come and go (a pool entry wrapped for
/// one layer) are bound per encoder instead, which needs no set update.
public final class NativeMetalRuntime: @unchecked Sendable {
    public let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    let pipelineCache: NativePipelineCache
    let residency: NativeResidencySet?
    private let lock = NSLock()
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private var residentBuffers: [MTLBuffer] = []

    /// The compile options MLX uses for its own kernels, and the signature
    /// that keys the binary archive by them.
    static func mlxCompileOptions() -> (options: MTLCompileOptions, signature: String) {
        let options = MTLCompileOptions()
        let version: String
        if #available(macOS 26.0, iOS 26.0, *) {
            options.languageVersion = .version4_0
            version = "4.0"
        } else if #available(macOS 15.0, iOS 18.0, *) {
            options.languageVersion = .version3_2
            version = "3.2"
        } else {
            options.languageVersion = .version3_1
            version = "3.1"
        }
        if #available(macOS 15.0, iOS 18.0, *) {
            options.mathMode = .safe
            options.mathFloatingPointFunctions = .precise
        } else {
            options.fastMathEnabled = false
        }
        return (options, "v=\(version)|math=safe|fp=precise")
    }

    /// Nil when the device has no Metal, the queue cannot be made, or the
    /// source does not compile: the caller keeps its MLX path then.
    public init?(
        label: String, source: String, device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        pipelineCacheDirectory: URL? = nil
    ) {
        // 256, not Metal's 64: a full queue blocks the next buffer
        // (`2026-12-15-qwen4-native-queue-and-kernel-squeezes.md`).
        guard let device,
            let queue = device.makeCommandQueue(maxCommandBufferCount: 256)
                ?? device.makeCommandQueue()
        else { return nil }
        let (options, signature) = Self.mlxCompileOptions()
        guard let library = try? device.makeLibrary(source: source, options: options) else {
            return nil
        }
        queue.label = label
        self.device = device
        self.queue = queue
        self.library = library
        self.pipelineCache = NativePipelineCache(
            device: device, label: label, source: source, compileSignature: signature,
            cacheDirectory: pipelineCacheDirectory)
        self.residency = NativeResidencySet(
            device: device, queue: queue, requestResidency: false, idleRefreshSeconds: 0)
    }

    deinit {
        pipelineCache.flush()
        residency?.teardown(from: queue)
    }

    /// The pipeline of the library's function `name`, compiled once.
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        lock.lock()
        if let cached = pipelines[name] {
            lock.unlock()
            return cached
        }
        lock.unlock()
        guard let function = library.makeFunction(name: name) else {
            throw NativeMetalRuntimeError.missingFunction(name)
        }
        let made = try pipelineCache.makeComputePipelineState(function: function)
        lock.lock()
        pipelines[name] = made
        lock.unlock()
        return made
    }

    /// A shared buffer of `length` bytes that lives as long as the runtime,
    /// added to the queue's residency set.
    func makeResidentBuffer(length: Int, label: String) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(
            length: Swift.max(16, length), options: .storageModeShared)
        else {
            throw NativeMetalRuntimeError.allocation(label, length)
        }
        buffer.label = label
        lock.lock()
        residentBuffers.append(buffer)
        lock.unlock()
        residency?.add([buffer])
        return buffer
    }

    /// Host bytes as a Metal buffer, without a copy: the buffer starts at the
    /// page holding `pointer` and runs to the page boundary after its last
    /// byte, and `offset` is where `pointer` lies in it. The caller keeps the
    /// bytes alive, and unchanged while a command buffer reads them.
    func wrapNoCopy(
        _ pointer: UnsafeRawPointer, count: Int
    ) -> (buffer: MTLBuffer, offset: Int)? {
        guard count > 0 else { return nil }
        let page = Int(getpagesize())
        let address = Int(bitPattern: pointer)
        let base = address & ~(page - 1)
        let offset = address - base
        let length = (offset + count + page - 1) / page * page
        guard let start = UnsafeMutableRawPointer(bitPattern: base),
            let buffer = device.makeBuffer(
                bytesNoCopy: start, length: length, options: .storageModeShared,
                deallocator: nil)
        else { return nil }
        return (buffer, offset)
    }

    /// Bytes the runtime's own buffers hold.
    var residentBufferBytes: Int {
        lock.lock()
        defer { lock.unlock() }
        return residentBuffers.reduce(0) { $0 + $1.length }
    }
}

enum NativeMetalRuntimeError: Error, CustomStringConvertible {
    case missingFunction(String)
    case allocation(String, Int)
    case commandBuffer(String)
    case wrap(String)

    var description: String {
        switch self {
        case .missingFunction(let name):
            return "native runtime: the library has no function \(name)"
        case .allocation(let label, let length):
            return "native runtime: no \(length)-byte buffer for \(label)"
        case .commandBuffer(let message), .wrap(let message):
            return "native runtime: \(message)"
        }
    }
}

import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// Parameterized Layer 2 streaming routed-expert reader for co-located `EXPB`
/// v1/v2 bundles (`held == 0` / streaming mode).
///
/// Supports both biased 3-array projections (MLX affine: 9-iovec `preadv`,
/// 3 adopted arrays per projection) and biasless 2-array projections (`MXFP4`,
/// 2-D Block-FP8: 6-iovec `preadv`, 2 adopted arrays per projection), with
/// reusable page-aligned operand buffers and Layer 1 ``UBCVictimCache`` Dual-FD
/// selective page caching.
public final class BundledExpertStreamer: @unchecked Sendable {
    /// One unit's `EXPB` bundle descriptor.
    public struct BundleUnit: Sendable, Equatable {
        public let unit: String
        public let layer: Int
        public let layout: ExpertBundleContainer.Layout
        public let reference: String

        public init(
            unit: String, layer: Int, layout: ExpertBundleContainer.Layout, reference: String
        ) {
            self.unit = unit
            self.layer = layer
            self.layout = layout
            self.reference = reference
        }
    }

    /// Page-aligned layout of one projection's gathered operand inside a single
    /// reusable ``AlignedBuffer`` (`packed | scales | biases?`).
    public struct StackLayout: Sendable, Equatable {
        public let hasBiases: Bool
        public let packedStride: Int
        public let scaleStride: Int
        public let biasStride: Int
        public let scaleOffset: Int
        public let biasOffset: Int?
        public let totalBytes: Int

        public init(experts: Int, geometry g: TileGeometry) throws {
            let hasBiases = g.quantMode.hasBiases
            guard experts >= 1, g.packedBytes > 0, g.scaleBytes > 0,
                (!hasBiases || g.biasBytes > 0),
                (g.cols * g.bits) % 32 == 0
            else {
                throw ExpertCacheError.artifact(
                    "invalid expert stack geometry: \(experts) experts, "
                        + "\(g.rows)x\(g.cols) at \(g.bits) bits (\(g.quantMode.name))")
            }
            self.hasBiases = hasBiases
            self.packedStride = g.packedBytes
            self.scaleStride = g.scaleBytes
            self.biasStride = g.biasBytes
            let page = AlignedBuffer.pageSize
            func roundUp(_ value: Int) -> Int { (value + page - 1) / page * page }
            let scaleOff = roundUp(experts * g.packedBytes)
            self.scaleOffset = scaleOff
            if hasBiases {
                let biasOff = scaleOff + roundUp(experts * g.scaleBytes)
                self.biasOffset = biasOff
                self.totalBytes = biasOff + roundUp(experts * g.biasBytes)
            } else {
                self.biasOffset = nil
                self.totalBytes = scaleOff + roundUp(experts * g.scaleBytes)
            }
        }
    }

    public let slots: Int
    public let queueDepth: Int
    public let verifiesTileDigests: Bool
    public let bypassesFileCache: Bool
    /// QoS class of the streamer's concurrent reader dispatch queue.
    public let readerQoS: DispatchQoS
    /// Whether misses use the Dual-FD Selective UBC Victim Cache.
    public var usesUBCVictimCache: Bool { victimCache != nil }

    private let bundlesByUnit: [String: BundleUnit]
    private let fileAccess: ModelFileAccess
    private let victimCache: UBCVictimCache?
    private let readAccounting: DeepSeekV4ReadAccounting
    private let readTimings: DeepSeekV41ExpertReadTimings?
    private let queue: DispatchQueue
    private let semaphore: DispatchSemaphore

    private let stateLock = NSLock()
    private var shuttingDown = false
    private var phase = DeepSeekV41ExpertCountingPhase.prefill
    private var phaseCounts = [DeepSeekV41ExpertTileCounts](
        repeating: DeepSeekV41ExpertTileCounts(),
        count: DeepSeekV41ExpertCountingPhase.allCases.count)
    private var pendingPrefetch: PrefetchJob?
    private var operandBuffers: [AlignedBuffer] = []
    private static let maximumCachedOperandBuffers = 9

    private let descriptorLock = NSLock()
    private var descriptors: [String: Int32] = [:]
    private var cachedDescriptors: [String: Int32] = [:]
    private var descriptorsClosed = false
    public private(set) var fileOpens = 0
    public private(set) var cachedFileOpens = 0
    public private(set) var fileCacheBypassedDescriptors = 0
    public private(set) var bundleReads = 0
    private var readLedger = Qwen4ExpertReadLedger()

    public var ubcVictimCacheStats: UBCVictimCacheStats {
        guard let victimCache else { return UBCVictimCacheStats(enabled: false) }
        descriptorLock.lock()
        let opens = cachedFileOpens
        descriptorLock.unlock()
        return victimCache.stats(cachedFileOpens: opens)
    }

    public init(
        bundles: [BundleUnit],
        fileAccess: ModelFileAccess,
        slots: Int,
        queueDepth: Int,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: UBCVictimCache.Configuration? = nil,
        readerQoS: DispatchQoS = .userInitiated
    ) {
        var map = [String: BundleUnit]()
        map.reserveCapacity(bundles.count)
        for item in bundles { map[item.unit] = item }
        self.bundlesByUnit = map
        self.fileAccess = fileAccess
        self.slots = slots
        self.queueDepth = max(1, queueDepth)
        self.verifiesTileDigests = verifiesTileDigests
        self.bypassesFileCache = bypassesFileCache
        if bypassesFileCache, usesUBCVictimCache || ubcVictimCacheConfiguration != nil {
            self.victimCache = UBCVictimCache(
                configuration: ubcVictimCacheConfiguration ?? .default)
        } else {
            self.victimCache = nil
        }
        self.readAccounting = readAccounting
        self.readTimings = readTimings
        self.readerQoS = readerQoS
        self.queue = DispatchQueue(
            label: "minirun.bundled-expert-streamer", qos: readerQoS, attributes: .concurrent)
        self.semaphore = DispatchSemaphore(value: max(1, queueDepth))
    }

    deinit { shutdown() }

    public var countingPhase: DeepSeekV41ExpertCountingPhase {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return phase
        }
        set {
            stateLock.lock()
            phase = newValue
            stateLock.unlock()
        }
    }

    public func tileCounts(_ phase: DeepSeekV41ExpertCountingPhase) -> DeepSeekV41ExpertTileCounts {
        stateLock.lock()
        defer { stateLock.unlock() }
        return phaseCounts[phase.rawValue]
    }

    public func takeReadWindow() -> Qwen4ExpertReadWindow {
        stateLock.lock()
        let taken = readLedger.take()
        stateLock.unlock()
        return taken.resolved()
    }

    public func shutdown() {
        stateLock.lock()
        shuttingDown = true
        let job = pendingPrefetch
        pendingPrefetch = nil
        stateLock.unlock()

        job?.discard(returningTo: self)

        stateLock.lock()
        operandBuffers.removeAll(keepingCapacity: false)
        stateLock.unlock()

        descriptorLock.lock()
        descriptorsClosed = true
        for fd in descriptors.values { _ = Darwin.close(fd) }
        descriptors.removeAll()
        for fd in cachedDescriptors.values { _ = Darwin.close(fd) }
        cachedDescriptors.removeAll()
        descriptorLock.unlock()
    }

    public func openDescriptorsSnapshot() -> (primary: [Int32], cached: [Int32]) {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        return (Array(descriptors.values), Array(cachedDescriptors.values))
    }

    // MARK: - Operand buffer recycling

    fileprivate func takeOperandBuffer(atLeast bytes: Int) throws -> AlignedBuffer {
        stateLock.lock()
        if let index = operandBuffers.firstIndex(where: { $0.count >= bytes }) {
            let reused = operandBuffers.remove(at: index)
            stateLock.unlock()
            return reused
        }
        stateLock.unlock()
        return try AlignedBuffer(count: bytes)
    }

    fileprivate func returnOperandBuffer(_ buffer: AlignedBuffer) {
        stateLock.lock()
        if !shuttingDown, operandBuffers.count < Self.maximumCachedOperandBuffers {
            operandBuffers.append(buffer)
        }
        stateLock.unlock()
    }

    private final class AdoptedStack: @unchecked Sendable {
        private let lock = NSLock()
        private var buffer: AlignedBuffer?
        private var holds: Int
        private weak var streamer: BundledExpertStreamer?

        init(buffer: AlignedBuffer, holds: Int, streamer: BundledExpertStreamer) {
            self.buffer = buffer
            self.holds = holds
            self.streamer = streamer
        }

        func release() {
            lock.lock()
            holds -= 1
            let spare = holds <= 0 ? buffer : nil
            if holds <= 0 { buffer = nil }
            lock.unlock()
            if let spare { streamer?.returnOperandBuffer(spare) }
        }
    }

    // MARK: - Prefetch & scatter

    private final class PrefetchJob: @unchecked Sendable {
        let bundle: BundleUnit
        let experts: [Int]
        let gateLayout: StackLayout
        let upLayout: StackLayout
        let downLayout: StackLayout
        var gateBuffer: AlignedBuffer?
        var upBuffer: AlignedBuffer?
        var downBuffer: AlignedBuffer?
        let group = DispatchGroup()
        private let errorLock = NSLock()
        private var firstError: Error?

        init(
            bundle: BundleUnit,
            experts: [Int],
            gateLayout: StackLayout,
            upLayout: StackLayout,
            downLayout: StackLayout,
            gateBuffer: AlignedBuffer,
            upBuffer: AlignedBuffer,
            downBuffer: AlignedBuffer
        ) {
            self.bundle = bundle
            self.experts = experts
            self.gateLayout = gateLayout
            self.upLayout = upLayout
            self.downLayout = downLayout
            self.gateBuffer = gateBuffer
            self.upBuffer = upBuffer
            self.downBuffer = downBuffer
        }

        func recordError(_ error: Error) {
            errorLock.lock()
            if firstError == nil { firstError = error }
            errorLock.unlock()
        }

        func waitAndTakeError() -> Error? {
            group.wait()
            errorLock.lock()
            defer { errorLock.unlock() }
            return firstError
        }

        func discard(returningTo streamer: BundledExpertStreamer) {
            group.wait()
            if let b = gateBuffer { streamer.returnOperandBuffer(b); gateBuffer = nil }
            if let b = upBuffer { streamer.returnOperandBuffer(b); upBuffer = nil }
            if let b = downBuffer { streamer.returnOperandBuffer(b); downBuffer = nil }
        }
    }

    private func startJob(unit: String, experts: [Int], demand: Bool) throws -> PrefetchJob {
        guard let bundle = bundlesByUnit[unit] else {
            throw ExpertCacheError.artifact("\(unit) has no expert bundle")
        }
        if verifiesTileDigests, bundle.layout.expertDigests == nil {
            throw ExpertCacheError.artifact("\(unit) expert bundle carries no digests to verify")
        }
        let count = experts.count
        let gateLayout = try StackLayout(experts: count, geometry: bundle.layout.gate.geometry)
        let upLayout = try StackLayout(experts: count, geometry: bundle.layout.up.geometry)
        let downLayout = try StackLayout(experts: count, geometry: bundle.layout.down.geometry)

        let gateBuf = try takeOperandBuffer(atLeast: gateLayout.totalBytes)
        let upBuf: AlignedBuffer
        do {
            upBuf = try takeOperandBuffer(atLeast: upLayout.totalBytes)
        } catch {
            returnOperandBuffer(gateBuf)
            throw error
        }
        let downBuf: AlignedBuffer
        do {
            downBuf = try takeOperandBuffer(atLeast: downLayout.totalBytes)
        } catch {
            returnOperandBuffer(upBuf)
            returnOperandBuffer(gateBuf)
            throw error
        }

        let job = PrefetchJob(
            bundle: bundle, experts: experts,
            gateLayout: gateLayout, upLayout: upLayout, downLayout: downLayout,
            gateBuffer: gateBuf, upBuffer: upBuf, downBuffer: downBuf)

        readTimings?.recordBatch(requests: count, adjacent: 0)

        let order = experts.indices.sorted { experts[$0] < experts[$1] }
        for slot in order {
            let expert = experts[slot]
            let submitted = MonotonicClock.now()
            job.group.enter()
            queue.async { [weak self, job] in
                defer { job.group.leave() }
                guard let self else { return }
                self.semaphore.wait()
                defer { self.semaphore.signal() }
                let started = MonotonicClock.now()
                self.readTimings?.recordQueueWait(nanoseconds: started &- submitted)
                do {
                    try self.readExpertIntoJob(
                        job: job, slot: slot, expert: expert, demand: demand,
                        queued: submitted, started: started)
                } catch {
                    job.recordError(error)
                }
            }
        }
        return job
    }

    public func prefetch(unit: String, experts: [Int]) throws {
        guard !experts.isEmpty else { return }
        stateLock.lock()
        guard !shuttingDown else {
            stateLock.unlock()
            return
        }
        if let current = pendingPrefetch, current.bundle.unit == unit, current.experts == experts {
            stateLock.unlock()
            return
        }
        let previous = pendingPrefetch
        pendingPrefetch = nil
        stateLock.unlock()

        previous?.discard(returningTo: self)
        let job = try startJob(unit: unit, experts: experts, demand: false)

        stateLock.lock()
        if shuttingDown {
            stateLock.unlock()
            job.discard(returningTo: self)
        } else {
            pendingPrefetch = job
            stateLock.unlock()
        }
    }

    public func stacks(
        unit: String, experts: [Int],
        onWait: ((_ waitNanoseconds: UInt64) -> Void)? = nil,
        onAdopt: ((_ adoptNanoseconds: UInt64) -> Void)? = nil
    ) throws -> (stacks: ExpertLayerStacks, slot: [Int: Int32]) {
        guard !experts.isEmpty else {
            throw ExpertCacheError.operatorInput("no experts to stack")
        }
        let timed = onWait != nil || onAdopt != nil
        let asked = timed ? MonotonicClock.now() : 0

        stateLock.lock()
        let taken = pendingPrefetch
        pendingPrefetch = nil
        stateLock.unlock()

        let job: PrefetchJob
        if let taken, taken.bundle.unit == unit, taken.experts == experts {
            job = taken
        } else {
            taken?.discard(returningTo: self)
            job = try startJob(unit: unit, experts: experts, demand: true)
        }

        if let error = job.waitAndTakeError() {
            job.discard(returningTo: self)
            throw error
        }
        if let onWait {
            onWait(MonotonicClock.now() &- asked)
        }

        let adoptStart = onAdopt != nil ? MonotonicClock.now() : 0
        guard let gateBuf = job.gateBuffer, let upBuf = job.upBuffer, let downBuf = job.downBuffer
        else {
            throw ExpertCacheError.artifact("expert bundle prefetch buffers already consumed")
        }
        job.gateBuffer = nil
        job.upBuffer = nil
        job.downBuffer = nil

        let count = experts.count
        func adoptProjection(
            _ buffer: AlignedBuffer,
            stackLayout: StackLayout,
            role: ExpertProjectionRole,
            geometry g: TileGeometry
        ) throws -> ExpertProjectionWeights {
            let spec = ExpertProjectionSpec(role: role, geometry: g)
            try spec.validateForSlab(layer: job.bundle.layer)
            let holds = spec.hasBiases ? 3 : 2
            let holder = AdoptedStack(buffer: buffer, holds: holds, streamer: self)
            let base = buffer.pointer
            let packed = MLXArray(
                rawPointer: base, spec.packedShape(width: count), dtype: .uint32,
                finalizer: { holder.release() })
            let scales = MLXArray(
                rawPointer: base + stackLayout.scaleOffset, spec.scaleShape(width: count),
                dtype: spec.scaleMLXType, finalizer: { holder.release() })
            let biases: MLXArray?
            if spec.hasBiases, let biasOffset = stackLayout.biasOffset {
                biases = MLXArray(
                    rawPointer: base + biasOffset, spec.scaleShape(width: count),
                    dtype: spec.scaleMLXType, finalizer: { holder.release() })
            } else {
                biases = nil
            }
            return ExpertProjectionWeights(
                packed: packed, scales: scales, biases: biases, geometry: g)
        }

        let gate = try adoptProjection(
            gateBuf, stackLayout: job.gateLayout, role: .gate,
            geometry: job.bundle.layout.gate.geometry)
        let up = try adoptProjection(
            upBuf, stackLayout: job.upLayout, role: .up,
            geometry: job.bundle.layout.up.geometry)
        let down = try adoptProjection(
            downBuf, stackLayout: job.downLayout, role: .down,
            geometry: job.bundle.layout.down.geometry)
        let stacks = ExpertLayerStacks(gate: gate, up: up, down: down)
        if let onAdopt {
            onAdopt(MonotonicClock.now() &- adoptStart)
        }

        var slotMap = [Int: Int32]()
        slotMap.reserveCapacity(count)
        for (index, expert) in experts.enumerated() { slotMap[expert] = Int32(index) }
        return (stacks, slotMap)
    }

    private func descriptor(_ reference: String, cached: Bool = false) throws -> Int32 {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        guard !descriptorsClosed else {
            throw ExpertCacheError.configuration("the bundled expert streamer has been shut down")
        }
        if cached, bypassesFileCache {
            if let open = cachedDescriptors[reference] { return open }
            let opened = try fileAccess.open(reference)
            cachedDescriptors[reference] = opened
            cachedFileOpens += 1
            return opened
        }
        if let open = descriptors[reference] { return open }
        let opened = try fileAccess.open(reference)
        if bypassesFileCache {
            if fcntl(opened, F_NOCACHE, 1) == -1 {
                let code = errno
                if code != ENOTSUP && code != EINVAL {
                    _ = Darwin.close(opened)
                    throw StorageCoreError.posix(
                        operation: "fcntl(F_NOCACHE)", path: reference, code: code)
                }
            } else {
                fileCacheBypassedDescriptors += 1
            }
        }
        descriptors[reference] = opened
        fileOpens += 1
        return opened
    }

    private func readExpertIntoJob(
        job: PrefetchJob, slot: Int, expert: Int, demand: Bool,
        queued: UInt64, started readStarted: UInt64
    ) throws {
        readTimings?.beginRead()
        var bytesRead = 0
        defer { readTimings?.endRead(bytes: bytesRead, demand: demand) }

        let layout = job.bundle.layout
        guard (0..<layout.expertCount).contains(expert) else {
            throw ExpertCacheError.operatorInput(
                "expert \(expert) is outside 0..<\(layout.expertCount)")
        }
        guard let gateBuf = job.gateBuffer, let upBuf = job.upBuffer, let downBuf = job.downBuffer
        else {
            throw ExpertCacheError.artifact("bundle streamer buffers missing")
        }

        func appendSlices(
            _ buffer: AlignedBuffer, _ stackLayout: StackLayout,
            to regions: inout [UnsafeMutableRawBufferPointer]
        ) {
            let base = buffer.pointer
            regions.append(
                UnsafeMutableRawBufferPointer(
                    start: base + slot * stackLayout.packedStride, count: stackLayout.packedStride))
            regions.append(
                UnsafeMutableRawBufferPointer(
                    start: base + stackLayout.scaleOffset + slot * stackLayout.scaleStride,
                    count: stackLayout.scaleStride))
            if stackLayout.hasBiases, let biasOffset = stackLayout.biasOffset,
                stackLayout.biasStride > 0
            {
                regions.append(
                    UnsafeMutableRawBufferPointer(
                        start: base + biasOffset + slot * stackLayout.biasStride,
                        count: stackLayout.biasStride))
            }
        }

        var regions = [UnsafeMutableRawBufferPointer]()
        regions.reserveCapacity(9)
        appendSlices(gateBuf, job.gateLayout, to: &regions)
        appendSlices(upBuf, job.upLayout, to: &regions)
        appendSlices(downBuf, job.downLayout, to: &regions)

        let useCachedFD: Bool
        if let victimCache {
            let isGhostHit = victimCache.checkAndTouchGhost(layer: job.bundle.layer, expert: expert)
            useCachedFD = victimCache.routeRead(isGhostHit: isGhostHit)
        } else {
            useCachedFD = false
        }

        let timed = readTimings != nil
        let started = timed ? MonotonicClock.now() : 0
        let fd = try descriptor(job.bundle.reference, cached: useCachedFD)
        let opened = timed ? MonotonicClock.now() : 0

        try ExpertSlabPool.readExactly(
            descriptor: fd, reference: job.bundle.reference, offset: layout.bundleOffset(expert),
            into: regions)
        let readDone = timed ? MonotonicClock.now() : 0

        if verifiesTileDigests {
            try ExpertBundleContainer.verifyExpertDigest(
                segments: regions.map { UnsafeRawBufferPointer($0) },
                layout: layout,
                expert: expert)
        }
        if let readTimings {
            readTimings.recordPhases(
                header: opened &- started, pread: readDone &- opened,
                digest: verifiesTileDigests ? MonotonicClock.now() &- readDone : 0)
        }

        bytesRead = layout.bundlePayloadBytes
        let readEnded = MonotonicClock.now()
        stateLock.lock()
        bundleReads += 1
        phaseCounts[phase.rawValue].reads += ExpertProjectionRole.allCases.count
        readLedger.recordRead(
            bundle: true, bytes: bytesRead, queued: queued, started: readStarted, ended: readEnded)
        readLedger.recordMissedExpert()
        stateLock.unlock()
        readAccounting.recordExpert(UInt64(bytesRead), didOverflow: false)
    }
}

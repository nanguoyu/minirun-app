import Darwin
import Foundation
import MLX
import MLXBridge
import StorageCore

/// Streaming routed-expert reader for v2 co-located `EXPB` bundles (`held == nil`).
///
/// For each requested layer and list of distinct experts, reads every expert
/// directly from `layerNN-experts.bundle` into three reusable page-aligned
/// stack buffers (`gate`, `up`, `down`) using one 9-iovec `preadv` per expert
/// across `queueDepth` concurrent GCD workers — zero intermediate tile cache
/// copy and 3x fewer syscalls and file opens than legacy 3-file v1 streaming.
public final class Qwen4BundledExpertStreamer: @unchecked Sendable {
    public let slots: Int
    public let queueDepth: Int
    public let verifiesTileDigests: Bool
    public let bypassesFileCache: Bool
    /// Whether misses use the Dual-FD Selective UBC Victim Cache.
    public var usesUBCVictimCache: Bool { victimCache != nil }

    private let container: Qwen4Container
    private let unitLayerIndex: [String: Int]
    private let victimCache: Qwen4UBCVictimCache?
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
    /// Every read's count, bytes, seconds and interval since the last window
    /// was taken; under `stateLock`, where `bundleReads` is kept.
    private var readLedger = Qwen4ExpertReadLedger()

    /// Cumulative Dual-FD Selective UBC Victim Cache telemetry.
    public var ubcVictimCacheStats: Qwen4UBCVictimCacheStats {
        guard let victimCache else { return Qwen4UBCVictimCacheStats(enabled: false) }
        descriptorLock.lock()
        let opens = cachedFileOpens
        descriptorLock.unlock()
        return victimCache.stats(cachedFileOpens: opens)
    }

    public init(
        container: Qwen4Container,
        slots: Int,
        queueDepth: Int,
        verifiesTileDigests: Bool,
        readAccounting: DeepSeekV4ReadAccounting,
        readTimings: DeepSeekV41ExpertReadTimings? = nil,
        bypassesFileCache: Bool = false,
        usesUBCVictimCache: Bool = false,
        ubcVictimCacheConfiguration: Qwen4UBCVictimCache.Configuration? = nil
    ) {
        self.container = container
        var unitMap = [String: Int]()
        for (layer, unit) in container.routedExpertUnits.enumerated() {
            unitMap[unit] = layer
        }
        self.unitLayerIndex = unitMap
        self.slots = slots
        self.queueDepth = max(1, queueDepth)
        self.verifiesTileDigests = verifiesTileDigests
        self.bypassesFileCache = bypassesFileCache
        if bypassesFileCache, usesUBCVictimCache || ubcVictimCacheConfiguration != nil {
            self.victimCache = Qwen4UBCVictimCache(
                configuration: ubcVictimCacheConfiguration ?? .default)
        } else {
            self.victimCache = nil
        }
        self.readAccounting = readAccounting
        self.readTimings = readTimings
        self.queue = DispatchQueue(
            label: "minirun.qwen4-bundle-streamer", qos: .userInitiated, attributes: .concurrent)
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

    /// The reads that landed since the last call (or since the streamer
    /// opened), and a new window begun. Every expert it reads is a miss: it
    /// holds none across gathers.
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

    /// Snapshot of currently open primary and cached descriptors (test seam).
    func openDescriptorsSnapshot() -> (primary: [Int32], cached: [Int32]) {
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
        private weak var streamer: Qwen4BundledExpertStreamer?

        init(buffer: AlignedBuffer, holds: Int, streamer: Qwen4BundledExpertStreamer) {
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
        let unit: String
        let experts: [Int]
        let layout: ExpertBundleContainer.Layout
        let gateLayout: Qwen4ExpertStore.StackLayout
        let upLayout: Qwen4ExpertStore.StackLayout
        let downLayout: Qwen4ExpertStore.StackLayout
        var gateBuffer: AlignedBuffer?
        var upBuffer: AlignedBuffer?
        var downBuffer: AlignedBuffer?
        let group = DispatchGroup()
        private let errorLock = NSLock()
        private var firstError: Error?

        init(
            unit: String,
            experts: [Int],
            layout: ExpertBundleContainer.Layout,
            gateLayout: Qwen4ExpertStore.StackLayout,
            upLayout: Qwen4ExpertStore.StackLayout,
            downLayout: Qwen4ExpertStore.StackLayout,
            gateBuffer: AlignedBuffer,
            upBuffer: AlignedBuffer,
            downBuffer: AlignedBuffer
        ) {
            self.unit = unit
            self.experts = experts
            self.layout = layout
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

        func discard(returningTo streamer: Qwen4BundledExpertStreamer) {
            group.wait()
            if let b = gateBuffer { streamer.returnOperandBuffer(b); gateBuffer = nil }
            if let b = upBuffer { streamer.returnOperandBuffer(b); upBuffer = nil }
            if let b = downBuffer { streamer.returnOperandBuffer(b); downBuffer = nil }
        }
    }

    private func startJob(unit: String, experts: [Int], demand: Bool) throws -> PrefetchJob {
        guard let layout = container.expertBundles[unit],
            let bundleFile = container.manifest.bundleFile(unit: unit)
        else {
            throw Qwen4Error.artifact("\(unit) has no expert bundle")
        }
        if verifiesTileDigests, layout.expertDigests == nil {
            throw Qwen4Error.artifact("\(unit) expert bundle carries no digests to verify")
        }
        let count = experts.count
        let gateLayout = try Qwen4ExpertStore.StackLayout(experts: count, geometry: layout.gate.geometry)
        let upLayout = try Qwen4ExpertStore.StackLayout(experts: count, geometry: layout.up.geometry)
        let downLayout = try Qwen4ExpertStore.StackLayout(experts: count, geometry: layout.down.geometry)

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
            unit: unit, experts: experts, layout: layout,
            gateLayout: gateLayout, upLayout: upLayout, downLayout: downLayout,
            gateBuffer: gateBuf, upBuffer: upBuf, downBuffer: downBuf)
        let reference = container.reference(bundleFile.path)

        readTimings?.recordBatch(requests: count, adjacent: 0)

        // Dispatch in ascending expert order so storage requests walk the file forward.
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
                        job: job, slot: slot, expert: expert, reference: reference, demand: demand,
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
        if let current = pendingPrefetch, current.unit == unit, current.experts == experts {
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

    func stacks(
        unit: String, experts: [Int], profile: Qwen4DecodeProfile? = nil,
        clock: Qwen4PassClock? = nil
    ) throws -> (stacks: Qwen4MoE.ExpertStacks, slot: [Int: Int32]) {
        guard !experts.isEmpty else {
            throw Qwen4Error.operatorInput("no experts to stack")
        }
        let timed = profile != nil || clock != nil
        let asked = timed ? MonotonicClock.now() : 0

        stateLock.lock()
        let taken = pendingPrefetch
        pendingPrefetch = nil
        stateLock.unlock()

        let job: PrefetchJob
        if let taken, taken.unit == unit, taken.experts == experts {
            job = taken
        } else {
            taken?.discard(returningTo: self)
            job = try startJob(unit: unit, experts: experts, demand: true)
        }

        if let error = job.waitAndTakeError() {
            job.discard(returningTo: self)
            throw error
        }
        let waited = timed ? MonotonicClock.now() &- asked : 0
        profile?.countTileRequests(Qwen4ExpertProjection.allCases.count * experts.count)
        profile?.carve(.expertWait, nanoseconds: waited)
        clock?.add(\.expertWaitSeconds, nanoseconds: waited)

        let adoptStart = timed ? MonotonicClock.now() : 0
        guard let gateBuf = job.gateBuffer, let upBuf = job.upBuffer, let downBuf = job.downBuffer
        else {
            throw Qwen4Error.artifact("expert bundle prefetch buffers already consumed")
        }
        job.gateBuffer = nil
        job.upBuffer = nil
        job.downBuffer = nil

        let count = experts.count
        func adoptProjection(
            _ buffer: AlignedBuffer,
            stackLayout: Qwen4ExpertStore.StackLayout,
            geometry g: TileGeometry
        ) throws -> AffineWeights {
            let holder = AdoptedStack(buffer: buffer, holds: 3, streamer: self)
            let base = buffer.pointer
            return try AffineWeights.adopting(
                packedPointer: base,
                scalesPointer: base + stackLayout.scaleOffset,
                biasesPointer: base + stackLayout.biasOffset,
                scaleDType: .bfloat16,
                experts: count,
                outFeatures: g.rows,
                inFeatures: g.cols,
                groupSize: g.groupSize,
                bits: g.bits,
                packedFinalizer: { holder.release() },
                scalesFinalizer: { holder.release() },
                biasesFinalizer: { holder.release() })
        }

        let gate = try adoptProjection(
            gateBuf, stackLayout: job.gateLayout, geometry: job.layout.gate.geometry)
        let up = try adoptProjection(
            upBuf, stackLayout: job.upLayout, geometry: job.layout.up.geometry)
        let down = try adoptProjection(
            downBuf, stackLayout: job.downLayout, geometry: job.layout.down.geometry)
        let stacks = try Qwen4MoE.ExpertStacks(gate: gate, up: up, down: down)
        let adoptNs = timed ? MonotonicClock.now() &- adoptStart : 0
        profile?.carve(.expertCopy, nanoseconds: adoptNs)
        clock?.add(\.expertCopySeconds, nanoseconds: adoptNs)

        var slotMap = [Int: Int32]()
        slotMap.reserveCapacity(count)
        for (index, expert) in experts.enumerated() { slotMap[expert] = Int32(index) }
        return (stacks, slotMap)
    }

    private func descriptor(_ reference: String, cached: Bool = false) throws -> Int32 {
        descriptorLock.lock()
        defer { descriptorLock.unlock() }
        guard !descriptorsClosed else {
            throw Qwen4Error.configuration("the bundled expert streamer has been shut down")
        }
        if cached, bypassesFileCache {
            if let open = cachedDescriptors[reference] { return open }
            let opened = try container.fileAccess.open(reference)
            cachedDescriptors[reference] = opened
            cachedFileOpens += 1
            return opened
        }
        if let open = descriptors[reference] { return open }
        let opened = try container.fileAccess.open(reference)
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
        job: PrefetchJob, slot: Int, expert: Int, reference: String, demand: Bool,
        queued: UInt64, started readStarted: UInt64
    ) throws {
        readTimings?.beginRead()
        var bytesRead = 0
        defer { readTimings?.endRead(bytes: bytesRead, demand: demand) }

        let layout = job.layout
        guard (0..<layout.expertCount).contains(expert) else {
            throw Qwen4Error.operatorInput("expert \(expert) is outside 0..<\(layout.expertCount)")
        }
        guard let gateBuf = job.gateBuffer, let upBuf = job.upBuffer, let downBuf = job.downBuffer
        else {
            throw Qwen4Error.artifact("bundle streamer buffers missing")
        }

        func slices(
            _ buffer: AlignedBuffer, _ stackLayout: Qwen4ExpertStore.StackLayout
        ) -> (
            UnsafeMutableRawBufferPointer,
            UnsafeMutableRawBufferPointer,
            UnsafeMutableRawBufferPointer
        ) {
            let base = buffer.pointer
            return (
                UnsafeMutableRawBufferPointer(
                    start: base + slot * stackLayout.packedStride, count: stackLayout.packedStride),
                UnsafeMutableRawBufferPointer(
                    start: base + stackLayout.scaleOffset + slot * stackLayout.scaleStride,
                    count: stackLayout.scaleStride),
                UnsafeMutableRawBufferPointer(
                    start: base + stackLayout.biasOffset + slot * stackLayout.biasStride,
                    count: stackLayout.biasStride)
            )
        }

        let (gP, gS, gB) = slices(gateBuf, job.gateLayout)
        let (uP, uS, uB) = slices(upBuf, job.upLayout)
        let (dP, dS, dB) = slices(downBuf, job.downLayout)
        let regions = [gP, gS, gB, uP, uS, uB, dP, dS, dB]

        let useCachedFD: Bool
        if let victimCache, let layer = unitLayerIndex[job.unit] {
            let isGhostHit = victimCache.checkAndTouchGhost(layer: layer, expert: expert)
            useCachedFD = victimCache.routeRead(isGhostHit: isGhostHit)
        } else {
            useCachedFD = false
        }

        let timed = readTimings != nil
        let started = timed ? MonotonicClock.now() : 0
        let fd = try descriptor(reference, cached: useCachedFD)
        let opened = timed ? MonotonicClock.now() : 0

        try Qwen4ExpertSlabPool.readExactly(
            descriptor: fd, reference: reference, offset: layout.bundleOffset(expert),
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
        phaseCounts[phase.rawValue].reads += Qwen4ExpertProjection.allCases.count
        readLedger.recordRead(
            bundle: true, bytes: bytesRead, queued: queued, started: readStarted, ended: readEnded)
        readLedger.recordMissedExpert()
        stateLock.unlock()
        readAccounting.recordExpert(UInt64(bytesRead), didOverflow: false)
    }
}

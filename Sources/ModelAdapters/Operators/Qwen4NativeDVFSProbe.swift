import Darwin
import Foundation
import Metal
import StorageCore

/// Self-contained, model-free Metal DVFS and GPU-driven MoE primitives probe
/// for P1 falsification (`qwen4-p1-metal-dvfs-probe`).
///
/// Measures three primitives across Apple Silicon GPUs without loading model
/// weights or importing MLX:
/// 1. `MTLSharedEvent` GPU->CPU->GPU round-trip latency across a 40-layer
///    causal canary chain, compared against `waitUntilCompleted` + re-encode.
/// 2. `dispatchThreadgroups(indirectBuffer:)` `{0, 0, 0}` zero-miss skip
///    overhead vs direct dispatch baseline and active indirect/direct dispatch.
/// 3. CLPC DVFS duty-cycle curve: steady-state FP32 FMA clock-proxy rate
///    (matching `Qwen4NativeReadProbe.PassSample`, 335,544,320 FMAs) and
///    per-layer GPU time inflation across 40 synthetic layers under continuous
///    submission, pulsed host-sync gaps (idle sleep, CPU `memcpy`, and
///    `F_NOCACHE` `pread`), and pre-encoded `MTLSharedEvent`-chained execution
///    with indirect `{0, 0, 0}` hit skips.
public enum Qwen4NativeDVFSProbe {
    public static let defaultLayers = 40
    public static let fmaSampleGroups = 4096
    public static let fmaSampleSteps = 5
    public static let fmaSampleChains = 8

    public enum ProbeError: Error, CustomStringConvertible {
        case unavailable(String)
        case commandFailed(String)
        case timeout(String)
        case verificationFailed(String)

        public var description: String {
            switch self {
            case .unavailable(let msg): return "Qwen4NativeDVFSProbe unavailable: \(msg)"
            case .commandFailed(let msg): return "Qwen4NativeDVFSProbe command failed: \(msg)"
            case .timeout(let msg): return "Qwen4NativeDVFSProbe timeout: \(msg)"
            case .verificationFailed(let msg): return "Qwen4NativeDVFSProbe verification failed: \(msg)"
            }
        }
    }

    // MARK: - Result Types

    public struct EnvironmentInfo: Codable, Sendable, Equatable {
        public let machineModel: String
        public let cpuBrand: String
        public let gpuName: String
        public let recommendedMaxWorkingSetBytes: UInt64
        public let osVersion: String
        public let buildConfiguration: String
        public let gitRevision: String
        public let thermalStateStart: String
        public let thermalStateEnd: String
    }

    public struct SharedEventRTTResult: Codable, Sendable, Equatable {
        public struct Variant: Codable, Sendable, Equatable {
            public let name: String
            public let medianLayerRTTMs: Double
            public let p10LayerRTTMs: Double
            public let p90LayerRTTMs: Double
            public let maxLayerRTTMs: Double
            public let amortizedLayerWallMs: Double
            public let medianCallbackWorkUs: Double
            public let canariesVerified: Int
            public let canaryFailures: Int
        }

        public let layers: Int
        public let warmupIterations: Int
        public let measuredIterations: Int
        public let variants: [Variant]
    }

    public struct IndirectSkipResult: Codable, Sendable, Equatable {
        public struct ModeResult: Codable, Sendable, Equatable {
            public let mode: String
            public let directBaselineGPUUsPerLayer: Double
            public let directBaselineGPUP10UsPerLayer: Double
            public let directBaselineGPUP90UsPerLayer: Double
            public let directBaselineWallUsPerLayer: Double
            public let indirectZeroSkipGPUUsPerLayer: Double
            public let indirectZeroSkipGPUP10UsPerLayer: Double
            public let indirectZeroSkipGPUP90UsPerLayer: Double
            public let indirectZeroSkipWallUsPerLayer: Double
            public let indirectZeroSkipDeltaGPUUsPerLayer: Double
            public let indirectZeroSkipDeltaWallUsPerLayer: Double
            public let indirectActiveMinGPUUsPerLayer: Double
            public let indirectActiveWorkGPUUsPerLayer: Double
            public let directActiveWorkGPUUsPerLayer: Double
            public let zeroSkipSentinelsUntouched: Bool
            public let activeSentinelsUpdated: Bool
        }

        public let layers: Int
        public let warmupIterations: Int
        public let measuredIterations: Int
        public let activeGroups: Int
        public let modes: [ModeResult]
    }

    public struct DVFSCurveResult: Codable, Sendable, Equatable {
        public struct RegimeResult: Codable, Sendable, Equatable {
            public let name: String
            public let category: String
            public let targetLayerUs: Double
            public let requestedGapUs: Double
            public let actualGapUsMedian: Double
            public let hitRate: Double
            public let medianGigaFMAsPerSecond: Double
            public let p10GigaFMAsPerSecond: Double
            public let p90GigaFMAsPerSecond: Double
            public let percentOfPeak: Double
            public let topClockSharePercent: Double
            public let layerGPUUsMedian: Double
            public let gpuTimeInflationRatio: Double
            public let tokenWallMsMedian: Double
            public let canariesVerified: Int
            public let canaryFailures: Int
        }

        public let layers: Int
        public let warmupTokens: Int
        public let measuredTokens: Int
        public let fmaSampleFMAs: Int
        public let primaryTargetLayerUs: Double
        public let calibratedWorkSteps: Int
        public let calibratedLayerGPUUs: Double
        public let continuousPeakGigaFMAsPerSecond: Double
        public let continuousLayerGPUUs: Double
        public let regimes: [RegimeResult]
    }

    public struct RepeatRun: Codable, Sendable, Equatable {
        public let repeatIndex: Int
        public let sharedEventRTT: SharedEventRTTResult
        public let indirectSkip: IndirectSkipResult
        public let dvfsCurve: DVFSCurveResult
    }

    public struct FullSweepReport: Codable, Sendable, Equatable {
        public let environment: EnvironmentInfo
        public let repeats: [RepeatRun]
    }

    public struct SweepConfig: Sendable, Equatable {
        public var layers: Int
        public var repeats: Int
        public var rttWarmup: Int
        public var rttIterations: Int
        public var indirectWarmup: Int
        public var indirectIterations: Int
        public var indirectActiveGroups: Int
        public var dvfsWarmupTokens: Int
        public var dvfsMeasuredTokens: Int
        public var dvfsWorkBufferBytes: Int
        public var dvfsPreadFileBytes: Int
        public var dvfsCooldownSeconds: Double
        public var includeExtendedRegimes: Bool

        public static let full = SweepConfig(
            layers: defaultLayers,
            repeats: 2,
            rttWarmup: 5,
            rttIterations: 20,
            indirectWarmup: 10,
            indirectIterations: 50,
            indirectActiveGroups: 32,
            dvfsWarmupTokens: 10,
            dvfsMeasuredTokens: 30,
            dvfsWorkBufferBytes: 32 << 20,
            dvfsPreadFileBytes: 32 << 20,
            dvfsCooldownSeconds: 0.35,
            includeExtendedRegimes: true
        )

        public static let smoke = SweepConfig(
            layers: 8,
            repeats: 1,
            rttWarmup: 1,
            rttIterations: 3,
            indirectWarmup: 2,
            indirectIterations: 5,
            indirectActiveGroups: 8,
            dvfsWarmupTokens: 2,
            dvfsMeasuredTokens: 4,
            dvfsWorkBufferBytes: 4 << 20,
            dvfsPreadFileBytes: 2 << 20,
            dvfsCooldownSeconds: 0.02,
            includeExtendedRegimes: false
        )
    }

    struct Calibration {
        let groups: Int
        let steps250: Int
        let measured250Us: Double
        let steps100: Int
        let measured100Us: Double
        let steps500: Int
        let measured500Us: Double
    }

    // MARK: - Context & Kernels

    public final class Context {
        public let device: MTLDevice
        let queue: MTLCommandQueue
        let listenerQueue: DispatchQueue
        let listener: MTLSharedEventListener
        let routeProducePipeline: MTLComputePipelineState
        let missConsumePipeline: MTLComputePipelineState
        let classifyIndirectPipeline: MTLComputePipelineState
        let indirectMissWorkPipeline: MTLComputePipelineState
        let synthLayerPipeline: MTLComputePipelineState
        let fmaProxyPipeline: MTLComputePipelineState
        let fmaSumsBuffer: MTLBuffer

        public var fmaSampleFMAs: Int {
            let width = min(256, fmaProxyPipeline.maxTotalThreadsPerThreadgroup)
            return Qwen4NativeDVFSProbe.fmaSampleGroups * width * 8 * Qwen4NativeDVFSProbe.fmaSampleChains
                * Qwen4NativeDVFSProbe.fmaSampleSteps
        }

        public init(device: MTLDevice) throws {
            guard let queue = device.makeCommandQueue(maxCommandBufferCount: 256) ?? device.makeCommandQueue() else {
                throw ProbeError.unavailable("failed to create MTLCommandQueue")
            }
            let library: MTLLibrary
            do {
                library = try device.makeLibrary(
                    source: "#define Q4DVFS_CHAINS \(Qwen4NativeDVFSProbe.fmaSampleChains)\n"
                        + Qwen4NativeDVFSProbe.metalSource,
                    options: nil
                )
            } catch {
                throw ProbeError.unavailable("Metal shader compilation failed: \(error)")
            }

            func makePipeline(_ name: String) throws -> MTLComputePipelineState {
                guard let fn = library.makeFunction(name: name) else {
                    throw ProbeError.unavailable("missing Metal function \(name)")
                }
                do {
                    return try device.makeComputePipelineState(function: fn)
                } catch {
                    throw ProbeError.unavailable("pipeline build failed for \(name): \(error)")
                }
            }

            self.device = device
            self.queue = queue
            self.listenerQueue = DispatchQueue(
                label: "minirun.qwen4.dvfs.shared-event",
                qos: .userInteractive
            )
            self.listener = MTLSharedEventListener(dispatchQueue: self.listenerQueue)
            self.routeProducePipeline = try makePipeline("dvfs_route_produce")
            self.missConsumePipeline = try makePipeline("dvfs_miss_consume")
            self.classifyIndirectPipeline = try makePipeline("dvfs_classify_indirect")
            self.indirectMissWorkPipeline = try makePipeline("dvfs_indirect_miss_work")
            self.synthLayerPipeline = try makePipeline("dvfs_synth_layer")
            self.fmaProxyPipeline = try makePipeline("dvfs_fma_proxy")
            guard let fmaSums = device.makeBuffer(length: 128, options: [.storageModeShared, .hazardTrackingModeUntracked])
            else {
                throw ProbeError.unavailable("failed to allocate FMA sums buffer")
            }
            memset(fmaSums.contents(), 0, 128)
            self.fmaSumsBuffer = fmaSums
        }

        /// Enqueues one FP32 FMA clock-proxy command buffer (335,544,320 FMAs,
        /// matching `Qwen4NativeReadProbe.PassSample`) and returns it committed.
        /// Optionally waits on `waitEvent` at `waitValue` so it chains directly
        /// onto the preceding GPU work with zero host bubble.
        func enqueueFMASampleCB(
            waitEvent: MTLEvent? = nil,
            waitValue: UInt64 = 0,
            signalEvent: MTLEvent? = nil,
            signalValue: UInt64 = 0
        ) throws -> MTLCommandBuffer {
            guard let cb = queue.makeCommandBuffer() else {
                throw ProbeError.commandFailed("failed to create FMA sample command buffer")
            }
            if let ev = waitEvent {
                cb.encodeWaitForEvent(ev, value: waitValue)
            }
            guard let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                throw ProbeError.commandFailed("failed to create FMA sample encoder")
            }
            let width = min(256, fmaProxyPipeline.maxTotalThreadsPerThreadgroup)
            var steps = UInt32(Qwen4NativeDVFSProbe.fmaSampleSteps)
            enc.setComputePipelineState(fmaProxyPipeline)
            enc.setBuffer(fmaSumsBuffer, offset: 0, index: 0)
            enc.setBytes(&steps, length: 4, index: 1)
            enc.dispatchThreadgroups(
                MTLSize(width: Qwen4NativeDVFSProbe.fmaSampleGroups, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
            )
            enc.endEncoding()
            if let sigEv = signalEvent {
                cb.encodeSignalEvent(sigEv, value: signalValue)
            }
            cb.commit()
            return cb
        }

        func readFMASampleRate(from cb: MTLCommandBuffer) throws -> Double {
            if let err = cb.error {
                throw ProbeError.commandFailed("FMA sample CB error: \(err)")
            }
            let gpuSeconds = cb.gpuEndTime - cb.gpuStartTime
            guard gpuSeconds > 0, gpuSeconds.isFinite else {
                throw ProbeError.commandFailed("non-positive FMA sample GPU time: \(gpuSeconds)")
            }
            return Double(fmaSampleFMAs) / gpuSeconds / 1e9
        }

        func sampleFMAGigaPerSecond() throws -> Double {
            let cb = try enqueueFMASampleCB()
            cb.waitUntilCompleted()
            return try readFMASampleRate(from: cb)
        }

        /// Warms the GPU clock to top frequency with back-to-back FP32 FMA
        /// dispatches for at least `targetSeconds`.
        func warmGPUClock(targetSeconds: Double = 0.030) throws {
            let width = min(256, fmaProxyPipeline.maxTotalThreadsPerThreadgroup)
            var steps = UInt32(Qwen4NativeDVFSProbe.fmaSampleSteps)
            var elapsed = 0.0
            var perDispatch = 0.0
            for _ in 0..<8 where elapsed < targetSeconds {
                let needed = perDispatch > 0 ? Int(((targetSeconds - elapsed) / perDispatch).rounded(.up)) : 4
                let dispatches = min(max(needed, 1), 128)
                guard let cb = queue.makeCommandBuffer(),
                    let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw ProbeError.commandFailed("failed to create warmup CB")
                }
                enc.setComputePipelineState(fmaProxyPipeline)
                enc.setBuffer(fmaSumsBuffer, offset: 0, index: 0)
                enc.setBytes(&steps, length: 4, index: 1)
                for _ in 0..<dispatches {
                    enc.dispatchThreadgroups(
                        MTLSize(width: Qwen4NativeDVFSProbe.fmaSampleGroups, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
                    )
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if let err = cb.error {
                    throw ProbeError.commandFailed("warmup CB error: \(err)")
                }
                let dt = max(cb.gpuEndTime - cb.gpuStartTime, 1e-6)
                elapsed += dt
                perDispatch = dt / Double(dispatches)
            }
        }

        /// Measures the steady top-clock FP32 FMA peak across `rounds` chained
        /// back-to-back FMA proxy command buffers after a 30 ms warmup.
        func measureContinuousFMABaselinePeak(rounds: Int = 10) throws -> Double {
            try warmGPUClock(targetSeconds: 0.030)
            guard let orderEvent = device.makeEvent() else {
                throw ProbeError.unavailable("failed to create MTLEvent for peak FMA measurement")
            }
            var cbs: [MTLCommandBuffer] = []
            cbs.reserveCapacity(rounds)
            for i in 0..<rounds {
                let cb = try enqueueFMASampleCB(
                    waitEvent: i > 0 ? orderEvent : nil,
                    waitValue: UInt64(i),
                    signalEvent: orderEvent,
                    signalValue: UInt64(i + 1)
                )
                cbs.append(cb)
            }
            cbs.last?.waitUntilCompleted()
            let rates = try cbs.map { try readFMASampleRate(from: $0) }
            // Use the median of the upper half (p75) to anchor to true steady
            // top clock while filtering occasional WindowServer preemption blips.
            return percentile(rates, 0.75)
        }
    }

    // MARK: - Top-Level Entry Points

    public static func runFullSweep(config: SweepConfig = .full) throws -> FullSweepReport {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw ProbeError.unavailable("MTLCreateSystemDefaultDevice returned nil")
        }
        let ctx = try Context(device: device)
        let thermalStart = currentThermalState()

        // Calibrate Exp 3 synthetic layer steps ONCE before repeats so every
        // repeat executes the exact same GPU workload.
        let workBytes = max(config.dvfsWorkBufferBytes, 1 << 20)
        let opts: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
        guard let calWorkBuf = device.makeBuffer(length: workBytes, options: opts),
            let calOutBuf = device.makeBuffer(length: max(config.layers * 128, 128), options: opts)
        else {
            throw ProbeError.unavailable("failed to allocate calibration buffers")
        }
        let workWordCount = workBytes / 16
        let u32Ptr = calWorkBuf.contents().bindMemory(to: UInt32.self, capacity: workBytes / 4)
        for i in stride(from: 0, to: workBytes / 4, by: 16) {
            u32Ptr[i] = UInt32(0x3F00_0000 | (i & 0x000F_FFFF))
        }
        try ctx.warmGPUClock(targetSeconds: 0.030)
        let cal250 = try calibrateSynthLayer(
            context: ctx, workBuf: calWorkBuf, outBuf: calOutBuf, workWordCount: workWordCount, targetUs: 250.0
        )
        let cal100: (groups: Int, steps: Int, measuredUs: Double)
        let cal500: (groups: Int, steps: Int, measuredUs: Double)
        if config.includeExtendedRegimes {
            cal100 = try calibrateSynthLayer(
                context: ctx, workBuf: calWorkBuf, outBuf: calOutBuf, workWordCount: workWordCount, targetUs: 100.0
            )
            cal500 = try calibrateSynthLayer(
                context: ctx, workBuf: calWorkBuf, outBuf: calOutBuf, workWordCount: workWordCount, targetUs: 500.0
            )
        } else {
            cal100 = cal250
            cal500 = cal250
        }
        let calibration = Calibration(
            groups: cal250.groups,
            steps250: cal250.steps,
            measured250Us: cal250.measuredUs,
            steps100: cal100.steps,
            measured100Us: cal100.measuredUs,
            steps500: cal500.steps,
            measured500Us: cal500.measuredUs
        )

        var runs: [RepeatRun] = []
        runs.reserveCapacity(config.repeats)
        for rep in 0..<config.repeats {
            let exp1 = try runSharedEventRTT(context: ctx, config: config)
            let exp2 = try runIndirectSkip(context: ctx, config: config)
            let exp3 = try runDVFSCurve(
                context: ctx,
                config: config,
                calibration: calibration,
                workBuf: calWorkBuf,
                outBuf: calOutBuf
            )
            runs.append(RepeatRun(
                repeatIndex: rep,
                sharedEventRTT: exp1,
                indirectSkip: exp2,
                dvfsCurve: exp3
            ))
        }

        let env = EnvironmentInfo(
            machineModel: sysctlString("hw.model") ?? sysctlString("hw.machine") ?? "unknown",
            cpuBrand: sysctlString("machdep.cpu.brand_string") ?? device.name,
            gpuName: device.name,
            recommendedMaxWorkingSetBytes: device.recommendedMaxWorkingSetSize,
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            buildConfiguration: currentBuildConfiguration(),
            gitRevision: BuildInfo.gitRevision,
            thermalStateStart: thermalStart,
            thermalStateEnd: currentThermalState()
        )
        return FullSweepReport(environment: env, repeats: runs)
    }

    // MARK: - Experiment 1: MTLSharedEvent GPU->CPU->GPU RTT

    public static func runSharedEventRTT(
        context ctx: Context,
        config: SweepConfig
    ) throws -> SharedEventRTTResult {
        let layers = config.layers
        let warmup = config.rttWarmup
        let measured = config.rttIterations

        let bufBytes = max(layers * MemoryLayout<UInt32>.stride, 64)
        let opts: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
        guard let gpuToCpuBuf = ctx.device.makeBuffer(length: bufBytes, options: opts),
            let cpuToGpuBuf = ctx.device.makeBuffer(length: bufBytes, options: opts),
            let verifiedBuf = ctx.device.makeBuffer(length: bufBytes, options: opts)
        else {
            throw ProbeError.unavailable("failed to allocate Exp 1 canary buffers")
        }

        // Scratch buffers for time-bounded 100 us memcpy work inside CPU callback.
        let copyBytes = 64 << 10
        let srcCopy = UnsafeMutableRawPointer.allocate(byteCount: copyBytes, alignment: 64)
        let dstCopy = UnsafeMutableRawPointer.allocate(byteCount: copyBytes, alignment: 64)
        defer {
            srcCopy.deallocate()
            dstCopy.deallocate()
        }
        memset(srcCopy, 0x5A, copyBytes)
        memset(dstCopy, 0x00, copyBytes)

        let targetWorkNs: UInt64 = 100_000  // 100 us
        let memcpy100us: () -> Void = {
            let t0 = MonotonicClock.now()
            while (MonotonicClock.now() &- t0) < targetWorkNs {
                memcpy(dstCopy, srcCopy, copyBytes)
            }
        }

        try ctx.warmGPUClock(targetSeconds: 0.015)

        var variants: [SharedEventRTTResult.Variant] = []

        variants.append(try measureSharedEventVariant(
            context: ctx,
            name: "sharedEvent_perLayerCB_noop",
            singleCB: false,
            layers: layers,
            warmup: warmup,
            measured: measured,
            gpuToCpuBuf: gpuToCpuBuf,
            cpuToGpuBuf: cpuToGpuBuf,
            verifiedBuf: verifiedBuf,
            workBlock: nil
        ))

        variants.append(try measureSharedEventVariant(
            context: ctx,
            name: "sharedEvent_singleCB_noop",
            singleCB: true,
            layers: layers,
            warmup: warmup,
            measured: measured,
            gpuToCpuBuf: gpuToCpuBuf,
            cpuToGpuBuf: cpuToGpuBuf,
            verifiedBuf: verifiedBuf,
            workBlock: nil
        ))

        variants.append(try measureSharedEventVariant(
            context: ctx,
            name: "sharedEvent_perLayerCB_memcpy100us",
            singleCB: false,
            layers: layers,
            warmup: warmup,
            measured: measured,
            gpuToCpuBuf: gpuToCpuBuf,
            cpuToGpuBuf: cpuToGpuBuf,
            verifiedBuf: verifiedBuf,
            workBlock: memcpy100us
        ))

        variants.append(try measureWaitUntilCompletedVariant(
            context: ctx,
            name: "waitUntilCompleted_reencode_noop",
            layers: layers,
            warmup: warmup,
            measured: measured,
            gpuToCpuBuf: gpuToCpuBuf,
            cpuToGpuBuf: cpuToGpuBuf,
            verifiedBuf: verifiedBuf,
            workBlock: nil
        ))

        variants.append(try measureWaitUntilCompletedVariant(
            context: ctx,
            name: "waitUntilCompleted_reencode_memcpy100us",
            layers: layers,
            warmup: warmup,
            measured: measured,
            gpuToCpuBuf: gpuToCpuBuf,
            cpuToGpuBuf: cpuToGpuBuf,
            verifiedBuf: verifiedBuf,
            workBlock: memcpy100us
        ))

        return SharedEventRTTResult(
            layers: layers,
            warmupIterations: warmup,
            measuredIterations: measured,
            variants: variants
        )
    }

    private static func measureSharedEventVariant(
        context ctx: Context,
        name: String,
        singleCB: Bool,
        layers: Int,
        warmup: Int,
        measured: Int,
        gpuToCpuBuf: MTLBuffer,
        cpuToGpuBuf: MTLBuffer,
        verifiedBuf: MTLBuffer,
        workBlock: (() -> Void)?
    ) throws -> SharedEventRTTResult.Variant {
        guard let gpuToCpuEvent = ctx.device.makeSharedEvent(),
            let cpuToGpuEvent = ctx.device.makeSharedEvent()
        else {
            throw ProbeError.unavailable("failed to create MTLSharedEvent")
        }

        let gpuPtr = gpuToCpuBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let cpuPtr = cpuToGpuBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let verPtr = verifiedBuf.contents().bindMemory(to: UInt32.self, capacity: layers)

        var stepRTTsMs: [Double] = []
        stepRTTsMs.reserveCapacity(measured * max(layers - 1, 1))
        var amortizedWallsMs: [Double] = []
        amortizedWallsMs.reserveCapacity(measured)
        var callbackWorkUs: [Double] = []
        callbackWorkUs.reserveCapacity(measured * layers)

        var verifiedCount = 0
        var failureCount = 0
        var eventBase: UInt64 = 0

        let timestamps = UnsafeMutablePointer<UInt64>.allocate(capacity: layers)
        let workDurationsNs = UnsafeMutablePointer<UInt64>.allocate(capacity: layers)
        let mismatchFlags = UnsafeMutablePointer<UInt32>.allocate(capacity: layers)
        defer {
            ctx.listenerQueue.sync {}
            timestamps.deallocate()
            workDurationsNs.deallocate()
            mismatchFlags.deallocate()
        }

        for iter in 0..<(warmup + measured) {
            let iterTag = UInt32(iter + 1)
            memset(gpuToCpuBuf.contents(), 0, layers * MemoryLayout<UInt32>.stride)
            memset(cpuToGpuBuf.contents(), 0, layers * MemoryLayout<UInt32>.stride)
            memset(verifiedBuf.contents(), 0, layers * MemoryLayout<UInt32>.stride)
            memset(mismatchFlags, 0, layers * MemoryLayout<UInt32>.stride)

            let sem = DispatchSemaphore(value: 0)
            let lastSignalVal = eventBase + UInt64(layers)

            for layer in 0..<layers {
                let sigVal = eventBase + UInt64(layer + 1)
                let expectedFromGPU = (iterTag << 16) | UInt32(layer + 1)
                let responseToGPU = ((iterTag ^ 0xA55A) << 16) | UInt32(layer + 1)
                gpuToCpuEvent.notify(ctx.listener, atValue: sigVal) { _, _ in
                    let tEnter = MonotonicClock.now()
                    timestamps[layer] = tEnter
                    if gpuPtr[layer] != expectedFromGPU {
                        mismatchFlags[layer] = 1
                    }
                    let tWorkStart = MonotonicClock.now()
                    workBlock?()
                    cpuPtr[layer] = responseToGPU
                    workDurationsNs[layer] = MonotonicClock.now() &- tWorkStart
                    cpuToGpuEvent.signaledValue = sigVal
                    if sigVal == lastSignalVal {
                        sem.signal()
                    }
                }
            }

            let tStart = MonotonicClock.now()
            let lastCB: MTLCommandBuffer
            if singleCB {
                guard let cb = ctx.queue.makeCommandBuffer() else {
                    cpuToGpuEvent.signaledValue = lastSignalVal
                    throw ProbeError.commandFailed("\(name): failed to create single CB")
                }
                for layer in 0..<layers {
                    let sigVal = eventBase + UInt64(layer + 1)
                    var lIdx = UInt32(layer)
                    var tag = iterTag

                    guard let enc0 = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                        cpuToGpuEvent.signaledValue = lastSignalVal
                        throw ProbeError.commandFailed("\(name): failed to create produce encoder")
                    }
                    enc0.setComputePipelineState(ctx.routeProducePipeline)
                    enc0.setBuffer(gpuToCpuBuf, offset: 0, index: 0)
                    enc0.setBytes(&lIdx, length: 4, index: 1)
                    enc0.setBytes(&tag, length: 4, index: 2)
                    enc0.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                    )
                    enc0.endEncoding()

                    cb.encodeSignalEvent(gpuToCpuEvent, value: sigVal)
                    cb.encodeWaitForEvent(cpuToGpuEvent, value: sigVal)

                    guard let enc1 = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                        cpuToGpuEvent.signaledValue = lastSignalVal
                        throw ProbeError.commandFailed("\(name): failed to create consume encoder")
                    }
                    enc1.setComputePipelineState(ctx.missConsumePipeline)
                    enc1.setBuffer(cpuToGpuBuf, offset: 0, index: 0)
                    enc1.setBuffer(verifiedBuf, offset: 0, index: 1)
                    enc1.setBytes(&lIdx, length: 4, index: 2)
                    enc1.setBytes(&tag, length: 4, index: 3)
                    enc1.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                    )
                    enc1.endEncoding()
                }
                cb.commit()
                lastCB = cb
            } else {
                var committedLast: MTLCommandBuffer?
                for layer in 0..<layers {
                    let sigVal = eventBase + UInt64(layer + 1)
                    var lIdx = UInt32(layer)
                    var tag = iterTag
                    guard let cb = ctx.queue.makeCommandBuffer() else {
                        cpuToGpuEvent.signaledValue = lastSignalVal
                        throw ProbeError.commandFailed("\(name): failed to create layer CB \(layer)")
                    }
                    guard let enc0 = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                        cpuToGpuEvent.signaledValue = lastSignalVal
                        throw ProbeError.commandFailed("\(name): failed to create produce encoder")
                    }
                    enc0.setComputePipelineState(ctx.routeProducePipeline)
                    enc0.setBuffer(gpuToCpuBuf, offset: 0, index: 0)
                    enc0.setBytes(&lIdx, length: 4, index: 1)
                    enc0.setBytes(&tag, length: 4, index: 2)
                    enc0.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                    )
                    enc0.endEncoding()

                    cb.encodeSignalEvent(gpuToCpuEvent, value: sigVal)
                    cb.encodeWaitForEvent(cpuToGpuEvent, value: sigVal)

                    guard let enc1 = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                        cpuToGpuEvent.signaledValue = lastSignalVal
                        throw ProbeError.commandFailed("\(name): failed to create consume encoder")
                    }
                    enc1.setComputePipelineState(ctx.missConsumePipeline)
                    enc1.setBuffer(cpuToGpuBuf, offset: 0, index: 0)
                    enc1.setBuffer(verifiedBuf, offset: 0, index: 1)
                    enc1.setBytes(&lIdx, length: 4, index: 2)
                    enc1.setBytes(&tag, length: 4, index: 3)
                    enc1.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                    )
                    enc1.endEncoding()

                    cb.commit()
                    committedLast = cb
                }
                guard let finalCB = committedLast else {
                    throw ProbeError.commandFailed("\(name): zero layers")
                }
                lastCB = finalCB
            }

            let waitResult = sem.wait(timeout: .now() + .seconds(10))
            if waitResult == .timedOut {
                cpuToGpuEvent.signaledValue = lastSignalVal
                lastCB.waitUntilCompleted()
                throw ProbeError.timeout("\(name): shared event chain timed out at iter \(iter)")
            }
            lastCB.waitUntilCompleted()
            let tEnd = MonotonicClock.now()

            if let err = lastCB.error {
                throw ProbeError.commandFailed("\(name): CB error \(err)")
            }

            for layer in 0..<layers {
                let expectedOut = ((iterTag ^ 0xA55A) << 16) | UInt32(layer + 1)
                if mismatchFlags[layer] == 0 && verPtr[layer] == expectedOut {
                    verifiedCount += 1
                } else {
                    failureCount += 1
                }
            }

            if iter >= warmup {
                amortizedWallsMs.append(MonotonicClock.seconds(from: tStart, to: tEnd) * 1e3 / Double(layers))
                for layer in 1..<layers {
                    let dtMs = MonotonicClock.seconds(from: timestamps[layer - 1], to: timestamps[layer]) * 1e3
                    stepRTTsMs.append(dtMs)
                }
                for layer in 0..<layers {
                    callbackWorkUs.append(Double(workDurationsNs[layer]) / 1_000.0)
                }
            }
            eventBase = lastSignalVal
        }

        if failureCount > 0 {
            throw ProbeError.verificationFailed("\(name): \(failureCount) canary ordering failures")
        }

        return SharedEventRTTResult.Variant(
            name: name,
            medianLayerRTTMs: percentile(stepRTTsMs, 0.50),
            p10LayerRTTMs: percentile(stepRTTsMs, 0.10),
            p90LayerRTTMs: percentile(stepRTTsMs, 0.90),
            maxLayerRTTMs: stepRTTsMs.max() ?? 0,
            amortizedLayerWallMs: percentile(amortizedWallsMs, 0.50),
            medianCallbackWorkUs: percentile(callbackWorkUs, 0.50),
            canariesVerified: verifiedCount,
            canaryFailures: failureCount
        )
    }

    private static func measureWaitUntilCompletedVariant(
        context ctx: Context,
        name: String,
        layers: Int,
        warmup: Int,
        measured: Int,
        gpuToCpuBuf: MTLBuffer,
        cpuToGpuBuf: MTLBuffer,
        verifiedBuf: MTLBuffer,
        workBlock: (() -> Void)?
    ) throws -> SharedEventRTTResult.Variant {
        let gpuPtr = gpuToCpuBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let cpuPtr = cpuToGpuBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let verPtr = verifiedBuf.contents().bindMemory(to: UInt32.self, capacity: layers)

        var layerRTTsMs: [Double] = []
        layerRTTsMs.reserveCapacity(measured * layers)
        var amortizedWallsMs: [Double] = []
        amortizedWallsMs.reserveCapacity(measured)
        var callbackWorkUs: [Double] = []
        callbackWorkUs.reserveCapacity(measured * layers)

        var verifiedCount = 0
        var failureCount = 0

        for iter in 0..<(warmup + measured) {
            let iterTag = UInt32(iter + 1)
            memset(gpuToCpuBuf.contents(), 0, layers * MemoryLayout<UInt32>.stride)
            memset(cpuToGpuBuf.contents(), 0, layers * MemoryLayout<UInt32>.stride)
            memset(verifiedBuf.contents(), 0, layers * MemoryLayout<UInt32>.stride)

            let tIterStart = MonotonicClock.now()
            for layer in 0..<layers {
                let tLayerStart = MonotonicClock.now()
                var lIdx = UInt32(layer)
                var tag = iterTag

                guard let cb0 = ctx.queue.makeCommandBuffer(),
                    let enc0 = cb0.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw ProbeError.commandFailed("\(name): failed to create produce CB")
                }
                enc0.setComputePipelineState(ctx.routeProducePipeline)
                enc0.setBuffer(gpuToCpuBuf, offset: 0, index: 0)
                enc0.setBytes(&lIdx, length: 4, index: 1)
                enc0.setBytes(&tag, length: 4, index: 2)
                enc0.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                )
                enc0.endEncoding()
                cb0.commit()
                cb0.waitUntilCompleted()
                if let err = cb0.error { throw ProbeError.commandFailed("\(name): produce CB error \(err)") }

                let expectedFromGPU = (iterTag << 16) | UInt32(layer + 1)
                let gpuOK = (gpuPtr[layer] == expectedFromGPU)

                let tWorkStart = MonotonicClock.now()
                workBlock?()
                let responseToGPU = ((iterTag ^ 0xA55A) << 16) | UInt32(layer + 1)
                cpuPtr[layer] = responseToGPU
                let workNs = MonotonicClock.now() &- tWorkStart

                guard let cb1 = ctx.queue.makeCommandBuffer(),
                    let enc1 = cb1.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw ProbeError.commandFailed("\(name): failed to create consume CB")
                }
                enc1.setComputePipelineState(ctx.missConsumePipeline)
                enc1.setBuffer(cpuToGpuBuf, offset: 0, index: 0)
                enc1.setBuffer(verifiedBuf, offset: 0, index: 1)
                enc1.setBytes(&lIdx, length: 4, index: 2)
                enc1.setBytes(&tag, length: 4, index: 3)
                enc1.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                )
                enc1.endEncoding()
                cb1.commit()
                cb1.waitUntilCompleted()
                if let err = cb1.error { throw ProbeError.commandFailed("\(name): consume CB error \(err)") }

                let tLayerEnd = MonotonicClock.now()
                if gpuOK && verPtr[layer] == responseToGPU {
                    verifiedCount += 1
                } else {
                    failureCount += 1
                }

                if iter >= warmup {
                    layerRTTsMs.append(MonotonicClock.seconds(from: tLayerStart, to: tLayerEnd) * 1e3)
                    callbackWorkUs.append(Double(workNs) / 1_000.0)
                }
            }
            let tIterEnd = MonotonicClock.now()
            if iter >= warmup {
                amortizedWallsMs.append(MonotonicClock.seconds(from: tIterStart, to: tIterEnd) * 1e3 / Double(layers))
            }
        }

        if failureCount > 0 {
            throw ProbeError.verificationFailed("\(name): \(failureCount) canary ordering failures")
        }

        return SharedEventRTTResult.Variant(
            name: name,
            medianLayerRTTMs: percentile(layerRTTsMs, 0.50),
            p10LayerRTTMs: percentile(layerRTTsMs, 0.10),
            p90LayerRTTMs: percentile(layerRTTsMs, 0.90),
            maxLayerRTTMs: layerRTTsMs.max() ?? 0,
            amortizedLayerWallMs: percentile(amortizedWallsMs, 0.50),
            medianCallbackWorkUs: percentile(callbackWorkUs, 0.50),
            canariesVerified: verifiedCount,
            canaryFailures: failureCount
        )
    }

    // MARK: - Experiment 2: dispatchThreadgroups(indirectBuffer:) {0,0,0} Skip Overhead

    public static func runIndirectSkip(
        context ctx: Context,
        config: SweepConfig
    ) throws -> IndirectSkipResult {
        let layers = config.layers
        let warmup = config.indirectWarmup
        let measured = config.indirectIterations
        let activeGroups = config.indirectActiveGroups
        let opts: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]

        let indirectStride = 16
        guard let indirectBuf = ctx.device.makeBuffer(length: max(layers * indirectStride, 64), options: opts),
            let flagsBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let sentinelBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let workInputBuf = ctx.device.makeBuffer(length: 64 << 10, options: opts),
            let workSumsBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts)
        else {
            throw ProbeError.unavailable("failed to allocate Exp 2 buffers")
        }

        let inPtr = workInputBuf.contents().bindMemory(to: UInt32.self, capacity: (64 << 10) / 4)
        for i in 0..<((64 << 10) / 4) { inPtr[i] = UInt32(truncatingIfNeeded: i) &* 2654435761 }

        try ctx.warmGPUClock(targetSeconds: 0.020)

        let singleCBResult = try measureIndirectMode(
            context: ctx,
            mode: "singleCB",
            singleCB: true,
            layers: layers,
            warmup: warmup,
            measured: measured,
            activeGroups: activeGroups,
            indirectBuf: indirectBuf,
            indirectStride: indirectStride,
            flagsBuf: flagsBuf,
            sentinelBuf: sentinelBuf,
            workInputBuf: workInputBuf,
            workSumsBuf: workSumsBuf
        )

        let perLayerCBResult = try measureIndirectMode(
            context: ctx,
            mode: "perLayerCB",
            singleCB: false,
            layers: layers,
            warmup: warmup,
            measured: measured,
            activeGroups: activeGroups,
            indirectBuf: indirectBuf,
            indirectStride: indirectStride,
            flagsBuf: flagsBuf,
            sentinelBuf: sentinelBuf,
            workInputBuf: workInputBuf,
            workSumsBuf: workSumsBuf
        )

        return IndirectSkipResult(
            layers: layers,
            warmupIterations: warmup,
            measuredIterations: measured,
            activeGroups: activeGroups,
            modes: [singleCBResult, perLayerCBResult]
        )
    }

    private enum IndirectArm: CaseIterable {
        case directBaseline
        case indirectZeroSkip
        case indirectActiveMin
        case indirectActiveWork
        case directActiveWork
    }

    private static func measureIndirectMode(
        context ctx: Context,
        mode: String,
        singleCB: Bool,
        layers: Int,
        warmup: Int,
        measured: Int,
        activeGroups: Int,
        indirectBuf: MTLBuffer,
        indirectStride: Int,
        flagsBuf: MTLBuffer,
        sentinelBuf: MTLBuffer,
        workInputBuf: MTLBuffer,
        workSumsBuf: MTLBuffer
    ) throws -> IndirectSkipResult.ModeResult {
        guard let orderEvent = ctx.device.makeEvent() else {
            throw ProbeError.unavailable("failed to create MTLEvent for Exp 2")
        }
        let tgWidth = min(128, ctx.indirectMissWorkPipeline.maxTotalThreadsPerThreadgroup)
        let sentinelInitial: UInt32 = 0xCAFEBABE
        let flagsPtr = flagsBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let sentinelPtr = sentinelBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let inputWords = UInt32(workInputBuf.length / 4)

        var gpuUsByArm: [IndirectArm: [Double]] = [:]
        var wallUsByArm: [IndirectArm: [Double]] = [:]
        for arm in IndirectArm.allCases {
            gpuUsByArm[arm] = []
            wallUsByArm[arm] = []
        }

        var zeroSkipVerifiedAll = true
        var activeVerifiedAll = true
        let arms = IndirectArm.allCases
        var orderCounter: UInt64 = 0

        for iter in 0..<(warmup + measured) {
            let offset = iter % arms.count
            for step in 0..<arms.count {
                let arm = arms[(offset + step) % arms.count]
                let groupsForArm: UInt32
                switch arm {
                case .directBaseline, .indirectZeroSkip:
                    groupsForArm = 0
                case .indirectActiveMin:
                    groupsForArm = 1
                case .indirectActiveWork, .directActiveWork:
                    groupsForArm = UInt32(activeGroups)
                }

                for l in 0..<layers {
                    flagsPtr[l] = groupsForArm
                    sentinelPtr[l] = sentinelInitial
                }

                let tStart = MonotonicClock.now()
                let totalGPUSeconds: Double

                if singleCB {
                    guard let cb = ctx.queue.makeCommandBuffer(),
                        let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
                    else {
                        throw ProbeError.commandFailed("\(mode): failed to create CB/encoder")
                    }
                    for l in 0..<layers {
                        var layerIdx = UInt32(l)
                        var words = inputWords
                        enc.setComputePipelineState(ctx.classifyIndirectPipeline)
                        enc.setBuffer(flagsBuf, offset: 0, index: 0)
                        enc.setBuffer(indirectBuf, offset: l * indirectStride, index: 1)
                        enc.setBytes(&layerIdx, length: 4, index: 2)
                        enc.dispatchThreadgroups(
                            MTLSize(width: 1, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                        )
                        if arm != .directBaseline {
                            enc.memoryBarrier(scope: .buffers)
                            enc.setComputePipelineState(ctx.indirectMissWorkPipeline)
                            enc.setBuffer(workInputBuf, offset: 0, index: 0)
                            enc.setBuffer(sentinelBuf, offset: 0, index: 1)
                            enc.setBuffer(workSumsBuf, offset: 0, index: 2)
                            enc.setBytes(&layerIdx, length: 4, index: 3)
                            enc.setBytes(&words, length: 4, index: 4)
                            switch arm {
                            case .indirectZeroSkip, .indirectActiveMin, .indirectActiveWork:
                                enc.dispatchThreadgroups(
                                    indirectBuffer: indirectBuf,
                                    indirectBufferOffset: l * indirectStride,
                                    threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
                                )
                            case .directActiveWork:
                                enc.dispatchThreadgroups(
                                    MTLSize(width: Int(groupsForArm), height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
                                )
                            case .directBaseline:
                                break
                            }
                        }
                        if l + 1 < layers {
                            enc.memoryBarrier(scope: .buffers)
                        }
                    }
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    if let err = cb.error {
                        throw ProbeError.commandFailed("\(mode): CB error \(err)")
                    }
                    totalGPUSeconds = max(0, cb.gpuEndTime - cb.gpuStartTime)
                } else {
                    var cbs: [MTLCommandBuffer] = []
                    cbs.reserveCapacity(layers)
                    for l in 0..<layers {
                        var layerIdx = UInt32(l)
                        var words = inputWords
                        guard let cb = ctx.queue.makeCommandBuffer() else {
                            throw ProbeError.commandFailed("\(mode): failed to create layer CB")
                        }
                        if l > 0 {
                            cb.encodeWaitForEvent(orderEvent, value: orderCounter)
                        }
                        guard let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                            throw ProbeError.commandFailed("\(mode): failed to create layer encoder")
                        }
                        enc.setComputePipelineState(ctx.classifyIndirectPipeline)
                        enc.setBuffer(flagsBuf, offset: 0, index: 0)
                        enc.setBuffer(indirectBuf, offset: l * indirectStride, index: 1)
                        enc.setBytes(&layerIdx, length: 4, index: 2)
                        enc.dispatchThreadgroups(
                            MTLSize(width: 1, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                        )
                        if arm != .directBaseline {
                            enc.memoryBarrier(scope: .buffers)
                            enc.setComputePipelineState(ctx.indirectMissWorkPipeline)
                            enc.setBuffer(workInputBuf, offset: 0, index: 0)
                            enc.setBuffer(sentinelBuf, offset: 0, index: 1)
                            enc.setBuffer(workSumsBuf, offset: 0, index: 2)
                            enc.setBytes(&layerIdx, length: 4, index: 3)
                            enc.setBytes(&words, length: 4, index: 4)
                            switch arm {
                            case .indirectZeroSkip, .indirectActiveMin, .indirectActiveWork:
                                enc.dispatchThreadgroups(
                                    indirectBuffer: indirectBuf,
                                    indirectBufferOffset: l * indirectStride,
                                    threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
                                )
                            case .directActiveWork:
                                enc.dispatchThreadgroups(
                                    MTLSize(width: Int(groupsForArm), height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
                                )
                            case .directBaseline:
                                break
                            }
                        }
                        enc.endEncoding()
                        orderCounter &+= 1
                        cb.encodeSignalEvent(orderEvent, value: orderCounter)
                        cb.commit()
                        cbs.append(cb)
                    }
                    cbs.last?.waitUntilCompleted()
                    for cb in cbs {
                        if let err = cb.error {
                            throw ProbeError.commandFailed("\(mode): layer CB error \(err)")
                        }
                    }
                    totalGPUSeconds = unionBusySeconds(cbs.map { ($0.gpuStartTime, $0.gpuEndTime) })
                }

                let wallSeconds = MonotonicClock.seconds(since: tStart)

                switch arm {
                case .directBaseline, .indirectZeroSkip:
                    for l in 0..<layers where sentinelPtr[l] != sentinelInitial {
                        zeroSkipVerifiedAll = false
                    }
                case .indirectActiveMin, .indirectActiveWork, .directActiveWork:
                    for l in 0..<layers {
                        let expected = UInt32(0x13570000) | UInt32(l + 1)
                        if sentinelPtr[l] != expected {
                            activeVerifiedAll = false
                        }
                    }
                }

                if iter >= warmup {
                    gpuUsByArm[arm]?.append(totalGPUSeconds * 1e6 / Double(layers))
                    wallUsByArm[arm]?.append(wallSeconds * 1e6 / Double(layers))
                }
            }
        }

        if !zeroSkipVerifiedAll {
            throw ProbeError.verificationFailed("\(mode): indirect {0,0,0} skip touched sentinel output")
        }
        if !activeVerifiedAll {
            throw ProbeError.verificationFailed("\(mode): active indirect/direct dispatch failed to update sentinel")
        }

        let directBaseGPU = gpuUsByArm[.directBaseline] ?? []
        let directBaseWall = wallUsByArm[.directBaseline] ?? []
        let skipGPU = gpuUsByArm[.indirectZeroSkip] ?? []
        let skipWall = wallUsByArm[.indirectZeroSkip] ?? []

        let baseMedGPU = percentile(directBaseGPU, 0.50)
        let baseMedWall = percentile(directBaseWall, 0.50)
        let skipMedGPU = percentile(skipGPU, 0.50)
        let skipMedWall = percentile(skipWall, 0.50)

        return IndirectSkipResult.ModeResult(
            mode: mode,
            directBaselineGPUUsPerLayer: baseMedGPU,
            directBaselineGPUP10UsPerLayer: percentile(directBaseGPU, 0.10),
            directBaselineGPUP90UsPerLayer: percentile(directBaseGPU, 0.90),
            directBaselineWallUsPerLayer: baseMedWall,
            indirectZeroSkipGPUUsPerLayer: skipMedGPU,
            indirectZeroSkipGPUP10UsPerLayer: percentile(skipGPU, 0.10),
            indirectZeroSkipGPUP90UsPerLayer: percentile(skipGPU, 0.90),
            indirectZeroSkipWallUsPerLayer: skipMedWall,
            indirectZeroSkipDeltaGPUUsPerLayer: skipMedGPU - baseMedGPU,
            indirectZeroSkipDeltaWallUsPerLayer: skipMedWall - baseMedWall,
            indirectActiveMinGPUUsPerLayer: percentile(gpuUsByArm[.indirectActiveMin] ?? [], 0.50),
            indirectActiveWorkGPUUsPerLayer: percentile(gpuUsByArm[.indirectActiveWork] ?? [], 0.50),
            directActiveWorkGPUUsPerLayer: percentile(gpuUsByArm[.directActiveWork] ?? [], 0.50),
            zeroSkipSentinelsUntouched: zeroSkipVerifiedAll,
            activeSentinelsUpdated: activeVerifiedAll
        )
    }

    // MARK: - Experiment 3: CLPC DVFS Duty-Cycle Curve

    private enum GapWorkKind {
        case none
        case sleepIdle
        case memcpyCPU
        case preadFile
    }

    private enum EventChainMode {
        case allHitNoWait
        case reactiveEveryLayer
        case missOnlyWait
        case overlappedPrefetch
    }

    static func runDVFSCurve(
        context ctx: Context,
        config: SweepConfig,
        calibration: Calibration,
        workBuf: MTLBuffer,
        outBuf: MTLBuffer
    ) throws -> DVFSCurveResult {
        let layers = config.layers
        let warmup = config.dvfsWarmupTokens
        let measured = config.dvfsMeasuredTokens
        let opts: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
        let workWordCount = workBuf.length / 16

        guard let indirectBuf = ctx.device.makeBuffer(length: max(layers * 16, 64), options: opts),
            let flagsBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let sentinelBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let missSumsBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let gpuCanaryBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let cpuCanaryBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts),
            let verCanaryBuf = ctx.device.makeBuffer(length: max(layers * 4, 64), options: opts)
        else {
            throw ProbeError.unavailable("failed to allocate Exp 3 buffers")
        }

        let ioChunkBytes = 256 << 10
        let copySrc = UnsafeMutableRawPointer.allocate(byteCount: ioChunkBytes, alignment: 64)
        let copyDst = UnsafeMutableRawPointer.allocate(byteCount: ioChunkBytes, alignment: 64)
        defer {
            copySrc.deallocate()
            copyDst.deallocate()
        }
        memset(copySrc, 0x3C, ioChunkBytes)
        memset(copyDst, 0x00, ioChunkBytes)

        let preadPath = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-dvfs-probe-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString).bin")
            .path
        let preadFD = try createPreadProbeFile(path: preadPath, totalBytes: config.dvfsPreadFileBytes)
        defer {
            close(preadFD)
            unlink(preadPath)
        }

        // Establish true continuous top-clock FMA peak after a 30 ms warmup.
        let peakFMABaseline = try ctx.measureContinuousFMABaselinePeak(rounds: 10)
        let targetPrimaryUs = 250.0

        var rawRegimes: [(
            name: String,
            category: String,
            targetLayerUs: Double,
            requestedGapUs: Double,
            actualGapUsMedian: Double,
            hitRate: Double,
            fmaSamples: [Double],
            layerGPUsUs: [Double],
            tokenWallsMs: [Double],
            canariesVerified: Int,
            canaryFailures: Int
        )] = []

        func cooldown() {
            if config.dvfsCooldownSeconds > 0 {
                usleep(useconds_t(config.dvfsCooldownSeconds * 1e6))
            }
        }

        // Regime A1: Continuous 40 layers in 1 CB (100% GPU occupancy reference).
        let a1 = try runContinuousRegime(
            context: ctx,
            singleCB: true,
            layers: layers,
            warmup: warmup,
            measured: measured,
            workBuf: workBuf,
            outBuf: outBuf,
            workWordCount: workWordCount,
            workGroups: calibration.groups,
            workSteps: calibration.steps250
        )
        rawRegimes.append((
            "A1_continuous_singleCB", "A_continuous", targetPrimaryUs, 0, 0, 1.0,
            a1.fmaSamples, a1.layerGPUsUs, a1.tokenWallsMs, 0, 0
        ))

        let continuousPeakFMA = max(peakFMABaseline, percentile(a1.fmaSamples, 0.50))
        let continuousLayerGPUUs = max(percentile(a1.layerGPUsUs, 0.50), 1e-3)

        // Regime A2: Continuous 40 MTLEvent-serialized CBs with 0 gap.
        cooldown()
        let a2 = try runContinuousRegime(
            context: ctx,
            singleCB: false,
            layers: layers,
            warmup: warmup,
            measured: measured,
            workBuf: workBuf,
            outBuf: outBuf,
            workWordCount: workWordCount,
            workGroups: calibration.groups,
            workSteps: calibration.steps250
        )
        rawRegimes.append((
            "A2_continuous_40CBs_0gap", "A_continuous", targetPrimaryUs, 0, 0, 1.0,
            a2.fmaSamples, a2.layerGPUsUs, a2.tokenWallsMs, 0, 0
        ))

        // Regime B: Pulsed host-sync (`waitUntilCompleted`) per layer + idle sleep gaps.
        let idleGapsUs: [Double] = config.includeExtendedRegimes
            ? [0, 50, 100, 200, 500, 1000, 1500]
            : [0, 500]
        for gapUs in idleGapsUs {
            cooldown()
            let res = try runPulsedRegime(
                context: ctx,
                layers: layers,
                warmup: warmup,
                measured: measured,
                workBuf: workBuf,
                outBuf: outBuf,
                workWordCount: workWordCount,
                workGroups: calibration.groups,
                workSteps: calibration.steps250,
                gapKind: gapUs == 0 ? .none : .sleepIdle,
                requestedGapUs: gapUs,
                copySrc: copySrc,
                copyDst: copyDst,
                copyBytes: ioChunkBytes,
                preadFD: preadFD,
                preadFileBytes: config.dvfsPreadFileBytes
            )
            rawRegimes.append((
                "B_pulsed_idle_\(Int(gapUs))us", "B_pulsed_idle", targetPrimaryUs, gapUs, res.actualGapUsMedian, 1.0,
                res.fmaSamples, res.layerGPUsUs, res.tokenWallsMs, 0, 0
            ))
        }

        // Regime B (CPU memcpy work during gap) and Regime B (real F_NOCACHE pread during gap).
        let activeGapsUs: [Double] = config.includeExtendedRegimes ? [200, 500, 1000, 1500] : [500]
        for gapUs in activeGapsUs {
            cooldown()
            let memRes = try runPulsedRegime(
                context: ctx,
                layers: layers,
                warmup: warmup,
                measured: measured,
                workBuf: workBuf,
                outBuf: outBuf,
                workWordCount: workWordCount,
                workGroups: calibration.groups,
                workSteps: calibration.steps250,
                gapKind: .memcpyCPU,
                requestedGapUs: gapUs,
                copySrc: copySrc,
                copyDst: copyDst,
                copyBytes: ioChunkBytes,
                preadFD: preadFD,
                preadFileBytes: config.dvfsPreadFileBytes
            )
            rawRegimes.append((
                "B_pulsed_memcpy_\(Int(gapUs))us", "B_pulsed_memcpy", targetPrimaryUs, gapUs, memRes.actualGapUsMedian,
                1.0, memRes.fmaSamples, memRes.layerGPUsUs, memRes.tokenWallsMs, 0, 0
            ))

            cooldown()
            let preadRes = try runPulsedRegime(
                context: ctx,
                layers: layers,
                warmup: warmup,
                measured: measured,
                workBuf: workBuf,
                outBuf: outBuf,
                workWordCount: workWordCount,
                workGroups: calibration.groups,
                workSteps: calibration.steps250,
                gapKind: .preadFile,
                requestedGapUs: gapUs,
                copySrc: copySrc,
                copyDst: copyDst,
                copyBytes: ioChunkBytes,
                preadFD: preadFD,
                preadFileBytes: config.dvfsPreadFileBytes
            )
            rawRegimes.append((
                "B_pulsed_pread_\(Int(gapUs))us", "B_pulsed_pread", targetPrimaryUs, gapUs, preadRes.actualGapUsMedian,
                1.0, preadRes.fmaSamples, preadRes.layerGPUsUs, preadRes.tokenWallsMs, 0, 0
            ))
        }

        // Duration sensitivity (100 us and 500 us per-layer GPU bursts at 0 us and 1000 us idle gap).
        if config.includeExtendedRegimes {
            for (label, targetUs, steps) in [
                ("100us", 100.0, calibration.steps100),
                ("500us", 500.0, calibration.steps500),
            ] {
                for gapUs in [0.0, 1000.0] {
                    cooldown()
                    let res = try runPulsedRegime(
                        context: ctx,
                        layers: layers,
                        warmup: warmup,
                        measured: measured,
                        workBuf: workBuf,
                        outBuf: outBuf,
                        workWordCount: workWordCount,
                        workGroups: calibration.groups,
                        workSteps: steps,
                        gapKind: gapUs == 0 ? .none : .sleepIdle,
                        requestedGapUs: gapUs,
                        copySrc: copySrc,
                        copyDst: copyDst,
                        copyBytes: ioChunkBytes,
                        preadFD: preadFD,
                        preadFileBytes: config.dvfsPreadFileBytes
                    )
                    rawRegimes.append((
                        "B_sens_\(label)_gap\(Int(gapUs))us", "B_sensitivity", targetUs, gapUs, res.actualGapUsMedian,
                        1.0, res.fmaSamples, res.layerGPUsUs, res.tokenWallsMs, 0, 0
                    ))
                }
            }
        }

        // Regime C: Pre-encoded MTLSharedEvent-chained continuous queue with indirect {0,0,0} skip.
        let cSpecs: [(name: String, mode: EventChainMode, hitRate: Double, missWorkUs: Double)]
        if config.includeExtendedRegimes {
            cSpecs = [
                ("C_100hit_indirectSkip", .allHitNoWait, 1.00, 0),
                ("C_85hit_reactiveEvery_0us", .reactiveEveryLayer, 0.85, 0),
                ("C_85hit_reactiveEvery_500us", .reactiveEveryLayer, 0.85, 500),
                ("C_85hit_missOnly_0us", .missOnlyWait, 0.85, 0),
                ("C_85hit_missOnly_200us", .missOnlyWait, 0.85, 200),
                ("C_85hit_missOnly_500us", .missOnlyWait, 0.85, 500),
                ("C_85hit_missOnly_1000us", .missOnlyWait, 0.85, 1000),
                ("C_85hit_overlapped_500us", .overlappedPrefetch, 0.85, 500),
                ("C_85hit_overlapped_1000us", .overlappedPrefetch, 0.85, 1000),
                ("C_50hit_missOnly_0us", .missOnlyWait, 0.50, 0),
                ("C_50hit_missOnly_500us", .missOnlyWait, 0.50, 500),
                ("C_50hit_overlapped_500us", .overlappedPrefetch, 0.50, 500),
            ]
        } else {
            cSpecs = [
                ("C_100hit_indirectSkip", .allHitNoWait, 1.00, 0),
                ("C_85hit_missOnly_200us", .missOnlyWait, 0.85, 200),
                ("C_85hit_overlapped_200us", .overlappedPrefetch, 0.85, 200),
            ]
        }

        for spec in cSpecs {
            cooldown()
            let res = try runEventChainedRegime(
                context: ctx,
                layers: layers,
                warmup: warmup,
                measured: measured,
                mode: spec.mode,
                hitRate: spec.hitRate,
                missWorkUs: spec.missWorkUs,
                workBuf: workBuf,
                outBuf: outBuf,
                workWordCount: workWordCount,
                workGroups: calibration.groups,
                workSteps: calibration.steps250,
                indirectBuf: indirectBuf,
                flagsBuf: flagsBuf,
                sentinelBuf: sentinelBuf,
                missSumsBuf: missSumsBuf,
                gpuCanaryBuf: gpuCanaryBuf,
                cpuCanaryBuf: cpuCanaryBuf,
                verCanaryBuf: verCanaryBuf,
                copySrc: copySrc,
                copyDst: copyDst,
                copyBytes: ioChunkBytes
            )
            rawRegimes.append((
                spec.name, "C_event_chained", targetPrimaryUs, spec.missWorkUs, res.actualGapUsMedian,
                spec.hitRate, res.fmaSamples, res.layerGPUsUs, res.tokenWallsMs,
                res.canariesVerified, res.canaryFailures
            ))
        }

        let topClockThreshold = continuousPeakFMA * 0.80
        let regimes: [DVFSCurveResult.RegimeResult] = rawRegimes.map { item in
            let medFMA = percentile(item.fmaSamples, 0.50)
            let p10FMA = percentile(item.fmaSamples, 0.10)
            let p90FMA = percentile(item.fmaSamples, 0.90)
            let pctPeak = continuousPeakFMA > 0 ? (medFMA / continuousPeakFMA) * 100.0 : 0
            let above80 = item.fmaSamples.filter { $0 >= topClockThreshold }.count
            let topShare = item.fmaSamples.isEmpty ? 0 : Double(above80) / Double(item.fmaSamples.count) * 100.0
            let medLayerGPU = percentile(item.layerGPUsUs, 0.50)
            let inflation = item.targetLayerUs == targetPrimaryUs
                ? medLayerGPU / continuousLayerGPUUs
                : medLayerGPU / max(item.targetLayerUs, 1.0)
            return DVFSCurveResult.RegimeResult(
                name: item.name,
                category: item.category,
                targetLayerUs: item.targetLayerUs,
                requestedGapUs: item.requestedGapUs,
                actualGapUsMedian: item.actualGapUsMedian,
                hitRate: item.hitRate,
                medianGigaFMAsPerSecond: medFMA,
                p10GigaFMAsPerSecond: p10FMA,
                p90GigaFMAsPerSecond: p90FMA,
                percentOfPeak: pctPeak,
                topClockSharePercent: topShare,
                layerGPUUsMedian: medLayerGPU,
                gpuTimeInflationRatio: inflation,
                tokenWallMsMedian: percentile(item.tokenWallsMs, 0.50),
                canariesVerified: item.canariesVerified,
                canaryFailures: item.canaryFailures
            )
        }

        return DVFSCurveResult(
            layers: layers,
            warmupTokens: warmup,
            measuredTokens: measured,
            fmaSampleFMAs: ctx.fmaSampleFMAs,
            primaryTargetLayerUs: targetPrimaryUs,
            calibratedWorkSteps: calibration.steps250,
            calibratedLayerGPUUs: calibration.measured250Us,
            continuousPeakGigaFMAsPerSecond: continuousPeakFMA,
            continuousLayerGPUUs: continuousLayerGPUUs,
            regimes: regimes
        )
    }

    /// Calibrates `workSteps` using a 20-layer single-CB burst (rejecting
    /// single-CB launch overhead and occasional WindowServer jitter via p25).
    private static func calibrateSynthLayer(
        context ctx: Context,
        workBuf: MTLBuffer,
        outBuf: MTLBuffer,
        workWordCount: Int,
        targetUs: Double
    ) throws -> (groups: Int, steps: Int, measuredUs: Double) {
        let groups = 256
        let burstLayers = 20
        let width = min(256, ctx.synthLayerPipeline.maxTotalThreadsPerThreadgroup)

        func measurePerLayerUs(_ steps: Int) throws -> Double {
            var samples: [Double] = []
            for rep in 0..<6 {
                guard let cb = ctx.queue.makeCommandBuffer(),
                    let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw ProbeError.commandFailed("calibration CB failed")
                }
                var wCount = UInt32(workWordCount)
                var sCount = UInt32(steps)
                enc.setComputePipelineState(ctx.synthLayerPipeline)
                enc.setBuffer(workBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&wCount, length: 4, index: 2)
                enc.setBytes(&sCount, length: 4, index: 3)
                for l in 0..<burstLayers {
                    var layerIdx = UInt32(l)
                    enc.setBytes(&layerIdx, length: 4, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: groups, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
                    )
                    if l + 1 < burstLayers { enc.memoryBarrier(scope: .buffers) }
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if let err = cb.error { throw ProbeError.commandFailed("calibration CB error \(err)") }
                if rep >= 1 {
                    samples.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(burstLayers))
                }
            }
            return percentile(samples, 0.25)
        }

        let tLow = try measurePerLayerUs(4)
        let tHigh = try measurePerLayerUs(20)
        let slope = max((tHigh - tLow) / 16.0, 0.5)
        let intercept = max(tLow - 4.0 * slope, 0.0)
        var bestSteps = max(1, Int(((targetUs - intercept) / slope).rounded()))
        var bestUs = try measurePerLayerUs(bestSteps)

        for _ in 0..<2 {
            guard bestUs > 0 else { break }
            let ratio = targetUs / bestUs
            if abs(ratio - 1.0) < 0.05 { break }
            let nextSteps = max(1, Int((Double(bestSteps) * ratio).rounded()))
            if nextSteps == bestSteps { break }
            let nextUs = try measurePerLayerUs(nextSteps)
            if abs(nextUs - targetUs) < abs(bestUs - targetUs) {
                bestSteps = nextSteps
                bestUs = nextUs
            } else {
                break
            }
        }
        return (groups, bestSteps, bestUs)
    }

    private static func runContinuousRegime(
        context ctx: Context,
        singleCB: Bool,
        layers: Int,
        warmup: Int,
        measured: Int,
        workBuf: MTLBuffer,
        outBuf: MTLBuffer,
        workWordCount: Int,
        workGroups: Int,
        workSteps: Int
    ) throws -> (fmaSamples: [Double], layerGPUsUs: [Double], tokenWallsMs: [Double]) {
        guard let orderEvent = ctx.device.makeEvent() else {
            throw ProbeError.unavailable("failed to create MTLEvent for continuous regime")
        }
        let width = min(256, ctx.synthLayerPipeline.maxTotalThreadsPerThreadgroup)
        var wCount = UInt32(workWordCount)
        var sCount = UInt32(workSteps)
        var fmaSamples: [Double] = []
        var layerGPUsUs: [Double] = []
        var tokenWallsMs: [Double] = []
        var orderCounter: UInt64 = 0

        for tok in 0..<(warmup + measured) {
            let tTokStart = MonotonicClock.now()
            let tokenGPUSeconds: Double
            let fmaCB: MTLCommandBuffer

            if singleCB {
                guard let cb = ctx.queue.makeCommandBuffer(),
                    let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw ProbeError.commandFailed("continuous singleCB failed")
                }
                enc.setComputePipelineState(ctx.synthLayerPipeline)
                enc.setBuffer(workBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&wCount, length: 4, index: 2)
                enc.setBytes(&sCount, length: 4, index: 3)
                for l in 0..<layers {
                    var lIdx = UInt32(l)
                    enc.setBytes(&lIdx, length: 4, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: workGroups, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
                    )
                    if l + 1 < layers { enc.memoryBarrier(scope: .buffers) }
                }
                enc.endEncoding()
                orderCounter &+= 1
                cb.encodeSignalEvent(orderEvent, value: orderCounter)
                cb.commit()
                // Chain FMA clock sample immediately after layer 40 on GPU (zero host bubble).
                fmaCB = try ctx.enqueueFMASampleCB(waitEvent: orderEvent, waitValue: orderCounter)
                cb.waitUntilCompleted()
                let tokWallMs = MonotonicClock.seconds(since: tTokStart) * 1e3
                fmaCB.waitUntilCompleted()
                if let err = cb.error { throw ProbeError.commandFailed("continuous singleCB error \(err)") }
                tokenGPUSeconds = max(0, cb.gpuEndTime - cb.gpuStartTime)
                let fmaRate = try ctx.readFMASampleRate(from: fmaCB)
                if tok >= warmup {
                    fmaSamples.append(fmaRate)
                    layerGPUsUs.append(tokenGPUSeconds * 1e6 / Double(layers))
                    tokenWallsMs.append(tokWallMs)
                }
            } else {
                var cbs: [MTLCommandBuffer] = []
                cbs.reserveCapacity(layers)
                for l in 0..<layers {
                    guard let cb = ctx.queue.makeCommandBuffer() else {
                        throw ProbeError.commandFailed("continuous 40CB failed")
                    }
                    if l > 0 {
                        cb.encodeWaitForEvent(orderEvent, value: orderCounter)
                    }
                    guard let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                        throw ProbeError.commandFailed("continuous 40CB encoder failed")
                    }
                    var lIdx = UInt32(l)
                    enc.setComputePipelineState(ctx.synthLayerPipeline)
                    enc.setBuffer(workBuf, offset: 0, index: 0)
                    enc.setBuffer(outBuf, offset: 0, index: 1)
                    enc.setBytes(&wCount, length: 4, index: 2)
                    enc.setBytes(&sCount, length: 4, index: 3)
                    enc.setBytes(&lIdx, length: 4, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: workGroups, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
                    )
                    enc.endEncoding()
                    orderCounter &+= 1
                    cb.encodeSignalEvent(orderEvent, value: orderCounter)
                    cb.commit()
                    cbs.append(cb)
                }
                fmaCB = try ctx.enqueueFMASampleCB(waitEvent: orderEvent, waitValue: orderCounter)
                cbs.last?.waitUntilCompleted()
                let tokWallMs = MonotonicClock.seconds(since: tTokStart) * 1e3
                fmaCB.waitUntilCompleted()
                for cb in cbs {
                    if let err = cb.error { throw ProbeError.commandFailed("continuous 40CB error \(err)") }
                }
                tokenGPUSeconds = unionBusySeconds(cbs.map { ($0.gpuStartTime, $0.gpuEndTime) })
                let fmaRate = try ctx.readFMASampleRate(from: fmaCB)
                if tok >= warmup {
                    fmaSamples.append(fmaRate)
                    layerGPUsUs.append(tokenGPUSeconds * 1e6 / Double(layers))
                    tokenWallsMs.append(tokWallMs)
                }
            }
        }
        return (fmaSamples, layerGPUsUs, tokenWallsMs)
    }

    private static func runPulsedRegime(
        context ctx: Context,
        layers: Int,
        warmup: Int,
        measured: Int,
        workBuf: MTLBuffer,
        outBuf: MTLBuffer,
        workWordCount: Int,
        workGroups: Int,
        workSteps: Int,
        gapKind: GapWorkKind,
        requestedGapUs: Double,
        copySrc: UnsafeMutableRawPointer,
        copyDst: UnsafeMutableRawPointer,
        copyBytes: Int,
        preadFD: Int32,
        preadFileBytes: Int
    ) throws -> (fmaSamples: [Double], layerGPUsUs: [Double], tokenWallsMs: [Double], actualGapUsMedian: Double) {
        let width = min(256, ctx.synthLayerPipeline.maxTotalThreadsPerThreadgroup)
        var wCount = UInt32(workWordCount)
        var sCount = UInt32(workSteps)
        let targetGapNs = UInt64((requestedGapUs * 1_000.0).rounded())

        var fmaSamples: [Double] = []
        var layerGPUsUs: [Double] = []
        var tokenWallsMs: [Double] = []
        var actualGapsUs: [Double] = []
        var preadOffset: Int = 0
        let preadChunk = min(copyBytes, max(preadFileBytes / 4, 4096))

        for tok in 0..<(warmup + measured) {
            let tTokStart = MonotonicClock.now()
            var tokenGPUSeconds = 0.0
            for l in 0..<layers {
                guard let cb = ctx.queue.makeCommandBuffer(),
                    let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw ProbeError.commandFailed("pulsed CB failed")
                }
                var lIdx = UInt32(l)
                enc.setComputePipelineState(ctx.synthLayerPipeline)
                enc.setBuffer(workBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&wCount, length: 4, index: 2)
                enc.setBytes(&sCount, length: 4, index: 3)
                enc.setBytes(&lIdx, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: workGroups, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if let err = cb.error { throw ProbeError.commandFailed("pulsed CB error \(err)") }
                tokenGPUSeconds += max(0, cb.gpuEndTime - cb.gpuStartTime)

                if gapKind != .none && targetGapNs > 0 {
                    let tGapStart = MonotonicClock.now()
                    switch gapKind {
                    case .none:
                        break
                    case .sleepIdle:
                        usleep(useconds_t(max(1, Int(requestedGapUs.rounded()))))
                    case .memcpyCPU:
                        while (MonotonicClock.now() &- tGapStart) < targetGapNs {
                            memcpy(copyDst, copySrc, min(copyBytes, 64 << 10))
                        }
                    case .preadFile:
                        while (MonotonicClock.now() &- tGapStart) < targetGapNs {
                            let n = pread(preadFD, copyDst, preadChunk, off_t(preadOffset))
                            if n <= 0 { break }
                            preadOffset = (preadOffset + preadChunk) % max(preadFileBytes - preadChunk, preadChunk)
                        }
                    }
                    if tok >= warmup {
                        actualGapsUs.append(MonotonicClock.seconds(since: tGapStart) * 1e6)
                    }
                }
            }
            let tokWallMs = MonotonicClock.seconds(since: tTokStart) * 1e3
            let fmaRate = try ctx.sampleFMAGigaPerSecond()
            if tok >= warmup {
                fmaSamples.append(fmaRate)
                layerGPUsUs.append(tokenGPUSeconds * 1e6 / Double(layers))
                tokenWallsMs.append(tokWallMs)
            }
        }
        return (
            fmaSamples,
            layerGPUsUs,
            tokenWallsMs,
            actualGapsUs.isEmpty ? 0 : percentile(actualGapsUs, 0.50)
        )
    }

    private static func runEventChainedRegime(
        context ctx: Context,
        layers: Int,
        warmup: Int,
        measured: Int,
        mode: EventChainMode,
        hitRate: Double,
        missWorkUs: Double,
        workBuf: MTLBuffer,
        outBuf: MTLBuffer,
        workWordCount: Int,
        workGroups: Int,
        workSteps: Int,
        indirectBuf: MTLBuffer,
        flagsBuf: MTLBuffer,
        sentinelBuf: MTLBuffer,
        missSumsBuf: MTLBuffer,
        gpuCanaryBuf: MTLBuffer,
        cpuCanaryBuf: MTLBuffer,
        verCanaryBuf: MTLBuffer,
        copySrc: UnsafeMutableRawPointer,
        copyDst: UnsafeMutableRawPointer,
        copyBytes: Int
    ) throws -> (
        fmaSamples: [Double],
        layerGPUsUs: [Double],
        tokenWallsMs: [Double],
        actualGapUsMedian: Double,
        canariesVerified: Int,
        canaryFailures: Int
    ) {
        guard let gpuToCpuEvent = ctx.device.makeSharedEvent(),
            let cpuToGpuEvent = ctx.device.makeSharedEvent(),
            let orderEvent = ctx.device.makeEvent()
        else {
            throw ProbeError.unavailable("failed to create Exp 3 Metal events")
        }

        let missCount = max(0, min(layers, Int((Double(layers) * (1.0 - hitRate)).rounded())))
        var isMiss = [Bool](repeating: false, count: layers)
        if missCount > 0 {
            for m in 0..<missCount {
                let idx = min(layers - 1, (m * layers + layers / 2) / missCount)
                isMiss[idx] = true
            }
        }

        let synthWidth = min(256, ctx.synthLayerPipeline.maxTotalThreadsPerThreadgroup)
        let missWidth = min(128, ctx.indirectMissWorkPipeline.maxTotalThreadsPerThreadgroup)
        let missGroups: UInt32 = 16
        let workInputWords = UInt32(min(workBuf.length / 4, 16384))
        let flagsPtr = flagsBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let sentinelPtr = sentinelBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let cpuPtr = cpuCanaryBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let verPtr = verCanaryBuf.contents().bindMemory(to: UInt32.self, capacity: layers)
        let sentinelInitial: UInt32 = 0xCAFEBABE
        let targetWorkNs = UInt64((missWorkUs * 1_000.0).rounded())

        var wCount = UInt32(workWordCount)
        var sCount = UInt32(workSteps)

        var fmaSamples: [Double] = []
        var layerGPUsUs: [Double] = []
        var tokenWallsMs: [Double] = []
        var observedWorkUs: [Double] = []
        var verifiedCount = 0
        var failureCount = 0
        var eventBase: UInt64 = 0
        var orderCounter: UInt64 = 0

        let overlappedQueue = DispatchQueue(label: "minirun.qwen4.dvfs.overlap", qos: .userInteractive)

        for tok in 0..<(warmup + measured) {
            let iterTag = UInt32(tok + 1)
            for l in 0..<layers {
                flagsPtr[l] = isMiss[l] ? missGroups : 0
                sentinelPtr[l] = sentinelInitial
            }
            memset(gpuCanaryBuf.contents(), 0, layers * 4)
            memset(cpuCanaryBuf.contents(), 0, layers * 4)
            memset(verCanaryBuf.contents(), 0, layers * 4)

            let waitLayers: [Int]
            switch mode {
            case .allHitNoWait:
                waitLayers = []
            case .reactiveEveryLayer:
                waitLayers = Array(0..<layers)
            case .missOnlyWait, .overlappedPrefetch:
                waitLayers = (0..<layers).filter { isMiss[$0] }
            }

            let sem = DispatchSemaphore(value: 0)
            let lastSigVal = eventBase + UInt64(waitLayers.count)
            let workNsBuf = UnsafeMutablePointer<UInt64>.allocate(capacity: max(waitLayers.count, 1))
            defer {
                overlappedQueue.sync {}
                ctx.listenerQueue.sync {}
                workNsBuf.deallocate()
            }
            memset(workNsBuf, 0, max(waitLayers.count, 1) * MemoryLayout<UInt64>.stride)

            if !waitLayers.isEmpty {
                switch mode {
                case .reactiveEveryLayer, .missOnlyWait:
                    for (seqIdx, layer) in waitLayers.enumerated() {
                        let sigVal = eventBase + UInt64(seqIdx + 1)
                        let doWork = isMiss[layer] && targetWorkNs > 0
                        let response = ((iterTag ^ 0xA55A) << 16) | UInt32(layer + 1)
                        gpuToCpuEvent.notify(ctx.listener, atValue: sigVal) { _, _ in
                            let tW = MonotonicClock.now()
                            if doWork {
                                while (MonotonicClock.now() &- tW) < targetWorkNs {
                                    memcpy(copyDst, copySrc, min(copyBytes, 64 << 10))
                                }
                            }
                            cpuPtr[layer] = response
                            workNsBuf[seqIdx] = doWork ? (MonotonicClock.now() &- tW) : 0
                            cpuToGpuEvent.signaledValue = sigVal
                            if sigVal == lastSigVal { sem.signal() }
                        }
                    }
                case .overlappedPrefetch:
                    overlappedQueue.async {
                        for (seqIdx, layer) in waitLayers.enumerated() {
                            let sigVal = eventBase + UInt64(seqIdx + 1)
                            let tW = MonotonicClock.now()
                            if targetWorkNs > 0 {
                                while (MonotonicClock.now() &- tW) < targetWorkNs {
                                    memcpy(copyDst, copySrc, min(copyBytes, 64 << 10))
                                }
                            }
                            let response = ((iterTag ^ 0xA55A) << 16) | UInt32(layer + 1)
                            cpuPtr[layer] = response
                            workNsBuf[seqIdx] = targetWorkNs > 0 ? (MonotonicClock.now() &- tW) : 0
                            cpuToGpuEvent.signaledValue = sigVal
                        }
                        sem.signal()
                    }
                case .allHitNoWait:
                    break
                }
            }

            let tTokStart = MonotonicClock.now()
            var waitSeqByLayer = [Int: UInt64]()
            for (seqIdx, layer) in waitLayers.enumerated() {
                waitSeqByLayer[layer] = eventBase + UInt64(seqIdx + 1)
            }

            var cbs: [MTLCommandBuffer] = []
            cbs.reserveCapacity(layers + waitLayers.count)
            var currentCB: MTLCommandBuffer?
            var currentEnc: MTLComputeCommandEncoder?

            func ensureOpenEncoder() throws -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
                if let cb = currentCB, let enc = currentEnc { return (cb, enc) }
                guard let cb = ctx.queue.makeCommandBuffer() else {
                    throw ProbeError.commandFailed("Exp 3 event chain: failed to create CB")
                }
                if orderCounter > 0 {
                    cb.encodeWaitForEvent(orderEvent, value: orderCounter)
                }
                guard let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                    throw ProbeError.commandFailed("Exp 3 event chain: failed to create encoder")
                }
                currentCB = cb
                currentEnc = enc
                return (cb, enc)
            }

            func flushCurrentCB(signalEventValue: UInt64?) {
                guard let cb = currentCB, let enc = currentEnc else { return }
                enc.endEncoding()
                orderCounter &+= 1
                cb.encodeSignalEvent(orderEvent, value: orderCounter)
                if let sigVal = signalEventValue {
                    cb.encodeSignalEvent(gpuToCpuEvent, value: sigVal)
                }
                cb.commit()
                cbs.append(cb)
                currentCB = nil
                currentEnc = nil
            }

            for l in 0..<layers {
                var lIdx = UInt32(l)
                var tag = iterTag
                var words = workInputWords
                let (_, enc) = try ensureOpenEncoder()

                enc.setComputePipelineState(ctx.synthLayerPipeline)
                enc.setBuffer(workBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBytes(&wCount, length: 4, index: 2)
                enc.setBytes(&sCount, length: 4, index: 3)
                enc.setBytes(&lIdx, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: workGroups, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: synthWidth, height: 1, depth: 1)
                )

                enc.setComputePipelineState(ctx.classifyIndirectPipeline)
                enc.setBuffer(flagsBuf, offset: 0, index: 0)
                enc.setBuffer(indirectBuf, offset: l * 16, index: 1)
                enc.setBytes(&lIdx, length: 4, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                )

                if let sigVal = waitSeqByLayer[l] {
                    let shouldSignal = (mode == .reactiveEveryLayer || mode == .missOnlyWait)
                    flushCurrentCB(signalEventValue: shouldSignal ? sigVal : nil)

                    guard let waitCB = ctx.queue.makeCommandBuffer() else {
                        cpuToGpuEvent.signaledValue = lastSigVal
                        throw ProbeError.commandFailed("Exp 3 event chain: failed to create wait CB")
                    }
                    waitCB.encodeWaitForEvent(orderEvent, value: orderCounter)
                    waitCB.encodeWaitForEvent(cpuToGpuEvent, value: sigVal)
                    guard let waitEnc = waitCB.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                        cpuToGpuEvent.signaledValue = lastSigVal
                        throw ProbeError.commandFailed("Exp 3 event chain: failed to create wait encoder")
                    }
                    waitEnc.setComputePipelineState(ctx.missConsumePipeline)
                    waitEnc.setBuffer(cpuCanaryBuf, offset: 0, index: 0)
                    waitEnc.setBuffer(verCanaryBuf, offset: 0, index: 1)
                    waitEnc.setBytes(&lIdx, length: 4, index: 2)
                    waitEnc.setBytes(&tag, length: 4, index: 3)
                    waitEnc.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                    )
                    waitEnc.setComputePipelineState(ctx.indirectMissWorkPipeline)
                    waitEnc.setBuffer(workBuf, offset: 0, index: 0)
                    waitEnc.setBuffer(sentinelBuf, offset: 0, index: 1)
                    waitEnc.setBuffer(missSumsBuf, offset: 0, index: 2)
                    waitEnc.setBytes(&lIdx, length: 4, index: 3)
                    waitEnc.setBytes(&words, length: 4, index: 4)
                    waitEnc.dispatchThreadgroups(
                        indirectBuffer: indirectBuf,
                        indirectBufferOffset: l * 16,
                        threadsPerThreadgroup: MTLSize(width: missWidth, height: 1, depth: 1)
                    )
                    waitEnc.memoryBarrier(scope: .buffers)
                    currentCB = waitCB
                    currentEnc = waitEnc
                } else {
                    enc.memoryBarrier(scope: .buffers)
                    enc.setComputePipelineState(ctx.indirectMissWorkPipeline)
                    enc.setBuffer(workBuf, offset: 0, index: 0)
                    enc.setBuffer(sentinelBuf, offset: 0, index: 1)
                    enc.setBuffer(missSumsBuf, offset: 0, index: 2)
                    enc.setBytes(&lIdx, length: 4, index: 3)
                    enc.setBytes(&words, length: 4, index: 4)
                    enc.dispatchThreadgroups(
                        indirectBuffer: indirectBuf,
                        indirectBufferOffset: l * 16,
                        threadsPerThreadgroup: MTLSize(width: missWidth, height: 1, depth: 1)
                    )
                    if l + 1 < layers { enc.memoryBarrier(scope: .buffers) }
                }
            }
            flushCurrentCB(signalEventValue: nil)

            // Chain the end-of-token FMA clock sample directly onto layer 40 on GPU.
            let fmaCB = try ctx.enqueueFMASampleCB(waitEvent: orderEvent, waitValue: orderCounter)

            if !waitLayers.isEmpty {
                let waitResult = sem.wait(timeout: .now() + .seconds(15))
                if waitResult == .timedOut {
                    cpuToGpuEvent.signaledValue = lastSigVal
                    cbs.last?.waitUntilCompleted()
                    fmaCB.waitUntilCompleted()
                    throw ProbeError.timeout("Exp 3 event chain timed out in mode \(mode)")
                }
            }
            cbs.last?.waitUntilCompleted()
            let tokWallMs = MonotonicClock.seconds(since: tTokStart) * 1e3
            fmaCB.waitUntilCompleted()

            for cb in cbs {
                if let err = cb.error { throw ProbeError.commandFailed("Exp 3 event chain CB error \(err)") }
            }
            let tokenGPUSeconds = unionBusySeconds(cbs.map { ($0.gpuStartTime, $0.gpuEndTime) })
            let fmaRate = try ctx.readFMASampleRate(from: fmaCB)

            for l in 0..<layers {
                if isMiss[l] {
                    let expectedSentinel = UInt32(0x13570000) | UInt32(l + 1)
                    if sentinelPtr[l] == expectedSentinel { verifiedCount += 1 } else { failureCount += 1 }
                } else {
                    if sentinelPtr[l] == sentinelInitial { verifiedCount += 1 } else { failureCount += 1 }
                }
            }
            for layer in waitLayers {
                let expectedCanary = ((iterTag ^ 0xA55A) << 16) | UInt32(layer + 1)
                if verPtr[layer] == expectedCanary { verifiedCount += 1 } else { failureCount += 1 }
            }

            if tok >= warmup {
                fmaSamples.append(fmaRate)
                layerGPUsUs.append(tokenGPUSeconds * 1e6 / Double(layers))
                tokenWallsMs.append(tokWallMs)
                for seqIdx in 0..<waitLayers.count where workNsBuf[seqIdx] > 0 {
                    observedWorkUs.append(Double(workNsBuf[seqIdx]) / 1_000.0)
                }
            }
            eventBase = lastSigVal
        }

        if failureCount > 0 {
            throw ProbeError.verificationFailed("Exp 3 event chain \(mode): \(failureCount) verification failures")
        }

        return (
            fmaSamples,
            layerGPUsUs,
            tokenWallsMs,
            observedWorkUs.isEmpty ? 0 : percentile(observedWorkUs, 0.50),
            verifiedCount,
            failureCount
        )
    }

    // MARK: - Formatting & Helpers

    /// Formats a compact ASCII report (<= 46 lines) suitable for both terminal
    /// logs and CI `tail -n 60` capture, stating both repeats
    /// and spread across every P1 gate.
    public static func compactSummary(for report: FullSweepReport) -> String {
        var lines: [String] = []
        let e = report.environment
        lines.append("=== Qwen4NativeDVFSProbe (\(e.buildConfiguration), git \(e.gitRevision)) ===")
        lines.append("Machine: \(e.machineModel) | CPU: \(e.cpuBrand) | GPU: \(e.gpuName)")
        lines.append("OS: \(e.osVersion) | Thermal: \(e.thermalStateStart)->\(e.thermalStateEnd) | Repeats: \(report.repeats.count)")

        guard let first = report.repeats.first else { return lines.joined(separator: "\n") }

        lines.append("-- Exp 1: MTLSharedEvent GPU->CPU->GPU RTT (L=\(first.sharedEventRTT.layers), gate < 0.400 ms med) --")
        for idx in first.sharedEventRTT.variants.indices {
            let name = first.sharedEventRTT.variants[idx].name
            let meds = report.repeats.map { $0.sharedEventRTT.variants[idx].medianLayerRTTMs }
            let p90s = report.repeats.map { $0.sharedEventRTT.variants[idx].p90LayerRTTMs }
            let maxs = report.repeats.map { $0.sharedEventRTT.variants[idx].maxLayerRTTMs }
            let walls = report.repeats.map { $0.sharedEventRTT.variants[idx].amortizedLayerWallMs }
            let work = report.repeats.map { $0.sharedEventRTT.variants[idx].medianCallbackWorkUs }
            let fails = report.repeats.reduce(0) { $0 + $1.sharedEventRTT.variants[idx].canaryFailures }
            lines.append(String(
                format: "  %-38s med=%@ms p90=%@ max=%@ wall=%@ cb=%@us fail=%d",
                (name as NSString).utf8String!,
                rangeStr(meds, "%.3f"),
                rangeStr(p90s, "%.3f"),
                rangeStr(maxs, "%.3f"),
                rangeStr(walls, "%.3f"),
                rangeStr(work, "%.0f"),
                fails
            ))
        }

        lines.append("-- Exp 2: Indirect {0,0,0} Skip Overhead (L=\(first.indirectSkip.layers), gate < 5.0 us/layer) --")
        for idx in first.indirectSkip.modes.indices {
            let m0 = first.indirectSkip.modes[idx]
            let baseG = report.repeats.map { $0.indirectSkip.modes[idx].directBaselineGPUUsPerLayer }
            let skipG = report.repeats.map { $0.indirectSkip.modes[idx].indirectZeroSkipGPUUsPerLayer }
            let dG = report.repeats.map { $0.indirectSkip.modes[idx].indirectZeroSkipDeltaGPUUsPerLayer }
            let dW = report.repeats.map { $0.indirectSkip.modes[idx].indirectZeroSkipDeltaWallUsPerLayer }
            let act1 = report.repeats.map { $0.indirectSkip.modes[idx].indirectActiveMinGPUUsPerLayer }
            let actG = report.repeats.map { $0.indirectSkip.modes[idx].indirectActiveWorkGPUUsPerLayer }
            let dirG = report.repeats.map { $0.indirectSkip.modes[idx].directActiveWorkGPUUsPerLayer }
            let ok = report.repeats.allSatisfy {
                $0.indirectSkip.modes[idx].zeroSkipSentinelsUntouched && $0.indirectSkip.modes[idx].activeSentinelsUpdated
            }
            lines.append(String(
                format: "  %-10s base=%@ skip=%@ dGPU=%@ dWall=%@ act1=%@ actG=%@ dirG=%@ us/L ok=%@",
                (m0.mode as NSString).utf8String!,
                rangeStr(baseG, "%.2f"),
                rangeStr(skipG, "%.2f"),
                rangeStr(dG, "%+.2f"),
                rangeStr(dW, "%+.2f"),
                rangeStr(act1, "%.2f"),
                rangeStr(actG, "%.2f"),
                rangeStr(dirG, "%.2f"),
                ok ? "Y" : "N"
            ))
        }

        let peaks = report.repeats.map { $0.dvfsCurve.continuousPeakGigaFMAsPerSecond }
        let calUs = report.repeats.map { $0.dvfsCurve.calibratedLayerGPUUs }
        lines.append(String(
            format: "-- Exp 3: CLPC DVFS Curve (L=%d, steps=%d cal=%@us/L, peak=%@ G-FMA/s, gate > 80%% top-clock) --",
            first.dvfsCurve.layers,
            first.dvfsCurve.calibratedWorkSteps,
            rangeStr(calUs, "%.1f"),
            rangeStr(peaks, "%.1f")
        ))
        for idx in first.dvfsCurve.regimes.indices {
            let r0 = first.dvfsCurve.regimes[idx]
            let fmas = report.repeats.map { $0.dvfsCurve.regimes[idx].medianGigaFMAsPerSecond }
            let pcts = report.repeats.map { $0.dvfsCurve.regimes[idx].percentOfPeak }
            let tops = report.repeats.map { $0.dvfsCurve.regimes[idx].topClockSharePercent }
            let gpus = report.repeats.map { $0.dvfsCurve.regimes[idx].layerGPUUsMedian }
            let infl = report.repeats.map { $0.dvfsCurve.regimes[idx].gpuTimeInflationRatio }
            let wall = report.repeats.map { $0.dvfsCurve.regimes[idx].tokenWallMsMedian }
            let gaps = report.repeats.map { $0.dvfsCurve.regimes[idx].actualGapUsMedian }
            lines.append(String(
                format: "  %-28s gap=%4.0fus FMA=%@ (%@%%) >=80=%@%% gpu=%@us(%@x) wall=%@ms",
                (r0.name as NSString).utf8String!,
                gaps.reduce(0, +) / Double(max(gaps.count, 1)),
                rangeStr(fmas, "%.0f"),
                rangeStr(pcts, "%.0f"),
                rangeStr(tops, "%.0f"),
                rangeStr(gpus, "%.0f"),
                rangeStr(infl, "%.2f"),
                rangeStr(wall, "%.1f")
            ))
        }
        return lines.joined(separator: "\n")
    }

    private static func rangeStr(_ values: [Double], _ fmt: String) -> String {
        guard let lo = values.min(), let hi = values.max() else { return "n/a" }
        if values.count == 1 { return String(format: fmt, lo) }
        return "\(String(format: fmt, lo))..\(String(format: fmt, hi))"
    }

    /// Computes the total busy duration of the union of `[start, end]` GPU intervals
    /// so overlapping command buffers are never double-counted.
    static func unionBusySeconds(_ intervals: [(Double, Double)]) -> Double {
        let valid = intervals.filter { $0.1 > $0.0 && $0.0 > 0 && $0.1.isFinite }.sorted { $0.0 < $1.0 }
        var total = 0.0
        var open: (Double, Double)?
        for interval in valid {
            if let cur = open, interval.0 <= cur.1 {
                open = (cur.0, max(cur.1, interval.1))
            } else {
                if let cur = open { total += cur.1 - cur.0 }
                open = interval
            }
        }
        if let cur = open { total += cur.1 - cur.0 }
        return total
    }

    private static func createPreadProbeFile(path: String, totalBytes: Int) throws -> Int32 {
        let fd = open(path, O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else {
            throw ProbeError.unavailable("failed to open temp pread file \(path): errno \(errno)")
        }
        let chunkSize = 1 << 20
        let chunk = [UInt8](repeating: 0xA5, count: chunkSize)
        var written = 0
        while written < totalBytes {
            let n = min(chunkSize, totalBytes - written)
            let res = chunk.withUnsafeBytes { ptr in
                write(fd, ptr.baseAddress!, n)
            }
            if res != n {
                close(fd)
                unlink(path)
                throw ProbeError.unavailable("short write preparing temp pread file: errno \(errno)")
            }
            written += n
        }
        _ = fcntl(fd, F_NOCACHE, 1)
        return fd
    }

    private static func percentile(_ values: [Double], _ q: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let pos = Double(sorted.count - 1) * q
        let lo = Int(pos.rounded(.down))
        let hi = Int(pos.rounded(.up))
        if lo == hi { return sorted[lo] }
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - Double(lo))
    }

    private static func sysctlString(_ key: String) -> String? {
        var size = 0
        guard sysctlbyname(key, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(key, &buf, &size, nil, 0) == 0 else { return nil }
        let str = String(cString: buf)
        return str.isEmpty ? nil : str
    }

    private static func currentThermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func currentBuildConfiguration() -> String {
        #if DEBUG
        return "Debug"
        #else
        return "Release"
        #endif
    }

    // MARK: - Metal Shaders

    static let metalSource = """
        #include <metal_stdlib>
        using namespace metal;

        // Exp 1: produce a causal routing canary before GPU->CPU event signal.
        kernel void dvfs_route_produce(
            device uint* gpuToCpuCanary [[buffer(0)]],
            constant uint& layerIndex [[buffer(1)]],
            constant uint& iterTag [[buffer(2)]],
            uint tid [[thread_position_in_grid]])
        {
            if (tid == 0) {
                gpuToCpuCanary[layerIndex] = (iterTag << 16) | (layerIndex + 1u);
            }
        }

        // Exp 1 & 3: consume CPU-written canary after CPU->GPU event wait.
        kernel void dvfs_miss_consume(
            device const uint* cpuToGpuCanary [[buffer(0)]],
            device uint* verifiedOut [[buffer(1)]],
            constant uint& layerIndex [[buffer(2)]],
            constant uint& iterTag [[buffer(3)]],
            uint tid [[thread_position_in_grid]])
        {
            if (tid == 0) {
                uint v = cpuToGpuCanary[layerIndex];
                uint expected = ((iterTag ^ 0xA55Au) << 16) | (layerIndex + 1u);
                verifiedOut[layerIndex] = (v == expected) ? v : (0xDEAD0000u | (layerIndex & 0xFFFFu));
            }
        }

        // Exp 2 & 3: classify hit/miss and populate MTLDispatchThreadgroupsIndirectArguments.
        struct IndirectArgs {
            uint x;
            uint y;
            uint z;
            uint pad;
        };

        kernel void dvfs_classify_indirect(
            device const uint* missGroupsByLayer [[buffer(0)]],
            device IndirectArgs* indirectOut [[buffer(1)]],
            constant uint& layerIndex [[buffer(2)]],
            uint tid [[thread_position_in_grid]])
        {
            if (tid == 0) {
                uint g = missGroupsByLayer[layerIndex];
                indirectOut[0].x = g;
                indirectOut[0].y = (g > 0u) ? 1u : 0u;
                indirectOut[0].z = (g > 0u) ? 1u : 0u;
                indirectOut[0].pad = 0u;
            }
        }

        // Exp 2 & 3: miss-path compute dispatched via indirectBuffer.
        // Never runs when indirect args are {0, 0, 0}, leaving sentinelOut untouched.
        kernel void dvfs_indirect_miss_work(
            device const uint* workInput [[buffer(0)]],
            device uint* sentinelOut [[buffer(1)]],
            device atomic_uint* workSums [[buffer(2)]],
            constant uint& layerIndex [[buffer(3)]],
            constant uint& inputWords [[buffer(4)]],
            uint tid [[thread_position_in_grid]],
            uint nthreads [[threads_per_grid]])
        {
            uint acc = 0u;
            for (uint i = tid; i < inputWords; i += nthreads * 16u) {
                acc ^= workInput[i];
            }
            acc = simd_xor(acc);
            if (simd_is_first()) {
                atomic_fetch_xor_explicit(&workSums[layerIndex], acc, memory_order_relaxed);
            }
            if (tid == 0) {
                sentinelOut[layerIndex] = 0x13570000u | (layerIndex + 1u);
            }
        }

        // Exp 3: realistic mixed memory-bandwidth + FMA synthetic layer workload.
        kernel void dvfs_synth_layer(
            device const uint4* weights [[buffer(0)]],
            device atomic_uint* sums [[buffer(1)]],
            constant uint& wordCount [[buffer(2)]],
            constant uint& steps [[buffer(3)]],
            constant uint& layerIndex [[buffer(4)]],
            uint tid [[thread_position_in_grid]],
            uint nthreads [[threads_per_grid]])
        {
            float a = float((tid + layerIndex) & 1023u) * 0.001f;
            float b = float((tid * 3u + 7u) & 1023u) * 0.001f;
            float c = 0.5f;
            float d = 0.25f;
            uint base = (layerIndex * 4099u + tid) % wordCount;
            uint stride = (nthreads % wordCount);
            if (stride == 0u) stride = 1u;
            uint idx = base;
            for (uint s = 0; s < steps; ++s) {
                uint4 w = weights[idx];
                float wx = as_type<float>((w.x & 0x007FFFFFu) | 0x3F000000u) - 0.5f;
                float wy = as_type<float>((w.y & 0x007FFFFFu) | 0x3F000000u) - 0.5f;
                for (uint j = 0; j < 16; ++j) {
                    a = fma(a, 0.999f, wx);
                    b = fma(b, 0.999f, wy);
                    c = fma(c, 0.998f, a);
                    d = fma(d, 0.998f, b);
                }
                idx += stride;
                if (idx >= wordCount) idx -= wordCount;
            }
            uint fold = as_type<uint>(a) ^ as_type<uint>(b) ^ as_type<uint>(c) ^ as_type<uint>(d);
            fold = simd_xor(fold);
            if (simd_is_first()) {
                atomic_fetch_xor_explicit(&sums[(layerIndex & 31u)], fold, memory_order_relaxed);
            }
        }

        // Exp 3: FP32 FMA clock-proxy kernel matching Qwen4NativeReadProbe.PassSample
        // (Q4DVFS_CHAINS=8 chains per thread, 8 FMAs/step/chain, 4096 groups x 5 steps).
        kernel void dvfs_fma_proxy(
            device atomic_uint* sums [[buffer(0)]],
            constant uint& steps [[buffer(1)]],
            uint i [[thread_position_in_grid]])
        {
            float f[Q4DVFS_CHAINS];
            for (uint k = 0; k < Q4DVFS_CHAINS; ++k) {
                f[k] = float((i + k) & 1023u) * 0.001f;
            }
            for (uint s = 0; s < steps; ++s) {
                for (uint j = 0; j < 8; ++j) {
                    for (uint k = 0; k < Q4DVFS_CHAINS; ++k) {
                        f[k] = fma(f[k], 0.999f, 0.001f);
                    }
                }
            }
            uint x = 0u;
            for (uint k = 0; k < Q4DVFS_CHAINS; ++k) {
                x ^= as_type<uint>(f[k]);
            }
            x = simd_xor(x);
            if (simd_is_first()) {
                atomic_fetch_xor_explicit(&sums[(i >> 5) & 31u], x, memory_order_relaxed);
            }
        }
        """
}

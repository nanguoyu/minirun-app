import Foundation
import Metal

/// Indirect dispatch gate for GPU hit-chain command buffers.
///
/// Each gated dispatch records its active `(width, height, depth)` threadgroup
/// dimensions into `templateArgs[count]` and encodes an indirect dispatch
/// reading `activeArgs[count]` (zero-initialized before commit so skipped
/// layers execute `{0, 0, 0}` threadgroups = zero threads and mutate no state).
struct Qwen4IndirectDispatchGate {
    let buffer: MTLBuffer
    let templateOffset: Int
    let activeOffset: Int
    let capacity: Int
    let templatePtr: UnsafeMutablePointer<UInt32>
    var count: Int = 0

    var remaining: Int { capacity - count }

    @inline(__always)
    mutating func dispatch(
        _ encoder: MTLComputeCommandEncoder,
        groups: MTLSize,
        threads: MTLSize
    ) {
        precondition(count < capacity, "native hit-chain: indirect dispatch capacity \(capacity) exceeded")
        let base = count * 4
        templatePtr[base + 0] = UInt32(groups.width)
        templatePtr[base + 1] = UInt32(groups.height)
        templatePtr[base + 2] = UInt32(groups.depth)
        templatePtr[base + 3] = 0
        encoder.dispatchThreadgroups(
            indirectBuffer: buffer,
            indirectBufferOffset: activeOffset + count * Qwen4NativeHitChain.indirectArgsStride,
            threadsPerThreadgroup: threads)
        count += 1
    }
}

/// Shared Metal buffers and adaptive window controller for single-CB GPU-side
/// SLRU hit-chaining in ``Qwen4NativePass`` and ``Qwen4NativePass/verify``.
final class Qwen4NativeHitChain {
    /// Byte stride of one `Q4NIndirectDispatchArgs` entry (`uint4`: x, y, z, pad).
    static let indirectArgsStride = 16
    /// Maximum gated indirect dispatches per hit-chain command buffer.
    /// At `rows <= 8`, a 40-layer pass needs at most ~720 gated dispatches.
    static let maxIndirectDispatches = 1024
    /// Byte stride of one `Q4NResolveParams` entry (32 bytes, 16-byte aligned).
    static let resolveParamsStride = 32

    /// Matches `Q4NHitChainControl` in Metal source, field for field.
    struct Control {
        var stopped: Int32 = 0
        var stoppedLayer: Int32 = -1
        var completedLayers: Int32 = 0
        var pad: Int32 = 0
    }

    /// Matches `Q4NResolveParams` in Metal source, field for field.
    struct ResolveParams {
        var layerIndex: Int32 = 0
        var expertStride: Int32 = 0
        var rows: Int32 = 0
        var topK: Int32 = 0
        var enableStart: Int32 = 0
        var enableCount: Int32 = 0
        var pad0: Int32 = 0
        var pad1: Int32 = 0
    }

    /// AIMD speculative window tracking how many consecutive layers to encode
    /// into one hit-chain command buffer without $O(L^2)$ re-encoding on
    /// miss-heavy workloads, plus a lossless low-hit-rate bypass with a
    /// leaky-bucket miss score and stepped multi-probe confirmation so
    /// sustained miss-heavy workloads skip hit-chain overhead (>95% bypassed)
    /// while moderate/high-hit workloads with transient high-miss bursts never
    /// false-lock for multiple passes (`DECISIONS.md` #3).
    struct AdaptiveWindow {
        /// Default leaky-bucket miss score required before entering bypass
        /// cooldown. Each immediate miss (`stopped && completed == 0`) adds
        /// `+1`, while each hit layer (`!stopped` or `completed > 0`) subtracts
        /// `defaultBypassHitPenalty` (clamped at `0`). At `penalty = 13`, the
        /// expected drift per layer is `-11.6` at 10% miss, `-3.90` at 65%
        /// miss, `-0.68` even during 88% `K = 4` bursts (resisting transient
        /// warmup/topic shifts), and `+0.72` at 98% miss (entering within ~1.5
        /// passes on sustained low-hit workloads).
        static let defaultBypassMissThreshold = 44
        /// Default leaky-bucket decay subtracted per completed hit layer.
        static let defaultBypassHitPenalty = 13
        /// Default maximum layers skipped between probes once sustained low-hit
        /// bypass is confirmed (`239 + 2 = 241`, prime and coprime to 40 layers).
        static let defaultBypassCooldownLayers = 239
        /// Default consecutive probe misses required during tentative bypass
        /// stages before escalating cooldown length.
        static let defaultBypassProbeLayers = 4

        private(set) var size: Int
        let maxSize: Int
        let bypassMissThreshold: Int
        let bypassHitPenalty: Int
        let bypassCooldownLayers: Int
        let bypassProbeLayers: Int
        private(set) var consecutiveImmediateMisses = 0
        private(set) var missScore = 0
        /// True while in the bypassed regime (counting down cooldown layers or
        /// executing a multi-layer probe window). Any probe hit immediately
        /// exits bypass and resumes AIMD chaining; only exhausting all probe
        /// layers with misses escalates the cooldown stage and re-arms bypass.
        private(set) var bypassActive = false
        private(set) var bypassRemaining = 0
        private(set) var bypassStage = 0
        private(set) var probeRemaining = 0

        /// True when the next layer should bypass hit-chain encoding and run
        /// the direct non-hit-chain walk.
        var isBypassed: Bool { bypassRemaining > 0 }

        init(
            initial: Int = 4,
            maxSize: Int,
            bypassMissThreshold: Int = defaultBypassMissThreshold,
            bypassCooldownLayers: Int = defaultBypassCooldownLayers,
            bypassHitPenalty: Int = defaultBypassHitPenalty,
            bypassProbeLayers: Int = defaultBypassProbeLayers
        ) {
            self.maxSize = Swift.max(1, maxSize)
            self.size = Swift.min(self.maxSize, Swift.max(1, initial))
            self.bypassMissThreshold = Swift.max(1, bypassMissThreshold)
            self.bypassHitPenalty = Swift.max(1, bypassHitPenalty)
            self.bypassCooldownLayers = Swift.max(0, bypassCooldownLayers)
            self.bypassProbeLayers = Swift.max(1, bypassProbeLayers)
        }

        private func stageParameters(for stage: Int) -> (cooldown: Int, probe: Int) {
            guard bypassCooldownLayers > 0 else { return (0, 1) }
            // Small configured cooldowns (< 80, used in deterministic unit tests)
            // run as a single flat stage at the requested cooldown & probe length.
            if bypassCooldownLayers < 80 {
                return (bypassCooldownLayers, bypassProbeLayers)
            }
            // Stepped tentative-to-confirmed escalation: short initial cooldowns
            // with multi-layer probes (`19 + 4 = 23`, `39 + 4 = 43`, `78 + 3 = 81`,
            // all coprime to 40 layers) prevent transient high-miss bursts from
            // causing multi-pass lockouts, escalating to `bypassCooldownLayers`
            // (`239 + 2 = 241`, prime) only after three consecutive all-miss
            // verification probe windows.
            switch stage {
            case 0: return (19, bypassProbeLayers)
            case 1: return (39, bypassProbeLayers)
            case 2: return (78, Swift.max(1, bypassProbeLayers - 1))
            default: return (bypassCooldownLayers, Swift.max(1, Swift.min(2, bypassProbeLayers)))
            }
        }

        /// Consumes one bypassed layer from the active cooldown countdown.
        mutating func consumeBypassLayer() {
            guard bypassRemaining > 0 else { return }
            bypassRemaining -= 1
        }

        mutating func record(encoded: Int, completed: Int, stopped: Bool) {
            let completedHits = stopped ? completed : encoded
            if completedHits > 0 {
                missScore = Swift.max(0, missScore - completedHits * bypassHitPenalty)
            }
            if stopped && completed == 0 {
                missScore = Swift.min(bypassMissThreshold, missScore + 1)
            }

            if bypassActive {
                if !stopped || completed > 0 {
                    consecutiveImmediateMisses = 0
                    bypassActive = false
                    bypassRemaining = 0
                    bypassStage = 0
                    probeRemaining = 0
                    size = Swift.min(maxSize, 2)
                } else {
                    consecutiveImmediateMisses += 1
                    probeRemaining = Swift.max(0, probeRemaining - 1)
                    if probeRemaining == 0 {
                        bypassStage = Swift.min(3, bypassStage + 1)
                        let params = stageParameters(for: bypassStage)
                        bypassRemaining = params.cooldown
                        probeRemaining = params.probe
                    }
                    size = 1
                }
                return
            }

            if !stopped {
                consecutiveImmediateMisses = 0
                if encoded >= size {
                    size = Swift.min(maxSize, Swift.max(size + 2, size * 2))
                }
                return
            }
            if completed == 0 {
                consecutiveImmediateMisses += 1
                if bypassCooldownLayers > 0 && missScore >= bypassMissThreshold {
                    bypassActive = true
                    bypassStage = 0
                    let params = stageParameters(for: 0)
                    bypassRemaining = params.cooldown
                    probeRemaining = params.probe
                    size = 1
                } else if consecutiveImmediateMisses >= 2 {
                    size = 1
                } else {
                    size = Swift.max(1, Swift.min(2, size / 2))
                }
            } else {
                consecutiveImmediateMisses = 0
                size = Swift.min(maxSize, Swift.max(2, completed + 1))
            }
        }
    }

    let layerCount: Int
    let expertCount: Int
    /// Shared `[layerCount][expertCount]` `Int16` expert-to-slot table attached
    /// to ``ExpertSlabPool`` for GPU-side slot lookup.
    let slotTableBuffer: MTLBuffer
    /// Single shared buffer holding `Control`, `ResolveParams[layerCount]`,
    /// `templateArgs[maxIndirectDispatches]`, and `activeArgs[maxIndirectDispatches]`.
    let controlBuffer: MTLBuffer
    let paramsOffset: Int
    let templateArgsOffset: Int
    let activeArgsOffset: Int
    let allocatedBytes: Int

    var allBuffers: [MTLBuffer] { [slotTableBuffer, controlBuffer] }

    private static func roundedPage(_ bytes: Int, page: Int) -> Int {
        (bytes + page - 1) / page * page
    }

    private static func align256(_ bytes: Int) -> Int {
        (bytes + 255) / 256 * 256
    }

    /// Exact page-rounded Metal bytes allocated for `layerCount` layers and
    /// `expertCount` experts per layer, matching ``Qwen4NativeDecodeMemory``.
    static func budgetBytes(layerCount: Int, expertCount: Int, page: Int = Int(getpagesize())) -> Int {
        let slotBytes = roundedPage(
            ExpertSlabPool.gpuSlotTableByteCount(layerCount: layerCount, expertCount: expertCount),
            page: page)
        let paramsOff = align256(MemoryLayout<Control>.stride)
        let templateOff = align256(paramsOff + Swift.max(1, layerCount) * resolveParamsStride)
        let activeOff = templateOff + maxIndirectDispatches * indirectArgsStride
        let controlTotal = roundedPage(activeOff + maxIndirectDispatches * indirectArgsStride, page: page)
        return slotBytes + controlTotal
    }

    init(
        device: MTLDevice,
        layerCount: Int,
        expertCount: Int,
        bufferOptions: MTLResourceOptions
    ) throws {
        let page = Int(getpagesize())
        let slotLength = Self.roundedPage(
            ExpertSlabPool.gpuSlotTableByteCount(layerCount: layerCount, expertCount: expertCount),
            page: page)
        let paramsOff = Self.align256(MemoryLayout<Control>.stride)
        let templateOff = Self.align256(paramsOff + Swift.max(1, layerCount) * Self.resolveParamsStride)
        let activeOff = templateOff + Self.maxIndirectDispatches * Self.indirectArgsStride
        let controlLength = Self.roundedPage(
            activeOff + Self.maxIndirectDispatches * Self.indirectArgsStride, page: page)

        guard let slotBuf = device.makeBuffer(length: slotLength, options: bufferOptions),
            let ctrlBuf = device.makeBuffer(length: controlLength, options: bufferOptions)
        else {
            throw Qwen4Error.operatorInput(
                "native hit-chain: failed to allocate \(slotLength + controlLength) B buffers")
        }
        // Initialize slot table to -1 (empty) so unattached reads are safe.
        let slotPtr = slotBuf.contents().bindMemory(to: Int16.self, capacity: slotLength / 2)
        for i in 0..<(slotLength / 2) { slotPtr[i] = -1 }
        memset(ctrlBuf.contents(), 0, controlLength)

        self.layerCount = layerCount
        self.expertCount = expertCount
        self.slotTableBuffer = slotBuf
        self.controlBuffer = ctrlBuf
        self.paramsOffset = paramsOff
        self.templateArgsOffset = templateOff
        self.activeArgsOffset = activeOff
        self.allocatedBytes = slotLength + controlLength
    }

    func resetControl() {
        var ctrl = Control(stopped: 0, stoppedLayer: -1, completedLayers: 0, pad: 0)
        memcpy(controlBuffer.contents(), &ctrl, MemoryLayout<Control>.stride)
    }

    func readControl() -> Control {
        controlBuffer.contents().load(as: Control.self)
    }

    func makeGate() -> Qwen4IndirectDispatchGate {
        let templatePtr = (controlBuffer.contents() + templateArgsOffset)
            .bindMemory(to: UInt32.self, capacity: Self.maxIndirectDispatches * 4)
        return Qwen4IndirectDispatchGate(
            buffer: controlBuffer,
            templateOffset: templateArgsOffset,
            activeOffset: activeArgsOffset,
            capacity: Self.maxIndirectDispatches,
            templatePtr: templatePtr)
    }

    func resolveParamsOffset(layer: Int) -> Int {
        paramsOffset + layer * Self.resolveParamsStride
    }

    func writeResolveParams(_ params: ResolveParams, layer: Int) {
        precondition(layer >= 0 && layer < layerCount)
        var copy = params
        memcpy(controlBuffer.contents() + resolveParamsOffset(layer: layer), &copy, MemoryLayout<ResolveParams>.stride)
    }

    func zeroActiveArgs(count: Int) {
        guard count > 0 else { return }
        let bytes = Swift.min(count, Self.maxIndirectDispatches) * Self.indirectArgsStride
        memset(controlBuffer.contents() + activeArgsOffset, 0, bytes)
    }

    /// Conservative upper bound on gated indirect dispatches needed to add one
    /// layer (front + resolver + back) plus optional native PLE into a batch.
    static func maxDispatchesPerLayer(isSparseAttention: Bool, rows: Int, includesPLE: Bool) -> Int {
        let ple = includesPLE ? 8 : 0
        if rows <= 1 {
            return (isSparseAttention ? 19 : 14) + ple
        }
        // Multi-row QSA can emit up to `3*rows + 13` front dispatches + 1 resolve + 4 back
        // (singleton + pair gate/up, down, combine); GDN emits 11 front + 1 resolve + 4 back.
        return (isSparseAttention ? (3 * rows + 18) : 16) + ple
    }
}

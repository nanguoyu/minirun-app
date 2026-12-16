import Foundation
import MinirunKit
import StorageCore

/// Where one Qwen4 pass's thread spent its time, from brackets the pass
/// already has: every one of them sits around a call the pass makes anyway
/// (a read or a wait for a streamed item, the router's readback, an expert
/// tile's wait and copy, the layer's closing `eval`), so measuring them adds
/// two clock reads a bracket and no forcing point. The brackets are disjoint
/// and all on the pass's thread, so their sum fits inside the pass's
/// ``Qwen4Step/seconds``; what they do not name is the rest of the pass
/// (building the graphs, the head's products, the n-gram mix, the state).
///
/// The decode profile (``Qwen4DecodeProfile``) splits a pass further, but it
/// forces the graph at every phase to do so; these are what the product path
/// measures without that.
public struct Qwen4PassTimings: Sendable, Equatable {
    /// Layer and final-mixer weights taken from storage on the pass's thread
    /// (no read-ahead): the reads themselves.
    public var denseReadSeconds: Double = 0
    /// Head windows read on the pass's thread (no read-ahead).
    public var headReadSeconds: Double = 0
    /// With read-ahead: the pass's thread waiting for an item the reader had
    /// not finished, dense and head alike.
    public var readAheadWaitSeconds: Double = 0
    /// The n-gram rows a token addresses: read, dequantised and evaluated.
    public var ngramSeconds: Double = 0
    /// The router: the wait for the scores it reads back (the GPU finishing
    /// the layer's attention half and the router) and the host's top-k.
    public var routerSeconds: Double = 0
    /// Routed experts' tiles not yet in the pool: the wait for their reads.
    public var expertWaitSeconds: Double = 0
    /// Routed experts' tiles copied out of the pool into the stacks the
    /// gather multiplies, with the stacks' allocation.
    public var expertCopySeconds: Double = 0
    /// The layer's closing `eval`: the GPU finishing the work submitted for
    /// the layer (the experts' products, the shared expert, the update).
    public var layerEvalSeconds: Double = 0
    /// The final mixer, output-head matmul, logits readback and greedy choice
    /// (excluding streamed head reads, which sit in `headReadSeconds` or
    /// `readAheadWaitSeconds`).
    public var headComputeSeconds: Double = 0
    /// MTP draft head catch-up and provisional chain (filled at the cycle level).
    public var mtpDraftSeconds: Double = 0
    /// MTP rollback of rejected rows and provisional head trim (filled at the
    /// cycle level).
    public var mtpRollbackSeconds: Double = 0
    /// Layers this covers (one pass's layer count, summed over passes).
    public var layers = 0
    /// The host's seconds from the start of the first layer to the end of
    /// the last: every layer bracket above falls inside it. Beside the
    /// pass, never summed into ``attributedSeconds``.
    public var layerWallSeconds: Double = 0
    /// The native pass only: the GPU's seconds executing the layers' command
    /// buffers (`gpuEndTime - gpuStartTime`, summed). Beside the pass, never
    /// summed into ``attributedSeconds``.
    public var layerGPUSeconds: Double = 0
    /// The native pass only: command buffers the host waited for inside
    /// ``layerEvalSeconds``; 0 for MLX's pass, which waits once a layer.
    public var layerWaits = 0
    /// The native pass only, in a step that was asked for it
    /// (``Qwen4Model/requestNativeDispatchProfile()``): one layer of each
    /// kind, every dispatch in a command buffer of its own. Empty otherwise.
    public var nativeDispatchProfiles: [Qwen4NativeDispatchProfile] = []
    /// A decode step or a verify pass, once the model prepared it
    /// (``Qwen4Model/preparePassFMASample()``): the short FP32 FMA chain run
    /// after the step's seconds were taken. Beside the pass.
    public var fmaSample: RunFMASample?
    /// The native pass's held walk only, outside a step that profiles its
    /// dispatches: where the time between one of its command buffers' end
    /// and the next's start went. Beside the pass; zero elsewhere.
    public var walk = Qwen4WalkGaps()

    public init() {}

    /// Every bracket, summed.
    public var attributedSeconds: Double {
        denseReadSeconds + headReadSeconds + readAheadWaitSeconds + ngramSeconds
            + routerSeconds + expertWaitSeconds + expertCopySeconds + layerEvalSeconds
            + headComputeSeconds + mtpDraftSeconds + mtpRollbackSeconds
    }

    /// `self` and `other`, bracket by bracket.
    public func adding(_ other: Qwen4PassTimings) -> Qwen4PassTimings {
        var sum = self
        sum.denseReadSeconds += other.denseReadSeconds
        sum.headReadSeconds += other.headReadSeconds
        sum.readAheadWaitSeconds += other.readAheadWaitSeconds
        sum.ngramSeconds += other.ngramSeconds
        sum.routerSeconds += other.routerSeconds
        sum.expertWaitSeconds += other.expertWaitSeconds
        sum.expertCopySeconds += other.expertCopySeconds
        sum.layerEvalSeconds += other.layerEvalSeconds
        sum.headComputeSeconds += other.headComputeSeconds
        sum.mtpDraftSeconds += other.mtpDraftSeconds
        sum.mtpRollbackSeconds += other.mtpRollbackSeconds
        sum.layers += other.layers
        sum.layerWallSeconds += other.layerWallSeconds
        sum.layerGPUSeconds += other.layerGPUSeconds
        sum.layerWaits += other.layerWaits
        sum.nativeDispatchProfiles += other.nativeDispatchProfiles
        sum.fmaSample = other.fmaSample ?? fmaSample
        sum.walk = walk.adding(other.walk)
        return sum
    }
}

/// Where a native held walk's time went between one of its command buffers'
/// end on the GPU and the next one's start (``Qwen4NativePass``), summed over
/// a pass. The GPU's side is read from the buffers' own GPU times; the
/// host's from clock reads between the walk's steps, each term the host's
/// time from the step before it to its own end, so the host terms of a gap
/// add up to the host's time from the wait's return to the next commit.
/// GPU times are on `mach_absolute_time`'s clock, as the host's are
/// (``MonotonicClock``).
public struct Qwen4WalkGaps: Sendable, Equatable, Codable {
    /// Command buffers the walk committed, and the pairs of consecutive
    /// ones whose gap is counted.
    public var buffers = 0
    public var gaps = 0
    /// The GPU's idle time: each buffer's start less the end of the one
    /// committed before it, where positive.
    public var gpuIdleSeconds: Double = 0
    /// Host waits for a buffer's end, and the time from that end to the
    /// wait's return.
    public var waits = 0
    public var wakeSeconds: Double = 0
    /// The previous back's leases given back (``Qwen4NativePass``
    /// `settle`).
    public var settleSeconds: Double = 0
    /// The layer's routed experts read from the routing kernel's buffer.
    public var routingSeconds: Double = 0
    /// The pool's reads queued (``Qwen4NativeHeldExperts/prefetch(unit:experts:)``),
    /// and its lease of the experts, the wait for missed reads included
    /// (``Qwen4NativeHeldExperts/heldOperand(unit:experts:clock:)``,
    /// ``Qwen4NativeHeldExperts/operand(unit:experts:profile:clock:prefetched:)``).
    public var prefetchSeconds: Double = 0
    public var operandSeconds: Double = 0
    /// The slab bound and the slots written.
    public var bindSeconds: Double = 0
    /// The held experts' buffer encoded and committed while the misses are
    /// read (the overlap).
    public var hitsSeconds: Double = 0
    /// The PLE addition, MLX's, between two buffers.
    public var pleSeconds: Double = 0
    /// The next buffer made and encoded, and its commit.
    public var encodeSeconds: Double = 0
    public var commitSeconds: Double = 0
    /// Buffers committed as they were encoded ahead, while the buffer
    /// before them ran or while the misses were read, and the host's time
    /// encoding them, which falls outside the gaps.
    public var aheadBuffers = 0
    public var aheadSeconds: Double = 0
    /// From a commit, or the previous buffer's end when that is later, to
    /// the buffer's start on the GPU.
    public var launchSeconds: Double = 0

    public init() {}

    /// `self` and `other`, term by term.
    public func adding(_ other: Qwen4WalkGaps) -> Qwen4WalkGaps {
        var sum = self
        sum.buffers += other.buffers
        sum.gaps += other.gaps
        sum.gpuIdleSeconds += other.gpuIdleSeconds
        sum.waits += other.waits
        sum.wakeSeconds += other.wakeSeconds
        sum.settleSeconds += other.settleSeconds
        sum.routingSeconds += other.routingSeconds
        sum.prefetchSeconds += other.prefetchSeconds
        sum.operandSeconds += other.operandSeconds
        sum.bindSeconds += other.bindSeconds
        sum.hitsSeconds += other.hitsSeconds
        sum.pleSeconds += other.pleSeconds
        sum.encodeSeconds += other.encodeSeconds
        sum.commitSeconds += other.commitSeconds
        sum.aheadBuffers += other.aheadBuffers
        sum.aheadSeconds += other.aheadSeconds
        sum.launchSeconds += other.launchSeconds
        return sum
    }
}

/// One native layer's dispatches in a decode step, each in a command
/// buffer of its own and committed in the step's order, so each sees the
/// one before it and computes what it computes in the step's buffer
/// (``Qwen4NativePass``). Its GPU seconds include its buffer's start, as
/// ``Qwen4NativeLayer/profileDispatches()``'s do.
public struct Qwen4NativeDispatchProfile: Sendable, Equatable {
    /// The layer's index in the model.
    public let layer: Int
    /// `gatedDeltaNet` or `sparseAttention` (``Qwen4NativeLayer/Kind``).
    public let kind: String
    /// In encoding order, ``Qwen4NativeLayer/dispatchNames``.
    public let names: [String]
    /// `gpuEndTime - gpuStartTime` of each dispatch's command buffer.
    public let gpuSeconds: [Double]
    /// ``Qwen4NativeLayer/dispatchReadBytes()`` at the step's position.
    public let readBytes: [Int]

    public init(layer: Int, kind: String, names: [String], gpuSeconds: [Double], readBytes: [Int]) {
        self.layer = layer
        self.kind = kind
        self.names = names
        self.gpuSeconds = gpuSeconds
        self.readBytes = readBytes
    }
}

/// The accumulator a pass carries to the calls it brackets. One pass, one
/// thread: no lock.
final class Qwen4PassClock {
    var timings = Qwen4PassTimings()

    /// `body`, with its seconds added to `keyPath`.
    @inline(__always)
    func time<R>(
        _ keyPath: WritableKeyPath<Qwen4PassTimings, Double>, _ body: () throws -> R
    ) rethrows -> R {
        let started = MonotonicClock.now()
        defer { timings[keyPath: keyPath] += MonotonicClock.seconds(since: started) }
        return try body()
    }

    @inline(__always)
    func add(_ keyPath: WritableKeyPath<Qwen4PassTimings, Double>, nanoseconds: UInt64) {
        timings[keyPath: keyPath] += Double(nanoseconds) / 1e9
    }
}

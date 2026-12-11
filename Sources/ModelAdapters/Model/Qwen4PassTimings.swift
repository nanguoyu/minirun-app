import Foundation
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
        return sum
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

import Foundation
import Metal

/// Keeps the GPU at its top clock in a decode round that streams experts. Behind every command
/// buffer of the round it commits a segment: arithmetic whose result nobody reads, on a queue of
/// its own. The segment waits on the GPU for that buffer's end, and ends when the round's next
/// buffer starts there. On an M1 Max 59 against 47 tok/s at 8 GB and 52 against 42 at 4 GB
/// (`docs/experiments/2026-12-28-qwen4-streaming-clock.md`).
///
/// The host cannot fill these gaps: it hears of a buffer's end late, and has to close the gap
/// before it commits the next.
final class Qwen4GGMLGapFiller: @unchecked Sendable {
    static let pieceKernel = "qwen4_ggml_gap_piece"
    static let startKernel = "qwen4_ggml_gap_start"
    /// The label of its queue and its buffers.
    static let label = "minirun.qwen4ggml.gap_fill"
    /// Each pass compiles it into its library.
    static let source = #"""

        // One piece of a segment. It does nothing once a buffer after number `after` has started:
        // each thread looks when the piece starts, adding nothing, because a plain load may keep
        // returning what the core has cached. Every operation needs the one before.
        kernel void qwen4_ggml_gap_piece(
            device float*                out        [[buffer(0)]],
            volatile device atomic_uint* started    [[buffer(1)]],
            constant uint&               operations [[buffer(2)]],
            constant uint&               after      [[buffer(3)]],
            uint tid [[thread_position_in_grid]]
        ) {
            if (atomic_fetch_add_explicit(started, 0, memory_order_relaxed) > after) return;
            float v = out[tid];
            for (uint k = 0; k < operations; ++k) v = fma(v, 0.999f, 0.001f);
            out[tid] = v;
        }

        // The first work of a buffer of the decode.
        kernel void qwen4_ggml_gap_start(
            volatile device atomic_uint* started [[buffer(0)]],
            constant uint&               number  [[buffer(1)]]
        ) {
            atomic_store_explicit(started, number, memory_order_relaxed);
        }

        """#
    /// One threadgroup, so one GPU core does the work.
    private static let threads = 256
    /// Operations a thread does in a piece one after the other: 11 us at the 1,296 MHz of an M1's
    /// GPU. The GPU runs pieces one after the other and lets the decode in between two.
    private static let operations: UInt32 = 300
    /// Pieces of a segment: the only strict bound on what a segment does beside the next buffer,
    /// 0.4 ms at 1,296 MHz and longer at a lower clock. That buffer's first dispatch ends the
    /// segment at its next piece, but nothing makes the GPU run that dispatch at once, and the
    /// host's own writes do not reach a segment that is running. In pieces a segment works less
    /// beside the next buffer than as one dispatch
    /// (`docs/experiments/2026-12-28-qwen4-streaming-clock.md`).
    static let pieces = 33
    private static let outBytes = threads * MemoryLayout<Float>.stride
    private static let startedBytes = 16
    static let bufferBytes = outBytes + startedBytes
    /// With this many segments not completed a buffer gets none, so the decode never waits for the
    /// filler, whatever holds a segment or its completion handler up. Without such a hold-up there
    /// are few, 5 at most in the tests, because the decode waits for the router of every layer.
    static let maxQueued = 32

    private let queue: MTLCommandQueue
    /// For the signal that a failed buffer may owe its segment.
    private let rescueQueue: MTLCommandQueue
    private let piece: MTLComputePipelineState
    private let start: MTLComputePipelineState
    /// Reaches a buffer's number when that buffer has ended.
    private let ended: MTLEvent
    /// Written by every piece, so that Metal runs them one after the other.
    private let out: MTLBuffer
    /// The number of the last buffer that has started. Untracked: Metal must not order the decode's
    /// buffers by it.
    private let started: MTLBuffer

    private let lock = NSLock()
    /// Segments that have not completed.
    private let running = DispatchGroup()
    private var inRound = false
    private var failed = false
    private var buffers = 0
    /// The number of the last buffer whose start was marked, and how many were.
    private var marked = 0
    private var marks = 0
    private var committed = 0
    private var queued = 0
    private var mostQueued = 0

    /// Segments committed so far, those not completed, and the most there were of those at once
    /// (for unit tests).
    var segments: (committed: Int, queued: Int, mostQueued: Int) {
        lock.withLock { (committed, queued, mostQueued) }
    }
    /// Buffers whose start was marked (for unit tests).
    var starts: Int { lock.withLock { marks } }
    /// Takes from a buffer the signal at its end and treats it as failed (for unit tests).
    var dropsSignalForTesting = false
    /// Makes the segments in place of ``makeSegment(after:)`` (for unit tests).
    var makeSegmentForTesting: ((Int) -> MTLCommandBuffer?)?

    init?(piece: MTLComputePipelineState, start: MTLComputePipelineState, device: MTLDevice) {
        guard piece.maxTotalThreadsPerThreadgroup >= Self.threads,
            // Making a buffer waits while the queue has this many, which `maxQueued` rules out.
            let queue = device.makeCommandQueue(maxCommandBufferCount: 256),
            let rescueQueue = device.makeCommandQueue(),
            let ended = device.makeEvent(),
            let out = device.makeBuffer(length: Self.outBytes, options: .storageModeShared),
            let started = device.makeBuffer(
                length: Self.startedBytes, options: [.storageModeShared, .hazardTrackingModeUntracked])
        else { return nil }
        memset(started.contents(), 0, started.length)
        queue.label = Self.label
        rescueQueue.label = Self.label
        out.label = Self.label
        started.label = Self.label
        (self.queue, self.rescueQueue, self.ended) = (queue, rescueQueue, ended)
        (self.piece, self.start, self.out, self.started) = (piece, start, out, started)
    }

    func beginRound() { lock.withLock { inRound = !failed } }

    /// No segment is added from here on.
    func endRound() { lock.withLock { inRound = false } }

    /// Returns once every segment has completed, which each does: the event it waits for is
    /// signalled by its buffer or, when that fails, by ``rescue()``. The last segment of a turn
    /// has no buffer to end it and runs its length.
    func waitForSegments() {
        if running.wait(timeout: .now() + 1) == .timedOut { lock.withLock { fail() } }
    }

    /// Call with every encoder of the round before its first dispatch: the first one of a buffer
    /// tells the segment before that the buffer has started.
    func markStart(in encoder: MTLComputeCommandEncoder) {
        lock.withLock {
            guard inRound, marked <= buffers else { return }
            marked = buffers + 1
            marks += 1
            var number = UInt32(truncatingIfNeeded: marked)
            encoder.setComputePipelineState(start)
            encoder.setBuffer(started, offset: 0, index: 0)
            encoder.setBytes(&number, length: MemoryLayout<UInt32>.stride, index: 1)
            let one = MTLSize(width: 1, height: 1, depth: 1)
            encoder.dispatchThreads(one, threadsPerThreadgroup: one)
        }
    }

    /// Commits a buffer of the decode, in a round with a segment behind it unless ``maxQueued`` are
    /// not completed. Returns whether one stands there. Metal is called without the lock: a call
    /// that waits for a completion handler would wait for ever, because the handlers take the lock.
    func commit(_ cmd: MTLCommandBuffer) -> Bool {
        let (number, hasRoom) = lock.withLock { () -> (Int?, Bool) in
            guard inRound else { return (nil, false) }
            buffers += 1
            guard queued < Self.maxQueued else { return (buffers, false) }
            queued += 1
            mostQueued = Swift.max(mostQueued, queued)
            running.enter()
            return (buffers, true)
        }
        guard let number else {
            cmd.commit()
            return false
        }
        let signals = !dropsSignalForTesting
        if signals { cmd.encodeSignalEvent(ended, value: UInt64(number)) }
        cmd.addCompletedHandler { [self] cmd in
            if cmd.status != .completed || !signals { rescue() }
        }
        cmd.commit()
        guard hasRoom else { return false }
        return autoreleasepool {
            guard let segment = (makeSegmentForTesting ?? makeSegment)(number) else {
                segmentEnded(well: false)
                return false
            }
            lock.withLock { committed += 1 }
            segment.addCompletedHandler { [self] in segmentEnded(well: $0.status == .completed) }
            segment.commit()
            return true
        }
    }

    private func segmentEnded(well: Bool) {
        lock.withLock {
            queued -= 1
            if !well { fail() }
        }
        running.leave()
    }

    /// A buffer failed, so the GPU may not have run the signal at its end. The last number ends
    /// every wait, and none follows it; the buffer's own could set the event back under a later
    /// segment that has yet to look.
    private func rescue() {
        let last = lock.withLock {
            fail()
            return buffers
        }
        let signal = rescueQueue.makeCommandBuffer()
        signal?.encodeSignalEvent(ended, value: UInt64(last))
        signal?.commit()
    }

    /// The decode goes on without the filler, for as long as the pass lives.
    private func fail() {
        failed = true
        inRound = false
    }

    func makeSegment(after number: Int) -> MTLCommandBuffer? {
        guard let cmd = queue.makeCommandBuffer() else { return nil }
        cmd.encodeWaitForEvent(ended, value: UInt64(number))
        guard let encoder = cmd.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(piece)
        encoder.setBuffer(out, offset: 0, index: 0)
        encoder.setBuffer(started, offset: 0, index: 1)
        var operations = Self.operations
        encoder.setBytes(&operations, length: MemoryLayout<UInt32>.stride, index: 2)
        var after = UInt32(truncatingIfNeeded: number)
        encoder.setBytes(&after, length: MemoryLayout<UInt32>.stride, index: 3)
        let threads = MTLSize(width: Self.threads, height: 1, depth: 1)
        for _ in 0..<Self.pieces { encoder.dispatchThreads(threads, threadsPerThreadgroup: threads) }
        encoder.endEncoding()
        return cmd
    }
}

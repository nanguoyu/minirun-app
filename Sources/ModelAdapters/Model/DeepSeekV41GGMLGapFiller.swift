import Foundation
import Metal

/// Keeps the GPU's clock up in a decode step of DeepSeek-V4.1 that streams its experts: while
/// the step has nothing on the GPU, short arithmetic whose result nobody reads runs on a queue
/// of its own. Without it the M1 Max clocks at 740 of 1,296 MHz and takes 30% longer a token
/// (`docs/experiments/2026-12-28-v41-decode-clock.md`).
///
/// A gap opens when the last command buffer of the step has completed and closes just before the
/// next one is committed. Nothing is added then, and the segments already queued run out.
final class DeepSeekV41GGMLGapFiller: @unchecked Sendable {
    static let kernel = "v41_ggml_gap_fill"
    /// One threadgroup, so one GPU core does the work.
    private static let threads = 256
    static let bufferBytes = threads * MemoryLayout<Float>.stride
    /// Operations a thread does one after the other: 0.1 ms at the 1,296 MHz of an M1's GPU.
    private static let operations: UInt32 = 3_300
    /// Segments queued at once, so that the next covers the host's delay in adding one.
    static let depth = 2
    /// The most segments in one gap: 0.1 s at 1,296 MHz, three times all the gaps of a token in
    /// the record together. A read that takes longer, or hangs, must not cost energy until it
    /// ends, and the clock no longer decides the time of such a step.
    static let segmentsPerGap = 1_000

    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    /// Written by every segment, so that Metal runs them one after the other.
    private let buffer: MTLBuffer

    private let lock = NSLock()
    private var inStep = false
    private var failed = false
    private var decodeBuffers = 0
    private var queued = 0
    private var leftInGap = 0
    private var committed = 0
    private var gapsClosed = 0

    /// Segments committed so far and those of them not completed (for unit tests).
    var segments: (committed: Int, queued: Int) { lock.withLock { (committed, queued) } }
    /// Command buffers of the decode that closed a gap or kept one closed (for unit tests).
    var decodeBufferCount: Int { lock.withLock { gapsClosed } }
    /// Makes the segments in place of ``makeSegment()`` (for unit tests).
    var makeSegmentForTesting: (() -> MTLCommandBuffer?)?

    init?(pipeline: MTLComputePipelineState, device: MTLDevice) {
        guard pipeline.maxTotalThreadsPerThreadgroup >= Self.threads,
            let queue = device.makeCommandQueue(),
            let buffer = device.makeBuffer(length: Self.bufferBytes, options: .storageModeShared)
        else { return nil }
        queue.label = "minirun.v41ggml.gap_fill"
        buffer.label = "minirun.v41ggml.gap_fill"
        self.queue = queue
        self.pipeline = pipeline
        self.buffer = buffer
    }

    func beginStep() {
        lock.withLock {
            inStep = !failed
            openGap()
        }
    }

    /// Adds nothing from here on. Does not wait for the segments already queued.
    func endStep() {
        lock.withLock { inStep = false }
    }

    /// Closes the gap until `cmd` has completed. Call just before the step commits it.
    func closeGap(for cmd: MTLCommandBuffer) {
        lock.withLock {
            guard inStep else { return }
            decodeBuffers += 1
            gapsClosed += 1
            cmd.addCompletedHandler { [self] _ in
                lock.withLock {
                    decodeBuffers -= 1
                    openGap()
                }
            }
        }
    }

    private func openGap() {
        leftInGap = Self.segmentsPerGap
        fill()
    }

    private func fill() {
        while inStep, decodeBuffers == 0, queued < Self.depth, leftInGap > 0 {
            guard let segment = autoreleasepool(invoking: makeSegmentForTesting ?? makeSegment) else {
                return fail()
            }
            leftInGap -= 1
            queued += 1
            committed += 1
            segment.addCompletedHandler { [self] segment in
                lock.withLock {
                    queued -= 1
                    if segment.status != .completed { fail() }
                    fill()
                }
            }
            segment.commit()
        }
    }

    /// The decode goes on without the filler, for as long as the pass lives.
    private func fail() {
        failed = true
        inStep = false
    }

    private func makeSegment() -> MTLCommandBuffer? {
        guard let segment = queue.makeCommandBuffer(),
            let encoder = segment.makeComputeCommandEncoder()
        else { return nil }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        var operations = Self.operations
        encoder.setBytes(&operations, length: MemoryLayout<UInt32>.stride, index: 1)
        let threads = MTLSize(width: Self.threads, height: 1, depth: 1)
        encoder.dispatchThreads(threads, threadsPerThreadgroup: threads)
        encoder.endEncoding()
        return segment
    }
}

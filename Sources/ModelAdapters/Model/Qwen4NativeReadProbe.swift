import Foundation
import MLX
import MLXBridge
import Metal
import MinirunKit

/// What the GPU does at most beside the native decode pass
/// (``RunReadProbe``, task `qwen4-gpu-read-probe`), on the pass's device and
/// queue after a reply's last decode step.
///
/// The read: the attention projections' packed weights, layer by layer from
/// the first, where the loader put them, each wrapped in place as the pass
/// wraps an array (``Qwen4NativeLayer/boundInPlace(_:device:)``); 256 MiB a
/// repeat, so a command buffer's start is a small part of it, no repeat
/// reading a byte another one read. Each thread of up to 1024 threadgroups
/// a stretch reads 16-byte words a grid apart, four loads in flight.
///
/// The FMAs: eight chains a thread in each precision the kernel makes, 64
/// FMAs a step, 16 steps, 4096 threadgroups; 2^30 FMAs a precision a command
/// buffer. The FP32 kernel first runs about 20 ms, mostly in one command
/// buffer, as a warm-up; then FP32, FP16 and both run in five rounds, their
/// order rotated each round.
///
/// After every decode step and verify pass, once prepared, the FP32 kernel
/// also runs as a short chain of its own (``PassSample``).
///
/// Every kernel folds what it read or made by XOR into its command buffer's
/// 32 words, the probe's only output, so no load or FMA can be left out.
/// Each command buffer is timed `gpuEndTime - gpuStartTime`. 768 MiB read
/// and 2^30 times 20 FMAs in the rounds: at 50 GB/s and 10^12 FMAs a second
/// about 16 and 21 ms of GPU, and the warm-up's 20.
public enum Qwen4NativeReadProbe {
    public static let defaultBytesPerRepeat = 256 << 20
    public static let defaultRepeats = 3
    public static let defaultChains = 8

    /// A stretch one dispatch reads: `words` 16-byte words from `offset` in
    /// `buffer`.
    struct Range {
        let buffer: MTLBuffer
        let offset: Int
        let words: Int
    }

    /// The arrays a layer's probe reads: the attention's input projection's
    /// packed weights (merged, or its parts where the loader holds them
    /// apart), then its output projection's.
    static func arrays(of layer: Qwen4LayerWeights) -> [MLXArray] {
        switch layer.mixer {
        case .gatedDeltaNet(let w):
            let input = w.mergedInputProjection.map { [$0] } ?? [w.inProjQKV, w.inProjZ, w.inProjB, w.inProjA]
            return (input + [w.outProj]).map(\.packed)
        case .sparseAttention(let w):
            let input =
                w.mergedInputProjection.map { [$0] } ?? [w.queryAndGate, w.key, w.value, w.indexerProjection]
            return (input + [w.output]).map(\.packed)
        }
    }

    /// `repeats` lists of stretches of `bytesPerRepeat` each, or of an equal
    /// share of what the layers' projections hold when they hold less, in
    /// 16-byte words from each array's first aligned word, in the layers'
    /// order. An array that cannot be wrapped in place (under a page, or not
    /// contiguous) is passed over. The layers must outlive the stretches.
    static func plan(
        layers: [Qwen4LayerWeights], device: MTLDevice, bytesPerRepeat: Int = defaultBytesPerRepeat,
        repeats: Int = defaultRepeats
    ) throws -> (bytesPerRepeat: Int, repeats: [[Range]]) {
        let wanted = max(repeats, 0) * (bytesPerRepeat / 16)
        var spans = [Range]()
        var held = 0
        for array in layers.lazy.flatMap(arrays(of:)) where held < wanted {
            guard let ref = Qwen4NativeLayer.boundInPlace(array, device: device) else { continue }
            let start = (ref.offset + 15) & ~15
            let words = (ref.offset + array.nbytes - start) / 16
            guard words > 0 else { continue }
            spans.append(Range(buffer: ref.buffer, offset: start, words: words))
            held += words
        }
        let share = repeats > 0 ? min(bytesPerRepeat / 16, held / repeats) : 0
        guard share > 0 else {
            throw Qwen4Error.operatorInput(
                "native read probe: the layers' projections hold \(16 * held) B, too few for \(repeats) repeats")
        }
        var plan = [[Range]](repeating: [], count: repeats)
        var taken = 0
        for span in spans {
            var used = 0
            while used < span.words, taken < share * repeats {
                let words = min(span.words - used, share - taken % share)
                plan[taken / share].append(Range(buffer: span.buffer, offset: span.offset + 16 * used, words: words))
                used += words
                taken += words
            }
        }
        return (16 * share, plan)
    }

    /// The probe's kernels on a device: the read, and the FMA kernel for each
    /// of ``RunReadProbe/FMA/Precision/allCases`` with `chains` chains a
    /// thread and a precision.
    struct Kernels {
        let device: MTLDevice
        let chains: Int
        let read: MTLComputePipelineState
        let fma: [MTLComputePipelineState]

        init(_ device: MTLDevice, chains: Int = defaultChains) throws {
            do {
                let library = try device.makeLibrary(
                    source: "#define Q4R_CHAINS \(chains)\n" + Qwen4NativeReadProbe.source, options: nil)
                func pipeline(_ name: String, kind: UInt32) throws -> MTLComputePipelineState {
                    var kind = kind
                    let values = MTLFunctionConstantValues()
                    values.setConstantValue(&kind, type: .uint, index: 0)
                    return try device.makeComputePipelineState(
                        function: library.makeFunction(name: name, constantValues: values))
                }
                read = try pipeline("q4r_read", kind: 0)
                fma = try RunReadProbe.FMA.Precision.allCases.indices.map { try pipeline("q4r_fma", kind: UInt32($0)) }
            } catch {
                throw Qwen4Error.unsupportedArchitecture("native read probe: the kernels do not compile: \(error)")
            }
            self.device = device
            self.chains = chains
        }
    }

    /// The probe over `layers`' projections, on the native pass's device and
    /// queue, after the pass's last step; `kernels` are compiled on first use
    /// and kept. Also the XOR of what each command buffer read or made: the
    /// read's repeats, then the warm-up's (all of it in one), then each
    /// round's FP32, FP16 and both.
    static func measure(
        layers: [Qwen4LayerWeights], pass: Qwen4NativePass, kernels: inout Kernels?,
        bytesPerRepeat: Int = defaultBytesPerRepeat, repeats: Int = defaultRepeats, warmUpSeconds: Double = 0.02,
        fmaRounds: Int = 5, fmaGroups: Int = 4096, fmaSteps: Int = 16
    ) throws -> (probe: RunReadProbe, checksums: [UInt32]) {
        try autoreleasepool {
            let device = pass.kernels.device
            let made = try kernels.flatMap { $0.device === device ? $0 : nil } ?? Kernels(device)
            kernels = made
            let plan = try Self.plan(layers: layers, device: device, bytesPerRepeat: bytesPerRepeat, repeats: repeats)
            let kinds = made.fma.count
            let slots = plan.repeats.count + 1 + kinds * fmaRounds
            guard let sums = device.makeBuffer(length: 128 * slots, options: .storageModeShared) else {
                throw Qwen4Error.operatorInput("native read probe: no buffer of \(128 * slots) B")
            }
            memset(sums.contents(), 0, sums.length)

            func time(
                _ pipeline: MTLComputePipelineState, slot: Int, _ encode: (MTLComputeCommandEncoder, Int) -> Void
            ) throws -> Double {
                try Self.time(pipeline, on: pass.kernels.queue, sums: sums, offset: 128 * slot, encode)
            }
            func runFMA(_ kind: Int, slot: Int, dispatches: Int = 1) throws -> Double {
                try time(made.fma[kind], slot: slot) { encoder, width in
                    for _ in 0..<dispatches { dispatch(encoder, groups: fmaGroups, width: width, fmaSteps) }
                }
            }

            let read = try plan.repeats.enumerated().map { slot, ranges in
                try time(made.read, slot: slot) { encoder, width in
                    for range in ranges {
                        encoder.setBuffer(range.buffer, offset: range.offset, index: 0)
                        let groups = min((range.words + 4 * width - 1) / (4 * width), 1024)
                        dispatch(encoder, groups: groups, width: width, range.words)
                    }
                }
            }
            // The warm-up: one FP32 dispatch, then in one command buffer as many
            // as fill the rest of the time asked at its pace, so the GPU is busy
            // without a gap until the rounds.
            let warmUpSlot = plan.repeats.count
            var warmUp = 0.0
            var each = 0.0
            for _ in 0..<8 where warmUp < warmUpSeconds {
                let rest = each > 0 ? ((warmUpSeconds - warmUp) / each).rounded(.up) : 1
                let dispatches = Int(min(max(rest, 1), 256))
                let seconds = try runFMA(0, slot: warmUpSlot, dispatches: dispatches)
                warmUp += seconds
                each = seconds / Double(dispatches)
            }
            // Round r runs the kernels from kind r on, so each kernel leads,
            // follows and closes rounds in turn.
            var seconds = [[Double]](repeating: [Double](repeating: 0, count: fmaRounds), count: kinds)
            for round in 0..<fmaRounds {
                for turn in 0..<kinds {
                    let kind = (round + turn) % kinds
                    seconds[kind][round] = try runFMA(kind, slot: warmUpSlot + 1 + kinds * round + kind)
                }
            }
            let fma: [RunReadProbe.FMA] = RunReadProbe.FMA.Precision.allCases.enumerated().map { kind, precision in
                let threads = fmaGroups * min(256, made.fma[kind].maxTotalThreadsPerThreadgroup)
                let fmas = threads * 8 * made.chains * fmaSteps * (precision == .floatAndHalf ? 2 : 1)
                return RunReadProbe.FMA(precision: precision, fmas: fmas, gpuSeconds: seconds[kind])
            }
            let words = sums.contents().bindMemory(to: UInt32.self, capacity: 32 * slots)
            let checksums = (0..<slots).map { slot in (0..<32).reduce(UInt32(0)) { $0 ^ words[32 * slot + $1] } }
            let probe = RunReadProbe(bytes: plan.bytesPerRepeat, gpuSeconds: read, fmaWarmUpSeconds: warmUp, fma: fma)
            return (probe, checksums)
        }
    }

    /// One command buffer on `queue` with `pipeline` and the 32 words at
    /// `offset` in `sums` bound, filled by `encode` (given the threadgroup
    /// width), committed and waited for: its GPU seconds.
    static func time(
        _ pipeline: MTLComputePipelineState, on queue: MTLCommandQueue, sums: MTLBuffer, offset: Int,
        _ encode: (MTLComputeCommandEncoder, Int) -> Void
    ) throws -> Double {
        try autoreleasepool {
            guard let commands = queue.makeCommandBuffer(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else { throw Qwen4Error.operatorInput("native read probe: no command buffer or encoder") }
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(sums, offset: offset, index: 1)
            encode(encoder, min(256, pipeline.maxTotalThreadsPerThreadgroup))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                throw Qwen4Error.operatorInput("native read probe: the command buffer failed: \(error)")
            }
            return commands.gpuEndTime - commands.gpuStartTime
        }
    }

    static func dispatch(_ encoder: MTLComputeCommandEncoder, groups: Int, width: Int, _ value: Int) {
        var value = UInt32(value)
        encoder.setBytes(&value, length: 4, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    /// The FP32 FMA kernel as a short chain after a decode step or a verify
    /// pass (``RunFMASample``): 4096 threadgroups and 5 steps, 335,544,320 FMAs,
    /// about 0.1 ms of the M1 Max's GPU at 1,296 MHz; one command buffer on
    /// a queue of its own, waited for. Its kernels are the probe's, so a
    /// reply's probe compiles none.
    final class PassSample {
        static let groups = 4096
        static let steps = 5
        let kernels: Kernels
        private let queue: MTLCommandQueue
        private let sums: MTLBuffer

        init(device: MTLDevice) throws {
            kernels = try Kernels(device)
            guard let queue = device.makeCommandQueue(),
                let sums = device.makeBuffer(length: 128, options: .storageModeShared)
            else { throw Qwen4Error.unsupportedArchitecture("FMA sample: no command queue or buffer") }
            self.queue = queue
            self.sums = sums
        }

        var fmas: Int {
            Self.groups * min(256, kernels.fma[0].maxTotalThreadsPerThreadgroup) * 8 * kernels.chains * Self.steps
        }

        /// The chain once; nil when its command buffer failed.
        func run() -> RunFMASample? {
            let seconds = try? Qwen4NativeReadProbe.time(kernels.fma[0], on: queue, sums: sums, offset: 0) {
                encoder, width in
                Qwen4NativeReadProbe.dispatch(encoder, groups: Self.groups, width: width, Self.steps)
            }
            return seconds.map { RunFMASample(fmas: fmas, gpuSeconds: $0) }
        }
    }

    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        // The FMA kernel's precisions: 0 FP32, 1 FP16, 2 both interleaved.
        constant uint q4r_kind [[function_constant(0)]];

        // XOR `x` of each thread into one of the command buffer's 32 words, a
        // simdgroup at a time, so no word takes every atomic.
        static void q4r_fold(device atomic_uint* sums, uint i, uint x) {
            x = simd_xor(x);
            if (simd_is_first()) atomic_fetch_xor_explicit(&sums[(i >> 5) & 31], x, memory_order_relaxed);
        }

        // Thread i of n reads words i, i + n, i + 2n, ... of the stretch, four
        // loads in flight.
        kernel void q4r_read(
            device const uint4* data [[buffer(0)]],
            device atomic_uint* sums [[buffer(1)]],
            constant uint& words [[buffer(2)]],
            uint i [[thread_position_in_grid]],
            uint n [[threads_per_grid]])
        {
            uint4 a(0), b(0), c(0), d(0);
            uint w = i;
            for (; w + 3 * n < words; w += 4 * n) {
                a ^= data[w];
                b ^= data[w + n];
                c ^= data[w + 2 * n];
                d ^= data[w + 3 * n];
            }
            for (; w < words; w += n) a ^= data[w];
            a ^= b ^ c ^ d;
            q4r_fold(sums, i, a.x ^ a.y ^ a.z ^ a.w);
        }

        // Q4R_CHAINS chains a precision, each chain's FMAs in order and the
        // chains free of one another: `steps` times 8 FMAs a chain.
        kernel void q4r_fma(
            device atomic_uint* sums [[buffer(1)]],
            constant uint& steps [[buffer(2)]],
            uint i [[thread_position_in_grid]])
        {
            float f[Q4R_CHAINS];
            half h[Q4R_CHAINS];
            for (uint k = 0; k < Q4R_CHAINS; ++k) {
                f[k] = float((i + k) & 1023) * 0.001f;
                h[k] = half(f[k]);
            }
            for (uint s = 0; s < steps; ++s) {
                for (uint j = 0; j < 8; ++j) {
                    for (uint k = 0; k < Q4R_CHAINS; ++k) {
                        if (q4r_kind != 1) f[k] = fma(f[k], 0.999f, 0.001f);
                        if (q4r_kind != 0) h[k] = fma(h[k], 0.999h, 0.001h);
                    }
                }
            }
            uint x = 0;
            for (uint k = 0; k < Q4R_CHAINS; ++k) x ^= as_type<uint>(f[k]) ^ uint(as_type<ushort>(h[k]));
            q4r_fold(sums, i, x);
        }
        """
}

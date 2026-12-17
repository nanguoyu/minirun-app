#if os(macOS) && arch(arm64)
    import Darwin
    import Foundation
    import Metal
    import MLX
    import MLXBridge
    import StorageCore
    import XCTest

    @testable import ModelAdapters

    /// MLX 0.31.4's single-token `.mxfp8` products, `fp_qmv_fast_impl` and
    /// `fp_qmv_impl` of `fp_quantized.h` at bits 8 and group 32, line for line
    /// but for the batch arguments a single token does not use, so their GPU
    /// time can be read from a command buffer of our own: MLX reports no time
    /// a kernel. `qmv` in MLX's `quantized.cpp` runs the fast form when the
    /// rows are a multiple of 8 and the columns of 512, the general form
    /// otherwise, both in threadgroups of 32 x 2 over 8 rows.
    /// `testTheMLXPortWritesMLXsBits` and the arm hold that it writes the bits
    /// `DeepSeekV41FP8Linear.projectPreRounded` writes.
    enum MLXMXFP8Port {
        static func usesFastForm(rows: Int, columns: Int) -> Bool {
            rows % 8 == 0 && columns % 512 == 0
        }

        static func functionName(
            rows: Int, columns: Int, input: DeepSeekV41NativeBlockFP8.Element,
            output: DeepSeekV41NativeBlockFP8.Element
        ) -> String {
            (usesFastForm(rows: rows, columns: columns) ? "mlxp_qmv_fast_" : "mlxp_qmv_")
                + input.code + output.code
        }

        static func encode(
            _ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState,
            rows: Int, columns: Int, packed: MTLBuffer, expandedScales: MTLBuffer,
            input: MTLBuffer, output: MTLBuffer
        ) {
            precondition(rows >= 8, "the port carries MLX's form for 8 rows or more")
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(packed, offset: 0, index: 0)
            encoder.setBuffer(expandedScales, offset: 0, index: 1)
            encoder.setBuffer(input, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            var k = Int32(columns)
            var n = Int32(rows)
            encoder.setBytes(&k, length: 4, index: 4)
            encoder.setBytes(&n, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: (rows + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
        }

        static let source = """
            #include <metal_stdlib>
            #include <metal_simdgroup>
            using namespace metal;

            // fp8.h: fp8_e4m3::operator float16_t(), then float.
            inline float mlxp_e4m3(uint8_t bits) {
                uint16_t v = (bits & 127) << 7;
                half converted = as_type<half>(v);
                converted *= 256.0;
                auto sign = bits & 128;
                return static_cast<float>(sign ? -converted : converted);
            }

            // fp8.h: fp8_e8m0::operator float().
            inline float mlxp_e8m0(uint8_t bits) {
                uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
                return as_type<float>(out);
            }

            template <typename T, typename U, int values_per_thread>
            inline void mlxp_load_vector(const device T* x, thread U* x_thread) {
            #pragma unroll
                for (int i = 0; i < values_per_thread; i++) {
                    x_thread[i] = x[i];
                }
            }

            template <typename T, typename U, int values_per_thread>
            inline void mlxp_load_vector_safe(const device T* x, thread U* x_thread, int N) {
                for (int i = 0; i < N; i++) {
                    x_thread[i] = x[i];
                }
                for (int i = N; i < values_per_thread; i++) {
                    x_thread[i] = 0;
                }
            }

            template <typename U, int values_per_thread>
            inline U mlxp_qdot(const device uint8_t* w, const thread U* x_thread, U scale) {
                U accum = 0;
                for (int i = 0; i < values_per_thread; i++) {
                    accum += x_thread[i] * mlxp_e4m3(w[i]);
                }
                return scale * accum;
            }

            template <typename U, int values_per_thread>
            inline U mlxp_qdot_safe(
                const device uint8_t* w, const thread U* x_thread, U scale, int N) {
                U accum = 0;
                for (int i = 0; i < N; i++) {
                    accum += x_thread[i] * mlxp_e4m3(w[i]);
                }
                return scale * accum;
            }

            template <typename T, typename TY>
            [[kernel]] void mlxp_qmv_fast(
                const device uint32_t* w [[buffer(0)]],
                const device uint8_t* scales [[buffer(1)]],
                const device T* x [[buffer(2)]],
                device TY* y [[buffer(3)]],
                const constant int& in_vec_size [[buffer(4)]],
                const constant int& out_vec_size [[buffer(5)]],
                uint3 tid [[threadgroup_position_in_grid]],
                uint simd_gid [[simdgroup_index_in_threadgroup]],
                uint simd_lid [[thread_index_in_simdgroup]]) {
                constexpr int packs_per_thread = 2;
                constexpr int num_simdgroups = 2;
                constexpr int results_per_simdgroup = 4;
                constexpr int pack_factor = 4;
                constexpr int bytes_per_pack = 4;
                constexpr int values_per_thread = pack_factor * packs_per_thread;
                constexpr int block_size = values_per_thread * 32;
                constexpr int scale_step_per_thread = 32 / values_per_thread;

                const device uint8_t* ws = (const device uint8_t*)w;

                typedef float U;
                thread U x_thread[values_per_thread];
                thread U result[results_per_simdgroup] = {0};

                const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
                const int in_vec_size_g = in_vec_size / 32;
                const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
                    simd_gid * results_per_simdgroup;

                ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
                scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
                x += tid.x * in_vec_size + simd_lid * values_per_thread;
                y += tid.x * out_vec_size + out_row;

                for (int k = 0; k < in_vec_size; k += block_size) {
                    mlxp_load_vector<T, U, values_per_thread>(x, x_thread);

                    for (int row = 0; row < results_per_simdgroup; row++) {
                        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
                        const device auto* sl = scales + row * in_vec_size_g;

                        U s = mlxp_e8m0(sl[0]);
                        result[row] += mlxp_qdot<U, values_per_thread>(wl, x_thread, s);
                    }

                    ws += block_size * bytes_per_pack / pack_factor;
                    scales += block_size / 32;
                    x += block_size;
                }

                for (int row = 0; row < results_per_simdgroup; row++) {
                    result[row] = simd_sum(result[row]);
                    if (simd_lid == 0) {
                        y[row] = static_cast<TY>(result[row]);
                    }
                }
            }

            // The general form for out_vec_size >= 8.
            template <typename T, typename TY>
            [[kernel]] void mlxp_qmv(
                const device uint32_t* w [[buffer(0)]],
                const device uint8_t* scales [[buffer(1)]],
                const device T* x [[buffer(2)]],
                device TY* y [[buffer(3)]],
                const constant int& in_vec_size [[buffer(4)]],
                const constant int& out_vec_size [[buffer(5)]],
                uint3 tid [[threadgroup_position_in_grid]],
                uint simd_gid [[simdgroup_index_in_threadgroup]],
                uint simd_lid [[thread_index_in_simdgroup]]) {
                constexpr int num_simdgroups = 2;
                constexpr int results_per_simdgroup = 4;
                constexpr int packs_per_thread = 1;
                constexpr int pack_factor = 4;
                constexpr int bytes_per_pack = 4;

                constexpr int values_per_thread = pack_factor * packs_per_thread;
                constexpr int block_size = values_per_thread * 32;
                constexpr int scale_step_per_thread = 32 / values_per_thread;

                const device uint8_t* ws = (const device uint8_t*)w;

                typedef float U;

                thread U x_thread[values_per_thread];
                thread U result[results_per_simdgroup] = {0};

                const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
                const int in_vec_size_g = in_vec_size / 32;
                const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
                    simd_gid * results_per_simdgroup;
                const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

                if (out_row >= out_vec_size) {
                    return;
                }

                ws += used_out_row * in_vec_size_w +
                    simd_lid * packs_per_thread * bytes_per_pack;
                scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
                x += tid.x * in_vec_size + simd_lid * values_per_thread;
                y += tid.x * out_vec_size + used_out_row;

                int k = 0;
                for (; k < in_vec_size - block_size; k += block_size) {
                    mlxp_load_vector<T, U, values_per_thread>(x, x_thread);

                    for (int row = 0; row < results_per_simdgroup; row++) {
                        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
                        const device auto* sl = scales + row * in_vec_size_g;

                        U s = mlxp_e8m0(sl[0]);
                        result[row] += mlxp_qdot<U, values_per_thread>(wl, x_thread, s);
                    }

                    ws += block_size * bytes_per_pack / pack_factor;
                    scales += block_size / 32;
                    x += block_size;
                }
                const int remaining = clamp(
                    static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
                    0,
                    values_per_thread);
                if (remaining > 0) {
                    mlxp_load_vector_safe<T, U, values_per_thread>(x, x_thread, remaining);

                    for (int row = 0; row < results_per_simdgroup; row++) {
                        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
                        const device auto* sl = scales + row * in_vec_size_g;

                        U s = mlxp_e8m0(sl[0]);
                        result[row] +=
                            mlxp_qdot_safe<U, values_per_thread>(wl, x_thread, s, remaining);
                    }
                }
                for (int row = 0; row < results_per_simdgroup; row++) {
                    result[row] = simd_sum(result[row]);
                    if (simd_lid == 0) {
                        y[row] = static_cast<TY>(result[row]);
                    }
                }
            }

            template [[host_name("mlxp_qmv_fast_bb")]] [[kernel]] decltype(mlxp_qmv_fast<bfloat, bfloat>) mlxp_qmv_fast<bfloat, bfloat>;
            template [[host_name("mlxp_qmv_fast_bf")]] [[kernel]] decltype(mlxp_qmv_fast<bfloat, float>) mlxp_qmv_fast<bfloat, float>;
            template [[host_name("mlxp_qmv_fast_ff")]] [[kernel]] decltype(mlxp_qmv_fast<float, float>) mlxp_qmv_fast<float, float>;
            template [[host_name("mlxp_qmv_bb")]] [[kernel]] decltype(mlxp_qmv<bfloat, bfloat>) mlxp_qmv<bfloat, bfloat>;
            template [[host_name("mlxp_qmv_bf")]] [[kernel]] decltype(mlxp_qmv<bfloat, float>) mlxp_qmv<bfloat, float>;
            template [[host_name("mlxp_qmv_ff")]] [[kernel]] decltype(mlxp_qmv<float, float>) mlxp_qmv<float, float>;
            """
    }

    /// The native Block-FP8 matvec against MLX's `.mxfp8` product on the M1
    /// Max, at the real shapes, on one block's real weights from the
    /// published container: the four checks' operator forms against float64,
    /// and the GPU time of every projection a decode pass runs, native and MLX,
    /// summed over a pass.
    ///
    /// Armed by `MINIRUN_V41_SESSION_ARM=block-fp8-matvec` through
    /// `Tools/v41_flash/run_stated_arm.sh` (the stated-arm workflow's `extra_env`),
    /// which names the container (`MINIRUN_V41_PRODUCT_ARTIFACT`) and the
    /// output directory (`MINIRUN_V41_PRODUCT_OUT`). It reads one block's
    /// dense tensors (`MINIRUN_V41_FP8_MATVEC_BLOCK`, default 14, which has
    /// every kind: the indexer and Engram) and nothing of the experts.
    ///
    /// ## What is timed
    ///
    /// - **native**: the kernel in a forms table, each form in each scale
    ///   layout; the product's own choice (``DeepSeekV41NativeBlockFP8/variant(rows:columns:)``)
    ///   is the metric's native figure.
    /// - **MLX kernel**: ``MLXMXFP8Port``, MLX's kernel and geometry in our
    ///   command buffer, the metric's MLX figure, since it writes MLX's bits.
    /// - **MLX eval**: `projectPreRounded` evaluated by MLX itself, wall
    ///   time, as a cross-check of what the product runs.
    ///
    /// A dispatch's time is `(t(21) - t(1)) / 20` for command buffers of 21
    /// and 1 dispatches in one serial encoder, the median of `trials`. The
    /// weights rotate through copies of at least 160 MB in all, so a
    /// projection does not find itself in the 48 MB system cache as it would
    /// not in a pass. Every command buffer of an arm is committed before the
    /// first is waited on, so the GPU is fed without host gaps. Two rounds,
    /// the second in the reverse order of arms.
    final class DeepSeekV41BlockFP8MatvecArmTests: XCTestCase {
        typealias Matvec = DeepSeekV41NativeBlockFP8
        typealias Element = DeepSeekV41NativeBlockFP8.Element
        typealias Variant = DeepSeekV41NativeBlockFP8.Variant

        // MARK: - The port is MLX's kernel

        func testTheMLXPortWritesMLXsBits() throws {
            let cache = FileManager.default.temporaryDirectory
                .appendingPathComponent("v41-fp8mv-port-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: cache) }
            let runtime = try XCTUnwrap(
                Matvec.makeRuntime(source: MLXMXFP8Port.source, pipelineCacheDirectory: cache))
            for (rows, columns) in [(64, 1024), (64, 1280), (96, 2304), (32, 512)] {
                let matrix = Matrix.random(rows: rows, columns: columns, seed: UInt64(rows + columns))
                let weights = try matrix.mlxWeights()
                for element in [Element.bfloat16, .float32] {
                    let input = try Self.roundedInput(
                        Self.pseudoGaussian(columns, seed: UInt64(columns)), element: element)
                    let mlx = try Self.mlxProduct(input, element: element, weights: weights)
                    let port = try Self.portProduct(
                        runtime: runtime, matrix: matrix, input: input, element: element,
                        output: element)
                    XCTAssertEqual(
                        port.map(\.bitPattern), mlx.map(\.bitPattern),
                        "\(rows)x\(columns) \(element)")
                }
            }
        }

        // MARK: - The arm

        func testNativeAgainstMLXAtRealShapesOnRealWeights() throws {
            let environment = ProcessInfo.processInfo.environment
            guard environment["MINIRUN_V41_SESSION_ARM"] == "block-fp8-matvec" else {
                throw XCTSkip(
                    "set MINIRUN_V41_SESSION_ARM=block-fp8-matvec (run_stated_arm.sh) to run the arm")
            }
            let root = URL(
                fileURLWithPath: try XCTUnwrap(environment["MINIRUN_V41_PRODUCT_ARTIFACT"]),
                isDirectory: true)
            let out = URL(
                fileURLWithPath: try XCTUnwrap(environment["MINIRUN_V41_PRODUCT_OUT"]),
                isDirectory: true)
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            let block = Int(environment["MINIRUN_V41_FP8_MATVEC_BLOCK"] ?? "") ?? 14
            let trials = Int(environment["MINIRUN_V41_FP8_MATVEC_TRIALS"] ?? "") ?? 9
            let variants = try environment["MINIRUN_V41_FP8_MATVEC_VARIANTS"].map(Self.parse)
                ?? Self.explorationVariants
            let samples = Int(environment["MINIRUN_V41_FP8_MATVEC_INPUTS"] ?? "") ?? 8

            var log = [String]()
            func say(_ line: String) {
                print("[v41-fp8mv] \(line)")
                fflush(stdout)
                log.append(line)
            }
            say(
                "machine \(Sysctl.string("hw.model") ?? "?"), "
                    + "\(ProcessInfo.processInfo.physicalMemory / (1 << 30)) GiB, macOS "
                    + "\(ProcessInfo.processInfo.operatingSystemVersionString), load "
                    + "\(Self.loadAverage()); block \(block), trials \(trials), "
                    + "inputs \(samples), forms \(variants.map(\.description).joined(separator: ","))")

            // One block's dense tensors, then the artifact is let go.
            let config = try DeepSeekV41Config(containerRoot: root)
            let loaded = try Self.loadBlock(root: root, config: config, block: block)
            say(
                "read block \(block): \(loaded.matrices.count) Block-FP8 matrices, "
                    + "\(loaded.matrices.values.reduce(0) { $0 + $1.packed.count }) B; "
                    + "footprint \(Self.footprintBytes()) B")

            let sampler: Qwen4PerfStateSampler? =
                environment["MINIRUN_V41_PERF_STATES"] == "1"
                ? Qwen4PerfStateSampler(output: out.appendingPathComponent("perf")) : nil
            sampler?.begin("setup")

            let cache = FileManager.default.temporaryDirectory
                .appendingPathComponent("v41-fp8mv-arm-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: cache) }
            let compileStarted = MonotonicClock.now()
            let runtime = try XCTUnwrap(
                Matvec.makeRuntime(
                    label: "minirun.v41-fp8mv-arm",
                    source: Matvec.source(variants: Matvec.defaultVariants + variants)
                        + "\n" + MLXMXFP8Port.source,
                    pipelineCacheDirectory: cache))
            let matvec = Matvec(runtime: runtime)
            say("library compiled in \(String(format: "%.2f", MonotonicClock.seconds(since: compileStarted))) s")

            var report: [String: Any] = [
                "block": block, "trials": trials, "inputs": samples,
                "forms": variants.map(\.description),
                "machine": Sysctl.string("hw.model") ?? "?",
                "os": ProcessInfo.processInfo.operatingSystemVersionString,
            ]

            // The inputs: real embedding rows for the hidden-width products and
            // the chains, normalised as a block's input is; pseudo-Gaussian
            // vectors with a few large values for the other widths. All through
            // the product's own block-32 E4M3 round trip.
            let hiddenInputs = try loaded.embeddings.prefix(samples).map {
                try Self.roundedInput(Self.rmsNormalized($0), element: .bfloat16)
            }
            func inputs(for projection: DeepSeekV41BlockFP8Projection) throws -> [[Float]] {
                let shape = projection.shape(config)
                if shape.columns == config.hiddenSize { return hiddenInputs }
                return try (0..<samples).map {
                    try Self.roundedInput(
                        Self.pseudoGaussian(shape.columns, seed: UInt64(shape.columns * 131 + $0)),
                        element: projection.element)
                }
            }

            // Checks 1 to 3, operator by operator.
            var checks: [String: Any] = [:]
            for projection in DeepSeekV41BlockFP8Projection.allCases {
                let matrix = try XCTUnwrap(loaded.matrices[projection])
                let result = try Self.check(
                    projection: projection, matrix: matrix, inputs: try inputs(for: projection),
                    matvec: matvec, variants: variants)
                checks[projection.rawValue] = result.record
                say(result.line)
                XCTAssertTrue(result.portMatchesMLX, "\(projection.rawValue): the port left MLX's bits")
                XCTAssertTrue(result.everyFormWithinBound, "\(projection.rawValue): a form's sum is out of bound")
                XCTAssertTrue(
                    result.differencesAreTies,
                    "\(projection.rawValue): a difference from MLX is not the order of the float32 sum")
            }
            report["checks"] = checks

            // Checks 3 and 4 over chains of the dense front.
            let chains = try Self.chains(
                loaded: loaded, config: config, inputs: hiddenInputs, matvec: matvec)
            report["chains"] = chains.record
            for line in chains.lines { say(line) }

            // The GPU time. A pass's sum: each projection's time head to head
            // times its count; with the pairs, `wq_a` and `wkv`, and the
            // shared `w1` and `w3`, as one paired dispatch each.
            var timing: [String: Any] = [:]
            var passSums: [String: [Double]] = [:]
            let pairs: [(DeepSeekV41BlockFP8Projection, DeepSeekV41BlockFP8Projection)] = [
                (.queryDown, .keyValue), (.sharedGate, .sharedUp),
            ]
            for round in 0..<2 {
                var native: [DeepSeekV41BlockFP8Projection: [String: Double]] = [:]
                for projection in DeepSeekV41BlockFP8Projection.allCases {
                    let matrix = try XCTUnwrap(loaded.matrices[projection])
                    let input = try inputs(for: projection)[0]
                    let runs = try Self.time(
                        projection: projection, matrix: matrix, input: input, round: round,
                        trials: trials, variants: variants, matvec: matvec, sampler: sampler)
                    var entry = timing[projection.rawValue] as? [String: Any] ?? [:]
                    entry["round \(round)"] = runs.record
                    timing[projection.rawValue] = entry
                    say(runs.line)
                    native[projection] = runs.metricArms
                    let count = Double(try projection.runsPerDecodePass(config))
                    for (arm, seconds) in runs.metricArms {
                        passSums[arm, default: [0, 0]][round] += count * seconds
                    }
                }
                var paired = ["native-paired": 0.0, "native-paired-compact": 0.0]
                var pairedOut: Set<DeepSeekV41BlockFP8Projection> = []
                for (first, second) in pairs {
                    let runs = try Self.timePair(
                        first, second, matrices: loaded.matrices, input: hiddenInputs[0],
                        round: round, trials: trials, matvec: matvec, sampler: sampler)
                    let label = "\(first.rawValue)+\(second.rawValue)"
                    var entry = timing[label] as? [String: Any] ?? [:]
                    entry["round \(round)"] = runs.record
                    timing[label] = entry
                    say(runs.line)
                    let count = Double(try first.runsPerDecodePass(config))
                    paired["native-paired"]! += count * runs.metricArms["native-pair"]!
                    paired["native-paired-compact"]! += count * runs.metricArms["native-pair-compact"]!
                    pairedOut.formUnion([first, second])
                }
                for projection in DeepSeekV41BlockFP8Projection.allCases
                where !pairedOut.contains(projection) {
                    let count = Double(try projection.runsPerDecodePass(config))
                    paired["native-paired"]! += count * native[projection]!["native"]!
                    paired["native-paired-compact"]! += count * native[projection]!["native-compact"]!
                }
                for (arm, seconds) in paired { passSums[arm, default: [0, 0]][round] = seconds }
            }
            report["timing"] = timing
            report["passSums"] = passSums
            for (arm, sums) in passSums.sorted(by: { $0.key < $1.key }) {
                say(
                    "pass sum \(arm): "
                        + sums.map { String(format: "%.3f ms", $0 * 1e3) }.joined(separator: ", "))
            }

            if let sampler {
                let lines = sampler.finish()
                try lines.joined(separator: "\n").write(
                    to: out.appendingPathComponent("perf-lines.txt"), atomically: true,
                    encoding: .utf8)
                report["clock"] = Self.clockSummary(sampler.closed)
                for line in Self.clockLines(sampler.closed) { say(line) }
            }
            report["log"] = log
            let data = try JSONSerialization.data(
                withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: out.appendingPathComponent("fp8-matvec.json"))
            say("written \(out.appendingPathComponent("fp8-matvec.json").path)")
        }

        // MARK: - Forms explored

        static let explorationVariants: [Variant] = [
            "r4s2k1v16", "r2s2k1v16", "r8s2k1v16", "r1s8k1v16", "r4s4k1v16", "r4s1k1v16",
            "r2s4k1v16", "r4s2k1v8", "r4s2k1v32", "r4s2k2v16", "r4s2k4v16", "r4s1k4v16",
            "r2s2k4v16", "r8s1k4v16", "r4s1k8v16", "r2s1k8v16", "r4s1k2v16", "r2s2k2v16",
            "r8s1k2v16", "r4s2k2v8", "r4s1k8v8",
        ].map { try! parseOne($0) }

        static func parse(_ text: String) throws -> [Variant] {
            try text.split(separator: ",").map { try parseOne(String($0)) }
        }

        static func parseOne(_ text: String) throws -> Variant {
            var numbers: [Character: Int] = [:]
            var key: Character?
            var digits = ""
            for character in text + "_" {
                if character.isNumber {
                    digits.append(character)
                } else {
                    if let key, let value = Int(digits) { numbers[key] = value }
                    key = character
                    digits = ""
                }
            }
            guard let r = numbers["r"], let s = numbers["s"], let k = numbers["k"],
                let v = numbers["v"]
            else { throw V41ProductGateConfigurationError.invalid("MINIRUN_V41_FP8_MATVEC_VARIANTS", text) }
            return Variant(rowsPerSimdgroup: r, simdgroupRows: s, kSlices: k, valuesPerLane: v)
        }

        // MARK: - The block's tensors

        struct Matrix {
            let rows: Int
            let columns: Int
            let packed: [UInt8]
            let expanded: [UInt8]

            var compact: [UInt8] {
                let groups = columns / 32
                var out = [UInt8](repeating: 0, count: (rows / 32) * groups)
                for blockRow in 0..<(rows / 32) {
                    for group in 0..<groups {
                        out[blockRow * groups + group] = expanded[blockRow * 32 * groups + group]
                    }
                }
                return out
            }

            func mlxWeights() throws -> BlockFP8Weights {
                let compact = self.compact
                return try packed.withUnsafeBytes { packedBytes in
                    try compact.withUnsafeBytes { scaleBytes in
                        try BlockFP8Weights(
                            packedBytes: packedBytes, compactScaleBytes: scaleBytes,
                            outFeatures: rows, inFeatures: columns, scaleBlockRows: 32,
                            scaleBlockColumns: 32)
                    }
                }
            }

            /// Another MLX operand of the same bytes, for the rotation: the
            /// bytes are copied into page-aligned memory MLX adopts, and not
            /// scanned again, since ``mlxWeights()`` scanned these same bytes.
            func mlxWeightsCopy() throws -> BlockFP8Weights {
                let page = 16_384
                let length = (packed.count + page - 1) / page * page
                var memory: UnsafeMutableRawPointer?
                guard posix_memalign(&memory, page, length) == 0, let memory else {
                    throw NativeMetalRuntimeError.allocation("an MLX copy", length)
                }
                packed.withUnsafeBytes { memory.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                let compact = self.compact
                do {
                    return try compact.withUnsafeBytes { scaleBytes in
                        try BlockFP8Weights.adopting(
                            packedPointer: memory, packedByteCount: packed.count,
                            compactScaleBytes: scaleBytes, outFeatures: rows, inFeatures: columns,
                            scaleBlockRows: 32, scaleBlockColumns: 32,
                            packedFiniteness: .establishedForTheseBytes,
                            finalizer: { free(memory) })
                    }
                } catch {
                    free(memory)
                    throw error
                }
            }

            init(rows: Int, columns: Int, packed: [UInt8], expanded: [UInt8]) {
                self.rows = rows
                self.columns = columns
                self.packed = packed
                self.expanded = expanded
            }

            init(_ weights: BlockFP8Weights) {
                rows = weights.outFeatures
                columns = weights.inFeatures
                packed = [UInt8](weights.packed.asData(access: .copy).data)
                expanded = [UInt8](weights.expandedScales.asData(access: .copy).data)
            }

            static func random(rows: Int, columns: Int, seed: UInt64) -> Matrix {
                var generator = SplitMix(seed)
                let packed = (0..<(rows * columns)).map { _ -> UInt8 in
                    let code = UInt8(truncatingIfNeeded: generator.next())
                    return code & 0x7F == 0x7F ? code & 0xFE : code
                }
                let groups = columns / 32
                let compact = (0..<((rows / 32) * groups)).map { _ in
                    UInt8(113 + Int(generator.next() % 10))
                }
                var expanded = [UInt8](repeating: 0, count: rows * groups)
                for row in 0..<rows {
                    for group in 0..<groups {
                        expanded[row * groups + group] = compact[(row / 32) * groups + group]
                    }
                }
                return Matrix(rows: rows, columns: columns, packed: packed, expanded: expanded)
            }

            /// The float64 product and the sum of the terms' magnitudes a row.
            func reference(_ input: [Float]) -> (values: [Double], magnitudes: [Double]) {
                let groups = columns / 32
                var e4m3 = [Double](repeating: 0, count: 256)
                for code in 0..<256 { e4m3[code] = DeepSeekV41BlockFP8MatvecArmTests.e4m3(UInt8(code)) }
                let x = input.map(Double.init)
                var values = [Double](repeating: 0, count: rows)
                var magnitudes = [Double](repeating: 0, count: rows)
                packed.withUnsafeBufferPointer { w in
                    for row in 0..<rows {
                        var total = 0.0
                        var magnitude = 0.0
                        let base = row * columns
                        for group in 0..<groups {
                            let scale = DeepSeekV41BlockFP8MatvecArmTests.e8m0(
                                expanded[row * groups + group])
                            var partial = 0.0
                            var partialMagnitude = 0.0
                            for column in (group * 32)..<(group * 32 + 32) {
                                let term = x[column] * e4m3[Int(w[base + column])]
                                partial += term
                                partialMagnitude += abs(term)
                            }
                            total += partial * scale
                            magnitude += partialMagnitude * scale
                        }
                        values[row] = total
                        magnitudes[row] = magnitude
                    }
                }
                return (values, magnitudes)
            }
        }

        struct Loaded {
            var matrices: [DeepSeekV41BlockFP8Projection: Matrix]
            let queryNorm: MLXArray
            let embeddings: [[Float]]
        }

        static func loadBlock(root: URL, config: DeepSeekV41Config, block: Int) throws -> Loaded {
            let access = ModelFileAccess { reference in
                let path = root.appendingPathComponent(reference).path
                let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
                guard descriptor >= 0 else {
                    throw StorageCoreError.posix(operation: "open", path: path, code: errno)
                }
                return descriptor
            }
            let artifact = try DeepSeekV41ModelArtifact(
                config: config,
                indexData: try Data(contentsOf: root.appendingPathComponent("index.json")),
                fileAccess: access, expertPoolSlots: 2, expertQueueDepth: 1,
                verifiesTileDigests: false, headWindowRows: 4_096, diagnostics: .off,
                loadManifest: { unitID in
                    try Data(
                        contentsOf: root.appendingPathComponent(unitID)
                            .appendingPathComponent("manifest.json"))
                })
            defer { artifact.release() }
            var matrices: [DeepSeekV41BlockFP8Projection: Matrix] = [:]
            var queryNorm: MLXArray?
            try artifact.withBlock(block) { weights in
                let attention = weights.attention
                matrices[.queryDown] = Matrix(attention.queryDown)
                matrices[.keyValue] = Matrix(attention.keyValue)
                matrices[.queryUp] = Matrix(attention.queryUp)
                matrices[.outputUp] = Matrix(attention.outputUp)
                if let indexer = attention.indexerQueryUp { matrices[.indexerQueryUp] = Matrix(indexer) }
                matrices[.sharedGate] = Matrix(weights.sharedGate)
                matrices[.sharedUp] = Matrix(weights.sharedUp)
                matrices[.sharedDown] = Matrix(weights.sharedDown)
                if let engram = weights.engram { matrices[.engramKeyValue] = Matrix(engram.keyValue) }
                let norm = MLXArray(attention.queryNorm.asType(.float32).asArray(Float.self))
                    .asType(attention.queryNorm.dtype)
                eval(norm)
                queryNorm = norm
            }
            for projection in DeepSeekV41BlockFP8Projection.allCases {
                let shape = projection.shape(config)
                guard let matrix = matrices[projection] else {
                    throw V41ProductGateConfigurationError.invalid(
                        "MINIRUN_V41_FP8_MATVEC_BLOCK", "block \(block) has no \(projection.rawValue)")
                }
                guard matrix.rows == shape.rows, matrix.columns == shape.columns else {
                    throw V41ProductGateConfigurationError.invalid(
                        projection.rawValue, "\(matrix.rows)x\(matrix.columns) against \(shape)")
                }
            }
            let ids = Array(DeepSeekV41StandingReference.release1017.tokenIDs)
            let rows = try artifact.embeddingRows(ids).asType(.float32)
            let width = config.hiddenSize
            let flat = rows.asArray(Float.self)
            let embeddings = (0..<ids.count).map { Array(flat[($0 * width)..<(($0 + 1) * width)]) }
            return Loaded(
                matrices: matrices, queryNorm: try XCTUnwrap(queryNorm), embeddings: embeddings)
        }

        // MARK: - Checks

        struct CheckResult {
            let record: [String: Any]
            let line: String
            let portMatchesMLX: Bool
            let everyFormWithinBound: Bool
            let differencesAreTies: Bool
        }

        static func check(
            projection: DeepSeekV41BlockFP8Projection, matrix: Matrix, inputs: [[Float]],
            matvec: Matvec, variants: [Variant]
        ) throws -> CheckResult {
            let element = projection.element
            let rows = matrix.rows
            let columns = matrix.columns
            let weights = try matrix.mlxWeights()
            let chosen = Matvec.variant(rows: rows, columns: columns)
            let gamma = Double(columns) * 0x1p-24

            var portMatches = true
            var withinBound = true
            var ties = true
            var nativeF32: [Double] = [], mlxF32: [Double] = []
            var nativeOut: [Double] = [], mlxOut: [Double] = []
            var nativeMax: [Double] = [], mlxMax: [Double] = []
            var nativeBlock: [Double] = [], mlxBlock: [Double] = []
            var differing = 0, mostSteps = 0
            var widestTie = 0.0, widestSumError = 0.0
            var nativeRoundings: [Double] = [], mlxRoundings: [Double] = []
            var nativeRoundingsRMS: [Double] = [], mlxRoundingsRMS: [Double] = []
            var total = 0

            for (index, input) in inputs.enumerated() {
                let reference = matrix.reference(input)
                let mlx = try mlxProduct(input, element: element, weights: weights)
                let port = try portProduct(
                    runtime: matvec.runtime, matrix: matrix, input: input, element: element,
                    output: element)
                if port.map(\.bitPattern) != mlx.map(\.bitPattern) { portMatches = false }
                let portSum = try portProduct(
                    runtime: matvec.runtime, matrix: matrix, input: input, element: element,
                    output: .float32)
                let sum = try matvec.product(
                    packed: matrix.packed, scales: matrix.expanded, scaleLayout: .expanded,
                    rows: rows, columns: columns, input: input, inputElement: element,
                    outputElement: .float32, variant: chosen)
                let out = element == .float32 ? sum : try matvec.product(
                    packed: matrix.packed, scales: matrix.expanded, scaleLayout: .expanded,
                    rows: rows, columns: columns, input: input, inputElement: element,
                    outputElement: element, variant: chosen)

                // Every explored form's float32 sum within the bound, on the
                // first input.
                if index == 0 {
                    for variant in variants {
                        for layout in [Matvec.ScaleLayout.expanded, .compact] {
                            let other = try matvec.product(
                                packed: matrix.packed,
                                scales: layout == .expanded ? matrix.expanded : matrix.compact,
                                scaleLayout: layout, rows: rows, columns: columns, input: input,
                                inputElement: element, outputElement: .float32, variant: variant)
                            for row in 0..<rows
                            where abs(Double(other[row]) - reference.values[row])
                                > gamma * reference.magnitudes[row] + 1e-30
                            {
                                withinBound = false
                            }
                        }
                    }
                }

                let rms = sqrt(reference.values.reduce(0) { $0 + $1 * $1 } / Double(rows))
                nativeF32.append(relativeRMS(sum, reference.values, rms))
                mlxF32.append(relativeRMS(portSum, reference.values, rms))
                nativeOut.append(relativeRMS(out, reference.values, rms))
                mlxOut.append(relativeRMS(mlx, reference.values, rms))
                nativeMax.append(maxError(out, reference.values) / rms)
                mlxMax.append(maxError(mlx, reference.values) / rms)
                nativeBlock.append(blockConcentration(out, reference.values))
                mlxBlock.append(blockConcentration(mlx, reference.values))
                // The float32 sums' errors element by element, in float32
                // roundings of the terms' magnitudes: what any order of the
                // sum makes of the same terms.
                func roundings(_ got: [Float]) -> (worst: Double, rms: Double) {
                    var worst = 0.0, total = 0.0
                    for row in 0..<rows {
                        let error = abs(Double(got[row]) - reference.values[row])
                            / (0x1p-24 * reference.magnitudes[row] + 1e-30)
                        worst = max(worst, error)
                        total += error * error
                    }
                    return (worst, sqrt(total / Double(rows)))
                }
                let nativeError = roundings(sum)
                let mlxError = roundings(portSum)
                nativeRoundings.append(nativeError.worst)
                mlxRoundings.append(mlxError.worst)
                nativeRoundingsRMS.append(nativeError.rms)
                mlxRoundingsRMS.append(mlxError.rms)
                for row in 0..<rows where sum[row].isFinite == false || out[row].isFinite == false {
                    withinBound = false
                }
                total += rows
                // Where the outputs differ, the difference is the order of
                // the float32 additions when each output is its own float32
                // sum rounded and both sums are within the bound any order
                // of the sum meets. One bfloat16 step apart, float64 lies near
                // the midpoint the two straddle; several steps apart, the row
                // cancels, so a float32 rounding of its terms spans several
                // of its own steps.
                for row in 0..<rows where out[row].bitPattern != mlx[row].bitPattern {
                    differing += 1
                    let bound = gamma * reference.magnitudes[row] + 1e-30
                    let rounding = 0x1p-24 * reference.magnitudes[row] + 1e-30
                    let sumErrors = max(
                        abs(Double(sum[row]) - reference.values[row]),
                        abs(Double(portSum[row]) - reference.values[row]))
                    widestSumError = max(widestSumError, sumErrors / rounding)
                    let roundedOwnSums: Bool
                    let steps: Int
                    if element == .bfloat16 {
                        roundedOwnSums =
                            Matvec.bfloat16Bits(sum[row]) == UInt16(out[row].bitPattern >> 16)
                            && Matvec.bfloat16Bits(portSum[row]) == UInt16(mlx[row].bitPattern >> 16)
                        steps = Int(out[row].bitPattern >> 16) - Int(mlx[row].bitPattern >> 16)
                        if abs(steps) == 1 {
                            let midpoint = (Double(out[row]) + Double(mlx[row])) / 2
                            widestTie = max(
                                widestTie, abs(reference.values[row] - midpoint) / rounding)
                        }
                    } else {
                        roundedOwnSums = true
                        steps = Int(out[row].bitPattern) - Int(mlx[row].bitPattern)
                    }
                    mostSteps = max(mostSteps, abs(steps))
                    if !roundedOwnSums || sumErrors > bound { ties = false }
                }
            }
            func median(_ values: [Double]) -> Double { DeepSeekV41BlockFP8MatvecArmTests.median(values) }
            func worst(_ values: [Double]) -> Double { values.max() ?? .nan }
            let record: [String: Any] = [
                "rows": rows, "columns": columns, "element": "\(element)",
                "form": chosen.description, "inputs": inputs.count,
                "portMatchesMLX": portMatches, "everyFormWithinBound": withinBound,
                "check1": [
                    "nativeFloat32RelRMS": nativeF32, "mlxFloat32RelRMS": mlxF32,
                    "nativeOutputRelRMS": nativeOut, "mlxOutputRelRMS": mlxOut,
                ],
                "check2": [
                    "nativeMaxErrorOverRMS": nativeMax, "mlxMaxErrorOverRMS": mlxMax,
                    "nativeWorstBlockOverAll": nativeBlock, "mlxWorstBlockOverAll": mlxBlock,
                    "nativeSumWorstRoundings": nativeRoundings, "mlxSumWorstRoundings": mlxRoundings,
                    "nativeSumRMSRoundings": nativeRoundingsRMS, "mlxSumRMSRoundings": mlxRoundingsRMS,
                ],
                "check3": [
                    "elements": total, "differFromMLX": differing, "mostSteps": mostSteps,
                    "widestOneStepMarginRoundings": widestTie,
                    "widestSumErrorRoundings": widestSumError, "allOrderOfSum": ties,
                ],
            ]
            let line = String(
                format: "%@ %dx%d %@: check 1 float32 %.2e (MLX %.2e) against output %.2e (MLX %.2e); "
                    + "check 2 max/rms %.2e (MLX %.2e), worst 32-row block/all %.2f (MLX %.2f), "
                    + "float32 sum error in roundings of the terms' magnitudes worst %.2f (MLX %.2f), "
                    + "RMS %.3f (MLX %.3f); "
                    + "check 3 %d of %d differ from MLX, most %d %@ apart, one-step margin at most "
                    + "%.3f roundings, the sums' errors there at most %.3f roundings, order of the sum %@; "
                    + "port = MLX %@",
                projection.rawValue, rows, columns, chosen.description,
                median(nativeF32), median(mlxF32), median(nativeOut), median(mlxOut),
                worst(nativeMax), worst(mlxMax), worst(nativeBlock), worst(mlxBlock),
                worst(nativeRoundings), worst(mlxRoundings), median(nativeRoundingsRMS),
                median(mlxRoundingsRMS),
                differing, total, mostSteps, element == .bfloat16 ? "bfloat16 steps" : "float32 ulps",
                widestTie, widestSumError, ties ? "yes" : "NO", portMatches ? "yes" : "NO")
            return CheckResult(
                record: record, line: line, portMatchesMLX: portMatches,
                everyFormWithinBound: withinBound, differencesAreTies: ties)
        }

        static func relativeRMS(_ got: [Float], _ want: [Double], _ rms: Double) -> Double {
            var total = 0.0
            for index in got.indices {
                let error = Double(got[index]) - want[index]
                total += error * error
            }
            return sqrt(total / Double(got.count)) / rms
        }

        static func maxError(_ got: [Float], _ want: [Double]) -> Double {
            var worst = 0.0
            for index in got.indices { worst = max(worst, abs(Double(got[index]) - want[index])) }
            return worst
        }

        /// The largest 32-row block's RMS error over the whole output's: near
        /// 1 when the error is spread, large when it sits in one block.
        static func blockConcentration(_ got: [Float], _ want: [Double]) -> Double {
            var all = 0.0
            var worst = 0.0
            for start in stride(from: 0, to: got.count, by: 32) {
                var block = 0.0
                let end = min(got.count, start + 32)
                for index in start..<end {
                    let error = Double(got[index]) - want[index]
                    block += error * error
                }
                all += block
                worst = max(worst, block / Double(end - start))
            }
            let mean = all / Double(got.count)
            return mean > 0 ? sqrt(worst / mean) : 1
        }

        // MARK: - Chains (checks 3 and 4)

        /// The two chains of a block's dense front that run Block-FP8
        /// products into each other, on the block's real weights:
        ///
        /// - query: `wq_a`, `q_norm`, the round trip, then `wq_b` and the
        ///   indexer's `wq_b` on the same rounded latent;
        /// - shared expert: `w1` and `w3`, the clamped SwiGLU and its round
        ///   trip, then `w2`.
        ///
        /// Free-running, native products feed native ones, and where the two
        /// chains part is where the first product differs (check 3).
        /// Teacher-forced, each native product takes MLX's input to that
        /// product, and its error against float64 of that input is set beside
        /// MLX's, stage by stage (check 4's form for an operator).
        static func chains(
            loaded: Loaded, config: DeepSeekV41Config, inputs: [[Float]], matvec: Matvec
        ) throws -> (record: [String: Any], lines: [String]) {
            let m = loaded.matrices
            let weights = try [
                DeepSeekV41BlockFP8Projection.queryDown, .queryUp, .indexerQueryUp, .sharedGate,
                .sharedUp, .sharedDown,
            ].reduce(into: [DeepSeekV41BlockFP8Projection: BlockFP8Weights]()) {
                $0[$1] = try m[$1]!.mlxWeights()
            }
            func mlx(_ x: MLXArray, _ p: DeepSeekV41BlockFP8Projection) throws -> MLXArray {
                try DeepSeekV41FP8Linear.projectPreRounded(x, weights: weights[p]!)
            }
            func native(_ x: MLXArray, _ p: DeepSeekV41BlockFP8Projection) throws -> MLXArray {
                let matrix = m[p]!
                let values = try matvec.product(
                    packed: matrix.packed, scales: matrix.expanded, scaleLayout: .expanded,
                    rows: matrix.rows, columns: matrix.columns,
                    input: x.asType(.float32).asArray(Float.self), inputElement: .bfloat16,
                    outputElement: .bfloat16)
                return MLXArray(values).reshaped([1, matrix.rows]).asType(.bfloat16)
            }
            func round(_ x: MLXArray) throws -> MLXArray {
                try DeepSeekV41FP8Linear.quantizeDequantizeActivation(x, diagnostics: .off)
            }
            func queryLatent(_ down: MLXArray) throws -> MLXArray {
                try round(
                    DeepSeekV41RMSNorm.apply(
                        down, weight: loaded.queryNorm, epsilon: config.rmsNormEpsilon))
            }
            func swiGLU(_ gate: MLXArray, _ up: MLXArray) throws -> MLXArray {
                if let fused = DeepSeekV41MetalKernels.moeSwiGLUFP8Quant32(
                    gate: gate, up: up, routingWeights: nil, swiGLULimit: config.swiGLULimit,
                    outputDType: .bfloat16, quantizeFP8: true)
                {
                    return fused
                }
                // `DeepSeekV41SharedExpert.forward` without the fused kernel.
                var g = gate.asType(.float32)
                var u = up.asType(.float32)
                if config.swiGLULimit > 0 {
                    let limit = MLXArray(config.swiGLULimit)
                    g = minimum(g, limit)
                    u = minimum(maximum(u, MLXArray(-config.swiGLULimit)), limit)
                }
                return try round((K3Activation.silu(g) * u).asType(.bfloat16))
            }
            func values(_ x: MLXArray) -> [Float] { x.asType(.float32).asArray(Float.self) }
            func differ(_ a: MLXArray, _ b: MLXArray) -> Int {
                zip(values(a), values(b)).filter { $0.bitPattern != $1.bitPattern }.count
            }
            /// Native's and MLX's relative RMS error against float64 on MLX's
            /// input to the stage.
            func forced(_ input: MLXArray, _ p: DeepSeekV41BlockFP8Projection) throws
                -> (native: Double, mlx: Double, differ: Int)
            {
                let x = values(input)
                let reference = m[p]!.reference(x).values
                let rms = sqrt(reference.reduce(0) { $0 + $1 * $1 } / Double(reference.count))
                let n = try native(input, p)
                let y = try mlx(input, p)
                return (
                    relativeRMS(values(n), reference, rms), relativeRMS(values(y), reference, rms),
                    differ(n, y)
                )
            }

            var stages: [String: [[String: Any]]] = [:]
            var lines: [String] = []
            for (index, input) in inputs.enumerated() {
                let x = MLXArray(input).reshaped([1, input.count]).asType(.bfloat16)
                // Query chain.
                let downM = try mlx(x, .queryDown)
                let downN = try native(x, .queryDown)
                let latentM = try queryLatent(downM)
                let latentN = try queryLatent(downN)
                let upM = try mlx(latentM, .queryUp)
                let upN = try native(latentN, .queryUp)
                let indexM = try mlx(latentM, .indexerQueryUp)
                let indexN = try native(latentN, .indexerQueryUp)
                let fDown = try forced(x, .queryDown)
                let fUp = try forced(latentM, .queryUp)
                let fIndex = try forced(latentM, .indexerQueryUp)
                // Shared-expert chain.
                let gateM = try mlx(x, .sharedGate)
                let gateN = try native(x, .sharedGate)
                let upMS = try mlx(x, .sharedUp)
                let upNS = try native(x, .sharedUp)
                let hiddenM = try swiGLU(gateM, upMS)
                let hiddenN = try swiGLU(gateN, upNS)
                let outM = try mlx(hiddenM, .sharedDown)
                let outN = try native(hiddenN, .sharedDown)
                let fGate = try forced(x, .sharedGate)
                let fUpS = try forced(x, .sharedUp)
                let fOut = try forced(hiddenM, .sharedDown)

                let query: [String: Any] = [
                    "wq_a differ": differ(downN, downM),
                    "rounded latent differ": differ(latentN, latentM),
                    "wq_b differ": differ(upN, upM),
                    "indexer wq_b differ": differ(indexN, indexM),
                    "forced wq_a native, MLX relRMS": [fDown.native, fDown.mlx],
                    "forced wq_b native, MLX relRMS": [fUp.native, fUp.mlx],
                    "forced indexer wq_b native, MLX relRMS": [fIndex.native, fIndex.mlx],
                    "forced wq_b differ": fUp.differ,
                ]
                let shared: [String: Any] = [
                    "w1 differ": differ(gateN, gateM), "w3 differ": differ(upNS, upMS),
                    "rounded SwiGLU differ": differ(hiddenN, hiddenM),
                    "w2 differ": differ(outN, outM),
                    "forced w1 native, MLX relRMS": [fGate.native, fGate.mlx],
                    "forced w3 native, MLX relRMS": [fUpS.native, fUpS.mlx],
                    "forced w2 native, MLX relRMS": [fOut.native, fOut.mlx],
                    "forced w2 differ": fOut.differ,
                ]
                stages["query", default: []].append(query)
                stages["shared", default: []].append(shared)
                lines.append(
                    String(
                        format: "chain %d query: wq_a %d differ, rounded latent %d, wq_b %d, indexer %d; "
                            + "forced relRMS wq_a %.2e/%.2e wq_b %.2e/%.2e indexer %.2e/%.2e (native/MLX)",
                        index, differ(downN, downM), differ(latentN, latentM), differ(upN, upM),
                        differ(indexN, indexM), fDown.native, fDown.mlx, fUp.native, fUp.mlx,
                        fIndex.native, fIndex.mlx))
                lines.append(
                    String(
                        format: "chain %d shared: w1 %d differ, w3 %d, rounded SwiGLU %d, w2 %d; "
                            + "forced relRMS w1 %.2e/%.2e w3 %.2e/%.2e w2 %.2e/%.2e (native/MLX)",
                        index, differ(gateN, gateM), differ(upNS, upMS), differ(hiddenN, hiddenM),
                        differ(outN, outM), fGate.native, fGate.mlx, fUpS.native, fUpS.mlx,
                        fOut.native, fOut.mlx))
            }
            return (stages, lines)
        }

        // MARK: - Timing

        /// A weight's copies for the rotation as Metal buffers, and an output.
        struct Rotation {
            let matrix: Matrix
            let packed: [MTLBuffer]
            let expanded: [MTLBuffer]
            let compact: [MTLBuffer]
            let output: MTLBuffer

            init(_ matrix: Matrix, copies: Int, device: MTLDevice) throws {
                func buffer(_ array: [UInt8]) throws -> MTLBuffer {
                    try array.withUnsafeBytes {
                        try XCTUnwrap(
                            device.makeBuffer(
                                bytes: $0.baseAddress!, length: $0.count,
                                options: .storageModeShared))
                    }
                }
                let compact = matrix.compact
                self.matrix = matrix
                packed = try (0..<copies).map { _ in try buffer(matrix.packed) }
                expanded = try (0..<copies).map { _ in try buffer(matrix.expanded) }
                self.compact = try (0..<copies).map { _ in try buffer(compact) }
                output = try XCTUnwrap(
                    device.makeBuffer(length: matrix.rows * 4, options: .storageModeShared))
            }

            func scales(_ layout: Matvec.ScaleLayout, _ copy: Int) -> MTLBuffer {
                layout == .expanded ? expanded[copy] : compact[copy]
            }

            func paired(_ layout: Matvec.ScaleLayout, _ copy: Int) -> Matvec.PairedWeight {
                Matvec.PairedWeight(
                    rows: matrix.rows, packed: packed[copy], packedOffset: 0,
                    scales: scales(layout, copy), scaleOffset: 0, output: output, outputOffset: 0)
            }
        }

        typealias Encode = (MTLComputeCommandEncoder, Int) throws -> Void

        /// Copies enough that the rotation spans at least 160 MB.
        static func copies(bytes: Int) -> Int { max(2, (160_000_000 + bytes - 1) / bytes) }

        static func inputBuffer(_ input: [Float], element: Element, device: MTLDevice) throws
            -> MTLBuffer
        {
            let bytes: [UInt8] =
                element == .bfloat16
                ? input.map(Matvec.bfloat16Bits).withUnsafeBytes { [UInt8]($0) }
                : input.withUnsafeBytes { [UInt8]($0) }
            return try bytes.withUnsafeBytes {
                try XCTUnwrap(
                    device.makeBuffer(
                        bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared))
            }
        }

        static func mlxKernel(
            _ r: Rotation, element: Element, x: MTLBuffer, runtime: NativeMetalRuntime
        ) throws -> Encode {
            let pipeline = try runtime.pipeline(
                MLXMXFP8Port.functionName(
                    rows: r.matrix.rows, columns: r.matrix.columns, input: element,
                    output: element))
            return { encoder, copy in
                MLXMXFP8Port.encode(
                    encoder, pipeline: pipeline, rows: r.matrix.rows, columns: r.matrix.columns,
                    packed: r.packed[copy], expandedScales: r.expanded[copy], input: x,
                    output: r.output)
            }
        }

        static func native(
            _ r: Rotation, variant: Variant?, layout: Matvec.ScaleLayout, element: Element,
            x: MTLBuffer, matvec: Matvec
        ) -> Encode {
            { encoder, copy in
                try matvec.encode(
                    encoder, variant: variant, rows: r.matrix.rows, columns: r.matrix.columns,
                    packed: r.packed[copy], packedOffset: 0, scales: r.scales(layout, copy),
                    scaleOffset: 0, scaleLayout: layout, input: x, inputOffset: 0,
                    inputElement: element, output: r.output, outputOffset: 0,
                    outputElement: element)
            }
        }

        struct TimingResult {
            let record: [String: Any]
            let line: String
            /// The arms the metric sums over a pass, in seconds a dispatch.
            let metricArms: [String: Double]
        }

        /// One projection: a warm-up, the metric's arms head to head (MLX's
        /// kernel and the native product in its chosen form, both scale
        /// layouts, interleaved trial by trial so they meet the same clock),
        /// then MLX's own path and every explored form one after another.
        static func time(
            projection: DeepSeekV41BlockFP8Projection, matrix: Matrix, input: [Float],
            round: Int, trials: Int, variants: [Variant], matvec: Matvec,
            sampler: Qwen4PerfStateSampler?
        ) throws -> TimingResult {
            try autoreleasepool {
                let element = projection.element
                let device = matvec.runtime.device
                let bytes = matrix.packed.count
                let copies = copies(bytes: bytes)
                let rotation = try Rotation(matrix, copies: copies, device: device)
                let x = try inputBuffer(input, element: element, device: device)
                let mlxWeights = try [matrix.mlxWeights()]
                    + (1..<copies).map { _ in try matrix.mlxWeightsCopy() }
                let mlxInput = MLXArray(input).reshaped([1, input.count])
                    .asType(element == .bfloat16 ? .bfloat16 : .float32)
                eval(mlxInput)
                for weights in mlxWeights { eval(weights.packed, weights.expandedScales) }
                let chosen = Matvec.variant(rows: matrix.rows, columns: matrix.columns)
                func nativeArm(_ variant: Variant, _ layout: Matvec.ScaleLayout) -> Encode {
                    native(
                        rotation, variant: variant, layout: layout, element: element, x: x,
                        matvec: matvec)
                }

                sampler?.mark("\(projection.rawValue) warm-up round \(round)", waits: true)
                try warmUp(matvec: matvec, copies: copies, encode: nativeArm(chosen, .expanded))
                sampler?.mark("\(projection.rawValue) head-to-head round \(round)", waits: true)
                let head = try timeInterleaved(
                    matvec: matvec, copies: copies, trials: trials, reversed: round == 1,
                    arms: [
                        ("mlx-kernel", try mlxKernel(rotation, element: element, x: x, runtime: matvec.runtime)),
                        ("native", nativeArm(chosen, .expanded)),
                        ("native-compact", nativeArm(chosen, .compact)),
                    ])

                var explored: [String: [Double]] = [:]
                var arms: [(String, () throws -> [Double])] = [
                    ("mlx-eval", { try timeMLX(weights: mlxWeights, input: mlxInput, trials: trials) })
                ]
                for variant in [chosen] + variants.filter({ $0 != chosen }) {
                    for layout in [Matvec.ScaleLayout.expanded, .compact] {
                        let name = "native-\(variant)-\(layout == .expanded ? "exp" : "cmp")"
                        arms.append((name, {
                            try timeEncoded(
                                matvec: matvec, copies: copies, trials: trials,
                                encode: nativeArm(variant, layout))
                        }))
                    }
                }
                if round == 1 { arms.reverse() }
                for (name, run) in arms {
                    sampler?.mark("\(projection.rawValue) \(name) round \(round)", waits: true)
                    explored[name] = try run()
                }
                sampler?.mark("between", waits: true)
                MLX.Memory.clearCache()

                let headMedians = head.mapValues(median)
                let exploredMedians = explored.mapValues(median)
                let best = exploredMedians.filter { $0.key.hasPrefix("native-") }
                    .min { $0.value < $1.value }
                let gigabytes = Double(bytes) / 1e9
                func us(_ seconds: Double?) -> Double { 1e6 * (seconds ?? .nan) }
                let line = String(
                    format: "time round %d %@ %dx%d (%d copies): head to head MLX kernel %.1f us "
                        + "(%.0f GB/s), native %@ %.1f us (%.0f GB/s), compact %.1f us; "
                        + "MLX eval %.1f us; fastest form %@ %.1f us",
                    round, projection.rawValue, matrix.rows, matrix.columns, copies,
                    us(headMedians["mlx-kernel"]), gigabytes / headMedians["mlx-kernel"]!,
                    chosen.description, us(headMedians["native"]),
                    gigabytes / headMedians["native"]!, us(headMedians["native-compact"]),
                    us(exploredMedians["mlx-eval"]), best?.key ?? "-", us(best?.value))
                return TimingResult(
                    record: [
                        "copies": copies, "bytes": bytes, "chosen": chosen.description,
                        "headToHeadMedianSeconds": headMedians, "headToHeadTrialSeconds": head,
                        "medianSeconds": exploredMedians, "trialSeconds": explored,
                    ],
                    line: line,
                    metricArms: [
                        "mlx-kernel": headMedians["mlx-kernel"]!,
                        "native": headMedians["native"]!,
                        "native-compact": headMedians["native-compact"]!,
                        "mlx-eval": exploredMedians["mlx-eval"]!,
                        "native-fastest-form": best?.value ?? .nan,
                    ])
            }
        }

        /// Two products of one input, as a block runs them back to back:
        /// MLX's kernel twice, the native product twice, each in its chosen
        /// form, and the native paired dispatch, head to head.
        static func timePair(
            _ first: DeepSeekV41BlockFP8Projection, _ second: DeepSeekV41BlockFP8Projection,
            matrices: [DeepSeekV41BlockFP8Projection: Matrix], input: [Float], round: Int,
            trials: Int, matvec: Matvec, sampler: Qwen4PerfStateSampler?
        ) throws -> TimingResult {
            try autoreleasepool {
                let element = first.element
                let device = matvec.runtime.device
                let a = try XCTUnwrap(matrices[first])
                let b = try XCTUnwrap(matrices[second])
                let bytes = a.packed.count + b.packed.count
                let copies = copies(bytes: bytes)
                let ra = try Rotation(a, copies: copies, device: device)
                let rb = try Rotation(b, copies: copies, device: device)
                let x = try inputBuffer(input, element: element, device: device)
                let portA = try mlxKernel(ra, element: element, x: x, runtime: matvec.runtime)
                let portB = try mlxKernel(rb, element: element, x: x, runtime: matvec.runtime)
                let nativeA = { (layout: Matvec.ScaleLayout) in
                    native(ra, variant: nil, layout: layout, element: element, x: x, matvec: matvec)
                }
                let nativeB = { (layout: Matvec.ScaleLayout) in
                    native(rb, variant: nil, layout: layout, element: element, x: x, matvec: matvec)
                }
                let chosen = Matvec.variant(rows: max(a.rows, b.rows), columns: a.columns)
                func pair(_ layout: Matvec.ScaleLayout) -> Encode {
                    { encoder, copy in
                        try matvec.encodePair(
                            encoder, columns: a.columns, first: ra.paired(layout, copy),
                            second: rb.paired(layout, copy), scaleLayout: layout, input: x,
                            inputOffset: 0, inputElement: element, outputElement: element)
                    }
                }
                func both(_ one: @escaping Encode, _ two: @escaping Encode) -> Encode {
                    { encoder, copy in
                        try one(encoder, copy)
                        try two(encoder, copy)
                    }
                }
                let label = "\(first.rawValue)+\(second.rawValue)"
                sampler?.mark("\(label) warm-up round \(round)", waits: true)
                try warmUp(matvec: matvec, copies: copies, encode: pair(.expanded))
                sampler?.mark("\(label) head-to-head round \(round)", waits: true)
                let head = try timeInterleaved(
                    matvec: matvec, copies: copies, trials: trials, reversed: round == 1,
                    arms: [
                        ("mlx-kernel", both(portA, portB)),
                        ("native", both(nativeA(.expanded), nativeB(.expanded))),
                        ("native-pair", pair(.expanded)),
                        ("native-compact", both(nativeA(.compact), nativeB(.compact))),
                        ("native-pair-compact", pair(.compact)),
                    ])
                sampler?.mark("between", waits: true)
                let medians = head.mapValues(median)
                let line = String(
                    format: "time round %d %@ (%d copies): head to head MLX kernel twice %.1f us, "
                        + "native twice %.1f us, native paired %@ %.1f us; compact %.1f us, paired %.1f us",
                    round, label, copies, 1e6 * medians["mlx-kernel"]!, 1e6 * medians["native"]!,
                    chosen.description, 1e6 * medians["native-pair"]!,
                    1e6 * medians["native-compact"]!, 1e6 * medians["native-pair-compact"]!)
                return TimingResult(
                    record: [
                        "copies": copies, "bytes": bytes, "chosen": chosen.description,
                        "headToHeadMedianSeconds": medians, "headToHeadTrialSeconds": head,
                    ],
                    line: line, metricArms: medians)
            }
        }

        /// Dispatches for at least 50 ms before an arm's trials, so the GPU
        /// clock has risen as it has for every arm after it.
        static func warmUp(matvec: Matvec, copies: Int, encode: Encode) throws {
            let started = MonotonicClock.now()
            var copy = 0
            repeat {
                try autoreleasepool {
                    let buffer = try matvec.makeCommandBuffer()
                    guard let encoder = buffer.makeComputeCommandEncoder() else {
                        throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
                    }
                    for _ in 0..<21 {
                        try encode(encoder, copy % copies)
                        copy += 1
                    }
                    encoder.endEncoding()
                    try Matvec.commitAndWait(buffer)
                }
            } while MonotonicClock.seconds(since: started) < 0.05
        }

        /// `(t(21) - t(1)) / 20` a trial for each arm, the arms' buffers of a
        /// trial committed one after another in an order that turns by one
        /// each trial (backwards with `reversed`), every buffer committed
        /// before the first wait.
        static func timeInterleaved(
            matvec: Matvec, copies: Int, trials: Int, reversed: Bool,
            arms: [(String, Encode)], repeats: Int = 20
        ) throws -> [String: [Double]] {
            try autoreleasepool {
                var pairs: [(arm: String, one: MTLCommandBuffer, many: MTLCommandBuffer)] = []
                var waits: [(MTLCommandBuffer, DispatchSemaphore)] = []
                func committed(_ encode: Encode, _ dispatches: [Int]) throws -> MTLCommandBuffer {
                    let buffer = try matvec.makeCommandBuffer()
                    guard let encoder = buffer.makeComputeCommandEncoder() else {
                        throw NativeMetalRuntimeError.commandBuffer("no compute encoder")
                    }
                    for copy in dispatches { try encode(encoder, copy) }
                    encoder.endEncoding()
                    let done = DispatchSemaphore(value: 0)
                    buffer.addCompletedHandler { _ in done.signal() }
                    buffer.commit()
                    waits.append((buffer, done))
                    return buffer
                }
                let ordered = reversed ? Array(arms.reversed()) : arms
                for trial in 0..<trials {
                    for index in 0..<ordered.count {
                        let (name, encode) = ordered[(index + trial) % ordered.count]
                        let one = try committed(encode, [trial % copies])
                        let many = try committed(encode, (0...repeats).map { (trial + $0) % copies })
                        pairs.append((name, one, many))
                    }
                }
                try waitAll(waits)
                var out: [String: [Double]] = [:]
                for pair in pairs {
                    out[pair.arm, default: []].append(
                        ((pair.many.gpuEndTime - pair.many.gpuStartTime)
                            - (pair.one.gpuEndTime - pair.one.gpuStartTime)) / Double(repeats))
                }
                return out
            }
        }

        /// One arm alone: ``timeInterleaved(matvec:copies:trials:reversed:arms:repeats:)``
        /// with one arm.
        static func timeEncoded(
            matvec: Matvec, copies: Int, trials: Int, encode: @escaping Encode
        ) throws -> [Double] {
            try timeInterleaved(
                matvec: matvec, copies: copies, trials: trials, reversed: false,
                arms: [("arm", encode)])["arm"] ?? []
        }

        static func waitAll(_ waits: [(MTLCommandBuffer, DispatchSemaphore)]) throws {
            for (buffer, done) in waits {
                while buffer.status != .completed, buffer.status != .error {
                    _ = done.wait(timeout: .now() + .milliseconds(Matvec.waitTimeoutMilliseconds))
                }
                guard buffer.status == .completed else {
                    throw NativeMetalRuntimeError.commandBuffer(
                        "a timed buffer ended \(buffer.status.rawValue): "
                            + "\(buffer.error.map { "\($0)" } ?? "no error")")
                }
            }
        }

        /// MLX's own path, wall time: `(t(21) - t(1)) / 20` a trial. MLX
        /// encodes independent products so they may overlap on the GPU, so
        /// this is a cross-check, not the metric.
        static func timeMLX(
            weights: [BlockFP8Weights], input: MLXArray, trials: Int, repeats: Int = 20
        ) throws -> [Double] {
            var out: [Double] = []
            for trial in 0..<trials {
                let started = MonotonicClock.now()
                let one = try DeepSeekV41FP8Linear.projectPreRounded(
                    input, weights: weights[trial % weights.count])
                eval(one)
                let single = MonotonicClock.seconds(since: started)
                let manyStarted = MonotonicClock.now()
                let many = try (0...repeats).map {
                    try DeepSeekV41FP8Linear.projectPreRounded(
                        input, weights: weights[(trial + $0) % weights.count])
                }
                eval(many)
                out.append((MonotonicClock.seconds(since: manyStarted) - single) / Double(repeats))
            }
            return out
        }

        // MARK: - The clock

        static func clockSummary(_ intervals: [Qwen4PerfStateSampler.Interval]) -> [[String: Any]] {
            intervals.map {
                [
                    "label": $0.pass, "seconds": $0.end - $0.begin,
                    "gpuActiveShare": $0.gpuActiveShare ?? -1, "gpuActiveMHz": $0.gpuActiveMHz ?? -1,
                ]
            }
        }

        /// The GPU clock under each kind of arm, medians over the timed
        /// intervals.
        static func clockLines(_ intervals: [Qwen4PerfStateSampler.Interval]) -> [String] {
            var groups: [String: [(Double, Double)]] = [:]
            for interval in intervals {
                let words = interval.pass.split(separator: " ")
                guard words.count >= 4, let arm = words.dropFirst().first else { continue }
                let kind = arm.hasPrefix("native") ? "native" : String(arm)
                groups[kind, default: []].append(
                    (interval.gpuActiveShare ?? .nan, interval.gpuActiveMHz ?? .nan))
            }
            return groups.sorted { $0.key < $1.key }.map { kind, values in
                String(
                    format: "clock %@: %d intervals, GPU active %.1f%% at %.0f MHz (medians)",
                    kind, values.count, 100 * median(values.map(\.0)), median(values.map(\.1)))
            }
        }

        // MARK: - Helpers

        static func portProduct(
            runtime: NativeMetalRuntime, matrix: Matrix, input: [Float], element: Element,
            output: Element
        ) throws -> [Float] {
            try autoreleasepool {
                let device = runtime.device
                let packed = try matrix.packed.withUnsafeBytes {
                    try XCTUnwrap(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count))
                }
                let scales = try matrix.expanded.withUnsafeBytes {
                    try XCTUnwrap(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count))
                }
                let x: MTLBuffer
                switch element {
                case .bfloat16:
                    let bits = input.map(DeepSeekV41NativeBlockFP8.bfloat16Bits)
                    x = try bits.withUnsafeBytes {
                        try XCTUnwrap(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count))
                    }
                case .float32:
                    x = try input.withUnsafeBytes {
                        try XCTUnwrap(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count))
                    }
                }
                let y = try XCTUnwrap(device.makeBuffer(length: matrix.rows * 4))
                let pipeline = try runtime.pipeline(
                    MLXMXFP8Port.functionName(
                        rows: matrix.rows, columns: matrix.columns, input: element, output: output))
                let buffer = try XCTUnwrap(runtime.queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(buffer.makeComputeCommandEncoder())
                MLXMXFP8Port.encode(
                    encoder, pipeline: pipeline, rows: matrix.rows, columns: matrix.columns,
                    packed: packed, expandedScales: scales, input: x, output: y)
                encoder.endEncoding()
                try DeepSeekV41NativeBlockFP8.commitAndWait(buffer)
                switch output {
                case .bfloat16:
                    let out = y.contents().bindMemory(to: UInt16.self, capacity: matrix.rows)
                    return (0..<matrix.rows).map { Float(bitPattern: UInt32(out[$0]) << 16) }
                case .float32:
                    let out = y.contents().bindMemory(to: Float.self, capacity: matrix.rows)
                    return Array(UnsafeBufferPointer(start: out, count: matrix.rows))
                }
            }
        }

        static func mlxProduct(
            _ input: [Float], element: Element, weights: BlockFP8Weights
        ) throws -> [Float] {
            let x = MLXArray(input).reshaped([1, input.count])
                .asType(element == .bfloat16 ? .bfloat16 : .float32)
            return try DeepSeekV41FP8Linear.projectPreRounded(x, weights: weights)
                .asType(.float32).asArray(Float.self)
        }

        /// `values` through the product's block-32 E4M3 round trip, in
        /// `element`.
        static func roundedInput(_ values: [Float], element: Element) throws -> [Float] {
            let array = MLXArray(values).reshaped([1, values.count])
                .asType(element == .bfloat16 ? .bfloat16 : .float32)
            return try DeepSeekV41FP8Linear.quantizeDequantizeActivation(array, diagnostics: .off)
                .asType(.float32).asArray(Float.self)
        }

        static func rmsNormalized(_ values: [Float]) -> [Float] {
            let mean = values.reduce(0) { $0 + Double($1) * Double($1) } / Double(values.count)
            let scale = Float(1 / sqrt(mean + 1e-20))
            return values.map { $0 * scale }
        }

        /// Uniform in [-1, 1) with every 97th value twenty times as large: a
        /// vector with outliers, as activations have.
        static func pseudoGaussian(_ count: Int, seed: UInt64) -> [Float] {
            var generator = SplitMix(seed)
            return (0..<count).map { index in
                let u = Float(generator.next() % 1_000_000) / 500_000 - 1
                return index % 97 == 0 ? u * 20 : u
            }
        }

        static func median(_ values: [Double]) -> Double {
            let sorted = values.filter(\.isFinite).sorted()
            guard !sorted.isEmpty else { return .nan }
            let middle = sorted.count / 2
            return sorted.count.isMultiple(of: 2)
                ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
        }

        static func e4m3(_ code: UInt8) -> Double {
            let sign: Double = code & 0x80 != 0 ? -1 : 1
            let exponent = Int((code >> 3) & 0x0F)
            let mantissa = Double(code & 0x07)
            if exponent == 0 { return sign * mantissa * 0x1p-9 }
            return sign * (8 + mantissa) * pow(2, Double(exponent - 10))
        }

        static func e8m0(_ code: UInt8) -> Double {
            code == 0 ? 0x1p-127 : pow(2, Double(Int(code) - 127))
        }

        static func loadAverage() -> String {
            var loads = [Double](repeating: 0, count: 3)
            guard getloadavg(&loads, 3) == 3 else { return "?" }
            return loads.map { String(format: "%.2f", $0) }.joined(separator: " ")
        }

        static func footprintBytes() -> UInt64 {
            var info = task_vm_info_data_t()
            var count = mach_msg_type_number_t(
                MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
            let result = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
                }
            }
            return result == KERN_SUCCESS ? info.phys_footprint : 0
        }

        struct SplitMix {
            var state: UInt64
            init(_ seed: UInt64) { state = seed }
            mutating func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                return z ^ (z >> 31)
            }
        }
    }
#endif

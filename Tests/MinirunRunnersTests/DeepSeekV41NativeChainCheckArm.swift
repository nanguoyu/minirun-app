#if os(macOS) && arch(arm64)
    import Darwin
    import Foundation
    import Metal
    import MLX
    import MLXBridge
    import StorageCore
    import XCTest

    @testable import ModelAdapters

    /// The chain's own operators (`DeepSeekV41NativeChainKernels`), each
    /// against a float64 reference of the same operator at the real shape on
    /// the container's real weights, beside MLX's own path's error against
    /// that reference: AGENTS "Measurement" checks 1 to 3 for what 2A's arm
    /// (`DeepSeekV41BlockFP8MatvecArmTests`) did not cover. The Block-FP8
    /// products are 2A's; the ports of MLX's fused kernels write MLX's bits.
    ///
    /// `MINIRUN_V41_SESSION_ARM=native-chain-checks` (`run_stated_arm.sh`);
    /// `MINIRUN_V41_CHECK_INPUTS` inputs an operator (default 8). Writes
    /// `chain-checks.json` under `MINIRUN_V41_PRODUCT_OUT`.
    ///
    /// Inputs are pseudo-Gaussian with a value twenty times larger every 97th,
    /// as 2A's arm takes them for the widths it had no real input for. Every
    /// error is against float64 of the operator on the same rounded inputs:
    /// relative RMS, the worst element in units of its own bfloat16 step, the
    /// elements where the native and MLX outputs differ, and for each such
    /// element how far float64 lies from the midpoint between the two (a near
    /// tie is a small fraction of a step). The worst element's and the
    /// differing elements' magnitudes are given against the reference's RMS:
    /// far below it is a value that cancels, whose own step is far below the
    /// rounding of the terms that make it.
    final class DeepSeekV41NativeChainCheckArmTests: XCTestCase {
        struct Measure: Codable {
            let op: String
            let form: String
            let elements: Int
            let relativeRMS: Double
            let worstSteps: Double
            /// |float64| at the worst element over the reference's RMS.
            let worstMagnitude: Double
        }

        struct Parting: Codable {
            let op: String
            let elements: Int
            let differing: Int
            let worstMidpointSteps: Double
            /// The largest |float64| among the differing elements over the
            /// reference's RMS.
            let largestMagnitude: Double
        }

        static func rms(_ values: [Double]) -> Double {
            (values.reduce(0) { $0 + $1 * $1 } / Double(Swift.max(values.count, 1))).squareRoot()
        }

        // MARK: - Numbers

        /// A deterministic pseudo-Gaussian vector, every 97th value twenty
        /// times larger.
        static func inputs(_ count: Int, seed: UInt64, scale: Double = 1) -> [Float] {
            var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            func uniform() -> Double {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                return (Double(state >> 11) + 0.5) / Double(1 << 53)
            }
            return (0..<count).map { index in
                let gaussian = (-2 * log(uniform())).squareRoot() * cos(2 * .pi * uniform())
                return Float(gaussian * scale * (index % 97 == 96 ? 20 : 1))
            }
        }

        static func bf16(_ value: Float) -> Float {
            var bits = value.bitPattern
            bits = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
            return Float(bitPattern: bits & 0xFFFF_0000)
        }

        /// One bfloat16 step at `value`'s magnitude.
        static func step(_ value: Double) -> Double {
            let magnitude = Swift.max(abs(value), 1e-30)
            return pow(2, floor(log2(magnitude)) - 7)
        }

        static func measure(
            _ op: String, _ form: String, _ actual: [Float], _ reference: [Double]
        ) -> Measure {
            var squared = 0.0
            var norm = 0.0
            var worst = 0.0
            var worstValue = 0.0
            for (a, r) in zip(actual, reference) {
                let error = Double(a) - r
                squared += error * error
                norm += r * r
                let steps = abs(error) / step(r)
                if steps > worst { worst = steps; worstValue = r }
            }
            return Measure(
                op: op, form: form, elements: actual.count,
                relativeRMS: (squared / Swift.max(norm, 1e-300)).squareRoot(), worstSteps: worst,
                worstMagnitude: abs(worstValue) / Swift.max(rms(reference), 1e-300))
        }

        static func parting(
            _ op: String, native: [Float], mlx: [Float], reference: [Double]
        ) -> Parting {
            var differing = 0
            var worst = 0.0
            var largest = 0.0
            for index in native.indices where native[index] != mlx[index] {
                differing += 1
                let midpoint = (Double(native[index]) + Double(mlx[index])) / 2
                worst = Swift.max(
                    worst, abs(reference[index] - midpoint) / step(reference[index]))
                largest = Swift.max(largest, abs(reference[index]))
            }
            return Parting(
                op: op, elements: native.count, differing: differing, worstMidpointSteps: worst,
                largestMagnitude: largest / Swift.max(rms(reference), 1e-300))
        }

        // MARK: - Running one kernel

        final class Bench {
            let chain: DeepSeekV41NativeChain
            var device: MTLDevice { chain.runtime.device }

            init(_ chain: DeepSeekV41NativeChain) { self.chain = chain }

            func buffer(_ values: [Float], bf16: Bool) -> MTLBuffer {
                if bf16 {
                    let bits = values.map { UInt16(Self.bits(DeepSeekV41NativeChainCheckArmTests.bf16($0)) >> 16) }
                    return device.makeBuffer(
                        bytes: bits, length: Swift.max(16, bits.count * 2),
                        options: .storageModeShared)!
                }
                return device.makeBuffer(
                    bytes: values, length: Swift.max(16, values.count * 4),
                    options: .storageModeShared)!
            }

            static func bits(_ value: Float) -> UInt32 { value.bitPattern }

            func output(_ count: Int) -> MTLBuffer {
                device.makeBuffer(length: Swift.max(16, count * 4), options: .storageModeShared)!
            }

            func read(_ buffer: MTLBuffer, _ count: Int, bf16: Bool) -> [Float] {
                if bf16 {
                    let pointer = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
                    return (0..<count).map { Float(bitPattern: UInt32(pointer[$0]) << 16) }
                }
                let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
                return Array(UnsafeBufferPointer(start: pointer, count: count))
            }

            func run(
                _ name: String, _ arguments: [DeepSeekV41NativeChain.Argument],
                threads: (Int, Int, Int), group: Int, threadgroups: Bool = false
            ) throws {
                let commands = try XCTUnwrap(chain.runtime.queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commands.makeComputeCommandEncoder())
                try chain.dispatch(
                    encoder, name, arguments, threads: threads, group: group,
                    threadgroups: threadgroups)
                encoder.endEncoding()
                try DeepSeekV41NativeBlockFP8.commitAndWait(commands)
            }
        }

        static func floats(_ array: MLXArray) -> [Float] {
            array.asType(.float32).asArray(Float.self)
        }

        /// An owned copy of a weight that outlives its block.
        static func owned(_ array: MLXArray) -> MLXArray {
            let copy = MLXArray(floats(array), array.shape).asType(array.dtype)
            eval(copy)
            return copy
        }

        // MARK: - The arm

        func testChainOperatorsAgainstFloat64OnRealWeights() throws {
            let environment = ProcessInfo.processInfo.environment
            guard environment["MINIRUN_V41_SESSION_ARM"] == "native-chain-checks" else {
                throw XCTSkip(
                    "set MINIRUN_V41_SESSION_ARM=native-chain-checks (run_stated_arm.sh) to run the arm")
            }
            let root = URL(
                fileURLWithPath: try XCTUnwrap(environment["MINIRUN_V41_PRODUCT_ARTIFACT"]),
                isDirectory: true)
            let out = URL(
                fileURLWithPath: try XCTUnwrap(environment["MINIRUN_V41_PRODUCT_OUT"]),
                isDirectory: true)
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            let samples = Int(environment["MINIRUN_V41_CHECK_INPUTS"] ?? "") ?? 8
            let config = try DeepSeekV41Config(containerRoot: root)
            let chain = try XCTUnwrap(DeepSeekV41NativeChain(config: config))
            let bench = Bench(chain)

            // The weights: a ratio-1 KV source (block 20) and an Engram block (14).
            var norms = [String: MLXArray]()
            var gateBias: MLXArray?
            var projectionWeight: MLXArray?
            var engramQuery: MLXArray?
            var engramKey: MLXArray?
            // The float32 projections of the compressors and the index key,
            // which the chain takes with the head's matvec and MLX with
            // `k3Linear` on widened operands: two orders of one float32 sum.
            var projections = [(String, MLXArray)]()
            try Self.withArtifact(root: root, config: config) { artifact in
                try artifact.withBlock(20) { weights in
                    let attention = weights.attention
                    norms["q_norm"] = Self.owned(attention.queryNorm)
                    norms["kv_norm"] = Self.owned(attention.keyValueNorm)
                    norms["compressor_norm"] = try Self.owned(XCTUnwrap(attention.compressorNorm))
                    norms["k_norm"] = try Self.owned(XCTUnwrap(attention.indexerKeyNorm))
                    gateBias = Self.owned(weights.gateBias)
                    projectionWeight = try Self.owned(XCTUnwrap(attention.indexerWeights))
                    projections.append(
                        ("block 20 compressor wkv", try Self.owned(XCTUnwrap(attention.compressorKeyValue))))
                    projections.append(
                        ("block 20 index key", try Self.owned(XCTUnwrap(attention.indexerKey))))
                }
                try artifact.withBlock(14) { weights in
                    let attention = weights.attention
                    projections.append(
                        ("block 14 compressor wkv", try Self.owned(XCTUnwrap(attention.compressorKeyValue))))
                    projections.append(
                        ("block 14 compressor gate", try Self.owned(XCTUnwrap(attention.compressorGate))))
                    let engram = try XCTUnwrap(weights.engram)
                    engramQuery = Self.owned(engram.queryWeight)
                    engramKey = Self.owned(engram.keyWeight)
                }
            }

            var measures = [Measure]()
            var partings = [Parting]()
            var log = [String]()
            func say(_ line: String) {
                print("[v41-chain-checks] \(line)")
                fflush(stdout)
                log.append(line)
            }
            say(
                "machine \(Sysctl.string("hw.model") ?? "?"), macOS "
                    + "\(ProcessInfo.processInfo.operatingSystemVersionString); inputs \(samples)")
            let epsilon = config.rmsNormEpsilon

            // 1. The RMS norms, at their widths, on bfloat16 inputs.
            for (name, weight) in norms.sorted(by: { $0.key < $1.key }) {
                let width = weight.shape[0]
                var native = [Float](), native32 = [Float](), mlx = [Float](), reference = [Double]()
                let weightValues = Self.floats(weight).map(Double.init)
                for sample in 0..<samples {
                    let x = Self.inputs(width, seed: UInt64(sample * 31 + width)).map(Self.bf16)
                    let xd = x.map(Double.init)
                    let inverse = 1 / ((xd.reduce(0) { $0 + $1 * $1 } / Double(width)) + Double(epsilon)).squareRoot()
                    reference += zip(xd, weightValues).map { $1 * ($0 * inverse) }
                    let input = bench.buffer(x, bf16: true)
                    let bound = try XCTUnwrap(weight.asData(access: .copy).data.withUnsafeBytes {
                        bench.device.makeBuffer(
                            bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                    })
                    let type = weight.dtype == .bfloat16 ? "bfloat" : "float"
                    for output in ["bfloat", "float"] {
                        let result = bench.output(width)
                        try bench.run(
                            DeepSeekV41NativeChainKernels.rmsNormName(
                                "bfloat", type, output: output),
                            [
                                .buffer(input, 0), .buffer(bound, 0), .buffer(result, 0),
                                .uint(UInt32(width)), .float(Float(1.0 / Double(width))),
                                .float(epsilon),
                            ], threads: (1, 1, 1),
                            group: DeepSeekV41NativeChainKernels.reductionThreads,
                            threadgroups: true)
                        if output == "bfloat" {
                            native += bench.read(result, width, bf16: true)
                        } else {
                            native32 += bench.read(result, width, bf16: false)
                        }
                    }
                    let mlxOut = try DeepSeekV41RMSNorm.apply(
                        MLXArray(x, [1, width]).asType(.bfloat16), weight: weight, epsilon: epsilon)
                    mlx += Self.floats(mlxOut)
                }
                measures.append(Self.measure(name, "native", native, reference))
                measures.append(Self.measure(name, "native float32", native32, reference))
                measures.append(Self.measure(name, "mlx", mlx, reference))
                partings.append(
                    Self.parting(name, native: native, mlx: mlx, reference: reference))
            }

            // 2. The router's scores: sqrt-softplus of float32 logits, and the bias.
            if let gateBias {
                let experts = gateBias.shape[0]
                var native = [Float](), mlx = [Float](), reference = [Double]()
                for sample in 0..<samples {
                    let logits = Self.inputs(experts, seed: UInt64(1000 + sample), scale: 3)
                    reference += logits.map { value -> Double in
                        let v = Double(value)
                        return (v > 20 ? v : Foundation.log1p(Foundation.exp(v))).squareRoot()
                    }
                    let input = bench.buffer(logits, bf16: false)
                    let bias = bench.buffer(Self.floats(gateBias), bf16: false)
                    let scores = bench.output(experts)
                    let ranked = bench.output(experts)
                    try bench.run(
                        DeepSeekV41NativeChainKernels.routerName("float"),
                        [
                            .buffer(input, 0), .buffer(bias, 0), .buffer(scores, 0),
                            .buffer(ranked, 0), .uint(UInt32(experts)),
                            .float(DeepSeekV41Router.softplusThreshold),
                        ], threads: (experts, 1, 1), group: Swift.min(256, experts))
                    native += bench.read(scores, experts, bf16: false)
                    mlx += Self.floats(DeepSeekV41Router.sqrtSoftplus(MLXArray(logits, [1, experts])))
                }
                measures.append(Self.measure("router scores", "native", native, reference))
                measures.append(Self.measure("router scores", "mlx", mlx, reference))
                partings.append(
                    Self.parting("router scores", native: native, mlx: mlx, reference: reference))
            }

            // 3. The indexer's scores at the real heads and dimension, over 1,024 keys.
            if let projectionWeight {
                let heads = config.indexHeadCount
                let dimension = config.indexHeadDimension
                let keys = 1024
                let hidden = config.hiddenSize
                var native = [Float](), native32 = [Float](), mlx = [Float](), reference = [Double]()
                for sample in 0..<Swift.min(samples, 4) {
                    let q = Self.inputs(heads * dimension, seed: UInt64(2000 + sample)).map(Self.bf16)
                    let kRaw = Self.inputs(keys * dimension, seed: UInt64(3000 + sample)).map(Self.bf16)
                    let kPacked = try DeepSeekV41PackedKV.packIndexKeys(
                        MLXArray(kRaw, [keys, dimension]).asType(.bfloat16), diagnostics: .off)
                    let kUnpacked = try DeepSeekV41PackedKV.unpackIndexKeys(
                        kPacked, indexHeadDimension: dimension)
                    let k = Self.floats(kUnpacked)
                    let x = Self.inputs(hidden, seed: UInt64(4000 + sample)).map(Self.bf16)
                    let projectionArray = projectionWeight
                    let parts = try DeepSeekV41Indexer.scoreParts(
                        hidden: MLXArray(x, [1, hidden]).asType(.bfloat16),
                        queries: MLXArray(q, [1, heads, dimension]).asType(.bfloat16),
                        indexKeys: kUnpacked,
                        weightsProjection: projectionArray, headDimension: dimension)
                    mlx += Self.floats(parts.scores)
                    // The head logits as MLX's path takes them, before its roundings.
                    let headLogits = Self.floats(
                        matmul(
                            MLXArray(x, [1, hidden]),
                            projectionArray.asType(.float32).transposed(1, 0)))
                    let scale = 1 / Double(dimension).squareRoot() / Double(heads).squareRoot()
                    for key in 0..<keys {
                        var total = 0.0
                        for head in 0..<heads {
                            var dot = 0.0
                            for d in 0..<dimension {
                                dot += Double(q[head * dimension + d]) * Double(k[key * dimension + d])
                            }
                            total += Swift.max(dot, 0) * Double(headLogits[head]) * scale
                        }
                        reference.append(total)
                    }
                    let queries = bench.buffer(q, bf16: true)
                    let kPackedData = kPacked.asData(access: .copy).data
                    let keyBuffer = try XCTUnwrap(
                        kPackedData.withUnsafeBytes { raw in
                            chain.runtime.device.makeBuffer(
                                bytes: raw.baseAddress!, length: Swift.max(16, raw.count),
                                options: .storageModeShared)
                        })
                    let logits = bench.buffer(headLogits, bf16: false)
                    for rounding in [true, false] {
                        let scores = bench.output(keys)
                        try bench.run(
                            DeepSeekV41NativeChainKernels.indexScoresName(rounding: rounding),
                            [
                                .buffer(queries, 0), .buffer(keyBuffer, 0), .buffer(logits, 0),
                                .buffer(scores, 0), .uint(UInt32(heads)),
                                .uint(UInt32(dimension)), .uint(UInt32(keys)),
                                .float(Float(scale)),
                            ], threads: (keys, 1, 1), group: 32, threadgroups: true)
                        if rounding {
                            native += bench.read(scores, keys, bf16: false)
                        } else {
                            native32 += bench.read(scores, keys, bf16: false)
                        }
                    }
                }
                measures.append(Self.measure("index scores", "native", native, reference))
                measures.append(Self.measure("index scores", "native float32", native32, reference))
                measures.append(Self.measure("index scores", "mlx", mlx, reference))
                partings.append(
                    Self.parting("index scores", native: native, mlx: mlx, reference: reference))
            }

            // 4. A ratio-2 compressor's pooling at the head dimension.
            do {
                let width = config.attentionHeadDimension
                let ratio = 2
                var native = [Float](), native32 = [Float](), mlx = [Float](), reference = [Double]()
                for sample in 0..<samples {
                    let values = Self.inputs(ratio * width, seed: UInt64(6000 + sample))
                    let scores = Self.inputs(ratio * width, seed: UInt64(7000 + sample), scale: 2)
                    for c in 0..<width {
                        let s = (0..<ratio).map { Double(scores[$0 * width + c]) }
                        let m = s.max()!
                        let e = s.map { Foundation.exp($0 - m) }
                        let denominator = e.reduce(0, +)
                        reference.append(
                            (0..<ratio).reduce(0.0) { $0 + Double(values[$1 * width + c]) * e[$1] / denominator })
                    }
                    for output in ["bfloat", "float"] {
                        let state = bench.output(2 * ratio * width)
                        let pooled = bench.output(width)
                        for slot in 0..<ratio {
                            try bench.run(
                                DeepSeekV41NativeChainKernels.compressorName(output: output),
                                [
                                    .buffer(bench.buffer(Array(values[(slot * width)..<((slot + 1) * width)]), bf16: false), 0),
                                    .buffer(bench.buffer(Array(scores[(slot * width)..<((slot + 1) * width)]), bf16: false), 0),
                                    .buffer(state, 0), .buffer(state, ratio * width * 4),
                                    .buffer(pooled, 0), .uint(UInt32(width)), .uint(UInt32(ratio)),
                                    .uint(UInt32(slot)), .uint(slot == ratio - 1 ? 1 : 0),
                                ], threads: (width, 1, 1), group: Swift.min(256, width))
                        }
                        if output == "bfloat" {
                            native += bench.read(pooled, width, bf16: true)
                        } else {
                            native32 += bench.read(pooled, width, bf16: false)
                        }
                    }
                    // `DeepSeekV41Compressor`'s decode pooling, then its bfloat16 cast.
                    let stateValues = MLXArray(values, [ratio, width])
                    let stateScores = MLXArray(scores, [ratio, width])
                    mlx += Self.floats(
                        sum(stateValues * softmax(stateScores, axis: 0, precise: true), axis: 0)
                            .asType(.bfloat16))
                }
                measures.append(Self.measure("compressor pooling", "native", native, reference))
                measures.append(
                    Self.measure("compressor pooling", "native float32", native32, reference))
                measures.append(Self.measure("compressor pooling", "mlx", mlx, reference))
                partings.append(
                    Self.parting("compressor pooling", native: native, mlx: mlx, reference: reference))
            }

            // 5. The compressors' and the index key's float32 projections,
            // each output's error in float32 roundings of its terms
            // (sum |w x| times 2^-24), the chain's and MLX's.
            for (name, weight) in projections {
                let rows = weight.shape[0]
                let width = weight.shape[1]
                let w = Self.floats(weight)
                let type = weight.dtype == .bfloat16 ? "bfloat" : "float"
                let bound = bench.buffer(w, bf16: weight.dtype == .bfloat16)
                var native = [Double](), mlxRoundings = [Double]()
                var nativeRMS = 0.0, mlxRMS = 0.0, norm = 0.0, differing = 0
                for sample in 0..<samples {
                    let x = Self.inputs(width, seed: UInt64(11000 + sample)).map(Self.bf16)
                    let input = bench.buffer(x, bf16: true)
                    let result = bench.output(rows)
                    try bench.run(
                        DeepSeekV41NativeChainKernels.matvecName("bfloat", type),
                        [
                            .buffer(input, 0), .buffer(bound, 0),
                            .ints([Int32(rows), Int32(width)]), .buffer(result, 0),
                        ], threads: (128, (rows + 7) / 8, 1), group: 128)
                    let ours = bench.read(result, rows, bf16: false)
                    let theirs = Self.floats(
                        k3Linear(
                            MLXArray(x, [1, width]).asType(.bfloat16).asType(.float32),
                            weight.asType(.float32)))
                    for row in 0..<rows {
                        var exact = 0.0, terms = 0.0
                        for i in 0..<width {
                            let product = Double(w[row * width + i]) * Double(x[i])
                            exact += product
                            terms += abs(product)
                        }
                        let unit = Swift.max(terms, 1e-30) * pow(2, -24)
                        let a = (Double(ours[row]) - exact) / unit
                        let b = (Double(theirs[row]) - exact) / unit
                        native.append(abs(a))
                        mlxRoundings.append(abs(b))
                        nativeRMS += (Double(ours[row]) - exact) * (Double(ours[row]) - exact)
                        mlxRMS += (Double(theirs[row]) - exact) * (Double(theirs[row]) - exact)
                        norm += exact * exact
                        if ours[row] != theirs[row] { differing += 1 }
                    }
                }
                func spread(_ values: [Double]) -> String {
                    let sorted = values.sorted()
                    let rms = (values.reduce(0) { $0 + $1 * $1 } / Double(values.count)).squareRoot()
                    return "RMS " + String(format: "%.3f", rms) + ", worst "
                        + String(format: "%.3f", sorted.last ?? 0)
                }
                say(
                    "\(name) [\(rows), \(width)] \(type): float32 roundings of the terms, native "
                        + spread(native) + "; MLX " + spread(mlxRoundings) + "; relative RMS native "
                        + String(format: "%.3e", (nativeRMS / norm).squareRoot()) + ", MLX "
                        + String(format: "%.3e", (mlxRMS / norm).squareRoot())
                        + "; float32 outputs differ at \(differing) of \(rows * samples)")
            }

            // 6. Engram's gate on every stream, block 14's real weights.
            if let engramQuery, let engramKey {
                let m = config.hyperConnectionMultiplicity
                let d = config.hiddenSize
                let query = Self.floats(engramQuery)
                let key = Self.floats(engramKey)
                let product = zip(query, key).map { $0 * $1 }
                let stride = query.count == d ? 0 : d
                var native = [Float](), native32 = [Float](), mlx = [Float](), reference = [Double]()
                // |h| + |gate kv| at each element: one float32 rounding of
                // the terms is this times 2^-24, the unit a value that
                // cancels is judged in.
                var terms = [Double]()
                // Each stream's gate: float64's, MLX's, and the native one as
                // its float32 output implies it, to judge the gate apart from
                // the elements it scales.
                var gates = [Double](), mlxGates = [Float]()
                // Each stream's gate input x, float64's, and the float32
                // rounding of its terms: sum |h w k| rh rk / sqrt(d) times 2^-24.
                var inputs = [Double](), inputRoundings = [Double]()
                var widenedH = [Double](), valueRows = [Double]()
                for sample in 0..<samples {
                    let h = Self.inputs(m * d, seed: UInt64(8000 + sample)).map(Self.bf16)
                    let kv = Self.inputs((m + 1) * d, seed: UInt64(9000 + sample)).map(Self.bf16)
                    for stream in 0..<m {
                        let hs = (0..<d).map { Double(h[stream * d + $0]) }
                        let ks = (0..<d).map { Double(kv[stream * d + $0]) }
                        let w = (0..<d).map { Double(product[stream * stride + $0]) }
                        let rh = 1 / ((hs.reduce(0) { $0 + $1 * $1 } / Double(d)) + Double(epsilon)).squareRoot()
                        let rk = 1 / ((ks.reduce(0) { $0 + $1 * $1 } / Double(d)) + Double(epsilon)).squareRoot()
                        var dot = 0.0
                        for i in 0..<d { dot += hs[i] * w[i] * ks[i] }
                        let x = dot * rh * rk / Double(d).squareRoot()
                        let magnitude = Swift.max(abs(x), 1e-6).squareRoot()
                        let gate = 1 / (1 + Foundation.exp(-(x.sign == .minus ? -magnitude : magnitude)))
                        for i in 0..<d {
                            reference.append(hs[i] + gate * Double(kv[m * d + i]))
                            terms.append(abs(hs[i]) + abs(gate * Double(kv[m * d + i])))
                        }
                        gates.append(gate)
                        inputs.append(x)
                        var magnitudes = 0.0
                        for i in 0..<d { magnitudes += abs(hs[i] * w[i] * ks[i]) }
                        inputRoundings.append(
                            magnitudes * rh * rk / Double(d).squareRoot() * pow(2, -24))
                        widenedH += hs
                    }
                    valueRows += (0..<d).map { Double(kv[m * d + $0]) }
                    let hBuffer = bench.buffer(h, bf16: true)
                    let kvBuffer = bench.buffer(kv, bf16: true)
                    let weightBuffer = bench.buffer(product, bf16: false)
                    for output in ["bfloat", "float"] {
                        let result = bench.output(m * d)
                        try bench.run(
                            DeepSeekV41NativeChainKernels.engramGateName("float", output: output),
                            [
                                .buffer(hBuffer, 0), .buffer(kvBuffer, 0), .buffer(weightBuffer, 0),
                                .buffer(result, 0), .uint(UInt32(d)), .uint(UInt32(stride)),
                                .float(epsilon), .float(Float(1.0 / Double(d))),
                                .float(Float(1.0 / Double(d).squareRoot())), .uint(UInt32(m * d)),
                            ], threads: (m, 1, 1),
                            group: DeepSeekV41NativeChainKernels.reductionThreads,
                            threadgroups: true)
                        if output == "bfloat" {
                            native += bench.read(result, m * d, bf16: true)
                        } else {
                            native32 += bench.read(result, m * d, bf16: false)
                        }
                    }
                    let gated = DeepSeekV41Engram.gated(
                        MLXArray(h, [1, m, d]).asType(.bfloat16),
                        kv: MLXArray(kv, [1, (m + 1) * d]).asType(.bfloat16),
                        queryWeight: engramQuery, keyWeight: engramKey, dimension: d,
                        multiplicity: m, epsilon: epsilon)
                    mlx += Self.floats(gated.output.asType(.bfloat16))
                    mlxGates += Self.floats(gated.gate.asType(.float32))
                }
                measures.append(Self.measure("engram gate", "native", native, reference))
                measures.append(Self.measure("engram gate", "native float32", native32, reference))
                measures.append(Self.measure("engram gate", "mlx", mlx, reference))
                partings.append(
                    Self.parting("engram gate", native: native, mlx: mlx, reference: reference))
                let rounding = { (index: Int) in Swift.max(terms[index], 1e-30) * pow(2, -24) }
                let float32Roundings = native32.indices.map {
                    abs(Double(native32[$0]) - reference[$0]) / rounding($0)
                }.max() ?? 0
                say(
                    "engram gate native float32: worst " + String(format: "%.2f", float32Roundings)
                        + " float32 roundings of |h| + |gate kv|")
                // The native gate a stream's float32 output implies, by least
                // squares over its d elements: (out - h) = gate * value.
                var nativeGateRoundings = [Double](), mlxGateRoundings = [Double]()
                var nativeInputRoundings = [Double](), mlxInputRoundings = [Double]()
                for t in gates.indices {
                    let sample = t / m
                    var numerator = 0.0, denominator = 0.0
                    for i in 0..<d {
                        let v = valueRows[sample * d + i]
                        numerator += (Double(native32[t * d + i]) - widenedH[t * d + i]) * v
                        denominator += v * v
                    }
                    let unit = Swift.max(abs(gates[t]), 1e-30) * pow(2, -24)
                    nativeGateRoundings.append(abs(numerator / denominator - gates[t]) / unit)
                    // The gate input each gate implies: sigmoid's inverse is
                    // the signed square root, so x = sign(m) m^2.
                    func input(_ gate: Double) -> Double {
                        let m = Foundation.log(gate / (1 - gate))
                        return (m < 0 ? -1 : 1) * m * m
                    }
                    let unitX = Swift.max(inputRoundings[t], 1e-30)
                    nativeInputRoundings.append(abs(input(numerator / denominator) - inputs[t]) / unitX)
                    mlxInputRoundings.append(abs(input(Double(mlxGates[t])) - inputs[t]) / unitX)
                    mlxGateRoundings.append(abs(Double(mlxGates[t]) - gates[t]) / unit)
                }
                func spread(_ values: [Double]) -> String {
                    let sorted = values.sorted()
                    return "median " + String(format: "%.2f", sorted[sorted.count / 2])
                        + ", worst " + String(format: "%.2f", sorted.last ?? 0)
                }
                say(
                    "engram gate per stream, float32 roundings of the gate from float64 over "
                        + "\(gates.count) streams: native " + spread(nativeGateRoundings)
                        + "; MLX " + spread(mlxGateRoundings))
                say(
                    "engram gate input per stream, float32 roundings of its terms from float64: "
                        + "native " + spread(nativeInputRoundings) + "; MLX "
                        + spread(mlxInputRoundings))
                for t in gates.indices {
                    say(
                        "engram gate stream \(t): float64 " + String(format: "%.8f", gates[t])
                            + ", native " + String(format: "%.2f", nativeGateRoundings[t])
                            + " roundings off, MLX " + String(format: "%.2f", mlxGateRoundings[t])
                            + "; input " + String(format: "%.4e", inputs[t]) + ", its terms' "
                            + "rounding " + String(format: "%.2e", inputRoundings[t])
                            + ", native " + String(format: "%.2f", nativeInputRoundings[t])
                            + " of them off, MLX " + String(format: "%.2f", mlxInputRoundings[t]))
                }
                let rms = Self.rms(reference)
                for index in native.indices where native[index] != mlx[index] {
                    let midpoint = (Double(native[index]) + Double(mlx[index])) / 2
                    say(
                        "engram gate element \(index): float64 "
                            + String(format: "%.4e", reference[index]) + " ("
                            + String(format: "%.2e", abs(reference[index]) / rms)
                            + " of the RMS), native " + String(format: "%.4e", native[index])
                            + ", MLX " + String(format: "%.4e", mlx[index]) + "; float64 "
                            + String(format: "%.2f", abs(reference[index] - midpoint) / rounding(index))
                            + " float32 roundings of the terms from the midpoint, native float32 "
                            + String(
                                format: "%.2f",
                                abs(Double(native32[index]) - reference[index]) / rounding(index))
                            + " from float64")
                }
            }

            for measure in measures {
                say(
                    "\(measure.op) \(measure.form): relative RMS "
                        + String(format: "%.3e", measure.relativeRMS) + ", worst "
                        + String(format: "%.3f", measure.worstSteps) + " steps over \(measure.elements)"
                        + ", that element " + String(format: "%.2e", measure.worstMagnitude)
                        + " of the RMS")
            }
            for parting in partings {
                say(
                    "\(parting.op): native and MLX differ at \(parting.differing) of \(parting.elements), "
                        + "float64 at most " + String(format: "%.4f", parting.worstMidpointSteps)
                        + " steps from the midpoint, the largest of them "
                        + String(format: "%.2e", parting.largestMagnitude) + " of the RMS")
            }
            struct Record: Codable {
                let measures: [Measure]
                let partings: [Parting]
                let log: [String]
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(Record(measures: measures, partings: partings, log: log))
                .write(to: out.appendingPathComponent("chain-checks.json"))
        }

        static func withArtifact(
            root: URL, config: DeepSeekV41Config, _ body: (DeepSeekV41ModelArtifact) throws -> Void
        ) throws {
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
            try body(artifact)
        }
    }
#endif

import Foundation
import MLX
import MLXBridge

/// Custom Metal kernels via `MLXFast.metalKernel` for DeepSeek V4.1 Flash.
///
/// Every entry point guards on ``usesMetal(_:)`` and supported tensor
/// geometries, returning `nil` on CPU streams or unsupported shapes so callers
/// fall back to their pure-MLX reference path without changing behavior.
enum DeepSeekV41MetalKernels {

    /// Bitmask of enabled Tier B fused kernel groups.
    ///
    /// Tier B ships default ON (approved 2026-12-16 under `DECISIONS.md`
    /// entry 5 after passing all 4 float64 rounding checks); Tier A bit-exact
    /// kernels remain always active. Set `MINIRUN_V41_FUSED_KERNELS=0` (or
    /// `none`) to fall back to the pure-MLX path, `1` / `all` / unset to keep
    /// all Tier B kernels enabled, or a comma-separated subset
    /// (`attn,matvec,mhc,moe`) for ablation.
    struct FusedGroups: OptionSet, Sendable {
        let rawValue: UInt8
        static let attn = FusedGroups(rawValue: 1 << 0)
        static let matvec = FusedGroups(rawValue: 1 << 1)
        static let mhc = FusedGroups(rawValue: 1 << 2)
        static let moe = FusedGroups(rawValue: 1 << 3)
        static let all: FusedGroups = [.attn, .matvec, .mhc, .moe]
    }

    private static let envFusedGroups: FusedGroups = {
        guard let rawPtr = getenv("MINIRUN_V41_FUSED_KERNELS") else { return .all }
        let raw = String(cString: rawPtr)
        if raw.isEmpty || raw == "1" || raw == "all" { return .all }
        if raw == "0" || raw == "none" { return [] }
        var groups: FusedGroups = []
        for token in raw.split(separator: ",") {
            switch token {
            case "attn": groups.insert(.attn)
            case "matvec": groups.insert(.matvec)
            case "mhc": groups.insert(.mhc)
            case "moe": groups.insert(.moe)
            default: break
            }
        }
        return groups
    }()

    /// Test-only override to toggle Tier B fused kernels in-process.
    nonisolated(unsafe) static var fusedKernelsOverrideForTesting: Bool? = nil

    @inline(__always)
    static var isFusedKernelsEnabled: Bool {
        if let override = fusedKernelsOverrideForTesting { return override }
        return !envFusedGroups.isEmpty
    }

    @inline(__always)
    static func isFusedGroupEnabled(_ group: FusedGroups) -> Bool {
        if let override = fusedKernelsOverrideForTesting { return override }
        return envFusedGroups.contains(group)
    }

    /// True when `stream` targets the Metal GPU backend.
    @inline(__always)
    static func usesMetal(_ stream: StreamOrDevice = .default) -> Bool {
        if stream.stream == .cpu { return false }
        if stream.stream == .gpu { return true }
        return Device.defaultDevice().deviceType == .gpu
    }

    // MARK: - Tier A: Bit-exact activation quantization round-trips

    /// Shared MSL helpers for pure integer IEEE-754 ties-to-even E4M3FN and
    /// E2M1 rounding so Metal fast-math cannot alter a tie or subnormal.
    static let activationQuantHeader = """
        inline float v41_round_e4m3_rne_nonneg(float mag) {
            uint b = as_type<uint>(mag);
            if (b >= 0x7F800000u) {
                // Non-finite passes through unchanged.
                return mag;
            }
            if (b >= 0x3C800000u) {
                // Normal E4M3FN (mag >= 2^-6): round-to-nearest-even on low 20 bits.
                uint kept_lsb = (b >> 20) & 1u;
                uint rounded = ((b + kept_lsb) + 0x0007FFFFu) & 0xFFF00000u;
                return as_type<float>(rounded);
            }
            if (b <= 0x3A800000u) {
                // mag <= 2^-10 = 0.5 * 2^-9: ties-to-even rounds to 0.
                return 0.0f;
            }
            // Subnormal E4M3FN (2^-10 < mag < 2^-6): grid is multiples of 2^-9.
            uint exp_bits = b >> 23;
            uint sig = (b & 0x007FFFFFu) | 0x00800000u;
            uint shift = 141u - exp_bits; // in [21, 24]
            uint q = sig >> shift;
            uint rem = sig & ((1u << shift) - 1u);
            uint half_step = 1u << (shift - 1u);
            if (rem > half_step || (rem == half_step && (q & 1u) != 0u)) {
                q += 1u;
            }
            return float(q) * 0x1p-9f;
        }

        inline float v41_round_e2m1_rne_nonneg(float mag) {
            float r = 0.0f;
            if (mag > 0.25f) r = 0.5f;
            if (mag >= 0.75f) r = 1.0f;
            if (mag > 1.25f) r = 1.5f;
            if (mag >= 1.75f) r = 2.0f;
            if (mag > 2.5f) r = 3.0f;
            if (mag >= 3.5f) r = 4.0f;
            if (mag > 5.0f) r = 6.0f;
            return r;
        }

        inline uchar v41_encode_e4m3_nonneg(float q_mag) {
            if (isnan(q_mag)) return 0x7Fu;
            if (q_mag <= 0.0f) return 0u;
            if (q_mag >= 448.0f) return 0x7Eu;
            const uint qb = as_type<uint>(q_mag);
            if (qb < 0x3C800000u) {
                return uchar(uint(q_mag * 512.0f));
            }
            const uint e = (qb >> 23) - 120u;
            const uint m = (qb >> 20) & 7u;
            return uchar((e << 3) | m);
        }

        inline float v41_decode_e4m3_nonneg(uchar code7) {
            if (code7 == 0u) return 0.0f;
            if (code7 == 0x7Fu) return NAN;
            const uint e = uint(code7) >> 3;
            const uint m = uint(code7) & 7u;
            if (e == 0u) return float(m) * 0x1p-9f;
            return as_type<float>(((e + 120u) << 23) | (m << 20));
        }

        inline uint v41_encode_e2m1_mag(float mag) {
            uint c = 0u;
            if (mag > 0.25f) c = 1u;
            if (mag >= 0.75f) c = 2u;
            if (mag > 1.25f) c = 3u;
            if (mag >= 1.75f) c = 4u;
            if (mag > 2.5f) c = 5u;
            if (mag >= 3.5f) c = 6u;
            if (mag > 5.0f) c = 7u;
            return c;
        }

        inline float v41_decode_e2m1_mag(uint c) {
            constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            return lut[c & 7u];
        }
        """

    /// Bit-exact block-32 E4M3FN / UE8M0 activation quantize-dequantize.
    ///
    /// Uses integer exponent arithmetic for `2^ceil(log2(max(amax, 1e-4) / 448))`
    /// and pure `uint32_t` ties-to-even rounding for both normal and subnormal
    /// E4M3FN values, so fast-math cannot alter any bit.
    private static let fp8ActQuantDequant32Kernel = MLXFast.metalKernel(
        name: "v41_fp8_act_quant_dequant_32",
        inputNames: ["x"],
        outputNames: ["out"],
        source: fp8ActQuantDequant32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp8ActQuantDequant32(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            input.ndim > 0,
            let width = input.shape.last, width > 0, width.isMultiple(of: 32),
            input.size > 0,
            input.dtype == .bfloat16 || input.dtype == .float16 || input.dtype == .float32
        else { return nil }

        let numBlocks = input.size / 32
        let tgCountY = (numBlocks + 3) / 4
        let flat = input.reshaped([numBlocks, 32], stream: stream)
        let out = fp8ActQuantDequant32Kernel(
            [flat],
            template: [("T", input.dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[numBlocks, 32]],
            outputDTypes: [input.dtype],
            stream: stream
        )[0]
        return out.reshaped(input.shape, stream: stream)
    }

    /// Bit-exact block-32 E2M1 / E8M0 indexer activation quantize-dequantize.
    private static let fp4E8M0QuantDequant32Kernel = MLXFast.metalKernel(
        name: "v41_fp4_e8m0_32",
        inputNames: ["x"],
        outputNames: ["out"],
        source: fp4E8M0QuantDequant32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp4E8M0QuantDequant32(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            input.ndim > 0,
            let width = input.shape.last, width > 0, width.isMultiple(of: 32),
            input.size > 0,
            input.dtype == .bfloat16 || input.dtype == .float16 || input.dtype == .float32
        else { return nil }

        let numBlocks = input.size / 32
        let tgCountY = (numBlocks + 3) / 4
        let flat = input.reshaped([numBlocks, 32], stream: stream)
        let out = fp4E8M0QuantDequant32Kernel(
            [flat],
            template: [("T", input.dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[numBlocks, 32]],
            outputDTypes: [input.dtype],
            stream: stream
        )[0]
        return out.reshaped(input.shape, stream: stream)
    }

    /// Bit-exact block-16 E2M1 / E4M3 compressed-KV activation quantize-dequantize.
    private static let fp4E4M3QuantDequant16Kernel = MLXFast.metalKernel(
        name: "v41_fp4_e4m3_16",
        inputNames: ["x"],
        outputNames: ["out"],
        source: fp4E4M3QuantDequant16Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp4E4M3QuantDequant16(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            input.ndim > 0,
            let width = input.shape.last, width > 0, width.isMultiple(of: 16),
            input.size > 0,
            input.dtype == .bfloat16 || input.dtype == .float16 || input.dtype == .float32
        else { return nil }

        let numBlocks = input.size / 16
        // 4 SIMD groups per threadgroup, 2 blocks of 16 per SIMD group = 8 blocks per TG.
        let tgCountY = (numBlocks + 7) / 8
        let flat = input.reshaped([numBlocks, 16], stream: stream)
        let out = fp4E4M3QuantDequant16Kernel(
            [flat],
            template: [("T", input.dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[numBlocks, 16]],
            outputDTypes: [input.dtype],
            stream: stream
        )[0]
        return out.reshaped(input.shape, stream: stream)
    }

    // MARK: - Tier A: Bit-exact packed KV cache pack/unpack kernels

    private static let fp8Pack32Kernel = MLXFast.metalKernel(
        name: "v41_fp8_pack_32",
        inputNames: ["x"],
        outputNames: ["out"],
        source: fp8Pack32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp8Pack32(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            input.ndim > 0,
            let width = input.shape.last, width > 0, width.isMultiple(of: 32),
            input.dtype == .bfloat16 || input.dtype == .float16 || input.dtype == .float32
        else { return nil }

        let rowBytes = width + width / 32
        var outShape = Array(input.shape.dropLast())
        outShape.append(rowBytes)
        if input.size == 0 {
            return MLXArray.zeros(outShape, dtype: .uint8)
        }
        let rows = input.size / width
        let numBlocks = rows * (width / 32)
        let tgCountY = (numBlocks + 3) / 4
        let flat = input.reshaped([rows, width], stream: stream)
        let out = fp8Pack32Kernel(
            [flat],
            template: [("T", input.dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, rowBytes]],
            outputDTypes: [.uint8],
            stream: stream
        )[0]
        return out.reshaped(outShape, stream: stream)
    }

    private static let fp8Unpack32Kernel = MLXFast.metalKernel(
        name: "v41_fp8_unpack_32",
        inputNames: ["packed"],
        outputNames: ["out"],
        source: fp8Unpack32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp8Unpack32(
        _ packed: MLXArray,
        headDimension: Int,
        dtype: DType = .bfloat16,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        let rowBytes = headDimension + headDimension / 32
        guard usesMetal(stream),
            packed.ndim > 0,
            headDimension > 0, headDimension.isMultiple(of: 32),
            packed.shape.last == rowBytes,
            packed.dtype == .uint8,
            dtype == .bfloat16 || dtype == .float16 || dtype == .float32
        else { return nil }

        var outShape = Array(packed.shape.dropLast())
        outShape.append(headDimension)
        if packed.size == 0 {
            return MLXArray.zeros(outShape, dtype: dtype)
        }
        let rows = packed.size / rowBytes
        let numBlocks = rows * (headDimension / 32)
        let tgCountY = (numBlocks + 3) / 4
        let flat = packed.reshaped([rows, rowBytes], stream: stream)
        let out = fp8Unpack32Kernel(
            [flat],
            template: [("T", dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, headDimension]],
            outputDTypes: [dtype],
            stream: stream
        )[0]
        return out.reshaped(outShape, stream: stream)
    }

    private static let fp4E4M3Pack16Kernel = MLXFast.metalKernel(
        name: "v41_fp4_e4m3_pack_16",
        inputNames: ["x"],
        outputNames: ["out"],
        source: fp4E4M3Pack16Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp4E4M3Pack16(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            input.ndim > 0,
            let width = input.shape.last, width > 0, width.isMultiple(of: 16),
            input.dtype == .bfloat16 || input.dtype == .float16 || input.dtype == .float32
        else { return nil }

        let rowBytes = width / 2 + width / 16
        var outShape = Array(input.shape.dropLast())
        outShape.append(rowBytes)
        if input.size == 0 {
            return MLXArray.zeros(outShape, dtype: .uint8)
        }
        let rows = input.size / width
        let numBlocks = rows * (width / 16)
        let tgCountY = (numBlocks + 7) / 8
        let flat = input.reshaped([rows, width], stream: stream)
        let out = fp4E4M3Pack16Kernel(
            [flat],
            template: [("T", input.dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, rowBytes]],
            outputDTypes: [.uint8],
            stream: stream
        )[0]
        return out.reshaped(outShape, stream: stream)
    }

    private static let fp4E4M3Unpack16Kernel = MLXFast.metalKernel(
        name: "v41_fp4_e4m3_unpack_16",
        inputNames: ["packed"],
        outputNames: ["out"],
        source: fp4E4M3Unpack16Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp4E4M3Unpack16(
        _ packed: MLXArray,
        headDimension: Int,
        dtype: DType = .bfloat16,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        let rowBytes = headDimension / 2 + headDimension / 16
        guard usesMetal(stream),
            packed.ndim > 0,
            headDimension > 0, headDimension.isMultiple(of: 16),
            packed.shape.last == rowBytes,
            packed.dtype == .uint8,
            dtype == .bfloat16 || dtype == .float16 || dtype == .float32
        else { return nil }

        var outShape = Array(packed.shape.dropLast())
        outShape.append(headDimension)
        if packed.size == 0 {
            return MLXArray.zeros(outShape, dtype: dtype)
        }
        let rows = packed.size / rowBytes
        let numBlocks = rows * (headDimension / 16)
        let tgCountY = (numBlocks + 7) / 8
        let flat = packed.reshaped([rows, rowBytes], stream: stream)
        let out = fp4E4M3Unpack16Kernel(
            [flat],
            template: [("T", dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, headDimension]],
            outputDTypes: [dtype],
            stream: stream
        )[0]
        return out.reshaped(outShape, stream: stream)
    }

    private static let fp4E8M0Pack32Kernel = MLXFast.metalKernel(
        name: "v41_fp4_e8m0_pack_32",
        inputNames: ["x"],
        outputNames: ["out"],
        source: fp4E8M0Pack32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp4E8M0Pack32(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard usesMetal(stream),
            input.ndim > 0,
            let width = input.shape.last, width > 0, width.isMultiple(of: 32),
            input.dtype == .bfloat16 || input.dtype == .float16 || input.dtype == .float32
        else { return nil }

        let rowBytes = width / 2 + width / 32
        var outShape = Array(input.shape.dropLast())
        outShape.append(rowBytes)
        if input.size == 0 {
            return MLXArray.zeros(outShape, dtype: .uint8)
        }
        let rows = input.size / width
        let numBlocks = rows * (width / 32)
        let tgCountY = (numBlocks + 3) / 4
        let flat = input.reshaped([rows, width], stream: stream)
        let out = fp4E8M0Pack32Kernel(
            [flat],
            template: [("T", input.dtype)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, rowBytes]],
            outputDTypes: [.uint8],
            stream: stream
        )[0]
        return out.reshaped(outShape, stream: stream)
    }

    private static let fp4E8M0Unpack32Kernel = MLXFast.metalKernel(
        name: "v41_fp4_e8m0_unpack_32",
        inputNames: ["packed"],
        outputNames: ["out"],
        source: fp4E8M0Unpack32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func fp4E8M0Unpack32(
        _ packed: MLXArray,
        indexHeadDimension: Int,
        dtype: DType = .bfloat16,
        roundToBFloat16: Bool = false,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        let rowBytes = indexHeadDimension / 2 + indexHeadDimension / 32
        guard usesMetal(stream),
            packed.ndim > 0,
            indexHeadDimension > 0, indexHeadDimension.isMultiple(of: 32),
            packed.shape.last == rowBytes,
            packed.dtype == .uint8,
            dtype == .bfloat16 || dtype == .float16 || dtype == .float32
        else { return nil }

        var outShape = Array(packed.shape.dropLast())
        outShape.append(indexHeadDimension)
        if packed.size == 0 {
            return MLXArray.zeros(outShape, dtype: dtype)
        }
        let rows = packed.size / rowBytes
        let numBlocks = rows * (indexHeadDimension / 32)
        let tgCountY = (numBlocks + 3) / 4
        let flat = packed.reshaped([rows, rowBytes], stream: stream)
        let out = fp4E8M0Unpack32Kernel(
            [flat],
            template: [("T", dtype), ("ROUND_BF16", roundToBFloat16)],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, indexHeadDimension]],
            outputDTypes: [dtype],
            stream: stream
        )[0]
        return out.reshaped(outShape, stream: stream)
    }

    // MARK: - Tier B.1: Single-dispatch tile-64 online-softmax sparse attention

    private static let sparseAttnDecodeKernel = MLXFast.metalKernel(
        name: "v41_sparse_attn_decode",
        inputNames: [
            "queries", "kv", "sinks", "tile_indices", "tile_offsets", "tile_count", "scale",
        ],
        outputNames: ["out"],
        source: sparseAttnDecodeSource,
        ensureRowContiguous: true
    )

    /// The fewest elements an array argument of a kernel here may have:
    /// `metal_kernel` writes a smaller one into the kernel's signature as
    /// `constant` and this many or more as `device`.
    static let kernelArgumentMinimumCount = 8

    /// The tile arguments of ``sparseAttentionToken(query:keysAndValues:sinks:tiles:scale:stream:)``:
    /// the tiles' KV rows one after another, each tile's start and the last
    /// tile's end, and the number of tiles.
    ///
    /// Both arrays are padded to ``kernelArgumentMinimumCount`` entries
    /// whatever the tiles, and the kernel reads `count` tiles, never the
    /// padding. Unpadded, a token naming fewer than eight KV rows (a prefill's
    /// first few) and one naming more gave the kernel two different
    /// sources under one name. MLX then clears its cached library and builds
    /// the other (`Device::clear_library`), dropping its reference to the
    /// pipeline that dispatches already queued were encoded with. Every
    /// attention block of a long prefill did that within one evaluation, and
    /// on the M1 Max the 983-id block ended in a GPU address fault, or in a
    /// non-finite router score when taken in passes
    /// (`docs/experiments/2026-12-17-v41-long-prefill-regression.md`).
    ///
    /// - Returns: `nil` when a tile is empty or holds more than 64 rows.
    static func sparseAttentionTileArguments(
        _ tiles: [[Int]]
    ) -> (indices: [Int32], offsets: [Int32], count: Int32)? {
        let minimum = kernelArgumentMinimumCount
        var indices = [Int32]()
        var offsets = [Int32]()
        offsets.reserveCapacity(Swift.max(tiles.count + 1, minimum))
        offsets.append(0)
        for tile in tiles {
            guard !tile.isEmpty, tile.count <= 64 else { return nil }
            for index in tile { indices.append(Int32(index)) }
            offsets.append(Int32(indices.count))
        }
        let count = Int32(tiles.count)
        let end = offsets[offsets.count - 1]
        indices.append(contentsOf: repeatElement(0, count: Swift.max(0, minimum - indices.count)))
        offsets.append(contentsOf: repeatElement(end, count: Swift.max(0, minimum - offsets.count)))
        return (indices, offsets, count)
    }

    /// Single-token sparse attention over non-empty tiles of at most 64 slots each.
    ///
    /// - Parameters:
    ///   - query: `[heads, dimension]` floating point.
    ///   - keysAndValues: `[rows, dimension]` floating point.
    ///   - sinks: `[heads]` float32.
    ///   - tiles: non-empty list of non-empty tiles (`<= 64` valid KV row indices each).
    /// - Returns: `[heads, dimension]` float32, or `nil` when falling back.
    static func sparseAttentionToken(
        query: MLXArray,
        keysAndValues: MLXArray,
        sinks: MLXArray,
        tiles: [[Int]],
        scale: Float,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.attn), usesMetal(stream),
            query.ndim == 2, keysAndValues.ndim == 2, sinks.ndim == 1,
            query.dtype.isFloatingPoint, keysAndValues.dtype.isFloatingPoint,
            !tiles.isEmpty
        else { return nil }

        let heads = query.shape[0]
        let dimension = query.shape[1]
        guard heads > 0, dimension > 0, dimension <= 1024,
            keysAndValues.shape[1] == dimension,
            sinks.shape[0] == heads
        else { return nil }

        guard let arguments = sparseAttentionTileArguments(tiles) else { return nil }

        let tg: Int
        if dimension <= 64 {
            tg = 64
        } else if dimension <= 128 {
            tg = 128
        } else {
            tg = 256
        }
        let slots = (dimension + tg - 1) / tg
        let sinks32 = sinks.dtype == .float32 ? sinks : sinks.asType(.float32)
        return sparseAttnDecodeKernel(
            [
                query,
                keysAndValues,
                sinks32,
                MLXArray(arguments.indices),
                MLXArray(arguments.offsets),
                MLXArray(arguments.count),
                MLXArray(scale),
            ],
            template: [
                ("T_Q", query.dtype), ("T_KV", keysAndValues.dtype),
                ("TG", tg), ("SLOTS", slots),
            ],
            grid: (tg, heads, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[heads, dimension]],
            outputDTypes: [.float32],
            stream: stream
        )[0]
    }

    // MARK: - Tier B.2: Direct BF16/F32 matvec kernels (wo_a, head, router)

    /// Grouped matvec `out[t, g * rank + r] = sum_d x[t, g, d] * w[g * rank + r, d]`
    /// reading bfloat16/float32 weights directly and accumulating in float32.
    private static let groupedBF16MatvecKernel = MLXFast.metalKernel(
        name: "v41_grouped_bf16_matvec",
        inputNames: ["x", "w", "rank"],
        outputNames: ["out"],
        source: groupedBF16MatvecSource,
        ensureRowContiguous: true
    )

    static func groupedBF16Matvec(
        _ grouped: MLXArray,
        weight: MLXArray,
        groups: Int,
        rank: Int,
        outputDType: DType = .bfloat16,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.matvec), usesMetal(stream),
            grouped.ndim == 3, weight.ndim == 2,
            grouped.dtype.isFloatingPoint, weight.dtype.isFloatingPoint,
            outputDType.isFloatingPoint
        else { return nil }

        let tokens = grouped.shape[0]
        let totalRows = groups * rank
        guard tokens >= 1, tokens <= 4, groups > 0, rank > 0,
            grouped.shape[1] == groups,
            weight.shape[0] == totalRows,
            weight.shape[1] == grouped.shape[2],
            weight.shape[1] > 0
        else { return nil }

        let tgCountY = (totalRows + 7) / 8
        return groupedBF16MatvecKernel(
            [grouped, weight, MLXArray(Int32(rank))],
            template: [("T_X", grouped.dtype), ("T_W", weight.dtype), ("T_OUT", outputDType)],
            grid: (128, tgCountY, tokens),
            threadGroup: (128, 1, 1),
            outputShapes: [[tokens, totalRows]],
            outputDTypes: [outputDType],
            stream: stream
        )[0]
    }

    /// Direct `y = x @ W^T` accumulating in float32 without materializing a
    /// float32 copy of `W`. Used by `DeepSeekV41Head` and `DeepSeekV41Router`.
    private static let bf16MatvecF32Kernel = MLXFast.metalKernel(
        name: "v41_bf16_matvec_f32",
        inputNames: ["x", "w"],
        outputNames: ["out"],
        source: bf16MatvecF32Source,
        ensureRowContiguous: true
    )

    static func bf16MatvecF32(
        _ x: MLXArray,
        weight: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.matvec), usesMetal(stream),
            x.ndim == 2, weight.ndim == 2,
            x.dtype.isFloatingPoint, weight.dtype.isFloatingPoint
        else { return nil }

        let tokens = x.shape[0]
        let outFeatures = weight.shape[0]
        let inFeatures = weight.shape[1]
        guard tokens >= 1, tokens <= 4,
            outFeatures > 0, inFeatures > 0,
            x.shape[1] == inFeatures
        else { return nil }

        let tgCountY = (outFeatures + 7) / 8
        return bf16MatvecF32Kernel(
            [x, weight],
            template: [("T_X", x.dtype), ("T_W", weight.dtype)],
            grid: (128, tgCountY, tokens),
            threadGroup: (128, 1, 1),
            outputShapes: [[tokens, outFeatures]],
            outputDTypes: [.float32],
            stream: stream
        )[0]
    }

    // MARK: - Tier B.3: Fused mHC suite

    /// Fused `F.linear(x.flatten().float(), hc_fn) * rsqrt(mean(x^2) + norm_eps)`.
    /// One 256-thread threadgroup per `(row, token)` saturates GPU bandwidth on
    /// `hc_*_fn` while computing `sum(x^2)` in the same pass with zero F32 copy.
    private static let mhcProjectRMSKernel = MLXFast.metalKernel(
        name: "v41_mhc_project_rms",
        inputNames: ["stream", "fn", "norm_eps"],
        outputNames: ["projected"],
        source: mhcProjectRMSSource,
        ensureRowContiguous: true
    )

    /// Fused `hc_split_sinkhorn`: split, sigmoid/scale/base, row softmax + 20
    /// Sinkhorn iterations in one SIMD group per token.
    private static let mhcSinkhornKernel = MLXFast.metalKernel(
        name: "v41_mhc_mixes_sinkhorn",
        inputNames: ["projected", "scale", "base", "eps", "iterations"],
        outputNames: ["pre_out", "post_out", "comb_out"],
        source: mhcSinkhornSource,
        ensureRowContiguous: true
    )

    static func mhcMixesSinkhorn(
        stream residual: MLXArray,
        function: MLXArray,
        scale: MLXArray,
        base: MLXArray,
        multiplicity: Int,
        iterations: Int,
        epsilon: Float,
        normEpsilon: Float,
        deviceStream: StreamOrDevice = .default
    ) -> (pre: MLXArray, post: MLXArray, combination: MLXArray)? {
        guard isFusedGroupEnabled(.mhc), usesMetal(deviceStream),
            multiplicity >= 1, multiplicity <= 8, iterations >= 1,
            residual.ndim == 3, residual.shape[1] == multiplicity,
            residual.dtype.isFloatingPoint, function.dtype.isFloatingPoint,
            scale.dtype.isFloatingPoint, base.dtype.isFloatingPoint
        else { return nil }

        let tokens = residual.shape[0]
        let hidden = residual.shape[2]
        let flattenedWidth = multiplicity * hidden
        let mixedWidth = multiplicity * (multiplicity + 2)
        guard tokens >= 1, hidden > 0,
            function.shape == [mixedWidth, flattenedWidth],
            scale.shape == [3], base.shape == [mixedWidth]
        else { return nil }

        let flat = residual.reshaped([tokens, flattenedWidth], stream: deviceStream)
        let projected: MLXArray
        if tokens <= 16 {
            projected = mhcProjectRMSKernel(
                [flat, function, MLXArray(normEpsilon)],
                template: [("T_S", residual.dtype), ("T_F", function.dtype)],
                grid: (256, mixedWidth, tokens),
                threadGroup: (256, 1, 1),
                outputShapes: [[tokens, mixedWidth]],
                outputDTypes: [.float32],
                stream: deviceStream
            )[0]
        } else {
            let flat32 = flat.asType(.float32)
            let invRMS = rsqrt(
                mean(flat32 * flat32, axis: -1, keepDims: true) + normEpsilon)
            projected = k3Linear(flat32, function.asType(.float32)) * invRMS
        }

        let outputs = mhcSinkhornKernel(
            [projected, scale, base, MLXArray(epsilon), MLXArray(Int32(iterations))],
            template: [("T_SC", scale.dtype), ("T_B", base.dtype), ("M", multiplicity)],
            grid: (32, tokens, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [tokens, multiplicity],
                [tokens, multiplicity],
                [tokens, multiplicity, multiplicity],
            ],
            outputDTypes: [.float32, .float32, .float32],
            stream: deviceStream
        )
        return (outputs[0], outputs[1], outputs[2])
    }

    /// Fused `RMSNorm(hc_pre(stream, pre_mix), weight, eps)` in one dispatch,
    /// preserving the intermediate `stream.dtype` rounding of `hc_pre`.
    private static let mhcContractRMSNormKernel = MLXFast.metalKernel(
        name: "v41_mhc_contract_rmsnorm",
        inputNames: ["stream", "pre_mix", "weight", "eps"],
        outputNames: ["out"],
        source: mhcContractRMSNormSource,
        ensureRowContiguous: true
    )

    static func mhcContractRMSNorm(
        stream residual: MLXArray,
        preMix: MLXArray,
        weight: MLXArray,
        epsilon: Float,
        deviceStream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.mhc), usesMetal(deviceStream),
            residual.ndim == 3, preMix.ndim == 2, weight.ndim == 1,
            residual.dtype.isFloatingPoint, preMix.dtype.isFloatingPoint,
            weight.dtype.isFloatingPoint
        else { return nil }

        let tokens = residual.shape[0]
        let multiplicity = residual.shape[1]
        let hidden = residual.shape[2]
        guard tokens >= 1, multiplicity >= 1, multiplicity <= 8, hidden > 0,
            preMix.shape == [tokens, multiplicity],
            weight.shape[0] == hidden
        else { return nil }

        let cached = hidden <= 256 * 24
        return mhcContractRMSNormKernel(
            [residual, preMix, weight, MLXArray(epsilon)],
            template: [
                ("T_S", residual.dtype), ("T_P", preMix.dtype), ("T_W", weight.dtype),
                ("M", multiplicity), ("CACHED", cached),
            ],
            grid: (256, tokens, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[tokens, hidden]],
            outputDTypes: [residual.dtype],
            stream: deviceStream
        )[0]
    }

    /// Fused `hc_post`: `out[t, j, d] = T_B(post[t, j] * branch[t, d] + sum_i comb[t, i, j] * residual[t, i, d])`.
    /// Eliminates `[tokens, M, M, D]` float32 materializations.
    private static let mhcExpandKernel = MLXFast.metalKernel(
        name: "v41_mhc_expand",
        inputNames: ["branch", "residual", "post", "comb"],
        outputNames: ["out"],
        source: mhcExpandSource,
        ensureRowContiguous: true
    )

    static func mhcExpand(
        branch: MLXArray,
        residual: MLXArray,
        post: MLXArray,
        combination: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.mhc), usesMetal(stream),
            branch.ndim == 2, residual.ndim == 3,
            branch.dtype.isFloatingPoint, residual.dtype.isFloatingPoint
        else { return nil }

        let tokens = residual.shape[0]
        let multiplicity = residual.shape[1]
        let hidden = residual.shape[2]
        guard tokens >= 1, multiplicity >= 1, multiplicity <= 8, hidden > 0,
            branch.shape == [tokens, hidden],
            post.shape == [tokens, multiplicity],
            combination.shape == [tokens, multiplicity, multiplicity]
        else { return nil }

        let post32 = post.dtype == .float32 ? post : post.asType(.float32)
        let comb32 = combination.dtype == .float32 ? combination : combination.asType(.float32)
        let tg = Swift.min(256, Swift.max(32, ((hidden + 31) / 32) * 32))
        let gridX = ((hidden + tg - 1) / tg) * tg
        return mhcExpandKernel(
            [branch, residual, post32, comb32],
            template: [("T_B", branch.dtype), ("T_R", residual.dtype), ("M", multiplicity)],
            grid: (gridX, tokens, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[tokens, multiplicity, hidden]],
            outputDTypes: [branch.dtype],
            stream: stream
        )[0]
    }

    // MARK: - Tier B.4: Fused MoE SwiGLU + clamp + weight + FP8 quant & Fused RoPE tail

    private static let moeSwiGLUFP8Quant32Kernel = MLXFast.metalKernel(
        name: "v41_moe_swiglu_fp8_quant_32",
        inputNames: ["gate", "up", "routing_weights", "swiglu_limit"],
        outputNames: ["out"],
        source: moeSwiGLUFP8Quant32Source,
        header: activationQuantHeader,
        ensureRowContiguous: true
    )

    static func moeSwiGLUFP8Quant32(
        gate: MLXArray,
        up: MLXArray,
        routingWeights: MLXArray?,
        swiGLULimit: Float,
        outputDType: DType,
        quantizeFP8: Bool,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.moe), usesMetal(stream),
            gate.ndim == 2, up.ndim == 2, gate.shape == up.shape,
            gate.dtype == up.dtype, gate.dtype.isFloatingPoint,
            outputDType == .bfloat16 || outputDType == .float16 || outputDType == .float32
        else { return nil }

        let rows = gate.shape[0]
        let width = gate.shape[1]
        guard rows > 0, width > 0, width.isMultiple(of: 32) else { return nil }

        let hasWeight = routingWeights != nil
        let weightsArg: MLXArray
        if let routingWeights {
            guard routingWeights.ndim == 1, routingWeights.shape[0] == rows else { return nil }
            weightsArg = routingWeights.dtype == .float32
                ? routingWeights : routingWeights.asType(.float32)
        } else {
            weightsArg = MLXArray([Float(1.0)])
        }

        let numBlocks = rows * (width / 32)
        let tgCountY = (numBlocks + 3) / 4
        return moeSwiGLUFP8Quant32Kernel(
            [gate, up, weightsArg, MLXArray(swiGLULimit)],
            template: [
                ("T_IN", gate.dtype), ("T_OUT", outputDType),
                ("HAS_WEIGHT", hasWeight), ("DO_FP8_QUANT", quantizeFP8),
            ],
            grid: (128, tgCountY, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, width]],
            outputDTypes: [outputDType],
            stream: stream
        )[0]
    }

    /// Fused trailing-channel adjacent-pair RoPE (copies prefix `0..<head_width`
    /// and rotates trailing `2 * half` channels in one dispatch).
    private static let ropeTailKernel = MLXFast.metalKernel(
        name: "v41_rope_tail",
        inputNames: ["x", "cosines", "sines", "head_width"],
        outputNames: ["out"],
        source: ropeTailSource,
        ensureRowContiguous: true
    )

    static func ropeTail(
        _ input: MLXArray,
        cosines: MLXArray,
        sines: MLXArray,
        rotaryDimension: Int,
        stream: StreamOrDevice = .default
    ) -> MLXArray? {
        guard isFusedGroupEnabled(.attn), usesMetal(stream),
            input.ndim >= 2, input.dtype.isFloatingPoint,
            let width = input.shape.last, width >= rotaryDimension,
            rotaryDimension > 0, rotaryDimension.isMultiple(of: 2)
        else { return nil }

        let tokens = input.shape[0]
        let half = rotaryDimension / 2
        guard tokens >= 1,
            cosines.shape == [tokens, half], sines.shape == [tokens, half]
        else { return nil }

        let vectorsPerToken = input.size / (tokens * width)
        guard vectorsPerToken >= 1 else { return nil }

        let headWidth = width - rotaryDimension
        let workWidth = headWidth + half
        let tg = Swift.min(256, Swift.max(32, ((workWidth + 31) / 32) * 32))
        let gridX = ((workWidth + tg - 1) / tg) * tg

        let flat = input.reshaped([tokens, vectorsPerToken, width], stream: stream)
        let out = ropeTailKernel(
            [flat, cosines, sines, MLXArray(Int32(headWidth))],
            template: [("T", input.dtype)],
            grid: (gridX, vectorsPerToken, tokens),
            threadGroup: (tg, 1, 1),
            outputShapes: [[tokens, vectorsPerToken, width]],
            outputDTypes: [input.dtype],
            stream: stream
        )[0]
        return out.reshaped(input.shape, stream: stream)
    }
}

// MARK: - Kernel bodies

/// The bodies of the fused kernels above, shared with the native layer chain
/// (`DeepSeekV41NativeChainKernels`), which compiles the same text so the two
/// paths run one arithmetic.
extension DeepSeekV41MetalKernels {
    static let fp8ActQuantDequant32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint num_blocks = uint(x_shape[0]);
            if (block >= num_blocks) return;

            const uint idx = block * 32u + lane;
            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = T(NAN);
                return;
            }

            const float amax = simd_max(metal::abs(xf));
            const float floored = (amax > 1e-4f) ? amax : 1e-4f;
            // 448 = 1.75 * 2^8 (mantissa 0x600000). For every positive normal
            // float32, ceil(log2(floored / 448)) matches IEEE float32 division
            // with zero rounding ambiguity at the 1.75 * 2^k boundary.
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00600000u) ? 7u : 8u);
            const float scale = as_type<float>(scale_exp << 23);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 448.0f);
            float q_mag = v41_round_e4m3_rne_nonneg(mag);
            q_mag = metal::min(q_mag, 448.0f);
            const float sgn = (xf > 0.0f) ? 1.0f : ((xf < 0.0f) ? -1.0f : 0.0f);
            out[idx] = T(sgn * q_mag * scale);
            """

    static let fp4E8M0QuantDequant32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint num_blocks = uint(x_shape[0]);
            if (block >= num_blocks) return;

            const uint idx = block * 32u + lane;
            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = T(NAN);
                return;
            }

            const float amax = simd_max(metal::abs(xf));
            // Floor = 6 * 2^-126 = 1.5 * 2^-124 (bits = 0x01C00000).
            const float min_amax = as_type<float>(0x01C00000u);
            const float floored = (amax > min_amax) ? amax : min_amax;
            // 6 = 1.5 * 2^2 (mantissa 0x400000). Exact integer power-of-two ceil.
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00400000u) ? 1u : 2u);
            const float scale = as_type<float>(scale_exp << 23);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 6.0f);
            const float q_mag = v41_round_e2m1_rne_nonneg(mag);
            const float sgn = (xf > 0.0f) ? 1.0f : ((xf < 0.0f) ? -1.0f : 0.0f);
            out[idx] = T(sgn * q_mag * scale);
            """

    static let fp4E4M3QuantDequant16Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint half_idx = lane >> 4;     // 0 or 1 within SIMD group
            const uint sublane = lane & 15u;     // 0..15 within block
            const uint block = (threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup) * 2u + half_idx;
            const uint num_blocks = uint(x_shape[0]);
            const bool valid = (block < num_blocks);
            const uint idx = block * 16u + sublane;

            const float xf = valid ? float(x[idx]) : 0.0f;
            int nf = (valid && (isnan(xf) || isinf(xf))) ? 1 : 0;
            nf |= simd_shuffle_xor(nf, 8u);
            nf |= simd_shuffle_xor(nf, 4u);
            nf |= simd_shuffle_xor(nf, 2u);
            nf |= simd_shuffle_xor(nf, 1u);

            float amax = metal::abs(xf);
            amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 1u));

            if (!valid) return;
            if (nf != 0) {
                out[idx] = T(NAN);
                return;
            }

            // Floor = 6 * 2^-9 = 0.01171875f.
            const float floored = (amax > 0.01171875f) ? amax : 0.01171875f;
            const float ratio = metal::precise::divide(floored, 6.0f);
            const float scale = v41_round_e4m3_rne_nonneg(ratio);
            const float norm = metal::precise::divide(xf, scale);
            const float mag = metal::min(metal::abs(norm), 6.0f);
            const float q_mag = v41_round_e2m1_rne_nonneg(mag);
            const float sgn = (xf > 0.0f) ? 1.0f : ((xf < 0.0f) ? -1.0f : 0.0f);
            out[idx] = T(sgn * q_mag * scale);
            """

    static let fp8Pack32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint rows = uint(x_shape[0]);
            const uint D = uint(x_shape[1]);
            const uint blocks_per_row = D >> 5;
            const uint num_blocks = rows * blocks_per_row;
            if (block >= num_blocks) return;

            const uint row = block / blocks_per_row;
            const uint b = block % blocks_per_row;
            const ulong idx = ulong(row) * ulong(D) + ulong(b * 32u + lane);
            const ulong row_bytes = ulong(D + blocks_per_row);
            const ulong row_base = ulong(row) * row_bytes;

            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                out[row_base + b * 32u + lane] = 0x7Fu;
                if (lane == 0u) out[row_base + D + b] = 0xFFu;
                return;
            }

            const float amax = simd_max(metal::abs(xf));
            const float floored = (amax > 1e-4f) ? amax : 1e-4f;
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00600000u) ? 7u : 8u);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 448.0f);
            float q_mag = v41_round_e4m3_rne_nonneg(mag);
            q_mag = metal::min(q_mag, 448.0f);
            const uchar code = v41_encode_e4m3_nonneg(q_mag) | ((xf < 0.0f) ? 0x80u : 0u);
            out[row_base + b * 32u + lane] = code;
            if (lane == 0u) {
                out[row_base + D + b] = uchar(scale_exp);
            }
            """

    static let fp8Unpack32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint rows = uint(packed_shape[0]);
            const uint row_bytes = uint(packed_shape[1]);
            const uint blocks_per_row = row_bytes / 33u;
            const uint D = blocks_per_row << 5;
            const uint num_blocks = rows * blocks_per_row;
            if (block >= num_blocks) return;

            const uint row = block / blocks_per_row;
            const uint b = block % blocks_per_row;
            const ulong row_base = ulong(row) * ulong(row_bytes);
            const ulong out_idx = ulong(row) * ulong(D) + ulong(b * 32u + lane);

            const uchar s = packed[row_base + D + b];
            const uchar code = packed[row_base + b * 32u + lane];
            if (s == 0xFFu || (code & 0x7Fu) == 0x7Fu) {
                out[out_idx] = T(NAN);
                return;
            }
            const float scale = as_type<float>(uint(s) << 23);
            const float q_mag = v41_decode_e4m3_nonneg(code & 0x7Fu);
            const float sgn = (code & 0x80u) ? -1.0f : 1.0f;
            out[out_idx] = T(sgn * q_mag * scale);
            """

    static let fp4E4M3Pack16Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint half_idx = lane >> 4;
            const uint sublane = lane & 15u;
            const uint block = (threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup) * 2u + half_idx;
            const uint rows = uint(x_shape[0]);
            const uint D = uint(x_shape[1]);
            const uint blocks_per_row = D >> 4;
            const uint num_blocks = rows * blocks_per_row;
            const bool valid = (block < num_blocks);
            const uint row = valid ? (block / blocks_per_row) : 0u;
            const uint b = valid ? (block % blocks_per_row) : 0u;
            const ulong idx = valid ? (ulong(row) * ulong(D) + ulong(b * 16u + sublane)) : 0ul;

            const float xf = valid ? float(x[idx]) : 0.0f;
            int nf = (valid && (isnan(xf) || isinf(xf))) ? 1 : 0;
            nf |= simd_shuffle_xor(nf, 8u);
            nf |= simd_shuffle_xor(nf, 4u);
            nf |= simd_shuffle_xor(nf, 2u);
            nf |= simd_shuffle_xor(nf, 1u);

            float amax = metal::abs(xf);
            amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 1u));

            const float floored = (amax > 0.01171875f) ? amax : 0.01171875f;
            const float ratio = metal::precise::divide(floored, 6.0f);
            const float scale = metal::min(v41_round_e4m3_rne_nonneg(ratio), 448.0f);
            const float norm = metal::precise::divide(xf, scale);
            const float mag = metal::min(metal::abs(norm), 6.0f);
            const uint nib = v41_encode_e2m1_mag(mag) | ((xf < 0.0f) ? 8u : 0u);
            const uint partner = simd_shuffle_xor(nib, 1u);

            if (!valid) return;
            const ulong row_bytes = ulong((D >> 1) + blocks_per_row);
            const ulong row_base = ulong(row) * row_bytes;
            if (nf != 0) {
                if ((sublane & 1u) == 0u) out[row_base + b * 8u + (sublane >> 1)] = 0u;
                if (sublane == 0u) out[row_base + (D >> 1) + b] = 0x7Fu;
                return;
            }
            if ((sublane & 1u) == 0u) {
                out[row_base + b * 8u + (sublane >> 1)] = uchar((nib & 0xFu) | ((partner & 0xFu) << 4));
            }
            if (sublane == 0u) {
                out[row_base + (D >> 1) + b] = v41_encode_e4m3_nonneg(scale);
            }
            """

    static let fp4E4M3Unpack16Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint half_idx = lane >> 4;
            const uint sublane = lane & 15u;
            const uint block = (threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup) * 2u + half_idx;
            const uint rows = uint(packed_shape[0]);
            const uint row_bytes = uint(packed_shape[1]);
            const uint blocks_per_row = row_bytes / 9u;
            const uint D = blocks_per_row << 4;
            const uint num_blocks = rows * blocks_per_row;
            if (block >= num_blocks) return;

            const uint row = block / blocks_per_row;
            const uint b = block % blocks_per_row;
            const ulong row_base = ulong(row) * ulong(row_bytes);
            const ulong out_idx = ulong(row) * ulong(D) + ulong(b * 16u + sublane);

            const uchar sb = packed[row_base + (D >> 1) + b];
            if (sb == 0x7Fu) {
                out[out_idx] = T(NAN);
                return;
            }
            const float scale = v41_decode_e4m3_nonneg(sb & 0x7Fu);
            const uchar byte_val = packed[row_base + b * 8u + (sublane >> 1)];
            const uint nib = (sublane & 1u) ? (uint(byte_val) >> 4) : (uint(byte_val) & 0xFu);
            const float q_mag = v41_decode_e2m1_mag(nib);
            const float sgn = (nib & 8u) ? -1.0f : 1.0f;
            out[out_idx] = T(sgn * q_mag * scale);
            """

    static let fp4E8M0Pack32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint rows = uint(x_shape[0]);
            const uint D = uint(x_shape[1]);
            const uint blocks_per_row = D >> 5;
            const uint num_blocks = rows * blocks_per_row;
            if (block >= num_blocks) return;

            const uint row = block / blocks_per_row;
            const uint b = block % blocks_per_row;
            const ulong idx = ulong(row) * ulong(D) + ulong(b * 32u + lane);
            const ulong row_bytes = ulong((D >> 1) + blocks_per_row);
            const ulong row_base = ulong(row) * row_bytes;

            const float xf = float(x[idx]);
            if (simd_any(isnan(xf) || isinf(xf))) {
                if ((lane & 1u) == 0u) out[row_base + b * 16u + (lane >> 1)] = 0u;
                if (lane == 0u) out[row_base + (D >> 1) + b] = 0xFFu;
                return;
            }

            const float amax = simd_max(metal::abs(xf));
            const float min_amax = as_type<float>(0x01C00000u);
            const float floored = (amax > min_amax) ? amax : min_amax;
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00400000u) ? 1u : 2u);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 6.0f);
            const uint nib = v41_encode_e2m1_mag(mag) | ((xf < 0.0f) ? 8u : 0u);
            const uint partner = simd_shuffle_xor(nib, 1u);
            if ((lane & 1u) == 0u) {
                out[row_base + b * 16u + (lane >> 1)] = uchar((nib & 0xFu) | ((partner & 0xFu) << 4));
            }
            if (lane == 0u) {
                out[row_base + (D >> 1) + b] = uchar(scale_exp);
            }
            """

    static let fp4E8M0Unpack32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint rows = uint(packed_shape[0]);
            const uint row_bytes = uint(packed_shape[1]);
            const uint blocks_per_row = row_bytes / 17u;
            const uint D = blocks_per_row << 5;
            const uint num_blocks = rows * blocks_per_row;
            if (block >= num_blocks) return;

            const uint row = block / blocks_per_row;
            const uint b = block % blocks_per_row;
            const ulong row_base = ulong(row) * ulong(row_bytes);
            const ulong out_idx = ulong(row) * ulong(D) + ulong(b * 32u + lane);

            const uchar s = packed[row_base + (D >> 1) + b];
            if (s == 0xFFu) {
                out[out_idx] = T(NAN);
                return;
            }
            const float scale = as_type<float>(uint(s) << 23);
            const uchar byte_val = packed[row_base + b * 16u + (lane >> 1)];
            const uint nib = (lane & 1u) ? (uint(byte_val) >> 4) : (uint(byte_val) & 0xFu);
            const float q_mag = v41_decode_e2m1_mag(nib);
            const float sgn = (nib & 8u) ? -1.0f : 1.0f;
            if (ROUND_BF16) {
                out[out_idx] = T(float(bfloat(sgn * q_mag * scale)));
            } else {
                out[out_idx] = T(sgn * q_mag * scale);
            }
            """

    static let sparseAttnDecodeSource = """
            constexpr int NUM_SIMDS = TG / 32;

            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint h = threadgroup_position_in_grid.y;

            const int D = queries_shape[1];
            const int num_tiles = tile_count;
            const uint q_base = h * uint(D);

            float q_reg[SLOTS];
            float acc_reg[SLOTS];
            for (int k = 0; k < SLOTS; ++k) {
                const int d = int(tid) + k * TG;
                q_reg[k] = (d < D) ? float(queries[q_base + uint(d)]) : 0.0f;
                acc_reg[k] = 0.0f;
            }

            threadgroup float tg_partial[8][NUM_SIMDS];
            threadgroup float tg_scores[64];
            threadgroup float tg_weights[64];
            threadgroup float tg_tile_max;
            threadgroup float tg_tile_sum;

            float running_max = -1e30f;
            float sum_exp = 0.0f;

            for (int tile = 0; tile < num_tiles; ++tile) {
                const int t_start = tile_offsets[tile];
                const int t_end = tile_offsets[tile + 1];
                const int t_len = t_end - t_start;

                // Score pass: up to 8 KV slots per threadgroup barrier.
                for (int s0 = 0; s0 < t_len; s0 += 8) {
                    const int batch = metal::min(8, t_len - s0);
                    for (int b = 0; b < batch; ++b) {
                        const uint row_base = uint(tile_indices[t_start + s0 + b]) * uint(D);
                        float p = 0.0f;
                        for (int k = 0; k < SLOTS; ++k) {
                            const int d = int(tid) + k * TG;
                            if (d < D) {
                                p = metal::fma(q_reg[k], float(kv[row_base + uint(d)]), p);
                            }
                        }
                        const float sg_sum = simd_sum(p);
                        if (lane == 0u) {
                            tg_partial[b][sg] = sg_sum;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (int(tid) < batch) {
                        float total = 0.0f;
                        for (int r = 0; r < NUM_SIMDS; ++r) {
                            total += tg_partial[tid][r];
                        }
                        tg_scores[s0 + int(tid)] = total * scale;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Online softmax update with per-tile bfloat16 weight rounding
                // in the numerator and float32 exponentials in the denominator.
                if (sg == 0u) {
                    float local_max = -1e30f;
                    for (int s = int(lane); s < t_len; s += 32) {
                        local_max = metal::max(local_max, tg_scores[s]);
                    }
                    const float tmax = simd_max(local_max);
                    const float new_max = metal::max(running_max, tmax);
                    float local_sum = 0.0f;
                    for (int s = int(lane); s < t_len; s += 32) {
                        const float e = metal::precise::exp(tg_scores[s] - new_max);
                        local_sum += e;
                        tg_weights[s] = float(bfloat(e));
                    }
                    const float tsum = simd_sum(local_sum);
                    if (lane == 0u) {
                        tg_tile_max = new_max;
                        tg_tile_sum = tsum;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float new_max = tg_tile_max;
                const float rescale = metal::precise::exp(running_max - new_max);
                sum_exp = sum_exp * rescale + tg_tile_sum;
                running_max = new_max;
                for (int k = 0; k < SLOTS; ++k) {
                    acc_reg[k] *= rescale;
                }

                // Value accumulation: KV rows are still warm in L1.
                for (int s = 0; s < t_len; ++s) {
                    const float w = tg_weights[s];
                    const uint row_base = uint(tile_indices[t_start + s]) * uint(D);
                    for (int k = 0; k < SLOTS; ++k) {
                        const int d = int(tid) + k * TG;
                        if (d < D) {
                            acc_reg[k] = metal::fma(w, float(kv[row_base + uint(d)]), acc_reg[k]);
                        }
                    }
                }
            }

            const float denom = sum_exp + metal::precise::exp(sinks[h] - running_max);
            for (int k = 0; k < SLOTS; ++k) {
                const int d = int(tid) + k * TG;
                if (d < D) {
                    out[q_base + uint(d)] = metal::precise::divide(acc_reg[k], denom);
                }
            }
            """

    static let groupedBF16MatvecSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint r_base = (threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup) * 2u;
            const uint t = threadgroup_position_in_grid.z;
            const uint total_rows = uint(w_shape[0]);
            if (r_base >= total_rows) return;

            const uint D = uint(w_shape[1]);
            const uint G = uint(x_shape[1]);
            const uint R = uint(rank);
            const uint g0 = r_base / R;
            const bool has_r1 = (r_base + 1u < total_rows);
            const uint g1 = has_r1 ? ((r_base + 1u) / R) : g0;
            const bool same_group = has_r1 && (g0 == g1);

            const uint x0_base = (t * G + g0) * D;
            const uint x1_base = (t * G + g1) * D;
            const uint w0_base = r_base * D;
            const uint w1_base = (r_base + 1u) * D;

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const uint d_vec = D & ~3u;

            if (same_group) {
                for (uint d = lane * 4u; d < d_vec; d += 128u) {
                    const float xv0 = float(x[x0_base + d]);
                    const float xv1 = float(x[x0_base + d + 1u]);
                    const float xv2 = float(x[x0_base + d + 2u]);
                    const float xv3 = float(x[x0_base + d + 3u]);

                    acc0 = metal::fma(xv0, float(w[w0_base + d]), acc0);
                    acc0 = metal::fma(xv1, float(w[w0_base + d + 1u]), acc0);
                    acc0 = metal::fma(xv2, float(w[w0_base + d + 2u]), acc0);
                    acc0 = metal::fma(xv3, float(w[w0_base + d + 3u]), acc0);

                    acc1 = metal::fma(xv0, float(w[w1_base + d]), acc1);
                    acc1 = metal::fma(xv1, float(w[w1_base + d + 1u]), acc1);
                    acc1 = metal::fma(xv2, float(w[w1_base + d + 2u]), acc1);
                    acc1 = metal::fma(xv3, float(w[w1_base + d + 3u]), acc1);
                }
                for (uint d = d_vec + lane; d < D; d += 32u) {
                    const float xv = float(x[x0_base + d]);
                    acc0 = metal::fma(xv, float(w[w0_base + d]), acc0);
                    acc1 = metal::fma(xv, float(w[w1_base + d]), acc1);
                }
            } else {
                for (uint d = lane * 4u; d < d_vec; d += 128u) {
                    acc0 = metal::fma(float(x[x0_base + d]), float(w[w0_base + d]), acc0);
                    acc0 = metal::fma(float(x[x0_base + d + 1u]), float(w[w0_base + d + 1u]), acc0);
                    acc0 = metal::fma(float(x[x0_base + d + 2u]), float(w[w0_base + d + 2u]), acc0);
                    acc0 = metal::fma(float(x[x0_base + d + 3u]), float(w[w0_base + d + 3u]), acc0);
                    if (has_r1) {
                        acc1 = metal::fma(float(x[x1_base + d]), float(w[w1_base + d]), acc1);
                        acc1 = metal::fma(float(x[x1_base + d + 1u]), float(w[w1_base + d + 1u]), acc1);
                        acc1 = metal::fma(float(x[x1_base + d + 2u]), float(w[w1_base + d + 2u]), acc1);
                        acc1 = metal::fma(float(x[x1_base + d + 3u]), float(w[w1_base + d + 3u]), acc1);
                    }
                }
                for (uint d = d_vec + lane; d < D; d += 32u) {
                    acc0 = metal::fma(float(x[x0_base + d]), float(w[w0_base + d]), acc0);
                    if (has_r1) {
                        acc1 = metal::fma(float(x[x1_base + d]), float(w[w1_base + d]), acc1);
                    }
                }
            }

            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            if (lane == 0u) {
                out[t * total_rows + r_base] = T_OUT(s0);
                if (has_r1) {
                    out[t * total_rows + r_base + 1u] = T_OUT(s1);
                }
            }
            """

    static let bf16MatvecF32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint r_base = (threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup) * 2u;
            const uint t = threadgroup_position_in_grid.z;
            const uint N = uint(w_shape[0]);
            if (r_base >= N) return;

            const uint K = uint(w_shape[1]);
            const bool has_r1 = (r_base + 1u < N);
            const uint x_base = t * K;
            const uint w0_base = r_base * K;
            const uint w1_base = (r_base + 1u) * K;

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const uint k_vec = K & ~3u;

            if (has_r1) {
                for (uint k = lane * 4u; k < k_vec; k += 128u) {
                    const float xv0 = float(x[x_base + k]);
                    const float xv1 = float(x[x_base + k + 1u]);
                    const float xv2 = float(x[x_base + k + 2u]);
                    const float xv3 = float(x[x_base + k + 3u]);

                    acc0 = metal::fma(xv0, float(w[w0_base + k]), acc0);
                    acc0 = metal::fma(xv1, float(w[w0_base + k + 1u]), acc0);
                    acc0 = metal::fma(xv2, float(w[w0_base + k + 2u]), acc0);
                    acc0 = metal::fma(xv3, float(w[w0_base + k + 3u]), acc0);

                    acc1 = metal::fma(xv0, float(w[w1_base + k]), acc1);
                    acc1 = metal::fma(xv1, float(w[w1_base + k + 1u]), acc1);
                    acc1 = metal::fma(xv2, float(w[w1_base + k + 2u]), acc1);
                    acc1 = metal::fma(xv3, float(w[w1_base + k + 3u]), acc1);
                }
                for (uint k = k_vec + lane; k < K; k += 32u) {
                    const float xv = float(x[x_base + k]);
                    acc0 = metal::fma(xv, float(w[w0_base + k]), acc0);
                    acc1 = metal::fma(xv, float(w[w1_base + k]), acc1);
                }
            } else {
                for (uint k = lane * 4u; k < k_vec; k += 128u) {
                    acc0 = metal::fma(float(x[x_base + k]), float(w[w0_base + k]), acc0);
                    acc0 = metal::fma(float(x[x_base + k + 1u]), float(w[w0_base + k + 1u]), acc0);
                    acc0 = metal::fma(float(x[x_base + k + 2u]), float(w[w0_base + k + 2u]), acc0);
                    acc0 = metal::fma(float(x[x_base + k + 3u]), float(w[w0_base + k + 3u]), acc0);
                }
                for (uint k = k_vec + lane; k < K; k += 32u) {
                    acc0 = metal::fma(float(x[x_base + k]), float(w[w0_base + k]), acc0);
                }
            }

            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            if (lane == 0u) {
                out[t * N + r_base] = s0;
                if (has_r1) {
                    out[t * N + r_base + 1u] = s1;
                }
            }
            """

    static let mhcProjectRMSSource = """
            constexpr int TG = 256;
            constexpr int NUM_SIMDS = TG / 32;
            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint r = threadgroup_position_in_grid.y;
            const uint t = threadgroup_position_in_grid.z;

            const uint R = uint(fn_shape[0]);
            const uint F = uint(fn_shape[1]);
            const uint x_base = t * F;
            const uint w_base = r * F;

            float dot_acc = 0.0f;
            float sq_acc = 0.0f;
            const uint f_vec = F & ~3u;
            for (uint i = tid * 4u; i < f_vec; i += uint(TG) * 4u) {
                const float x0 = float(stream[x_base + i]);
                const float x1 = float(stream[x_base + i + 1u]);
                const float x2 = float(stream[x_base + i + 2u]);
                const float x3 = float(stream[x_base + i + 3u]);

                dot_acc = metal::fma(x0, float(fn[w_base + i]), dot_acc);
                dot_acc = metal::fma(x1, float(fn[w_base + i + 1u]), dot_acc);
                dot_acc = metal::fma(x2, float(fn[w_base + i + 2u]), dot_acc);
                dot_acc = metal::fma(x3, float(fn[w_base + i + 3u]), dot_acc);

                sq_acc = metal::fma(x0, x0, sq_acc);
                sq_acc = metal::fma(x1, x1, sq_acc);
                sq_acc = metal::fma(x2, x2, sq_acc);
                sq_acc = metal::fma(x3, x3, sq_acc);
            }
            for (uint i = f_vec + tid; i < F; i += uint(TG)) {
                const float xv = float(stream[x_base + i]);
                dot_acc = metal::fma(xv, float(fn[w_base + i]), dot_acc);
                sq_acc = metal::fma(xv, xv, sq_acc);
            }

            const float sg_dot = simd_sum(dot_acc);
            const float sg_sq = simd_sum(sq_acc);

            threadgroup float tg_dot[NUM_SIMDS];
            threadgroup float tg_sq[NUM_SIMDS];
            if (lane == 0u) {
                tg_dot[sg] = sg_dot;
                tg_sq[sg] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total_dot = 0.0f;
                float total_sq = 0.0f;
                for (int s = 0; s < NUM_SIMDS; ++s) {
                    total_dot += tg_dot[s];
                    total_sq += tg_sq[s];
                }
                const float inv_rms = metal::precise::rsqrt(
                    metal::precise::divide(total_sq, float(F)) + norm_eps);
                projected[t * R + r] = total_dot * inv_rms;
            }
            """

    static let mhcSinkhornSource = """
            const uint lane = thread_index_in_simdgroup;
            const uint t = threadgroup_position_in_grid.y;
            const int R = M * (M + 2);
            const uint p_base = t * uint(R);

            const float sc0 = float(scale[0]);
            const float sc1 = float(scale[1]);
            const float sc2 = float(scale[2]);

            if (int(lane) < M) {
                const float v_pre = projected[p_base + lane] * sc0 + float(base[lane]);
                const float y_pre = metal::precise::divide(
                    1.0f, 1.0f + metal::precise::exp(-metal::abs(v_pre)));
                const float s_pre = (v_pre < 0.0f) ? (1.0f - y_pre) : y_pre;
                pre_out[t * uint(M) + lane] = s_pre + eps;

                const float v_post = projected[p_base + uint(M) + lane] * sc1 + float(base[uint(M) + lane]);
                const float y_post = metal::precise::divide(
                    1.0f, 1.0f + metal::precise::exp(-metal::abs(v_post)));
                const float s_post = (v_post < 0.0f) ? (1.0f - y_post) : y_post;
                post_out[t * uint(M) + lane] = s_post * 2.0f;
            }

            threadgroup float mat[64];
            const int MM = M * M;
            for (int idx = int(lane); idx < MM; idx += 32) {
                const uint src = uint(2 * M + idx);
                mat[idx] = projected[p_base + src] * sc2 + float(base[src]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Iteration 0: row softmax + eps, then column normalization.
            if (int(lane) < M) {
                const int row = int(lane);
                float rmax = mat[row * M];
                for (int c = 1; c < M; ++c) {
                    rmax = metal::max(rmax, mat[row * M + c]);
                }
                float rsum = 0.0f;
                for (int c = 0; c < M; ++c) {
                    float e = metal::precise::exp(mat[row * M + c] - rmax);
                    mat[row * M + c] = e;
                    rsum += e;
                }
                for (int c = 0; c < M; ++c) {
                    mat[row * M + c] = metal::precise::divide(mat[row * M + c], rsum) + eps;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (int(lane) < M) {
                const int col = int(lane);
                float csum = 0.0f;
                for (int r = 0; r < M; ++r) {
                    csum += mat[r * M + col];
                }
                const float denom = csum + eps;
                for (int r = 0; r < M; ++r) {
                    mat[r * M + col] = metal::precise::divide(mat[r * M + col], denom);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Iterations 1 ..< iterations: alternate bare row & col normalizations.
            const int iters = iterations;
            for (int it = 1; it < iters; ++it) {
                if (int(lane) < M) {
                    const int row = int(lane);
                    float rsum = 0.0f;
                    for (int c = 0; c < M; ++c) {
                        rsum += mat[row * M + c];
                    }
                    const float denom = rsum + eps;
                    for (int c = 0; c < M; ++c) {
                        mat[row * M + c] = metal::precise::divide(mat[row * M + c], denom);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (int(lane) < M) {
                    const int col = int(lane);
                    float csum = 0.0f;
                    for (int r = 0; r < M; ++r) {
                        csum += mat[r * M + col];
                    }
                    const float denom = csum + eps;
                    for (int r = 0; r < M; ++r) {
                        mat[r * M + col] = metal::precise::divide(mat[r * M + col], denom);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint c_base = t * uint(MM);
            for (int idx = int(lane); idx < MM; idx += 32) {
                comb_out[c_base + uint(idx)] = mat[idx];
            }
            """

    static let mhcContractRMSNormSource = """
            constexpr int TG = 256;
            constexpr int NUM_SIMDS = TG / 32;
            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint t = threadgroup_position_in_grid.y;

            const int D = stream_shape[2];
            float pm[M];
            for (int m = 0; m < M; ++m) {
                pm[m] = float(pre_mix[t * uint(M) + uint(m)]);
            }

            float local_sq = 0.0f;
            float cached_vals[24];
            if (CACHED) {
                int slot = 0;
                for (int d = int(tid); d < D; d += TG) {
                    float acc = 0.0f;
                    for (int m = 0; m < M; ++m) {
                        acc = metal::fma(pm[m], float(stream[(t * uint(M) + uint(m)) * uint(D) + uint(d)]), acc);
                    }
                    const float c = float(T_S(acc));
                    cached_vals[slot++] = c;
                    local_sq = metal::fma(c, c, local_sq);
                }
            } else {
                for (int d = int(tid); d < D; d += TG) {
                    float acc = 0.0f;
                    for (int m = 0; m < M; ++m) {
                        acc = metal::fma(pm[m], float(stream[(t * uint(M) + uint(m)) * uint(D) + uint(d)]), acc);
                    }
                    const float c = float(T_S(acc));
                    local_sq = metal::fma(c, c, local_sq);
                }
            }

            const float sg_sq = simd_sum(local_sq);
            threadgroup float tg_sq[NUM_SIMDS];
            if (lane == 0u) {
                tg_sq[sg] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float total_sq = 0.0f;
            for (int s = 0; s < NUM_SIMDS; ++s) {
                total_sq += tg_sq[s];
            }
            const float inv_rms = metal::precise::rsqrt(
                metal::precise::divide(total_sq, float(D)) + eps);

            if (CACHED) {
                int slot = 0;
                for (int d = int(tid); d < D; d += TG) {
                    const float c = cached_vals[slot++];
                    const float w = float(weight[uint(d)]);
                    out[t * uint(D) + uint(d)] = T_S(w * (c * inv_rms));
                }
            } else {
                for (int d = int(tid); d < D; d += TG) {
                    float acc = 0.0f;
                    for (int m = 0; m < M; ++m) {
                        acc = metal::fma(pm[m], float(stream[(t * uint(M) + uint(m)) * uint(D) + uint(d)]), acc);
                    }
                    const float c = float(T_S(acc));
                    const float w = float(weight[uint(d)]);
                    out[t * uint(D) + uint(d)] = T_S(w * (c * inv_rms));
                }
            }
            """

    static let mhcExpandSource = """
            const uint d = thread_position_in_grid.x;
            const uint t = threadgroup_position_in_grid.y;
            const uint D = uint(branch_shape[1]);
            if (d >= D) return;

            const float b = float(branch[t * D + d]);
            float r[M];
            for (int i = 0; i < M; ++i) {
                r[i] = float(residual[(t * uint(M) + uint(i)) * D + d]);
            }
            const uint pm_base = t * uint(M);
            const uint cm_base = t * uint(M * M);
            for (int j = 0; j < M; ++j) {
                float acc = post[pm_base + uint(j)] * b;
                for (int i = 0; i < M; ++i) {
                    acc = metal::fma(comb[cm_base + uint(i * M + j)], r[i], acc);
                }
                out[(t * uint(M) + uint(j)) * D + d] = T_B(acc);
            }
            """

    static let moeSwiGLUFP8Quant32Source = """
            const uint lane = thread_index_in_simdgroup;
            const uint block = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
            const uint rows = uint(gate_shape[0]);
            const uint D = uint(gate_shape[1]);
            const uint blocks_per_row = D / 32u;
            const uint num_blocks = rows * blocks_per_row;
            if (block >= num_blocks) return;

            const uint row = block / blocks_per_row;
            const uint idx = block * 32u + lane;

            float g = float(gate[idx]);
            float u = float(up[idx]);
            if (swiglu_limit > 0.0f) {
                g = (g > swiglu_limit) ? swiglu_limit : g;
                u = metal::clamp(u, -swiglu_limit, swiglu_limit);
            }
            const float sy = metal::precise::divide(
                1.0f, 1.0f + metal::precise::exp(-metal::abs(g)));
            const float sig = (g < 0.0f) ? (1.0f - sy) : sy;
            float h = (g * sig) * u;
            if (HAS_WEIGHT) {
                h *= routing_weights[row];
            }

            // Round to input activation dtype (e.g., bfloat16) before w2 / FP8 quant.
            const float xf = float(T_OUT(h));
            if (!DO_FP8_QUANT) {
                out[idx] = T_OUT(xf);
                return;
            }

            if (simd_any(isnan(xf) || isinf(xf))) {
                out[idx] = T_OUT(NAN);
                return;
            }
            const float amax = simd_max(metal::abs(xf));
            const float floored = (amax > 1e-4f) ? amax : 1e-4f;
            const uint fbits = as_type<uint>(floored);
            const uint fexp = (fbits >> 23) & 0xFFu;
            const uint fmant = fbits & 0x007FFFFFu;
            const uint scale_exp = fexp - ((fmant > 0x00600000u) ? 7u : 8u);
            const float scale = as_type<float>(scale_exp << 23);
            const float inv_scale = as_type<float>((254u - scale_exp) << 23);

            const float norm = xf * inv_scale;
            const float mag = metal::min(metal::abs(norm), 448.0f);
            float q_mag = v41_round_e4m3_rne_nonneg(mag);
            q_mag = metal::min(q_mag, 448.0f);
            const float sgn = (xf > 0.0f) ? 1.0f : ((xf < 0.0f) ? -1.0f : 0.0f);
            out[idx] = T_OUT(sgn * q_mag * scale);
            """

    static let ropeTailSource = """
            const uint c = thread_position_in_grid.x;
            const uint v = threadgroup_position_in_grid.y;
            const uint t = threadgroup_position_in_grid.z;
            const uint V = uint(x_shape[1]);
            const uint W = uint(x_shape[2]);
            const uint H = uint(cosines_shape[1]);
            const uint hw = uint(head_width);
            const uint work = hw + H;
            if (c >= work) return;

            const uint row_base = (t * V + v) * W;
            if (c < hw) {
                out[row_base + c] = x[row_base + c];
            } else {
                const uint p = c - hw;
                const uint d0 = hw + 2u * p;
                const float ev = float(x[row_base + d0]);
                const float od = float(x[row_base + d0 + 1u]);
                const float cs = cosines[t * H + p];
                const float sn = sines[t * H + p];
                out[row_base + d0] = T(ev * cs - od * sn);
                out[row_base + d0 + 1u] = T(ev * sn + od * cs);
            }
            """
}

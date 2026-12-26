import Foundation
import MLX

/// Runtime quantization mode for Qwen4 Sparse Attention K and V cache blocks.
///
/// - `.bf16` (default): unquantized activation-dtype K and V rows, bit-identical
///   to `main`.
/// - `.q8`: per-head-group 8-bit affine quantization (`uint8` codes + FP16
///   `(scale, bias)` per group).
/// - `.q4`: per-head-group 4-bit affine quantization (two `uint4` nibbles per
///   byte + FP16 `(scale, bias)` per group).
///
/// Compressed indexer `groupKeys` and `rawIndexKeys` always stay in the
/// activation dtype (BF16) so QSA indexer top-K selection stays identical.
public enum Qwen4KVQuantMode: String, Codable, Equatable, Sendable, CaseIterable {
    case bf16
    case q8
    case q4

    /// Environment variable controlling stated-run KV cache quantization.
    public static let environmentKey = "MINIRUN_QWEN4_KV_QUANT"

    /// Bits per stored K/V element when quantized; `nil` for `.bf16`.
    public var quantBits: Int? {
        switch self {
        case .bf16: return nil
        case .q8: return 8
        case .q4: return 4
        }
    }

    /// Quantization group size along `headDimension`: 64 for standard head
    /// dimensions divisible by 64 (including Qwen4's 256 and 128), 32 for
    /// non-64 multiples of 32 (96, 160, 224), or `headDimension` for smaller
    /// test fixtures.
    public static func groupSize(for headDimension: Int) -> Int {
        if headDimension >= 64, headDimension.isMultiple(of: 64) { return 64 }
        if headDimension >= 32, headDimension.isMultiple(of: 32) { return 32 }
        return headDimension
    }

    /// Number of quantization groups per head of `headDimension` channels.
    public static func groupCount(for headDimension: Int) -> Int {
        let gs = groupSize(for: headDimension)
        precondition(gs > 0 && headDimension.isMultiple(of: gs))
        return headDimension / gs
    }

    /// Packed byte width of one `[headDimension]` K or V head vector.
    ///
    /// Layout when quantized (`.q8` / `.q4`):
    /// - `[0 ..< groups * 4)`: `groups` pairs of `(scale: float16, bias: float16)`
    ///   in little-endian byte order (`half2` aligned at offset 0).
    /// - `[groups * 4 ..< packedHeadBytes)`: quantized codes (`headDimension`
    ///   bytes for `.q8`; `headDimension / 2` bytes for `.q4`, with element
    ///   `2*k` in the low nibble `0x0F` and element `2*k + 1` in the high
    ///   nibble `0xF0`).
    ///
    /// At Qwen4's `headDimension = 256` (`groupSize = 64`, 4 groups):
    /// - `.q8`: `16 + 256 = 272 B/head` (`544 B/pos` K or V; `1,088 B/pos` K+V).
    /// - `.q4`: `16 + 128 = 144 B/head` (`288 B/pos` K or V; `576 B/pos` K+V).
    public func packedHeadBytes(headDimension: Int, elementBytes: Int = 2) -> Int {
        switch self {
        case .bf16:
            return headDimension * elementBytes
        case .q8:
            let groups = Self.groupCount(for: headDimension)
            return groups * 4 + headDimension
        case .q4:
            precondition(headDimension.isMultiple(of: 2), "q4 KV cache requires an even headDimension")
            let groups = Self.groupCount(for: headDimension)
            return groups * 4 + headDimension / 2
        }
    }

    /// Validates that `headDimension` can be quantized under this mode.
    public func validate(headDimension: Int) throws {
        guard headDimension > 0 else {
            throw Qwen4SparseAttentionError.configuration("headDimension \(headDimension) is not positive")
        }
        switch self {
        case .bf16:
            return
        case .q8:
            let gs = Self.groupSize(for: headDimension)
            guard gs > 0, headDimension.isMultiple(of: gs) else {
                throw Qwen4SparseAttentionError.configuration(
                    "q8 KV cache cannot group headDimension \(headDimension)")
            }
        case .q4:
            let gs = Self.groupSize(for: headDimension)
            guard headDimension.isMultiple(of: 2), gs > 0, gs.isMultiple(of: 2),
                headDimension.isMultiple(of: gs)
            else {
                throw Qwen4SparseAttentionError.configuration(
                    "q4 KV cache requires an even headDimension divisible by its group size; got \(headDimension)")
            }
        }
    }

    /// Parses `MINIRUN_QWEN4_KV_QUANT` (`bf16`, `q8`, `q4`), defaulting to `.bf16`
    /// when unset or empty.
    public static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> Qwen4KVQuantMode {
        guard let raw = environment[environmentKey], !raw.isEmpty else {
            return .bf16
        }
        guard let mode = Qwen4KVQuantMode(rawValue: raw.lowercased()) else {
            throw Qwen4Error.configuration(
                "\(environmentKey) '\(raw)' (expected bf16, q8, or q4)")
        }
        return mode
    }
}

/// MLX pack / unpack implementation matching the native Metal `q4n_kv_*`
/// kernels bit-for-bit on affine `(scale, bias)` FP16 group quantization.
enum Qwen4KVQuantization {
    private static let fp16Max: Float = 65_504.0

    /// Packs `[rows, kvHeads, headDim]` floating-point K or V rows into
    /// contiguous `[rows, kvHeads, packedHeadBytes]` `.uint8` bytes.
    static func pack(_ tensor: MLXArray, mode: Qwen4KVQuantMode) -> MLXArray {
        precondition(mode != .bf16, "pack is only for quantized KV modes")
        precondition(tensor.ndim == 3)
        let rows = tensor.dim(0)
        let kvHeads = tensor.dim(1)
        let headDim = tensor.dim(2)
        let gs = Qwen4KVQuantMode.groupSize(for: headDim)
        let groups = headDim / gs
        let qMax: Float = mode == .q8 ? 255.0 : 15.0

        let f32 = tensor.asType(.float32).reshaped([rows, kvHeads, groups, gs])
        let minVal = f32.min(axis: -1)
        let maxVal = f32.max(axis: -1)
        let biasHalf = clip(minVal, min: MLXArray(-fp16Max), max: MLXArray(fp16Max)).asType(.float16)
        let biasF32 = biasHalf.asType(.float32)
        let span = maximum(maxVal - biasF32, MLXArray(Float(0)))
        let scaleHalf = clip(span / MLXArray(qMax), min: MLXArray(Float(0)), max: MLXArray(fp16Max))
            .asType(.float16)
        let scaleF32 = scaleHalf.asType(.float32)

        let biasExp = expandedDimensions(biasF32, axis: -1)
        let scaleExp = expandedDimensions(scaleF32, axis: -1)
        let positive = scaleExp .> MLXArray(Float(0))
        let safeScale = which(positive, scaleExp, MLXArray(Float(1)))
        let scaled = which(positive, (f32 - biasExp) / safeScale, MLXArray(Float(0)))
        let q = clip(MLX.round(scaled), min: MLXArray(Float(0)), max: MLXArray(qMax))
            .asType(.uint8)
            .reshaped([rows, kvHeads, headDim])

        let codes: MLXArray
        switch mode {
        case .bf16:
            preconditionFailure("unreachable")
        case .q8:
            codes = q
        case .q4:
            let pairs = q.reshaped([rows, kvHeads, headDim / 2, 2])
            let lo = pairs[0..., 0..., 0..., 0]
            let hi = pairs[0..., 0..., 0..., 1]
            codes = lo + leftShift(hi, MLXArray(UInt8(4)))
        }

        // `[rows, kvHeads, groups, 2]` float16 -> `[rows, kvHeads, groups * 4]` uint8.
        let metaHalf = contiguous(stacked([scaleHalf, biasHalf], axis: -1))
        let metaBytes = metaHalf.view(dtype: .uint8).reshaped([rows, kvHeads, groups * 4])
        return contiguous(concatenated([metaBytes, codes], axis: -1))
    }

    /// Unpacks `[rows, kvHeads, packedHeadBytes]` `.uint8` rows into
    /// `[rows, kvHeads, headDim]` `.float32`.
    static func unpackToFloat32(
        _ packed: MLXArray, headDimension headDim: Int, mode: Qwen4KVQuantMode
    ) -> MLXArray {
        precondition(mode != .bf16, "unpackToFloat32 is only for quantized KV modes")
        precondition(packed.ndim == 3 && packed.dtype == .uint8)
        let rows = packed.dim(0)
        let kvHeads = packed.dim(1)
        let gs = Qwen4KVQuantMode.groupSize(for: headDim)
        let groups = headDim / gs
        let metaByteCount = groups * 4
        precondition(packed.dim(2) == mode.packedHeadBytes(headDimension: headDim))

        let metaSlice = contiguous(packed[0..., 0..., 0..<metaByteCount])
        let metaHalf = metaSlice.view(dtype: .float16).reshaped([rows, kvHeads, groups, 2])
        let scale = metaHalf[0..., 0..., 0..., 0..<1].asType(.float32)
        let bias = metaHalf[0..., 0..., 0..., 1..<2].asType(.float32)

        let codeSlice = packed[0..., 0..., metaByteCount...]
        let qFloat: MLXArray
        switch mode {
        case .bf16:
            preconditionFailure("unreachable")
        case .q8:
            qFloat = codeSlice.reshaped([rows, kvHeads, groups, gs]).asType(.float32)
        case .q4:
            let lo = (codeSlice & MLXArray(UInt8(0x0F))).asType(.float32)
            let hi = rightShift(codeSlice, MLXArray(UInt8(4))).asType(.float32)
            qFloat = stacked([lo, hi], axis: -1).reshaped([rows, kvHeads, groups, gs])
        }
        return (bias + scale * qFloat).reshaped([rows, kvHeads, headDim])
    }

    /// Upper bound on MLX transient scratch bytes held during `pack` for one
    /// K or V tensor of `positions` rows.
    static func packScratchBytes(
        geometry g: Qwen4SparseAttentionGeometry, positions: Int, mode: Qwen4KVQuantMode
    ) -> Int {
        guard mode != .bf16, positions > 0 else { return 0 }
        let kvd = g.keyValueHeads * g.headDimension
        let packed = g.keyValueHeads * mode.packedHeadBytes(headDimension: g.headDimension)
        // f32 widen + scaled + rounded + uint8 q + codes/meta + packed output.
        return positions * (3 * kvd * 4 + 2 * kvd + 2 * packed)
    }

    /// Upper bound on MLX transient scratch bytes held when dequantizing `rows`
    /// packed K or V rows to float32 (including joined packed buffer, unpacked
    /// float32 codes, and final float32 output).
    static func unpackPerPositionBytes(
        geometry g: Qwen4SparseAttentionGeometry, mode: Qwen4KVQuantMode, gathered: Bool
    ) -> Int {
        let kvd = g.keyValueHeads * g.headDimension
        let f32 = 4
        let packed = g.keyValueHeads * mode.packedHeadBytes(headDimension: g.headDimension)
        // Gathered pieces (if sparse) + joined packed + qFloat (lo+hi+stacked for q4) + result.
        let piecesFactor = gathered ? 2 : 1
        let f32Copies = mode == .q4 ? 4 : 2
        return packed * piecesFactor + kvd * f32 * f32Copies
    }
}

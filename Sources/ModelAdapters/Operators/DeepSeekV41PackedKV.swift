import Foundation
import MLX

/// Native packed byte layouts and bit-exact codecs for DeepSeek V4.1 KV caches.
///
/// V4.1 already quantizes every cached KV tensor before storing it:
/// - **Window ring** (`FP8 E4M3FN + UE8M0`, block size 32): `D + D/32` bytes per
///   row (`528 B/row` for `D = 512`), laid out as `D` E4M3FN code bytes followed
///   by `D/32` E8M0 scale exponent bytes.
/// - **Compressed KV** (`FP4 E2M1 + E4M3FN`, block size 16): `D/2 + D/16` bytes
///   per row (`288 B/row` for `D = 512`), laid out as `D/2` packed 4-bit E2M1
///   nibble bytes (low nibble = even element, high nibble = odd element)
///   followed by `D/16` unsigned E4M3FN scale bytes.
/// - **Index keys** (`FP4 E2M1 + UE8M0`, block size 32): `D_idx/2 + D_idx/32`
///   bytes per row (`68 B/row` for `D_idx = 128`), laid out as `D_idx/2` packed
///   4-bit E2M1 nibble bytes followed by `D_idx/32` E8M0 scale exponent bytes.
///
/// Storing the caches in these exact byte layouts instead of dequantized
/// bfloat16 shrinks long-context KV memory and session snapshots by ~3.5x with
/// zero bit differences (`DECISIONS.md` entry 4): all-zero bytes decode to exact
/// `+0.0` bfloat16, and every finite value, tie, subnormal, negative zero, and
/// non-finite block round-trips bit-identically to the quantize-dequantize
/// operators.
public enum DeepSeekV41PackedKV {
    public static let windowBlockSize = 32
    public static let compressedBlockSize = 16
    public static let indexKeyBlockSize = 32

    public static func windowRowBytes(headDimension: Int) -> Int {
        precondition(headDimension > 0 && headDimension.isMultiple(of: windowBlockSize))
        return headDimension + headDimension / windowBlockSize
    }

    public static func compressedRowBytes(headDimension: Int) -> Int {
        precondition(headDimension > 0 && headDimension.isMultiple(of: compressedBlockSize))
        return headDimension / 2 + headDimension / compressedBlockSize
    }

    public static func indexKeyRowBytes(indexHeadDimension: Int) -> Int {
        precondition(indexHeadDimension > 0 && indexHeadDimension.isMultiple(of: indexKeyBlockSize))
        return indexHeadDimension / 2 + indexHeadDimension / indexKeyBlockSize
    }

    public static func windowHeadDimension(rowBytes: Int) -> Int? {
        guard rowBytes > 0, rowBytes.isMultiple(of: 33) else { return nil }
        return (rowBytes / 33) * windowBlockSize
    }

    public static func compressedHeadDimension(rowBytes: Int) -> Int? {
        guard rowBytes > 0, rowBytes.isMultiple(of: 9) else { return nil }
        return (rowBytes / 9) * compressedBlockSize
    }

    public static func indexKeyHeadDimension(rowBytes: Int) -> Int? {
        guard rowBytes > 0, rowBytes.isMultiple(of: 17) else { return nil }
        return (rowBytes / 17) * indexKeyBlockSize
    }

    // MARK: - Window (FP8 E4M3FN + E8M0, block 32)

    public static func packWindow(
        _ input: MLXArray,
        stream: StreamOrDevice = .default,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        diagnostics: DeepSeekV4Diagnostics = .validating
    ) throws -> MLXArray {
        guard input.ndim > 0, let width = input.shape.last, width > 0,
            width.isMultiple(of: windowBlockSize),
            input.dtype.isFloatingPoint, !input.dtype.isComplex
        else {
            throw DeepSeekV4Error.attention(
                "FP8 packed window input must be real floating point with a positive last "
                    + "dimension divisible by \(windowBlockSize); got \(input.shape) \(input.dtype)")
        }
        if diagnostics.validateFiniteness, input.size > 0 {
            guard measuringPhase(
                phaseAccounting,
                excludingGPUBoundaryFrom: phaseAccounting?
                    .recordFinitenessSweep(nanoseconds:),
                {
                    waitingForGPU(phaseAccounting, .finitenessSweep) {
                        isFinite(input.asType(.float32)).all().item(Bool.self)
                    }
                }) else {
                throw DeepSeekV4Error.attention(
                    "FP8 activation input contains a non-finite value")
            }
        }
        if let fused = measuringPhase(
            phaseAccounting,
            excludingGPUBoundaryFrom: phaseAccounting?.recordActivationScaleSync(nanoseconds:),
            { DeepSeekV41MetalKernels.fp8Pack32(input, stream: stream) }
        ) {
            return fused
        }
        return packWindowCPU(input)
    }

    public static func unpackWindow(
        _ packed: MLXArray,
        headDimension: Int,
        dtype: DType = .bfloat16,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard headDimension > 0, headDimension.isMultiple(of: windowBlockSize) else {
            throw DeepSeekV41Error.configuration(
                "packed window headDimension must be a positive multiple of \(windowBlockSize); "
                    + "got \(headDimension)")
        }
        let expectedRowBytes = windowRowBytes(headDimension: headDimension)
        guard packed.ndim > 0, packed.shape.last == expectedRowBytes,
            packed.dtype == .uint8,
            dtype == .bfloat16 || dtype == .float16 || dtype == .float32
        else {
            throw DeepSeekV41Error.configuration(
                "packed window must be uint8 with last dimension \(expectedRowBytes); got "
                    + "\(packed.shape) \(packed.dtype)")
        }
        if let fused = DeepSeekV41MetalKernels.fp8Unpack32(
            packed, headDimension: headDimension, dtype: dtype, stream: stream)
        {
            return fused
        }
        return unpackWindowCPU(packed, headDimension: headDimension, dtype: dtype)
    }

    // MARK: - Compressed KV (FP4 E2M1 + E4M3FN, block 16)

    public static func packCompressed(
        _ input: MLXArray,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard input.ndim > 0, let width = input.shape.last, width > 0,
            width.isMultiple(of: compressedBlockSize),
            input.dtype.isFloatingPoint, !input.dtype.isComplex
        else {
            throw DeepSeekV41Error.configuration(
                "compressed-KV FP4 input must be real floating point with a last dimension "
                    + "divisible by \(compressedBlockSize); got \(input.shape) \(input.dtype)")
        }
        if let fused = DeepSeekV41MetalKernels.fp4E4M3Pack16(input, stream: stream) {
            return fused
        }
        return packCompressedCPU(input)
    }

    public static func unpackCompressed(
        _ packed: MLXArray,
        headDimension: Int,
        dtype: DType = .bfloat16,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard headDimension > 0, headDimension.isMultiple(of: compressedBlockSize) else {
            throw DeepSeekV41Error.configuration(
                "packed compressed KV headDimension must be a positive multiple of "
                    + "\(compressedBlockSize); got \(headDimension)")
        }
        let expectedRowBytes = compressedRowBytes(headDimension: headDimension)
        guard packed.ndim > 0, packed.shape.last == expectedRowBytes,
            packed.dtype == .uint8,
            dtype == .bfloat16 || dtype == .float16 || dtype == .float32
        else {
            throw DeepSeekV41Error.configuration(
                "packed compressed KV must be uint8 with last dimension \(expectedRowBytes); got "
                    + "\(packed.shape) \(packed.dtype)")
        }
        if let fused = DeepSeekV41MetalKernels.fp4E4M3Unpack16(
            packed, headDimension: headDimension, dtype: dtype, stream: stream)
        {
            return fused
        }
        return unpackCompressedCPU(packed, headDimension: headDimension, dtype: dtype)
    }

    // MARK: - Index keys (FP4 E2M1 + E8M0, block 32)

    public static func packIndexKeys(
        _ input: MLXArray,
        stream: StreamOrDevice = .default,
        phaseAccounting: DeepSeekV4PhaseAccounting? = nil,
        diagnostics: DeepSeekV4Diagnostics = .validating
    ) throws -> MLXArray {
        guard input.ndim > 0, let width = input.shape.last, width > 0,
            width.isMultiple(of: indexKeyBlockSize),
            input.dtype.isFloatingPoint, !input.dtype.isComplex
        else {
            throw DeepSeekV4Error.attention(
                "FP4 packed index keys input must be real floating point with a positive last "
                    + "dimension divisible by \(indexKeyBlockSize); got \(input.shape) \(input.dtype)")
        }
        if diagnostics.validateFiniteness, input.size > 0 {
            guard measuringPhase(
                phaseAccounting,
                excludingGPUBoundaryFrom: phaseAccounting?
                    .recordFinitenessSweep(nanoseconds:),
                {
                    waitingForGPU(phaseAccounting, .finitenessSweep) {
                        isFinite(input.asType(.float32)).all().item(Bool.self)
                    }
                }) else {
                throw DeepSeekV4Error.attention(
                    "FP4 activation input contains a non-finite value")
            }
        }
        if let fused = measuringPhase(
            phaseAccounting,
            excludingGPUBoundaryFrom: phaseAccounting?.recordActivationScaleSync(nanoseconds:),
            { DeepSeekV41MetalKernels.fp4E8M0Pack32(input, stream: stream) }
        ) {
            return fused
        }
        return packIndexKeysCPU(input)
    }

    public static func unpackIndexKeys(
        _ packed: MLXArray,
        indexHeadDimension: Int,
        dtype: DType = .bfloat16,
        roundToBFloat16: Bool = false,
        stream: StreamOrDevice = .default
    ) throws -> MLXArray {
        guard indexHeadDimension > 0, indexHeadDimension.isMultiple(of: indexKeyBlockSize) else {
            throw DeepSeekV41Error.configuration(
                "packed index keys dimension must be a positive multiple of \(indexKeyBlockSize); "
                    + "got \(indexHeadDimension)")
        }
        let expectedRowBytes = indexKeyRowBytes(indexHeadDimension: indexHeadDimension)
        guard packed.ndim > 0, packed.shape.last == expectedRowBytes,
            packed.dtype == .uint8,
            dtype == .bfloat16 || dtype == .float16 || dtype == .float32
        else {
            throw DeepSeekV41Error.configuration(
                "packed index keys must be uint8 with last dimension \(expectedRowBytes); got "
                    + "\(packed.shape) \(packed.dtype)")
        }
        if let fused = DeepSeekV41MetalKernels.fp4E8M0Unpack32(
            packed, indexHeadDimension: indexHeadDimension, dtype: dtype,
            roundToBFloat16: roundToBFloat16, stream: stream)
        {
            return fused
        }
        return unpackIndexKeysCPU(
            packed, indexHeadDimension: indexHeadDimension, dtype: dtype,
            roundToBFloat16: roundToBFloat16)
    }

    // MARK: - Exact CPU reference implementations (fallback & test oracle)

    @inline(__always)
    static func roundE4M3RNENonneg(_ mag: Float) -> Float {
        let b = mag.bitPattern
        if b >= 0x7F80_0000 { return mag }
        if b >= 0x3C80_0000 {
            let keptLSB = (b >> 20) & 1
            let rounded = ((b &+ keptLSB) &+ 0x0007_FFFF) & 0xFFF0_0000
            return Float(bitPattern: rounded)
        }
        if b <= 0x3A80_0000 { return 0.0 }
        let expBits = b >> 23
        let sig = (b & 0x007F_FFFF) | 0x0080_0000
        let shift = 141 - expBits
        var q = sig >> shift
        let rem = sig & ((1 << shift) - 1)
        let halfStep: UInt32 = 1 << (shift - 1)
        if rem > halfStep || (rem == halfStep && (q & 1) != 0) {
            q += 1
        }
        return Float(q) * 0x1p-9
    }

    @inline(__always)
    static func encodeE4M3Nonneg(_ qMag: Float) -> UInt8 {
        if qMag.isNaN { return 0x7F }
        if qMag <= 0.0 { return 0 }
        if qMag >= 448.0 { return 0x7E }
        let qb = qMag.bitPattern
        if qb < 0x3C80_0000 {
            return UInt8(UInt32(qMag * 512.0))
        }
        let e = (qb >> 23) - 120
        let m = (qb >> 20) & 7
        return UInt8((e << 3) | m)
    }

    @inline(__always)
    static func decodeE4M3Nonneg(_ code7: UInt8) -> Float {
        if code7 == 0 { return 0.0 }
        if code7 == 0x7F { return .nan }
        let e = UInt32(code7) >> 3
        let m = UInt32(code7) & 7
        if e == 0 { return Float(m) * 0x1p-9 }
        return Float(bitPattern: ((e + 120) << 23) | (m << 20))
    }

    @inline(__always)
    static func encodeE2M1Mag(_ mag: Float) -> UInt8 {
        var c: UInt8 = 0
        if mag > 0.25 { c = 1 }
        if mag >= 0.75 { c = 2 }
        if mag > 1.25 { c = 3 }
        if mag >= 1.75 { c = 4 }
        if mag > 2.5 { c = 5 }
        if mag >= 3.5 { c = 6 }
        if mag > 5.0 { c = 7 }
        return c
    }

    private static let e2m1MagLUT: [Float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    @inline(__always)
    static func decodeE2M1Mag(_ code: UInt8) -> Float {
        e2m1MagLUT[Int(code & 7)]
    }

    @inline(__always)
    static func roundFloatToBF16(_ value: Float) -> Float {
        let bits = value.bitPattern
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            return (bits & 0x007F_FFFF) != 0 ? .nan : value
        }
        let lsb = (bits >> 16) & 1
        let rounded = (bits &+ 0x7FFF &+ lsb) & 0xFFFF_0000
        return Float(bitPattern: rounded)
    }

    /// Matches Metal GPU float32 flush-to-zero on subnormal inputs (`0 < |x| < 2^-126`)
    /// while leaving normals, zeros, infinities, and NaNs untouched.
    @inline(__always)
    private static func flushSubnormal(_ x: Float) -> Float {
        abs(x) < Float.leastNormalMagnitude ? 0 : x
    }

    static func packWindowCPU(_ input: MLXArray) -> MLXArray {
        let width = input.shape.last!
        let blocksPerRow = width / windowBlockSize
        let rowBytes = windowRowBytes(headDimension: width)
        var outShape = Array(input.shape.dropLast())
        outShape.append(rowBytes)
        if input.size == 0 { return MLXArray.zeros(outShape, dtype: .uint8) }
        let rows = input.size / width
        let floats = input.asType(.float32).asArray(Float.self)
        var packed = [UInt8](repeating: 0, count: rows * rowBytes)
        for row in 0..<rows {
            let inRow = row * width
            let outRow = row * rowBytes
            for b in 0..<blocksPerRow {
                let inBlock = inRow + b * windowBlockSize
                var hasNonFinite = false
                var amax: Float = 0
                for j in 0..<windowBlockSize {
                    let v = floats[inBlock + j]
                    if !v.isFinite {
                        hasNonFinite = true
                        break
                    }
                    let a = abs(v)
                    if a > amax { amax = a }
                }
                if hasNonFinite {
                    for j in 0..<windowBlockSize { packed[outRow + b * windowBlockSize + j] = 0x7F }
                    packed[outRow + width + b] = 0xFF
                    continue
                }
                let floored: Float = amax > 1e-4 ? amax : 1e-4
                let fbits = floored.bitPattern
                let fexp = (fbits >> 23) & 0xFF
                let fmant = fbits & 0x007F_FFFF
                let scaleExp = fexp - (fmant > 0x0060_0000 ? 7 : 8)
                let invScale = Float(bitPattern: (254 - scaleExp) << 23)
                packed[outRow + width + b] = UInt8(scaleExp)
                for j in 0..<windowBlockSize {
                    let xf = flushSubnormal(floats[inBlock + j])
                    let norm = xf * invScale
                    let mag = Swift.min(abs(norm), 448.0)
                    let qMag = Swift.min(roundE4M3RNENonneg(mag), 448.0)
                    let signBit: UInt8 = xf < 0.0 ? 0x80 : 0
                    packed[outRow + b * windowBlockSize + j] = encodeE4M3Nonneg(qMag) | signBit
                }
            }
        }
        return MLXArray(packed, outShape)
    }

    static func unpackWindowCPU(
        _ packed: MLXArray, headDimension: Int, dtype: DType = .bfloat16
    ) -> MLXArray {
        let blocksPerRow = headDimension / windowBlockSize
        let rowBytes = windowRowBytes(headDimension: headDimension)
        var outShape = Array(packed.shape.dropLast())
        outShape.append(headDimension)
        if packed.size == 0 { return MLXArray.zeros(outShape, dtype: dtype) }
        let rows = packed.size / rowBytes
        let bytes = packed.asArray(UInt8.self)
        var out = [Float](repeating: 0, count: rows * headDimension)
        for row in 0..<rows {
            let inRow = row * rowBytes
            let outRow = row * headDimension
            for b in 0..<blocksPerRow {
                let s = bytes[inRow + headDimension + b]
                let scale = Float(bitPattern: UInt32(s) << 23)
                for j in 0..<windowBlockSize {
                    let code = bytes[inRow + b * windowBlockSize + j]
                    if s == 0xFF || (code & 0x7F) == 0x7F {
                        out[outRow + b * windowBlockSize + j] = .nan
                    } else {
                        let qMag = decodeE4M3Nonneg(code & 0x7F)
                        let sgn: Float = (code & 0x80) != 0 ? -1.0 : 1.0
                        out[outRow + b * windowBlockSize + j] = sgn * qMag * scale
                    }
                }
            }
        }
        return MLXArray(out, outShape).asType(dtype)
    }

    static func packCompressedCPU(_ input: MLXArray) -> MLXArray {
        let width = input.shape.last!
        let blocksPerRow = width / compressedBlockSize
        let rowBytes = compressedRowBytes(headDimension: width)
        var outShape = Array(input.shape.dropLast())
        outShape.append(rowBytes)
        if input.size == 0 { return MLXArray.zeros(outShape, dtype: .uint8) }
        let rows = input.size / width
        let floats = input.asType(.float32).asArray(Float.self)
        var packed = [UInt8](repeating: 0, count: rows * rowBytes)
        let halfWidth = width / 2
        for row in 0..<rows {
            let inRow = row * width
            let outRow = row * rowBytes
            for b in 0..<blocksPerRow {
                let inBlock = inRow + b * compressedBlockSize
                var hasNonFinite = false
                var amax: Float = 0
                for j in 0..<compressedBlockSize {
                    let v = floats[inBlock + j]
                    if !v.isFinite {
                        hasNonFinite = true
                        break
                    }
                    let a = abs(v)
                    if a > amax { amax = a }
                }
                if hasNonFinite {
                    for p in 0..<8 { packed[outRow + b * 8 + p] = 0 }
                    packed[outRow + halfWidth + b] = 0x7F
                    continue
                }
                let floored: Float = amax > 0.01171875 ? amax : 0.01171875
                let scale = Swift.min(roundE4M3RNENonneg(floored / 6.0), 448.0)
                packed[outRow + halfWidth + b] = encodeE4M3Nonneg(scale)
                for p in 0..<8 {
                    let x0 = flushSubnormal(floats[inBlock + 2 * p])
                    let x1 = flushSubnormal(floats[inBlock + 2 * p + 1])
                    let n0 = encodeE2M1Mag(Swift.min(abs(x0 / scale), 6.0)) | (x0 < 0.0 ? 8 : 0)
                    let n1 = encodeE2M1Mag(Swift.min(abs(x1 / scale), 6.0)) | (x1 < 0.0 ? 8 : 0)
                    packed[outRow + b * 8 + p] = (n0 & 0xF) | ((n1 & 0xF) << 4)
                }
            }
        }
        return MLXArray(packed, outShape)
    }

    static func unpackCompressedCPU(
        _ packed: MLXArray, headDimension: Int, dtype: DType = .bfloat16
    ) -> MLXArray {
        let blocksPerRow = headDimension / compressedBlockSize
        let rowBytes = compressedRowBytes(headDimension: headDimension)
        var outShape = Array(packed.shape.dropLast())
        outShape.append(headDimension)
        if packed.size == 0 { return MLXArray.zeros(outShape, dtype: dtype) }
        let rows = packed.size / rowBytes
        let bytes = packed.asArray(UInt8.self)
        var out = [Float](repeating: 0, count: rows * headDimension)
        let halfWidth = headDimension / 2
        for row in 0..<rows {
            let inRow = row * rowBytes
            let outRow = row * headDimension
            for b in 0..<blocksPerRow {
                let sb = bytes[inRow + halfWidth + b]
                if sb == 0x7F {
                    for j in 0..<compressedBlockSize {
                        out[outRow + b * compressedBlockSize + j] = .nan
                    }
                    continue
                }
                let scale = decodeE4M3Nonneg(sb & 0x7F)
                for j in 0..<compressedBlockSize {
                    let byteVal = bytes[inRow + b * 8 + (j >> 1)]
                    let nib: UInt8 = (j & 1) != 0 ? (byteVal >> 4) : (byteVal & 0xF)
                    let qMag = decodeE2M1Mag(nib)
                    let sgn: Float = (nib & 8) != 0 ? -1.0 : 1.0
                    out[outRow + b * compressedBlockSize + j] = sgn * qMag * scale
                }
            }
        }
        return MLXArray(out, outShape).asType(dtype)
    }

    static func packIndexKeysCPU(_ input: MLXArray) -> MLXArray {
        let width = input.shape.last!
        let blocksPerRow = width / indexKeyBlockSize
        let rowBytes = indexKeyRowBytes(indexHeadDimension: width)
        var outShape = Array(input.shape.dropLast())
        outShape.append(rowBytes)
        if input.size == 0 { return MLXArray.zeros(outShape, dtype: .uint8) }
        let rows = input.size / width
        let floats = input.asType(.float32).asArray(Float.self)
        var packed = [UInt8](repeating: 0, count: rows * rowBytes)
        let halfWidth = width / 2
        let minAmax = Float(bitPattern: 0x01C0_0000)
        for row in 0..<rows {
            let inRow = row * width
            let outRow = row * rowBytes
            for b in 0..<blocksPerRow {
                let inBlock = inRow + b * indexKeyBlockSize
                var hasNonFinite = false
                var amax: Float = 0
                for j in 0..<indexKeyBlockSize {
                    let v = floats[inBlock + j]
                    if !v.isFinite {
                        hasNonFinite = true
                        break
                    }
                    let a = abs(v)
                    if a > amax { amax = a }
                }
                if hasNonFinite {
                    for p in 0..<16 { packed[outRow + b * 16 + p] = 0 }
                    packed[outRow + halfWidth + b] = 0xFF
                    continue
                }
                let floored = amax > minAmax ? amax : minAmax
                let fbits = floored.bitPattern
                let fexp = (fbits >> 23) & 0xFF
                let fmant = fbits & 0x007F_FFFF
                let scaleExp = fexp - (fmant > 0x0040_0000 ? 1 : 2)
                let invScale = Float(bitPattern: (254 - scaleExp) << 23)
                packed[outRow + halfWidth + b] = UInt8(scaleExp)
                for p in 0..<16 {
                    let x0 = flushSubnormal(floats[inBlock + 2 * p])
                    let x1 = flushSubnormal(floats[inBlock + 2 * p + 1])
                    let n0 = encodeE2M1Mag(Swift.min(abs(x0 * invScale), 6.0)) | (x0 < 0.0 ? 8 : 0)
                    let n1 = encodeE2M1Mag(Swift.min(abs(x1 * invScale), 6.0)) | (x1 < 0.0 ? 8 : 0)
                    packed[outRow + b * 16 + p] = (n0 & 0xF) | ((n1 & 0xF) << 4)
                }
            }
        }
        return MLXArray(packed, outShape)
    }

    static func unpackIndexKeysCPU(
        _ packed: MLXArray, indexHeadDimension: Int, dtype: DType = .bfloat16,
        roundToBFloat16: Bool = false
    ) -> MLXArray {
        let blocksPerRow = indexHeadDimension / indexKeyBlockSize
        let rowBytes = indexKeyRowBytes(indexHeadDimension: indexHeadDimension)
        var outShape = Array(packed.shape.dropLast())
        outShape.append(indexHeadDimension)
        if packed.size == 0 { return MLXArray.zeros(outShape, dtype: dtype) }
        let rows = packed.size / rowBytes
        let bytes = packed.asArray(UInt8.self)
        var out = [Float](repeating: 0, count: rows * indexHeadDimension)
        let halfWidth = indexHeadDimension / 2
        for row in 0..<rows {
            let inRow = row * rowBytes
            let outRow = row * indexHeadDimension
            for b in 0..<blocksPerRow {
                let s = bytes[inRow + halfWidth + b]
                if s == 0xFF {
                    for j in 0..<indexKeyBlockSize {
                        out[outRow + b * indexKeyBlockSize + j] = .nan
                    }
                    continue
                }
                let scale = Float(bitPattern: UInt32(s) << 23)
                for j in 0..<indexKeyBlockSize {
                    let byteVal = bytes[inRow + b * 16 + (j >> 1)]
                    let nib: UInt8 = (j & 1) != 0 ? (byteVal >> 4) : (byteVal & 0xF)
                    let qMag = decodeE2M1Mag(nib)
                    let sgn: Float = (nib & 8) != 0 ? -1.0 : 1.0
                    let value = sgn * qMag * scale
                    out[outRow + b * indexKeyBlockSize + j] =
                        roundToBFloat16 ? roundFloatToBF16(value) : value
                }
            }
        }
        return MLXArray(out, outShape).asType(dtype)
    }
}

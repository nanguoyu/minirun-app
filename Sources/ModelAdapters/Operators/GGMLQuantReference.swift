import Foundation
import StorageCore

/// Errors thrown by ``GGMLQuantReference`` on invalid dimensions, unsupported
/// quantization types, or undersized buffers.
public enum GGMLQuantReferenceError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case unsupportedQuantType(GGMLQuantType)
    case nonPositiveDimension(name: String, value: Int)
    case invalidBlockBufferLength(type: GGMLQuantType, expected: Int, actual: Int)
    case invalidOutputLength(expected: Int, actual: Int)
    case invalidInputLength(expected: Int, actual: Int)
    case byteOffsetOutOfBounds(offset: Int, requiredBytes: Int, bufferBytes: Int)
    case invalidPageConfiguration(pageBytes: Int, rowsPerPage: Int, rowBytes: Int)

    public var description: String {
        switch self {
        case .unsupportedQuantType(let type):
            return "GGMLQuantReference: unsupported quantized type \(type.name)"
        case .nonPositiveDimension(let name, let value):
            return "GGMLQuantReference: \(name) must be positive, got \(value)"
        case .invalidBlockBufferLength(let type, let expected, let actual):
            return "GGMLQuantReference: \(type.name) block requires \(expected) bytes, got \(actual)"
        case .invalidOutputLength(let expected, let actual):
            return "GGMLQuantReference: output requires \(expected) elements, got \(actual)"
        case .invalidInputLength(let expected, let actual):
            return "GGMLQuantReference: input requires \(expected) elements, got \(actual)"
        case .byteOffsetOutOfBounds(let offset, let requiredBytes, let bufferBytes):
            return "GGMLQuantReference: offset \(offset) + \(requiredBytes) bytes exceeds buffer length \(bufferBytes)"
        case .invalidPageConfiguration(let pageBytes, let rowsPerPage, let rowBytes):
            return "GGMLQuantReference: invalid page configuration pageBytes=\(pageBytes) rowsPerPage=\(rowsPerPage) rowBytes=\(rowBytes)"
        }
    }

    public var errorDescription: String? { description }
}

/// Exact CPU float64 (and upstream float32) dequantization and GEMV/GEMM
/// reference for all 15 quantized ``StorageCore/GGMLQuantType`` formats.
///
/// Lookup tables and block layouts match MIT-licensed upstream `ggml-common.h`
/// and `ggml-quants.c` from `ggml-org/llama.cpp`. This file links only
/// `Foundation` and `StorageCore` (zero MLX, zero Metal).
public enum GGMLQuantReference {
    /// All 15 quantized GGML formats supported by the reference and native
    /// Metal kernel library.
    public static let supportedQuantizedTypes: [GGMLQuantType] = [
        .q8_0,
        .q2_k,
        .q3_k,
        .q4_k,
        .q5_k,
        .q6_k,
        .iq4_nl,
        .iq4_xs,
        .iq1_s,
        .iq1_m,
        .iq2_xxs,
        .iq2_xs,
        .iq2_s,
        .iq3_xxs,
        .iq3_s,
    ]

    public static let iq1SDelta: Double = 0.125
    public static let iq1MDelta: Double = 0.125
    public static let iq1SDeltaFloat: Float = 0.125
    public static let iq1MDeltaFloat: Float = 0.125

    // MARK: - Scalar Bit Conversions

    /// Exact IEEE 754 binary16 bit pattern to `Float` conversion (handles
    /// normals, subnormals, signed zero, infinities, and quiet NaNs portably).
    @inline(__always)
    public static func float16ToFloat(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 {
                return Float(bitPattern: sign)
            }
            var m = frac
            var e: UInt32 = 113  // 127 - 14
            while (m & 0x0400) == 0 {
                m <<= 1
                e &-= 1
            }
            m &= 0x03FF
            return Float(bitPattern: sign | (e << 23) | (m << 13))
        } else if exp == 31 {
            let mantissa = frac == 0 ? 0 : (0x0040_0000 | (frac << 13))
            return Float(bitPattern: sign | 0x7F80_0000 | mantissa)
        } else {
            let fExp = UInt32(exp + 112)  // exp + (127 - 15)
            return Float(bitPattern: sign | (fExp << 23) | (frac << 13))
        }
    }

    /// Exact IEEE 754 binary16 bit pattern to `Double` conversion.
    @inline(__always)
    public static func float16ToDouble(_ bits: UInt16) -> Double {
        Double(float16ToFloat(bits))
    }

    /// IEEE 754 `Float` to binary16 bit pattern using round-to-nearest-even.
    @inline(__always)
    public static func floatToFloat16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF)
        let mant = bits & 0x007F_FFFF
        if exp == 0xFF {
            if mant == 0 {
                return sign | 0x7C00
            }
            let payload = UInt16(mant >> 13)
            return sign | 0x7E00 | (payload == 0 ? 1 : payload)
        }
        let halfExp = exp - 112
        if halfExp >= 31 {
            return sign | 0x7C00
        }
        if halfExp <= 0 {
            if halfExp < -10 {
                return sign
            }
            let fullMant = mant | 0x0080_0000
            let shift = UInt32(14 - halfExp)
            let halfBit = UInt32(1) << (shift - 1)
            let remMask = (UInt32(1) << shift) - 1
            let rem = fullMant & remMask
            var q = fullMant >> shift
            if rem > halfBit || (rem == halfBit && (q & 1) != 0) {
                q &+= 1
            }
            return sign | UInt16(q)
        }
        let rem = mant & 0x1FFF
        var q = (UInt32(halfExp) << 10) | (mant >> 13)
        if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
            q &+= 1
        }
        return sign | UInt16(q)
    }

    /// Exact bfloat16 bit pattern to `Float` conversion.
    @inline(__always)
    public static func bfloat16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    /// `Float` to bfloat16 bit pattern using round-to-nearest-even (matching
    /// Metal `bfloat(x)`).
    @inline(__always)
    public static func floatToBFloat16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16((bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        let rounded = bits &+ 0x0000_7FFF &+ lsb
        return UInt16(rounded >> 16)
    }

    // MARK: - Little-Endian Raw Load Helpers

    @inline(__always)
    private static func loadU16(_ base: UnsafeRawPointer, offset: Int) -> UInt16 {
        let b0 = UInt16(base.load(fromByteOffset: offset, as: UInt8.self))
        let b1 = UInt16(base.load(fromByteOffset: offset + 1, as: UInt8.self))
        return b0 | (b1 << 8)
    }

    @inline(__always)
    private static func loadU32(_ base: UnsafeRawPointer, offset: Int) -> UInt32 {
        let b0 = UInt32(base.load(fromByteOffset: offset, as: UInt8.self))
        let b1 = UInt32(base.load(fromByteOffset: offset + 1, as: UInt8.self))
        let b2 = UInt32(base.load(fromByteOffset: offset + 2, as: UInt8.self))
        let b3 = UInt32(base.load(fromByteOffset: offset + 3, as: UInt8.self))
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    @inline(__always)
    private static func getScaleMinK4(
        _ j: Int, scalesBase: UnsafeRawPointer
    ) -> (sc: UInt8, m: UInt8) {
        if j < 4 {
            let sc = scalesBase.load(fromByteOffset: j, as: UInt8.self) & 63
            let m = scalesBase.load(fromByteOffset: j + 4, as: UInt8.self) & 63
            return (sc, m)
        } else {
            let qj4 = scalesBase.load(fromByteOffset: j + 4, as: UInt8.self)
            let qjm4 = scalesBase.load(fromByteOffset: j - 4, as: UInt8.self)
            let qj0 = scalesBase.load(fromByteOffset: j, as: UInt8.self)
            let sc = (qj4 & 0x0F) | ((qjm4 >> 6) << 4)
            let m = (qj4 >> 4) | ((qj0 >> 6) << 4)
            return (sc, m)
        }
    }

    // MARK: - Block Dequantization (Float64)

    /// Dequantizes one encoded GGML block into exact `Double` values.
    public static func dequantizeBlock(
        type: GGMLQuantType,
        block: UnsafeRawBufferPointer,
        into output: UnsafeMutableBufferPointer<Double>
    ) throws {
        let expectedBytes = type.blockBytes
        guard block.count >= expectedBytes else {
            throw GGMLQuantReferenceError.invalidBlockBufferLength(
                type: type, expected: expectedBytes, actual: block.count)
        }
        let expectedElems = type.blockElements
        guard output.count >= expectedElems else {
            throw GGMLQuantReferenceError.invalidOutputLength(
                expected: expectedElems, actual: output.count)
        }
        guard let base = block.baseAddress, let out = output.baseAddress else {
            throw GGMLQuantReferenceError.invalidBlockBufferLength(
                type: type, expected: expectedBytes, actual: 0)
        }

        switch type {
        case .f32, .bf16:
            throw GGMLQuantReferenceError.unsupportedQuantType(type)

        case .q8_0:
            let d = float16ToDouble(loadU16(base, offset: 0))
            for j in 0..<32 {
                let q = base.load(fromByteOffset: 2 + j, as: Int8.self)
                out[j] = Double(q) * d
            }

        case .q2_k:
            let d = float16ToDouble(loadU16(base, offset: 80))
            let minVal = float16ToDouble(loadU16(base, offset: 82))
            var yIdx = 0
            var isIdx = 0
            var qOff = 16
            for _ in 0..<2 {
                var shift = 0
                for _ in 0..<4 {
                    var sc = base.load(fromByteOffset: isIdx, as: UInt8.self)
                    isIdx += 1
                    var dl = d * Double(sc & 0x0F)
                    var ml = minVal * Double(sc >> 4)
                    for l in 0..<16 {
                        let q = Int8((base.load(fromByteOffset: qOff + l, as: UInt8.self) >> shift) & 3)
                        out[yIdx] = dl * Double(q) - ml
                        yIdx += 1
                    }

                    sc = base.load(fromByteOffset: isIdx, as: UInt8.self)
                    isIdx += 1
                    dl = d * Double(sc & 0x0F)
                    ml = minVal * Double(sc >> 4)
                    for l in 0..<16 {
                        let q = Int8((base.load(fromByteOffset: qOff + l + 16, as: UInt8.self) >> shift) & 3)
                        out[yIdx] = dl * Double(q) - ml
                        yIdx += 1
                    }
                    shift += 2
                }
                qOff += 32
            }

        case .q3_k:
            let dAll = float16ToDouble(loadU16(base, offset: 108))
            let sOff = 96
            var unpackedScales = [Int](repeating: 0, count: 16)
            for j in 0..<16 {
                let low4: Int
                if j < 8 {
                    low4 = Int(base.load(fromByteOffset: sOff + j, as: UInt8.self) & 0x0F)
                } else {
                    low4 = Int(base.load(fromByteOffset: sOff + j - 8, as: UInt8.self) >> 4)
                }
                let hi2 = Int((base.load(fromByteOffset: sOff + 8 + (j % 4), as: UInt8.self) >> (2 * (j / 4))) & 3)
                unpackedScales[j] = (low4 | (hi2 << 4)) - 32
            }
            var yIdx = 0
            var isIdx = 0
            var qOff = 32
            var m: UInt8 = 1
            for _ in 0..<2 {
                var shift = 0
                for _ in 0..<4 {
                    var dl = dAll * Double(unpackedScales[isIdx])
                    isIdx += 1
                    for l in 0..<16 {
                        let qLow = Int((base.load(fromByteOffset: qOff + l, as: UInt8.self) >> shift) & 3)
                        let hBit = (base.load(fromByteOffset: l, as: UInt8.self) & m) != 0 ? 0 : 4
                        out[yIdx] = dl * Double(qLow - hBit)
                        yIdx += 1
                    }

                    dl = dAll * Double(unpackedScales[isIdx])
                    isIdx += 1
                    for l in 0..<16 {
                        let qLow = Int((base.load(fromByteOffset: qOff + l + 16, as: UInt8.self) >> shift) & 3)
                        let hBit = (base.load(fromByteOffset: l + 16, as: UInt8.self) & m) != 0 ? 0 : 4
                        out[yIdx] = dl * Double(qLow - hBit)
                        yIdx += 1
                    }
                    shift += 2
                    m &<<= 1
                }
                qOff += 32
            }

        case .q4_k:
            let d = float16ToDouble(loadU16(base, offset: 0))
            let minVal = float16ToDouble(loadU16(base, offset: 2))
            let scalesPtr = base.advanced(by: 4)
            var yIdx = 0
            var qOff = 16
            var isIdx = 0
            for _ in 0..<4 {
                let (sc0, m0) = getScaleMinK4(isIdx, scalesBase: scalesPtr)
                let d1 = d * Double(sc0)
                let m1 = minVal * Double(m0)
                let (sc1, m1Raw) = getScaleMinK4(isIdx + 1, scalesBase: scalesPtr)
                let d2 = d * Double(sc1)
                let m2 = minVal * Double(m1Raw)
                for l in 0..<32 {
                    let q = base.load(fromByteOffset: qOff + l, as: UInt8.self)
                    out[yIdx] = d1 * Double(q & 0x0F) - m1
                    yIdx += 1
                }
                for l in 0..<32 {
                    let q = base.load(fromByteOffset: qOff + l, as: UInt8.self)
                    out[yIdx] = d2 * Double(q >> 4) - m2
                    yIdx += 1
                }
                qOff += 32
                isIdx += 2
            }

        case .q5_k:
            let d = float16ToDouble(loadU16(base, offset: 0))
            let minVal = float16ToDouble(loadU16(base, offset: 2))
            let scalesPtr = base.advanced(by: 4)
            let qhOff = 16
            var qlOff = 48
            var yIdx = 0
            var isIdx = 0
            var u1: UInt8 = 1
            var u2: UInt8 = 2
            for _ in 0..<4 {
                let (sc0, m0) = getScaleMinK4(isIdx, scalesBase: scalesPtr)
                let d1 = d * Double(sc0)
                let m1 = minVal * Double(m0)
                let (sc1, m1Raw) = getScaleMinK4(isIdx + 1, scalesBase: scalesPtr)
                let d2 = d * Double(sc1)
                let m2 = minVal * Double(m1Raw)
                for l in 0..<32 {
                    let ql = base.load(fromByteOffset: qlOff + l, as: UInt8.self)
                    let qh = base.load(fromByteOffset: qhOff + l, as: UInt8.self)
                    let q = Int(ql & 0x0F) + ((qh & u1) != 0 ? 16 : 0)
                    out[yIdx] = d1 * Double(q) - m1
                    yIdx += 1
                }
                for l in 0..<32 {
                    let ql = base.load(fromByteOffset: qlOff + l, as: UInt8.self)
                    let qh = base.load(fromByteOffset: qhOff + l, as: UInt8.self)
                    let q = Int(ql >> 4) + ((qh & u2) != 0 ? 16 : 0)
                    out[yIdx] = d2 * Double(q) - m2
                    yIdx += 1
                }
                qlOff += 32
                isIdx += 2
                u1 &<<= 2
                u2 &<<= 2
            }

        case .q6_k:
            let d = float16ToDouble(loadU16(base, offset: 208))
            var qlOff = 0
            var qhOff = 128
            var scOff = 192
            var yBase = 0
            for _ in 0..<2 {
                for l in 0..<32 {
                    let isSub = l / 16
                    let ql0 = base.load(fromByteOffset: qlOff + l, as: UInt8.self)
                    let ql32 = base.load(fromByteOffset: qlOff + l + 32, as: UInt8.self)
                    let qh = base.load(fromByteOffset: qhOff + l, as: UInt8.self)
                    let q1 = Int((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32
                    let q2 = Int((ql32 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32
                    let q3 = Int((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32
                    let q4 = Int((ql32 >> 4) | (((qh >> 6) & 3) << 4)) - 32
                    let sc0 = Double(base.load(fromByteOffset: scOff + isSub + 0, as: Int8.self))
                    let sc2 = Double(base.load(fromByteOffset: scOff + isSub + 2, as: Int8.self))
                    let sc4 = Double(base.load(fromByteOffset: scOff + isSub + 4, as: Int8.self))
                    let sc6 = Double(base.load(fromByteOffset: scOff + isSub + 6, as: Int8.self))
                    out[yBase + l + 0] = d * sc0 * Double(q1)
                    out[yBase + l + 32] = d * sc2 * Double(q2)
                    out[yBase + l + 64] = d * sc4 * Double(q3)
                    out[yBase + l + 96] = d * sc6 * Double(q4)
                }
                yBase += 128
                qlOff += 64
                qhOff += 32
                scOff += 8
            }

        case .iq4_nl:
            let d = float16ToDouble(loadU16(base, offset: 0))
            for j in 0..<16 {
                let q = base.load(fromByteOffset: 2 + j, as: UInt8.self)
                out[j] = d * Double(kvaluesIQ4NL[Int(q & 0x0F)])
                out[j + 16] = d * Double(kvaluesIQ4NL[Int(q >> 4)])
            }

        case .iq4_xs:
            let d = float16ToDouble(loadU16(base, offset: 0))
            let scalesH = loadU16(base, offset: 2)
            for ib in 0..<8 {
                let sl = base.load(fromByteOffset: 4 + ib / 2, as: UInt8.self)
                let ls = Int((sl >> (4 * (ib % 2))) & 0x0F) | (Int((scalesH >> (2 * ib)) & 3) << 4)
                let dl = d * Double(ls - 32)
                let qsOff = 8 + 16 * ib
                let yBase = 32 * ib
                for j in 0..<16 {
                    let q = base.load(fromByteOffset: qsOff + j, as: UInt8.self)
                    out[yBase + j] = dl * Double(kvaluesIQ4NL[Int(q & 0x0F)])
                    out[yBase + j + 16] = dl * Double(kvaluesIQ4NL[Int(q >> 4)])
                }
            }

        case .iq1_s:
            let d = float16ToDouble(loadU16(base, offset: 0))
            var yIdx = 0
            for ib in 0..<8 {
                let qhVal = loadU16(base, offset: 34 + 2 * ib)
                let dl = d * Double(2 * Int((qhVal >> 12) & 7) + 1)
                let delta = (qhVal & 0x8000) != 0 ? -iq1SDelta : iq1SDelta
                for l in 0..<4 {
                    let qsByte = Int(base.load(fromByteOffset: 2 + 4 * ib + l, as: UInt8.self))
                    let hi = Int((qhVal >> (3 * l)) & 7) << 8
                    let gridWord = iq1SGrid[qsByte | hi]
                    for j in 0..<8 {
                        let gv = Int8(bitPattern: UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        out[yIdx] = dl * (Double(gv) + delta)
                        yIdx += 1
                    }
                }
            }

        case .iq1_m:
            let sc0 = loadU16(base, offset: 48)
            let sc1 = loadU16(base, offset: 50)
            let sc2 = loadU16(base, offset: 52)
            let sc3 = loadU16(base, offset: 54)
            let dBits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000)
            let d = float16ToDouble(dBits)
            var yIdx = 0
            for ib in 0..<8 {
                let scWord = loadU16(base, offset: 48 + 2 * (ib / 2))
                let dl1 = d * Double(2 * Int((scWord >> (6 * (ib % 2) + 0)) & 7) + 1)
                let dl2 = d * Double(2 * Int((scWord >> (6 * (ib % 2) + 3)) & 7) + 1)
                let qh0 = base.load(fromByteOffset: 32 + 2 * ib, as: UInt8.self)
                let qh1 = base.load(fromByteOffset: 32 + 2 * ib + 1, as: UInt8.self)
                let qs0 = Int(base.load(fromByteOffset: 4 * ib + 0, as: UInt8.self))
                let qs1 = Int(base.load(fromByteOffset: 4 * ib + 1, as: UInt8.self))
                let qs2 = Int(base.load(fromByteOffset: 4 * ib + 2, as: UInt8.self))
                let qs3 = Int(base.load(fromByteOffset: 4 * ib + 3, as: UInt8.self))
                let idx0 = qs0 | ((Int(qh0) << 8) & 0x700)
                let idx1 = qs1 | ((Int(qh0) << 4) & 0x700)
                let idx2 = qs2 | ((Int(qh1) << 8) & 0x700)
                let idx3 = qs3 | ((Int(qh1) << 4) & 0x700)
                let deltas = (
                    (qh0 & 0x08) != 0 ? -iq1MDelta : iq1MDelta,
                    (qh0 & 0x80) != 0 ? -iq1MDelta : iq1MDelta,
                    (qh1 & 0x08) != 0 ? -iq1MDelta : iq1MDelta,
                    (qh1 & 0x80) != 0 ? -iq1MDelta : iq1MDelta
                )
                let indices = [idx0, idx1, idx2, idx3]
                let deltaArr = [deltas.0, deltas.1, deltas.2, deltas.3]
                for l in 0..<4 {
                    let dl = l < 2 ? dl1 : dl2
                    let delta = deltaArr[l]
                    let gridWord = iq1SGrid[indices[l]]
                    for j in 0..<8 {
                        let gv = Int8(bitPattern: UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        out[yIdx] = dl * (Double(gv) + delta)
                        yIdx += 1
                    }
                }
            }

        case .iq2_xxs:
            let d = float16ToDouble(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let subOff = 2 + 8 * ib32
                let aux32S = loadU32(base, offset: subOff + 4)
                let db = d * (0.5 + Double(aux32S >> 28)) * 0.25
                for l in 0..<4 {
                    let gIdx = Int(base.load(fromByteOffset: subOff + l, as: UInt8.self))
                    let gridWord = iq2XXSGrid[gIdx]
                    let signs = ksignsIQ2XS[Int((aux32S >> (7 * l)) & 127)]
                    for j in 0..<8 {
                        let gv = Double(UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        let sgn: Double = (signs & kmaskIQ2XS[j]) != 0 ? -1.0 : 1.0
                        out[yIdx] = db * gv * sgn
                        yIdx += 1
                    }
                }
            }

        case .iq2_xs:
            let d = float16ToDouble(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let scByte = base.load(fromByteOffset: 66 + ib32, as: UInt8.self)
                let db0 = d * (0.5 + Double(scByte & 0x0F)) * 0.25
                let db1 = d * (0.5 + Double(scByte >> 4)) * 0.25
                for l in 0..<4 {
                    let qVal = loadU16(base, offset: 2 + 8 * ib32 + 2 * l)
                    let gridWord = iq2XSGrid[Int(qVal & 511)]
                    let signs = ksignsIQ2XS[Int(qVal >> 9)]
                    let db = l < 2 ? db0 : db1
                    for j in 0..<8 {
                        let gv = Double(UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        let sgn: Double = (signs & kmaskIQ2XS[j]) != 0 ? -1.0 : 1.0
                        out[yIdx] = db * gv * sgn
                        yIdx += 1
                    }
                }
            }

        case .iq2_s:
            let d = float16ToDouble(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let scByte = base.load(fromByteOffset: 74 + ib32, as: UInt8.self)
                let db0 = d * (0.5 + Double(scByte & 0x0F)) * 0.25
                let db1 = d * (0.5 + Double(scByte >> 4)) * 0.25
                let qhVal = Int(base.load(fromByteOffset: 66 + ib32, as: UInt8.self))
                for l in 0..<4 {
                    let dl = l < 2 ? db0 : db1
                    let qsByte = Int(base.load(fromByteOffset: 2 + 4 * ib32 + l, as: UInt8.self))
                    let signByte = base.load(fromByteOffset: 2 + 32 + 4 * ib32 + l, as: UInt8.self)
                    let idx = qsByte | ((qhVal << (8 - 2 * l)) & 0x300)
                    let gridWord = iq2SGrid[idx]
                    for j in 0..<8 {
                        let gv = Double(UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        let sgn: Double = (signByte & kmaskIQ2XS[j]) != 0 ? -1.0 : 1.0
                        out[yIdx] = dl * gv * sgn
                        yIdx += 1
                    }
                }
            }

        case .iq3_xxs:
            let d = float16ToDouble(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let aux32 = loadU32(base, offset: 2 + 64 + 4 * ib32)
                let db = d * (0.5 + Double(aux32 >> 28)) * 0.5
                for l in 0..<4 {
                    let signs = ksignsIQ2XS[Int((aux32 >> (7 * l)) & 127)]
                    let g1Idx = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 0, as: UInt8.self))
                    let g2Idx = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 1, as: UInt8.self))
                    let g1 = iq3XXSGrid[g1Idx]
                    let g2 = iq3XXSGrid[g2Idx]
                    for j in 0..<4 {
                        let v1 = Double(UInt8(truncatingIfNeeded: g1 >> (8 * j)))
                        let v2 = Double(UInt8(truncatingIfNeeded: g2 >> (8 * j)))
                        let s1: Double = (signs & kmaskIQ2XS[j + 0]) != 0 ? -1.0 : 1.0
                        let s2: Double = (signs & kmaskIQ2XS[j + 4]) != 0 ? -1.0 : 1.0
                        out[yIdx + j + 0] = db * v1 * s1
                        out[yIdx + j + 4] = db * v2 * s2
                    }
                    yIdx += 8
                }
            }

        case .iq3_s:
            let d = float16ToDouble(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let scByte = base.load(fromByteOffset: 106 + ib32 / 2, as: UInt8.self)
                let scNib = Int((scByte >> (4 * (ib32 % 2))) & 0x0F)
                let db = d * Double(1 + 2 * scNib)
                let qhVal = Int(base.load(fromByteOffset: 66 + ib32, as: UInt8.self))
                for l in 0..<4 {
                    let qs0 = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 0, as: UInt8.self))
                    let qs1 = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 1, as: UInt8.self))
                    let signByte = base.load(fromByteOffset: 74 + 4 * ib32 + l, as: UInt8.self)
                    let idx1 = qs0 | ((qhVal << (8 - 2 * l)) & 256)
                    let idx2 = qs1 | ((qhVal << (7 - 2 * l)) & 256)
                    let g1 = iq3SGrid[idx1]
                    let g2 = iq3SGrid[idx2]
                    for j in 0..<4 {
                        let v1 = Double(UInt8(truncatingIfNeeded: g1 >> (8 * j)))
                        let v2 = Double(UInt8(truncatingIfNeeded: g2 >> (8 * j)))
                        let s1: Double = (signByte & kmaskIQ2XS[j + 0]) != 0 ? -1.0 : 1.0
                        let s2: Double = (signByte & kmaskIQ2XS[j + 4]) != 0 ? -1.0 : 1.0
                        out[yIdx + j + 0] = db * v1 * s1
                        out[yIdx + j + 4] = db * v2 * s2
                    }
                    yIdx += 8
                }
            }
        }
    }

    // MARK: - Block Dequantization (Upstream Float32 Exact Order)

    /// Dequantizes one encoded GGML block in the exact float32 operation order
    /// of upstream `ggml-quants.c` (bit-for-bit identical across all 15 types).
    public static func dequantizeBlockFloat32(
        type: GGMLQuantType,
        block: UnsafeRawBufferPointer,
        into output: UnsafeMutableBufferPointer<Float>
    ) throws {
        let expectedBytes = type.blockBytes
        guard block.count >= expectedBytes else {
            throw GGMLQuantReferenceError.invalidBlockBufferLength(
                type: type, expected: expectedBytes, actual: block.count)
        }
        let expectedElems = type.blockElements
        guard output.count >= expectedElems else {
            throw GGMLQuantReferenceError.invalidOutputLength(
                expected: expectedElems, actual: output.count)
        }
        guard let base = block.baseAddress, let out = output.baseAddress else {
            throw GGMLQuantReferenceError.invalidBlockBufferLength(
                type: type, expected: expectedBytes, actual: 0)
        }

        switch type {
        case .f32, .bf16:
            throw GGMLQuantReferenceError.unsupportedQuantType(type)

        case .q8_0:
            let d = float16ToFloat(loadU16(base, offset: 0))
            for j in 0..<32 {
                let q = base.load(fromByteOffset: 2 + j, as: Int8.self)
                out[j] = Float(q) * d
            }

        case .q2_k:
            let d = float16ToFloat(loadU16(base, offset: 80))
            let minVal = float16ToFloat(loadU16(base, offset: 82))
            var yIdx = 0
            var isIdx = 0
            var qOff = 16
            for _ in 0..<2 {
                var shift = 0
                for _ in 0..<4 {
                    var sc = base.load(fromByteOffset: isIdx, as: UInt8.self)
                    isIdx += 1
                    var dl = d * Float(sc & 0x0F)
                    var ml = minVal * Float(sc >> 4)
                    for l in 0..<16 {
                        let q = Int8((base.load(fromByteOffset: qOff + l, as: UInt8.self) >> shift) & 3)
                        out[yIdx] = dl * Float(q) - ml
                        yIdx += 1
                    }

                    sc = base.load(fromByteOffset: isIdx, as: UInt8.self)
                    isIdx += 1
                    dl = d * Float(sc & 0x0F)
                    ml = minVal * Float(sc >> 4)
                    for l in 0..<16 {
                        let q = Int8((base.load(fromByteOffset: qOff + l + 16, as: UInt8.self) >> shift) & 3)
                        out[yIdx] = dl * Float(q) - ml
                        yIdx += 1
                    }
                    shift += 2
                }
                qOff += 32
            }

        case .q3_k:
            let dAll = float16ToFloat(loadU16(base, offset: 108))
            let sOff = 96
            var unpackedScales = [Int](repeating: 0, count: 16)
            for j in 0..<16 {
                let low4: Int
                if j < 8 {
                    low4 = Int(base.load(fromByteOffset: sOff + j, as: UInt8.self) & 0x0F)
                } else {
                    low4 = Int(base.load(fromByteOffset: sOff + j - 8, as: UInt8.self) >> 4)
                }
                let hi2 = Int((base.load(fromByteOffset: sOff + 8 + (j % 4), as: UInt8.self) >> (2 * (j / 4))) & 3)
                unpackedScales[j] = (low4 | (hi2 << 4)) - 32
            }
            var yIdx = 0
            var isIdx = 0
            var qOff = 32
            var m: UInt8 = 1
            for _ in 0..<2 {
                var shift = 0
                for _ in 0..<4 {
                    var dl = dAll * Float(unpackedScales[isIdx])
                    isIdx += 1
                    for l in 0..<16 {
                        let qLow = Int((base.load(fromByteOffset: qOff + l, as: UInt8.self) >> shift) & 3)
                        let hBit = (base.load(fromByteOffset: l, as: UInt8.self) & m) != 0 ? 0 : 4
                        out[yIdx] = dl * Float(qLow - hBit)
                        yIdx += 1
                    }

                    dl = dAll * Float(unpackedScales[isIdx])
                    isIdx += 1
                    for l in 0..<16 {
                        let qLow = Int((base.load(fromByteOffset: qOff + l + 16, as: UInt8.self) >> shift) & 3)
                        let hBit = (base.load(fromByteOffset: l + 16, as: UInt8.self) & m) != 0 ? 0 : 4
                        out[yIdx] = dl * Float(qLow - hBit)
                        yIdx += 1
                    }
                    shift += 2
                    m &<<= 1
                }
                qOff += 32
            }

        case .q4_k:
            let d = float16ToFloat(loadU16(base, offset: 0))
            let minVal = float16ToFloat(loadU16(base, offset: 2))
            let scalesPtr = base.advanced(by: 4)
            var yIdx = 0
            var qOff = 16
            var isIdx = 0
            for _ in 0..<4 {
                let (sc0, m0) = getScaleMinK4(isIdx, scalesBase: scalesPtr)
                let d1 = d * Float(sc0)
                let m1 = minVal * Float(m0)
                let (sc1, m1Raw) = getScaleMinK4(isIdx + 1, scalesBase: scalesPtr)
                let d2 = d * Float(sc1)
                let m2 = minVal * Float(m1Raw)
                for l in 0..<32 {
                    let q = base.load(fromByteOffset: qOff + l, as: UInt8.self)
                    out[yIdx] = d1 * Float(q & 0x0F) - m1
                    yIdx += 1
                }
                for l in 0..<32 {
                    let q = base.load(fromByteOffset: qOff + l, as: UInt8.self)
                    out[yIdx] = d2 * Float(q >> 4) - m2
                    yIdx += 1
                }
                qOff += 32
                isIdx += 2
            }

        case .q5_k:
            let d = float16ToFloat(loadU16(base, offset: 0))
            let minVal = float16ToFloat(loadU16(base, offset: 2))
            let scalesPtr = base.advanced(by: 4)
            let qhOff = 16
            var qlOff = 48
            var yIdx = 0
            var isIdx = 0
            var u1: UInt8 = 1
            var u2: UInt8 = 2
            for _ in 0..<4 {
                let (sc0, m0) = getScaleMinK4(isIdx, scalesBase: scalesPtr)
                let d1 = d * Float(sc0)
                let m1 = minVal * Float(m0)
                let (sc1, m1Raw) = getScaleMinK4(isIdx + 1, scalesBase: scalesPtr)
                let d2 = d * Float(sc1)
                let m2 = minVal * Float(m1Raw)
                for l in 0..<32 {
                    let ql = base.load(fromByteOffset: qlOff + l, as: UInt8.self)
                    let qh = base.load(fromByteOffset: qhOff + l, as: UInt8.self)
                    let q = Int(ql & 0x0F) + ((qh & u1) != 0 ? 16 : 0)
                    out[yIdx] = d1 * Float(q) - m1
                    yIdx += 1
                }
                for l in 0..<32 {
                    let ql = base.load(fromByteOffset: qlOff + l, as: UInt8.self)
                    let qh = base.load(fromByteOffset: qhOff + l, as: UInt8.self)
                    let q = Int(ql >> 4) + ((qh & u2) != 0 ? 16 : 0)
                    out[yIdx] = d2 * Float(q) - m2
                    yIdx += 1
                }
                qlOff += 32
                isIdx += 2
                u1 &<<= 2
                u2 &<<= 2
            }

        case .q6_k:
            let d = float16ToFloat(loadU16(base, offset: 208))
            var qlOff = 0
            var qhOff = 128
            var scOff = 192
            var yBase = 0
            for _ in 0..<2 {
                for l in 0..<32 {
                    let isSub = l / 16
                    let ql0 = base.load(fromByteOffset: qlOff + l, as: UInt8.self)
                    let ql32 = base.load(fromByteOffset: qlOff + l + 32, as: UInt8.self)
                    let qh = base.load(fromByteOffset: qhOff + l, as: UInt8.self)
                    let q1 = Int((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32
                    let q2 = Int((ql32 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32
                    let q3 = Int((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32
                    let q4 = Int((ql32 >> 4) | (((qh >> 6) & 3) << 4)) - 32
                    let sc0 = Float(base.load(fromByteOffset: scOff + isSub + 0, as: Int8.self))
                    let sc2 = Float(base.load(fromByteOffset: scOff + isSub + 2, as: Int8.self))
                    let sc4 = Float(base.load(fromByteOffset: scOff + isSub + 4, as: Int8.self))
                    let sc6 = Float(base.load(fromByteOffset: scOff + isSub + 6, as: Int8.self))
                    out[yBase + l + 0] = d * sc0 * Float(q1)
                    out[yBase + l + 32] = d * sc2 * Float(q2)
                    out[yBase + l + 64] = d * sc4 * Float(q3)
                    out[yBase + l + 96] = d * sc6 * Float(q4)
                }
                yBase += 128
                qlOff += 64
                qhOff += 32
                scOff += 8
            }

        case .iq4_nl:
            let d = float16ToFloat(loadU16(base, offset: 0))
            for j in 0..<16 {
                let q = base.load(fromByteOffset: 2 + j, as: UInt8.self)
                out[j] = d * Float(kvaluesIQ4NL[Int(q & 0x0F)])
                out[j + 16] = d * Float(kvaluesIQ4NL[Int(q >> 4)])
            }

        case .iq4_xs:
            let d = float16ToFloat(loadU16(base, offset: 0))
            let scalesH = loadU16(base, offset: 2)
            for ib in 0..<8 {
                let sl = base.load(fromByteOffset: 4 + ib / 2, as: UInt8.self)
                let ls = Int((sl >> (4 * (ib % 2))) & 0x0F) | (Int((scalesH >> (2 * ib)) & 3) << 4)
                let dl = d * Float(ls - 32)
                let qsOff = 8 + 16 * ib
                let yBase = 32 * ib
                for j in 0..<16 {
                    let q = base.load(fromByteOffset: qsOff + j, as: UInt8.self)
                    out[yBase + j] = dl * Float(kvaluesIQ4NL[Int(q & 0x0F)])
                    out[yBase + j + 16] = dl * Float(kvaluesIQ4NL[Int(q >> 4)])
                }
            }

        case .iq1_s:
            let d = float16ToFloat(loadU16(base, offset: 0))
            var yIdx = 0
            for ib in 0..<8 {
                let qhVal = loadU16(base, offset: 34 + 2 * ib)
                let dl = d * Float(2 * Int((qhVal >> 12) & 7) + 1)
                let delta = (qhVal & 0x8000) != 0 ? -iq1SDeltaFloat : iq1SDeltaFloat
                for l in 0..<4 {
                    let qsByte = Int(base.load(fromByteOffset: 2 + 4 * ib + l, as: UInt8.self))
                    let hi = Int((qhVal >> (3 * l)) & 7) << 8
                    let gridWord = iq1SGrid[qsByte | hi]
                    for j in 0..<8 {
                        let gv = Int8(bitPattern: UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        out[yIdx] = dl * (Float(gv) + delta)
                        yIdx += 1
                    }
                }
            }

        case .iq1_m:
            let sc0 = loadU16(base, offset: 48)
            let sc1 = loadU16(base, offset: 50)
            let sc2 = loadU16(base, offset: 52)
            let sc3 = loadU16(base, offset: 54)
            let dBits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000)
            let d = float16ToFloat(dBits)
            var yIdx = 0
            for ib in 0..<8 {
                let scWord = loadU16(base, offset: 48 + 2 * (ib / 2))
                let dl1 = d * Float(2 * Int((scWord >> (6 * (ib % 2) + 0)) & 7) + 1)
                let dl2 = d * Float(2 * Int((scWord >> (6 * (ib % 2) + 3)) & 7) + 1)
                let qh0 = base.load(fromByteOffset: 32 + 2 * ib, as: UInt8.self)
                let qh1 = base.load(fromByteOffset: 32 + 2 * ib + 1, as: UInt8.self)
                let qs0 = Int(base.load(fromByteOffset: 4 * ib + 0, as: UInt8.self))
                let qs1 = Int(base.load(fromByteOffset: 4 * ib + 1, as: UInt8.self))
                let qs2 = Int(base.load(fromByteOffset: 4 * ib + 2, as: UInt8.self))
                let qs3 = Int(base.load(fromByteOffset: 4 * ib + 3, as: UInt8.self))
                let idx0 = qs0 | ((Int(qh0) << 8) & 0x700)
                let idx1 = qs1 | ((Int(qh0) << 4) & 0x700)
                let idx2 = qs2 | ((Int(qh1) << 8) & 0x700)
                let idx3 = qs3 | ((Int(qh1) << 4) & 0x700)
                let indices = [idx0, idx1, idx2, idx3]
                let deltaArr: [Float] = [
                    (qh0 & 0x08) != 0 ? -iq1MDeltaFloat : iq1MDeltaFloat,
                    (qh0 & 0x80) != 0 ? -iq1MDeltaFloat : iq1MDeltaFloat,
                    (qh1 & 0x08) != 0 ? -iq1MDeltaFloat : iq1MDeltaFloat,
                    (qh1 & 0x80) != 0 ? -iq1MDeltaFloat : iq1MDeltaFloat,
                ]
                for l in 0..<4 {
                    let dl = l < 2 ? dl1 : dl2
                    let delta = deltaArr[l]
                    let gridWord = iq1SGrid[indices[l]]
                    for j in 0..<8 {
                        let gv = Int8(bitPattern: UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        out[yIdx] = dl * (Float(gv) + delta)
                        yIdx += 1
                    }
                }
            }

        case .iq2_xxs:
            let d = float16ToFloat(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let subOff = 2 + 8 * ib32
                let aux32S = loadU32(base, offset: subOff + 4)
                let db = d * (0.5 + Float(aux32S >> 28)) * 0.25
                for l in 0..<4 {
                    let gIdx = Int(base.load(fromByteOffset: subOff + l, as: UInt8.self))
                    let gridWord = iq2XXSGrid[gIdx]
                    let signs = ksignsIQ2XS[Int((aux32S >> (7 * l)) & 127)]
                    for j in 0..<8 {
                        let gv = Float(UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        let sgn: Float = (signs & kmaskIQ2XS[j]) != 0 ? -1.0 : 1.0
                        out[yIdx] = db * gv * sgn
                        yIdx += 1
                    }
                }
            }

        case .iq2_xs:
            let d = float16ToFloat(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let scByte = base.load(fromByteOffset: 66 + ib32, as: UInt8.self)
                let db0 = d * (0.5 + Float(scByte & 0x0F)) * 0.25
                let db1 = d * (0.5 + Float(scByte >> 4)) * 0.25
                for l in 0..<4 {
                    let qVal = loadU16(base, offset: 2 + 8 * ib32 + 2 * l)
                    let gridWord = iq2XSGrid[Int(qVal & 511)]
                    let signs = ksignsIQ2XS[Int(qVal >> 9)]
                    let db = l < 2 ? db0 : db1
                    for j in 0..<8 {
                        let gv = Float(UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        let sgn: Float = (signs & kmaskIQ2XS[j]) != 0 ? -1.0 : 1.0
                        out[yIdx] = db * gv * sgn
                        yIdx += 1
                    }
                }
            }

        case .iq2_s:
            let d = float16ToFloat(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let scByte = base.load(fromByteOffset: 74 + ib32, as: UInt8.self)
                let db0 = d * (0.5 + Float(scByte & 0x0F)) * 0.25
                let db1 = d * (0.5 + Float(scByte >> 4)) * 0.25
                let qhVal = Int(base.load(fromByteOffset: 66 + ib32, as: UInt8.self))
                for l in 0..<4 {
                    let dl = l < 2 ? db0 : db1
                    let qsByte = Int(base.load(fromByteOffset: 2 + 4 * ib32 + l, as: UInt8.self))
                    let signByte = base.load(fromByteOffset: 2 + 32 + 4 * ib32 + l, as: UInt8.self)
                    let idx = qsByte | ((qhVal << (8 - 2 * l)) & 0x300)
                    let gridWord = iq2SGrid[idx]
                    for j in 0..<8 {
                        let gv = Float(UInt8(truncatingIfNeeded: gridWord >> (8 * j)))
                        let sgn: Float = (signByte & kmaskIQ2XS[j]) != 0 ? -1.0 : 1.0
                        out[yIdx] = dl * gv * sgn
                        yIdx += 1
                    }
                }
            }

        case .iq3_xxs:
            let d = float16ToFloat(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let aux32 = loadU32(base, offset: 2 + 64 + 4 * ib32)
                let db = d * (0.5 + Float(aux32 >> 28)) * 0.5
                for l in 0..<4 {
                    let signs = ksignsIQ2XS[Int((aux32 >> (7 * l)) & 127)]
                    let g1Idx = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 0, as: UInt8.self))
                    let g2Idx = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 1, as: UInt8.self))
                    let g1 = iq3XXSGrid[g1Idx]
                    let g2 = iq3XXSGrid[g2Idx]
                    for j in 0..<4 {
                        let v1 = Float(UInt8(truncatingIfNeeded: g1 >> (8 * j)))
                        let v2 = Float(UInt8(truncatingIfNeeded: g2 >> (8 * j)))
                        let s1: Float = (signs & kmaskIQ2XS[j + 0]) != 0 ? -1.0 : 1.0
                        let s2: Float = (signs & kmaskIQ2XS[j + 4]) != 0 ? -1.0 : 1.0
                        out[yIdx + j + 0] = db * v1 * s1
                        out[yIdx + j + 4] = db * v2 * s2
                    }
                    yIdx += 8
                }
            }

        case .iq3_s:
            let d = float16ToFloat(loadU16(base, offset: 0))
            var yIdx = 0
            for ib32 in 0..<8 {
                let scByte = base.load(fromByteOffset: 106 + ib32 / 2, as: UInt8.self)
                let scNib = Int((scByte >> (4 * (ib32 % 2))) & 0x0F)
                let db = d * Float(1 + 2 * scNib)
                let qhVal = Int(base.load(fromByteOffset: 66 + ib32, as: UInt8.self))
                for l in 0..<4 {
                    let qs0 = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 0, as: UInt8.self))
                    let qs1 = Int(base.load(fromByteOffset: 2 + 8 * ib32 + 2 * l + 1, as: UInt8.self))
                    let signByte = base.load(fromByteOffset: 74 + 4 * ib32 + l, as: UInt8.self)
                    let idx1 = qs0 | ((qhVal << (8 - 2 * l)) & 256)
                    let idx2 = qs1 | ((qhVal << (7 - 2 * l)) & 256)
                    let g1 = iq3SGrid[idx1]
                    let g2 = iq3SGrid[idx2]
                    for j in 0..<4 {
                        let v1 = Float(UInt8(truncatingIfNeeded: g1 >> (8 * j)))
                        let v2 = Float(UInt8(truncatingIfNeeded: g2 >> (8 * j)))
                        let s1: Float = (signByte & kmaskIQ2XS[j + 0]) != 0 ? -1.0 : 1.0
                        let s2: Float = (signByte & kmaskIQ2XS[j + 4]) != 0 ? -1.0 : 1.0
                        out[yIdx + j + 0] = db * v1 * s1
                        out[yIdx + j + 4] = db * v2 * s2
                    }
                    yIdx += 8
                }
            }
        }
    }

    // MARK: - Row / Matrix Dequantization and Float64 GEMV / GEMM

    /// Dequantizes a contiguous row of `cols` elements into `Double`.
    public static func dequantizeRow(
        type: GGMLQuantType,
        bytes: UnsafeRawBufferPointer,
        cols: Int
    ) throws -> [Double] {
        guard type != .f32 && type != .bf16 else {
            throw GGMLQuantReferenceError.unsupportedQuantType(type)
        }
        let rowBytes = try type.rowBytes(cols: cols)
        guard bytes.count >= rowBytes else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: 0, requiredBytes: rowBytes, bufferBytes: bytes.count)
        }
        let blocksPerRow = cols / type.blockElements
        let blockBytes = type.blockBytes
        let blockElems = type.blockElements
        var result = [Double](repeating: 0.0, count: cols)
        guard let srcBase = bytes.baseAddress else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: 0, requiredBytes: rowBytes, bufferBytes: 0)
        }
        try result.withUnsafeMutableBufferPointer { (dstBuf: inout UnsafeMutableBufferPointer<Double>) -> Void in
            guard let dstBase = dstBuf.baseAddress else { return }
            for b in 0..<blocksPerRow {
                let blockSlice = UnsafeRawBufferPointer(
                    start: srcBase.advanced(by: b * blockBytes), count: blockBytes)
                let outSlice = UnsafeMutableBufferPointer(
                    start: dstBase.advanced(by: b * blockElems), count: blockElems)
                try dequantizeBlock(type: type, block: blockSlice, into: outSlice)
            }
        }
        return result
    }

    /// Dequantizes a contiguous row of `cols` elements in exact upstream
    /// `ggml-quants.c` float32 arithmetic.
    public static func dequantizeRowFloat32(
        type: GGMLQuantType,
        bytes: UnsafeRawBufferPointer,
        cols: Int
    ) throws -> [Float] {
        guard type != .f32 && type != .bf16 else {
            throw GGMLQuantReferenceError.unsupportedQuantType(type)
        }
        let rowBytes = try type.rowBytes(cols: cols)
        guard bytes.count >= rowBytes else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: 0, requiredBytes: rowBytes, bufferBytes: bytes.count)
        }
        let blocksPerRow = cols / type.blockElements
        let blockBytes = type.blockBytes
        let blockElems = type.blockElements
        var result = [Float](repeating: 0.0, count: cols)
        guard let srcBase = bytes.baseAddress else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: 0, requiredBytes: rowBytes, bufferBytes: 0)
        }
        try result.withUnsafeMutableBufferPointer { (dstBuf: inout UnsafeMutableBufferPointer<Float>) -> Void in
            guard let dstBase = dstBuf.baseAddress else { return }
            for b in 0..<blocksPerRow {
                let blockSlice = UnsafeRawBufferPointer(
                    start: srcBase.advanced(by: b * blockBytes), count: blockBytes)
                let outSlice = UnsafeMutableBufferPointer(
                    start: dstBase.advanced(by: b * blockElems), count: blockElems)
                try dequantizeBlockFloat32(type: type, block: blockSlice, into: outSlice)
            }
        }
        return result
    }

    /// Dequantizes a row-major `[rows, cols]` quantized matrix into `Double`.
    public static func dequantizeMatrix(
        type: GGMLQuantType,
        bytes: UnsafeRawBufferPointer,
        byteOffset: Int = 0,
        rows: Int,
        cols: Int
    ) throws -> [Double] {
        guard type != .f32 && type != .bf16 else {
            throw GGMLQuantReferenceError.unsupportedQuantType(type)
        }
        let totalBytes = try type.matrixBytes(rows: rows, cols: cols)
        let (endOffset, endOverflow) = byteOffset.addingReportingOverflow(totalBytes)
        guard byteOffset >= 0, !endOverflow, endOffset <= bytes.count else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: byteOffset, requiredBytes: totalBytes, bufferBytes: bytes.count)
        }
        guard let base = bytes.baseAddress else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: byteOffset, requiredBytes: totalBytes, bufferBytes: 0)
        }
        let rowBytes = totalBytes / rows
        let blocksPerRow = cols / type.blockElements
        let blockBytes = type.blockBytes
        let blockElems = type.blockElements
        let (elemCount, elemOverflow) = rows.multipliedReportingOverflow(by: cols)
        guard !elemOverflow else {
            throw GGMLQuantReferenceError.invalidOutputLength(expected: Int.max, actual: 0)
        }
        var result = [Double](repeating: 0.0, count: elemCount)
        try result.withUnsafeMutableBufferPointer { (dstBuf: inout UnsafeMutableBufferPointer<Double>) -> Void in
            guard let dstBase = dstBuf.baseAddress else { return }
            for r in 0..<rows {
                let rowStart = base.advanced(by: byteOffset + r * rowBytes)
                let dstRow = dstBase.advanced(by: r * cols)
                for b in 0..<blocksPerRow {
                    let blockSlice = UnsafeRawBufferPointer(
                        start: rowStart.advanced(by: b * blockBytes), count: blockBytes)
                    let outSlice = UnsafeMutableBufferPointer(
                        start: dstRow.advanced(by: b * blockElems), count: blockElems)
                    try dequantizeBlock(type: type, block: blockSlice, into: outSlice)
                }
            }
        }
        return result
    }

    /// Convenience `Data` overload of ``dequantizeMatrix(type:bytes:byteOffset:rows:cols:)``.
    public static func dequantizeMatrix(
        type: GGMLQuantType,
        data: Data,
        byteOffset: Int = 0,
        rows: Int,
        cols: Int
    ) throws -> [Double] {
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [Double] in
            try dequantizeMatrix(
                type: type, bytes: raw, byteOffset: byteOffset, rows: rows, cols: cols)
        }
    }

    /// Computes exact float64 `y = W @ x` (`[rows]` from `W[rows, cols]` and
    /// `x[cols]`), dequantizing one block at a time without materializing the
    /// full weight matrix.
    public static func matvecFloat64(
        type: GGMLQuantType,
        weights: UnsafeRawBufferPointer,
        weightByteOffset: Int = 0,
        rows: Int,
        cols: Int,
        input: [Double]
    ) throws -> [Double] {
        guard input.count == cols else {
            throw GGMLQuantReferenceError.invalidInputLength(expected: cols, actual: input.count)
        }
        return try matmulFloat64(
            type: type,
            weights: weights,
            weightByteOffset: weightByteOffset,
            rows: rows,
            cols: cols,
            input: input,
            batchSize: 1)
    }

    /// Convenience `Data` overload of ``matvecFloat64(type:weights:weightByteOffset:rows:cols:input:)``.
    public static func matvecFloat64(
        type: GGMLQuantType,
        weights: Data,
        weightByteOffset: Int = 0,
        rows: Int,
        cols: Int,
        input: [Double]
    ) throws -> [Double] {
        try weights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [Double] in
            try matvecFloat64(
                type: type,
                weights: raw,
                weightByteOffset: weightByteOffset,
                rows: rows,
                cols: cols,
                input: input)
        }
    }

    /// Computes exact float64 `Y = X @ W^T` (`[batchSize, rows]` row-major)
    /// from quantized `W[rows, cols]` and `X[batchSize, cols]`, dequantizing
    /// one block at a time in float64.
    public static func matmulFloat64(
        type: GGMLQuantType,
        weights: UnsafeRawBufferPointer,
        weightByteOffset: Int = 0,
        rows: Int,
        cols: Int,
        input: [Double],
        batchSize: Int
    ) throws -> [Double] {
        guard type != .f32 && type != .bf16 else {
            throw GGMLQuantReferenceError.unsupportedQuantType(type)
        }
        guard batchSize > 0 else {
            throw GGMLQuantReferenceError.nonPositiveDimension(name: "batchSize", value: batchSize)
        }
        guard cols > 0 else {
            throw GGMLQuantReferenceError.nonPositiveDimension(name: "cols", value: cols)
        }
        let (expectedInput, inOverflow) = batchSize.multipliedReportingOverflow(by: cols)
        guard !inOverflow, input.count == expectedInput else {
            throw GGMLQuantReferenceError.invalidInputLength(
                expected: inOverflow ? Int.max : expectedInput, actual: input.count)
        }
        let totalBytes = try type.matrixBytes(rows: rows, cols: cols)
        let (endOffset, endOverflow) = weightByteOffset.addingReportingOverflow(totalBytes)
        guard weightByteOffset >= 0, !endOverflow, endOffset <= weights.count else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: weightByteOffset, requiredBytes: totalBytes, bufferBytes: weights.count)
        }
        guard let base = weights.baseAddress else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: weightByteOffset, requiredBytes: totalBytes, bufferBytes: 0)
        }

        let rowBytes = totalBytes / rows
        let blocksPerRow = cols / type.blockElements
        let blockBytes = type.blockBytes
        let blockElems = type.blockElements

        let (outCount, outOverflow) = batchSize.multipliedReportingOverflow(by: rows)
        guard !outOverflow else {
            throw GGMLQuantReferenceError.invalidOutputLength(expected: Int.max, actual: 0)
        }
        var output = [Double](repeating: 0.0, count: outCount)
        var blockScratch = [Double](repeating: 0.0, count: blockElems)

        try blockScratch.withUnsafeMutableBufferPointer { (scratchBuf: inout UnsafeMutableBufferPointer<Double>) -> Void in
            guard let wBlock = scratchBuf.baseAddress else { return }
            for r in 0..<rows {
                let rowStart = base.advanced(by: weightByteOffset + r * rowBytes)
                for b in 0..<blocksPerRow {
                    let blockSlice = UnsafeRawBufferPointer(
                        start: rowStart.advanced(by: b * blockBytes), count: blockBytes)
                    try dequantizeBlock(type: type, block: blockSlice, into: scratchBuf)
                    let kBase = b * blockElems
                    for m in 0..<batchSize {
                        let xBase = m * cols + kBase
                        var acc = output[m * rows + r]
                        for k in 0..<blockElems {
                            acc += wBlock[k] * input[xBase + k]
                        }
                        output[m * rows + r] = acc
                    }
                }
            }
        }
        return output
    }

    /// Convenience `Data` overload of ``matmulFloat64(type:weights:weightByteOffset:rows:cols:input:batchSize:)``.
    public static func matmulFloat64(
        type: GGMLQuantType,
        weights: Data,
        weightByteOffset: Int = 0,
        rows: Int,
        cols: Int,
        input: [Double],
        batchSize: Int
    ) throws -> [Double] {
        try weights.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [Double] in
            try matmulFloat64(
                type: type,
                weights: raw,
                weightByteOffset: weightByteOffset,
                rows: rows,
                cols: cols,
                input: input,
                batchSize: batchSize)
        }
    }

    /// Gathers and dequantizes `rowIndices` from a quantized table (contiguous
    /// when `pageBytes == 0`, or paged `EngramRowPage` v3 when `pageBytes > 0`
    /// and `rowsPerPage > 0`) into `[rowIndices.count, cols]` `Double`.
    public static func gatherRowsFloat64(
        type: GGMLQuantType,
        table: UnsafeRawBufferPointer,
        tableByteOffset: Int = 0,
        cols: Int,
        rowIndices: [UInt32],
        pageBytes: Int = 0,
        rowsPerPage: Int = 0
    ) throws -> [Double] {
        guard type != .f32 && type != .bf16 else {
            throw GGMLQuantReferenceError.unsupportedQuantType(type)
        }
        let rowBytes = try type.rowBytes(cols: cols)
        guard tableByteOffset >= 0 else {
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: tableByteOffset, requiredBytes: rowBytes, bufferBytes: table.count)
        }
        if pageBytes != 0 || rowsPerPage != 0 {
            let (pagePayload, ppOverflow) = rowsPerPage.multipliedReportingOverflow(by: rowBytes)
            guard pageBytes > 0, rowsPerPage > 0, !ppOverflow, pagePayload <= pageBytes else {
                throw GGMLQuantReferenceError.invalidPageConfiguration(
                    pageBytes: pageBytes, rowsPerPage: rowsPerPage, rowBytes: rowBytes)
            }
        }
        guard let base = table.baseAddress else {
            if rowIndices.isEmpty { return [] }
            throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                offset: tableByteOffset, requiredBytes: rowBytes, bufferBytes: 0)
        }
        let (outCount, outOverflow) = rowIndices.count.multipliedReportingOverflow(by: cols)
        guard !outOverflow else {
            throw GGMLQuantReferenceError.invalidOutputLength(expected: Int.max, actual: 0)
        }
        var output = [Double](repeating: 0.0, count: outCount)
        let blocksPerRow = cols / type.blockElements
        let blockBytes = type.blockBytes
        let blockElems = type.blockElements

        try output.withUnsafeMutableBufferPointer { (dstBuf: inout UnsafeMutableBufferPointer<Double>) -> Void in
            guard let dstBase = dstBuf.baseAddress else { return }
            for (outRow, rawIndex) in rowIndices.enumerated() {
                let rowIdx = Int(rawIndex)
                let bytePos: Int
                if pageBytes > 0 {
                    let page = rowIdx / rowsPerPage
                    let within = rowIdx % rowsPerPage
                    let (pageOff, poOverflow) = page.multipliedReportingOverflow(by: pageBytes)
                    let (withinOff, woOverflow) = within.multipliedReportingOverflow(by: rowBytes)
                    let (relOff, roOverflow) = pageOff.addingReportingOverflow(withinOff)
                    let (absOff, aoOverflow) = tableByteOffset.addingReportingOverflow(relOff)
                    guard !poOverflow, !woOverflow, !roOverflow, !aoOverflow else {
                        throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                            offset: tableByteOffset, requiredBytes: rowBytes, bufferBytes: table.count)
                    }
                    bytePos = absOff
                } else {
                    let (relOff, roOverflow) = rowIdx.multipliedReportingOverflow(by: rowBytes)
                    let (absOff, aoOverflow) = tableByteOffset.addingReportingOverflow(relOff)
                    guard !roOverflow, !aoOverflow else {
                        throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                            offset: tableByteOffset, requiredBytes: rowBytes, bufferBytes: table.count)
                    }
                    bytePos = absOff
                }
                let (endPos, endOverflow) = bytePos.addingReportingOverflow(rowBytes)
                guard bytePos >= 0, !endOverflow, endPos <= table.count else {
                    throw GGMLQuantReferenceError.byteOffsetOutOfBounds(
                        offset: bytePos, requiredBytes: rowBytes, bufferBytes: table.count)
                }
                let rowPtr = base.advanced(by: bytePos)
                let dstRow = dstBase.advanced(by: outRow * cols)
                for b in 0..<blocksPerRow {
                    let blockSlice = UnsafeRawBufferPointer(
                        start: rowPtr.advanced(by: b * blockBytes), count: blockBytes)
                    let outSlice = UnsafeMutableBufferPointer(
                        start: dstRow.advanced(by: b * blockElems), count: blockElems)
                    try dequantizeBlock(type: type, block: blockSlice, into: outSlice)
                }
            }
        }
        return output
    }

    // MARK: - Upstream GGML Lookup Tables (MIT, ggml-org/llama.cpp)

    public static let kvaluesIQ4NL: [Int8] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    ]

    public static let kmaskIQ2XS: [UInt8] = [
        1, 2, 4, 8, 16, 32, 64, 128
    ]

    public static let ksignsIQ2XS: [UInt8] = [
          0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
        144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
        160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
         48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
        192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
         80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
         96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
        240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
    ]

    public static let iq2XXSGrid: [UInt64] = [
        0x0808080808080808, 0x080808080808082B, 0x0808080808081919, 0x0808080808082B08,
        0x0808080808082B2B, 0x0808080808190819, 0x0808080808191908, 0x08080808082B0808,
        0x08080808082B082B, 0x08080808082B2B08, 0x08080808082B2B2B, 0x0808080819080819,
        0x0808080819081908, 0x0808080819190808, 0x0808080819192B08, 0x08080808192B0819,
        0x08080808192B1908, 0x080808082B080808, 0x080808082B08082B, 0x080808082B082B2B,
        0x080808082B2B082B, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
        0x0808081908191919, 0x0808081919080808, 0x080808192B081908, 0x080808192B192B08,
        0x0808082B08080808, 0x0808082B0808082B, 0x0808082B082B082B, 0x0808082B2B08082B,
        0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082B0819,
        0x08081908082B1908, 0x0808190819080808, 0x080819081908082B, 0x0808190819082B08,
        0x08081908192B0808, 0x080819082B080819, 0x080819082B081908, 0x080819082B190808,
        0x080819082B2B1908, 0x0808191908080808, 0x080819190808082B, 0x0808191908082B08,
        0x08081919082B0808, 0x080819191908192B, 0x08081919192B2B19, 0x080819192B080808,
        0x080819192B190819, 0x0808192B08082B19, 0x0808192B08190808, 0x0808192B19080808,
        0x0808192B2B081908, 0x0808192B2B2B1908, 0x08082B0808080808, 0x08082B0808081919,
        0x08082B0808082B08, 0x08082B0808191908, 0x08082B08082B2B08, 0x08082B0819080819,
        0x08082B0819081908, 0x08082B0819190808, 0x08082B081919082B, 0x08082B082B082B08,
        0x08082B1908081908, 0x08082B1919080808, 0x08082B2B0808082B, 0x08082B2B08191908,
        0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082B0819,
        0x0819080819080808, 0x08190808192B0808, 0x081908082B081908, 0x081908082B190808,
        0x081908082B191919, 0x0819081908080808, 0x0819081908082B08, 0x08190819082B0808,
        0x0819081919190808, 0x0819081919192B2B, 0x081908192B080808, 0x0819082B082B1908,
        0x0819082B19081919, 0x0819190808080808, 0x0819190808082B08, 0x08191908082B0808,
        0x08191908082B1919, 0x0819190819082B19, 0x081919082B080808, 0x0819191908192B08,
        0x08191919192B082B, 0x0819192B08080808, 0x0819192B0819192B, 0x08192B0808080819,
        0x08192B0808081908, 0x08192B0808190808, 0x08192B0819080808, 0x08192B082B080819,
        0x08192B1908080808, 0x08192B1908081919, 0x08192B192B2B0808, 0x08192B2B19190819,
        0x082B080808080808, 0x082B08080808082B, 0x082B080808082B2B, 0x082B080819081908,
        0x082B0808192B0819, 0x082B08082B080808, 0x082B08082B08082B, 0x082B0819082B2B19,
        0x082B081919082B08, 0x082B082B08080808, 0x082B082B0808082B, 0x082B190808080819,
        0x082B190808081908, 0x082B190808190808, 0x082B190819080808, 0x082B19081919192B,
        0x082B191908080808, 0x082B191919080819, 0x082B1919192B1908, 0x082B192B2B190808,
        0x082B2B0808082B08, 0x082B2B08082B0808, 0x082B2B082B191908, 0x082B2B2B19081908,
        0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192B08,
        0x19080808082B0819, 0x19080808082B1908, 0x1908080819080808, 0x1908080819082B08,
        0x190808081919192B, 0x19080808192B0808, 0x190808082B080819, 0x190808082B081908,
        0x190808082B190808, 0x1908081908080808, 0x19080819082B0808, 0x19080819192B0819,
        0x190808192B080808, 0x190808192B081919, 0x1908082B08080819, 0x1908082B08190808,
        0x1908082B19082B08, 0x1908082B1919192B, 0x1908082B192B2B08, 0x1908190808080808,
        0x1908190808082B08, 0x19081908082B0808, 0x190819082B080808, 0x190819082B192B19,
        0x190819190819082B, 0x19081919082B1908, 0x1908192B08080808, 0x19082B0808080819,
        0x19082B0808081908, 0x19082B0808190808, 0x19082B0819080808, 0x19082B0819081919,
        0x19082B1908080808, 0x19082B1919192B08, 0x19082B19192B0819, 0x19082B192B08082B,
        0x19082B2B19081919, 0x19082B2B2B190808, 0x1919080808080808, 0x1919080808082B08,
        0x1919080808190819, 0x1919080808192B19, 0x19190808082B0808, 0x191908082B080808,
        0x191908082B082B08, 0x1919081908081908, 0x191908191908082B, 0x191908192B2B1908,
        0x1919082B2B190819, 0x191919082B190808, 0x191919082B19082B, 0x1919191908082B2B,
        0x1919192B08080819, 0x1919192B19191908, 0x19192B0808080808, 0x19192B0808190819,
        0x19192B0808192B19, 0x19192B08192B1908, 0x19192B1919080808, 0x19192B2B08082B08,
        0x192B080808081908, 0x192B080808190808, 0x192B080819080808, 0x192B0808192B2B08,
        0x192B081908080808, 0x192B081919191919, 0x192B082B08192B08, 0x192B082B192B0808,
        0x192B190808080808, 0x192B190808081919, 0x192B191908190808, 0x192B19190819082B,
        0x192B19192B081908, 0x192B2B081908082B, 0x2B08080808080808, 0x2B0808080808082B,
        0x2B08080808082B2B, 0x2B08080819080819, 0x2B0808082B08082B, 0x2B08081908081908,
        0x2B08081908192B08, 0x2B08081919080808, 0x2B08082B08190819, 0x2B08190808080819,
        0x2B08190808081908, 0x2B08190808190808, 0x2B08190808191919, 0x2B08190819080808,
        0x2B081908192B0808, 0x2B08191908080808, 0x2B0819191908192B, 0x2B0819192B191908,
        0x2B08192B08082B19, 0x2B08192B19080808, 0x2B08192B192B0808, 0x2B082B080808082B,
        0x2B082B1908081908, 0x2B082B2B08190819, 0x2B19080808081908, 0x2B19080808190808,
        0x2B190808082B1908, 0x2B19080819080808, 0x2B1908082B2B0819, 0x2B1908190819192B,
        0x2B1908192B080808, 0x2B19082B19081919, 0x2B19190808080808, 0x2B191908082B082B,
        0x2B19190819081908, 0x2B19191919190819, 0x2B192B082B080819, 0x2B192B19082B0808,
        0x2B2B08080808082B, 0x2B2B080819190808, 0x2B2B08082B081919, 0x2B2B081908082B19,
        0x2B2B082B08080808, 0x2B2B190808192B08, 0x2B2B2B0819190808, 0x2B2B2B1908081908,
    ]

    public static let iq2XSGrid: [UInt64] = [
        0x0808080808080808, 0x080808080808082B, 0x0808080808081919, 0x0808080808082B08,
        0x0808080808082B2B, 0x0808080808190819, 0x0808080808191908, 0x080808080819192B,
        0x0808080808192B19, 0x08080808082B0808, 0x08080808082B082B, 0x08080808082B1919,
        0x08080808082B2B08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192B,
        0x0808080819082B19, 0x0808080819190808, 0x080808081919082B, 0x0808080819191919,
        0x0808080819192B08, 0x08080808192B0819, 0x08080808192B1908, 0x080808082B080808,
        0x080808082B08082B, 0x080808082B081919, 0x080808082B082B08, 0x080808082B190819,
        0x080808082B191908, 0x080808082B192B19, 0x080808082B2B0808, 0x0808081908080819,
        0x0808081908081908, 0x080808190808192B, 0x0808081908082B19, 0x0808081908190808,
        0x080808190819082B, 0x0808081908191919, 0x0808081908192B08, 0x0808081908192B2B,
        0x08080819082B0819, 0x08080819082B1908, 0x0808081919080808, 0x080808191908082B,
        0x0808081919081919, 0x0808081919082B08, 0x0808081919190819, 0x0808081919191908,
        0x08080819192B0808, 0x08080819192B2B08, 0x080808192B080819, 0x080808192B081908,
        0x080808192B190808, 0x0808082B08080808, 0x0808082B0808082B, 0x0808082B08081919,
        0x0808082B08082B08, 0x0808082B08190819, 0x0808082B08191908, 0x0808082B082B0808,
        0x0808082B19080819, 0x0808082B19081908, 0x0808082B19190808, 0x0808082B19191919,
        0x0808082B2B080808, 0x0808082B2B082B2B, 0x0808190808080819, 0x0808190808081908,
        0x080819080808192B, 0x0808190808082B19, 0x0808190808190808, 0x080819080819082B,
        0x0808190808191919, 0x0808190808192B08, 0x08081908082B0819, 0x08081908082B1908,
        0x0808190819080808, 0x080819081908082B, 0x0808190819081919, 0x0808190819082B08,
        0x0808190819190819, 0x0808190819191908, 0x080819081919192B, 0x08081908192B0808,
        0x080819082B080819, 0x080819082B081908, 0x080819082B190808, 0x0808191908080808,
        0x080819190808082B, 0x0808191908081919, 0x0808191908082B08, 0x0808191908190819,
        0x0808191908191908, 0x08081919082B0808, 0x0808191919080819, 0x0808191919081908,
        0x0808191919190808, 0x08081919192B0819, 0x080819192B080808, 0x0808192B08080819,
        0x0808192B08081908, 0x0808192B08190808, 0x0808192B082B192B, 0x0808192B19080808,
        0x0808192B1908082B, 0x0808192B2B081908, 0x08082B0808080808, 0x08082B080808082B,
        0x08082B0808081919, 0x08082B0808082B08, 0x08082B0808082B2B, 0x08082B0808190819,
        0x08082B0808191908, 0x08082B08082B0808, 0x08082B08082B1919, 0x08082B0819080819,
        0x08082B0819081908, 0x08082B0819190808, 0x08082B0819192B08, 0x08082B082B080808,
        0x08082B082B2B0808, 0x08082B082B2B2B2B, 0x08082B1908080819, 0x08082B1908081908,
        0x08082B1908190808, 0x08082B1919080808, 0x08082B192B080819, 0x08082B192B082B19,
        0x08082B2B08080808, 0x08082B2B082B0808, 0x08082B2B082B2B08, 0x08082B2B2B19192B,
        0x08082B2B2B2B0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192B,
        0x0819080808082B19, 0x0819080808190808, 0x081908080819082B, 0x0819080808191919,
        0x0819080808192B08, 0x08190808082B0819, 0x08190808082B1908, 0x0819080819080808,
        0x081908081908082B, 0x0819080819081919, 0x0819080819082B08, 0x0819080819190819,
        0x0819080819191908, 0x08190808192B0808, 0x08190808192B2B2B, 0x081908082B080819,
        0x081908082B081908, 0x081908082B190808, 0x0819081908080808, 0x081908190808082B,
        0x0819081908081919, 0x0819081908082B08, 0x0819081908190819, 0x0819081908191908,
        0x08190819082B0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
        0x081908192B080808, 0x081908192B191908, 0x081908192B19192B, 0x0819082B08080819,
        0x0819082B08081908, 0x0819082B0808192B, 0x0819082B08190808, 0x0819082B19080808,
        0x0819082B192B0808, 0x0819190808080808, 0x081919080808082B, 0x0819190808081919,
        0x0819190808082B08, 0x0819190808190819, 0x0819190808191908, 0x08191908082B0808,
        0x0819190819080819, 0x0819190819081908, 0x0819190819082B19, 0x0819190819190808,
        0x08191908192B1908, 0x081919082B080808, 0x0819191908080819, 0x0819191908081908,
        0x0819191908190808, 0x0819191919080808, 0x0819192B08080808, 0x0819192B08191908,
        0x0819192B19082B19, 0x08192B0808080819, 0x08192B0808081908, 0x08192B0808190808,
        0x08192B080819082B, 0x08192B0819080808, 0x08192B0819191908, 0x08192B082B08192B,
        0x08192B1908080808, 0x08192B1908081919, 0x08192B19192B192B, 0x08192B2B19190819,
        0x08192B2B2B2B2B19, 0x082B080808080808, 0x082B08080808082B, 0x082B080808081919,
        0x082B080808082B08, 0x082B080808082B2B, 0x082B080808190819, 0x082B080808191908,
        0x082B0808082B0808, 0x082B080819080819, 0x082B080819081908, 0x082B080819190808,
        0x082B08082B080808, 0x082B08082B2B0808, 0x082B081908080819, 0x082B081908081908,
        0x082B081908190808, 0x082B081919080808, 0x082B081919082B08, 0x082B0819192B1919,
        0x082B082B08080808, 0x082B082B082B082B, 0x082B082B2B080808, 0x082B082B2B2B2B08,
        0x082B190808080819, 0x082B190808081908, 0x082B190808190808, 0x082B1908082B2B19,
        0x082B190819080808, 0x082B191908080808, 0x082B191919080819, 0x082B19191919082B,
        0x082B19192B192B19, 0x082B192B08080819, 0x082B192B08192B2B, 0x082B192B2B2B192B,
        0x082B2B0808080808, 0x082B2B0808082B08, 0x082B2B0808082B2B, 0x082B2B08082B0808,
        0x082B2B0819191919, 0x082B2B082B082B08, 0x082B2B082B2B082B, 0x082B2B19192B2B08,
        0x082B2B192B190808, 0x082B2B2B08082B08, 0x082B2B2B082B0808, 0x082B2B2B2B08082B,
        0x082B2B2B2B082B08, 0x082B2B2B2B082B2B, 0x1908080808080819, 0x1908080808081908,
        0x190808080808192B, 0x1908080808082B19, 0x1908080808190808, 0x190808080819082B,
        0x1908080808191919, 0x1908080808192B08, 0x19080808082B0819, 0x19080808082B1908,
        0x1908080819080808, 0x190808081908082B, 0x1908080819081919, 0x1908080819082B08,
        0x1908080819082B2B, 0x1908080819190819, 0x1908080819191908, 0x19080808192B0808,
        0x19080808192B1919, 0x190808082B080819, 0x190808082B081908, 0x190808082B190808,
        0x1908081908080808, 0x190808190808082B, 0x1908081908081919, 0x1908081908082B08,
        0x1908081908190819, 0x1908081908191908, 0x19080819082B0808, 0x1908081919080819,
        0x1908081919081908, 0x1908081919190808, 0x190808192B080808, 0x190808192B081919,
        0x190808192B2B082B, 0x1908082B08080819, 0x1908082B08081908, 0x1908082B08190808,
        0x1908082B0819082B, 0x1908082B082B2B19, 0x1908082B19080808, 0x1908190808080808,
        0x190819080808082B, 0x1908190808081919, 0x1908190808082B08, 0x1908190808190819,
        0x1908190808191908, 0x1908190808192B19, 0x19081908082B0808, 0x1908190819080819,
        0x1908190819081908, 0x1908190819190808, 0x190819082B080808, 0x190819082B191908,
        0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082B1908,
        0x1908191919080808, 0x190819192B192B2B, 0x1908192B08080808, 0x1908192B08082B2B,
        0x1908192B19081908, 0x1908192B19190808, 0x19082B0808080819, 0x19082B0808081908,
        0x19082B0808190808, 0x19082B0819080808, 0x19082B0819081919, 0x19082B0819191908,
        0x19082B08192B082B, 0x19082B1908080808, 0x19082B1908190819, 0x19082B1919081908,
        0x19082B1919190808, 0x19082B19192B2B19, 0x19082B2B08081908, 0x1919080808080808,
        0x191908080808082B, 0x1919080808081919, 0x1919080808082B08, 0x1919080808190819,
        0x1919080808191908, 0x19190808082B0808, 0x19190808082B2B08, 0x1919080819080819,
        0x1919080819081908, 0x1919080819190808, 0x191908082B080808, 0x1919081908080819,
        0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
        0x191908191908082B, 0x1919082B08080808, 0x1919082B19081908, 0x1919082B2B2B2B2B,
        0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082B0819,
        0x1919190819080808, 0x19191908192B0808, 0x191919082B080819, 0x191919082B2B0819,
        0x1919191908080808, 0x1919191908082B08, 0x191919192B080808, 0x191919192B082B08,
        0x1919192B082B0819, 0x1919192B192B2B08, 0x1919192B2B2B0819, 0x19192B0808080808,
        0x19192B0808191908, 0x19192B0819080819, 0x19192B0819190808, 0x19192B082B192B19,
        0x19192B1908192B2B, 0x19192B1919080808, 0x19192B191908082B, 0x19192B2B2B081919,
        0x192B080808080819, 0x192B080808081908, 0x192B080808190808, 0x192B080819080808,
        0x192B080819191908, 0x192B0808192B082B, 0x192B08082B08192B, 0x192B08082B2B2B19,
        0x192B081908080808, 0x192B082B082B1908, 0x192B082B19082B2B, 0x192B082B2B19082B,
        0x192B190808080808, 0x192B19080819192B, 0x192B191908190808, 0x192B191919080808,
        0x192B191919081919, 0x192B19192B2B1908, 0x192B2B0808080819, 0x192B2B08192B2B2B,
        0x192B2B19082B1919, 0x192B2B2B0808192B, 0x192B2B2B19191908, 0x192B2B2B192B082B,
        0x2B08080808080808, 0x2B0808080808082B, 0x2B08080808081919, 0x2B08080808082B08,
        0x2B08080808190819, 0x2B08080808191908, 0x2B080808082B0808, 0x2B080808082B2B2B,
        0x2B08080819080819, 0x2B08080819081908, 0x2B08080819190808, 0x2B0808082B080808,
        0x2B0808082B08082B, 0x2B0808082B2B2B08, 0x2B0808082B2B2B2B, 0x2B08081908080819,
        0x2B08081908081908, 0x2B0808190808192B, 0x2B08081908190808, 0x2B08081919080808,
        0x2B08081919190819, 0x2B08081919192B19, 0x2B08082B08080808, 0x2B08082B082B0808,
        0x2B08082B2B080808, 0x2B08082B2B08082B, 0x2B08082B2B2B0808, 0x2B08082B2B2B2B08,
        0x2B08190808080819, 0x2B08190808081908, 0x2B08190808190808, 0x2B0819080819082B,
        0x2B08190808191919, 0x2B08190819080808, 0x2B081908192B0808, 0x2B0819082B082B19,
        0x2B08191908080808, 0x2B08191919081908, 0x2B0819192B2B1919, 0x2B08192B08192B08,
        0x2B08192B192B2B2B, 0x2B082B0808080808, 0x2B082B0808082B08, 0x2B082B08082B1919,
        0x2B082B0819192B2B, 0x2B082B082B080808, 0x2B082B082B08082B, 0x2B082B082B2B2B08,
        0x2B082B190808192B, 0x2B082B2B082B082B, 0x2B082B2B2B080808, 0x2B082B2B2B082B08,
        0x2B082B2B2B19192B, 0x2B082B2B2B2B2B08, 0x2B19080808080819, 0x2B19080808081908,
        0x2B19080808190808, 0x2B19080819080808, 0x2B1908081919192B, 0x2B1908082B081908,
        0x2B19081908080808, 0x2B190819082B082B, 0x2B190819192B1908, 0x2B19082B1919192B,
        0x2B19082B2B082B19, 0x2B19190808080808, 0x2B19190808081919, 0x2B19190819081908,
        0x2B19190819190808, 0x2B19190819192B08, 0x2B191919082B2B19, 0x2B1919192B190808,
        0x2B1919192B19082B, 0x2B19192B19080819, 0x2B192B0819190819, 0x2B192B082B2B192B,
        0x2B192B1919082B19, 0x2B192B2B08191919, 0x2B192B2B192B0808, 0x2B2B080808080808,
        0x2B2B08080808082B, 0x2B2B080808082B08, 0x2B2B080808082B2B, 0x2B2B0808082B0808,
        0x2B2B0808082B2B2B, 0x2B2B08082B2B0808, 0x2B2B081919190819, 0x2B2B081919192B19,
        0x2B2B08192B2B192B, 0x2B2B082B08080808, 0x2B2B082B0808082B, 0x2B2B082B08082B08,
        0x2B2B082B082B2B2B, 0x2B2B082B2B080808, 0x2B2B082B2B2B0808, 0x2B2B190819080808,
        0x2B2B19082B191919, 0x2B2B192B192B1919, 0x2B2B192B2B192B08, 0x2B2B2B0808082B2B,
        0x2B2B2B08082B0808, 0x2B2B2B08082B082B, 0x2B2B2B08082B2B08, 0x2B2B2B082B2B0808,
        0x2B2B2B082B2B2B08, 0x2B2B2B1908081908, 0x2B2B2B192B081908, 0x2B2B2B192B08192B,
        0x2B2B2B2B082B2B08, 0x2B2B2B2B082B2B2B, 0x2B2B2B2B2B190819, 0x2B2B2B2B2B2B2B2B,
    ]

    public static let iq2SGrid: [UInt64] = [
        0x0808080808080808, 0x080808080808082B, 0x0808080808081919, 0x0808080808082B08,
        0x0808080808082B2B, 0x0808080808190819, 0x0808080808191908, 0x080808080819192B,
        0x0808080808192B19, 0x08080808082B0808, 0x08080808082B082B, 0x08080808082B1919,
        0x08080808082B2B08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192B,
        0x0808080819082B19, 0x0808080819190808, 0x080808081919082B, 0x0808080819191919,
        0x0808080819192B08, 0x08080808192B0819, 0x08080808192B1908, 0x08080808192B192B,
        0x08080808192B2B19, 0x080808082B080808, 0x080808082B08082B, 0x080808082B081919,
        0x080808082B082B08, 0x080808082B190819, 0x080808082B191908, 0x080808082B2B0808,
        0x080808082B2B1919, 0x080808082B2B2B2B, 0x0808081908080819, 0x0808081908081908,
        0x080808190808192B, 0x0808081908082B19, 0x0808081908190808, 0x080808190819082B,
        0x0808081908191919, 0x0808081908192B08, 0x08080819082B0819, 0x08080819082B1908,
        0x0808081919080808, 0x080808191908082B, 0x0808081919081919, 0x0808081919082B08,
        0x0808081919190819, 0x0808081919191908, 0x080808191919192B, 0x0808081919192B19,
        0x08080819192B0808, 0x08080819192B1919, 0x08080819192B2B08, 0x080808192B080819,
        0x080808192B081908, 0x080808192B190808, 0x080808192B19082B, 0x080808192B191919,
        0x080808192B2B0819, 0x080808192B2B1908, 0x0808082B08080808, 0x0808082B0808082B,
        0x0808082B08081919, 0x0808082B08082B08, 0x0808082B08190819, 0x0808082B08191908,
        0x0808082B082B0808, 0x0808082B082B2B2B, 0x0808082B19080819, 0x0808082B19081908,
        0x0808082B1908192B, 0x0808082B19082B19, 0x0808082B19190808, 0x0808082B19191919,
        0x0808082B2B080808, 0x0808082B2B081919, 0x0808082B2B082B2B, 0x0808082B2B191908,
        0x0808082B2B2B082B, 0x0808190808080819, 0x0808190808081908, 0x080819080808192B,
        0x0808190808082B19, 0x0808190808190808, 0x080819080819082B, 0x0808190808191919,
        0x0808190808192B08, 0x08081908082B0819, 0x08081908082B1908, 0x08081908082B192B,
        0x08081908082B2B19, 0x0808190819080808, 0x080819081908082B, 0x0808190819081919,
        0x0808190819082B08, 0x0808190819082B2B, 0x0808190819190819, 0x0808190819191908,
        0x080819081919192B, 0x0808190819192B19, 0x08081908192B0808, 0x08081908192B082B,
        0x08081908192B1919, 0x080819082B080819, 0x080819082B081908, 0x080819082B08192B,
        0x080819082B082B19, 0x080819082B190808, 0x080819082B191919, 0x080819082B192B08,
        0x080819082B2B0819, 0x080819082B2B1908, 0x0808191908080808, 0x080819190808082B,
        0x0808191908081919, 0x0808191908082B08, 0x0808191908082B2B, 0x0808191908190819,
        0x0808191908191908, 0x080819190819192B, 0x0808191908192B19, 0x08081919082B0808,
        0x08081919082B1919, 0x08081919082B2B08, 0x0808191919080819, 0x0808191919081908,
        0x080819191908192B, 0x0808191919082B19, 0x0808191919190808, 0x080819191919082B,
        0x0808191919191919, 0x0808191919192B08, 0x08081919192B0819, 0x08081919192B1908,
        0x080819192B080808, 0x080819192B08082B, 0x080819192B081919, 0x080819192B082B08,
        0x080819192B190819, 0x080819192B191908, 0x080819192B2B0808, 0x0808192B08080819,
        0x0808192B08081908, 0x0808192B0808192B, 0x0808192B08082B19, 0x0808192B08190808,
        0x0808192B08191919, 0x0808192B19080808, 0x0808192B19081919, 0x0808192B19082B08,
        0x0808192B19190819, 0x0808192B19191908, 0x0808192B192B0808, 0x0808192B2B080819,
        0x0808192B2B081908, 0x0808192B2B190808, 0x08082B0808080808, 0x08082B080808082B,
        0x08082B0808081919, 0x08082B0808082B08, 0x08082B0808190819, 0x08082B0808191908,
        0x08082B080819192B, 0x08082B0808192B19, 0x08082B08082B0808, 0x08082B08082B1919,
        0x08082B08082B2B2B, 0x08082B0819080819, 0x08082B0819081908, 0x08082B081908192B,
        0x08082B0819082B19, 0x08082B0819190808, 0x08082B081919082B, 0x08082B0819191919,
        0x08082B0819192B08, 0x08082B08192B0819, 0x08082B08192B1908, 0x08082B082B080808,
        0x08082B082B081919, 0x08082B082B191908, 0x08082B082B2B2B2B, 0x08082B1908080819,
        0x08082B1908081908, 0x08082B1908190808, 0x08082B190819082B, 0x08082B1908191919,
        0x08082B1908192B08, 0x08082B19082B0819, 0x08082B1919080808, 0x08082B1919081919,
        0x08082B1919082B08, 0x08082B1919190819, 0x08082B1919191908, 0x08082B19192B0808,
        0x08082B192B080819, 0x08082B192B190808, 0x08082B2B08080808, 0x08082B2B08190819,
        0x08082B2B08191908, 0x08082B2B082B082B, 0x08082B2B082B2B08, 0x08082B2B082B2B2B,
        0x08082B2B19190808, 0x08082B2B2B192B19, 0x0819080808080819, 0x0819080808081908,
        0x081908080808192B, 0x0819080808082B19, 0x0819080808190808, 0x081908080819082B,
        0x0819080808191919, 0x0819080808192B08, 0x08190808082B0819, 0x08190808082B1908,
        0x08190808082B192B, 0x0819080819080808, 0x081908081908082B, 0x0819080819081919,
        0x0819080819082B08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192B,
        0x0819080819192B19, 0x08190808192B0808, 0x08190808192B082B, 0x08190808192B1919,
        0x08190808192B2B08, 0x081908082B080819, 0x081908082B081908, 0x081908082B08192B,
        0x081908082B190808, 0x081908082B191919, 0x081908082B192B08, 0x081908082B2B0819,
        0x081908082B2B1908, 0x0819081908080808, 0x081908190808082B, 0x0819081908081919,
        0x0819081908082B08, 0x0819081908082B2B, 0x0819081908190819, 0x0819081908191908,
        0x081908190819192B, 0x0819081908192B19, 0x08190819082B0808, 0x08190819082B082B,
        0x08190819082B1919, 0x08190819082B2B08, 0x0819081919080819, 0x0819081919081908,
        0x081908191908192B, 0x0819081919082B19, 0x0819081919190808, 0x081908191919082B,
        0x0819081919191919, 0x0819081919192B08, 0x08190819192B0819, 0x08190819192B1908,
        0x081908192B080808, 0x081908192B08082B, 0x081908192B081919, 0x081908192B082B08,
        0x081908192B190819, 0x081908192B191908, 0x0819082B08080819, 0x0819082B08081908,
        0x0819082B08082B19, 0x0819082B08190808, 0x0819082B08191919, 0x0819082B082B0819,
        0x0819082B082B1908, 0x0819082B19080808, 0x0819082B19081919, 0x0819082B19190819,
        0x0819082B19191908, 0x0819082B2B080819, 0x0819082B2B081908, 0x0819082B2B190808,
        0x0819190808080808, 0x081919080808082B, 0x0819190808081919, 0x0819190808082B08,
        0x0819190808190819, 0x0819190808191908, 0x081919080819192B, 0x0819190808192B19,
        0x08191908082B0808, 0x08191908082B1919, 0x08191908082B2B08, 0x0819190819080819,
        0x0819190819081908, 0x081919081908192B, 0x0819190819082B19, 0x0819190819190808,
        0x081919081919082B, 0x0819190819191919, 0x0819190819192B08, 0x08191908192B0819,
        0x08191908192B1908, 0x081919082B080808, 0x081919082B08082B, 0x081919082B081919,
        0x081919082B082B08, 0x081919082B190819, 0x081919082B191908, 0x081919082B2B0808,
        0x0819191908080819, 0x0819191908081908, 0x081919190808192B, 0x0819191908082B19,
        0x0819191908190808, 0x081919190819082B, 0x0819191908191919, 0x0819191908192B08,
        0x08191919082B0819, 0x08191919082B1908, 0x0819191919080808, 0x081919191908082B,
        0x0819191919081919, 0x0819191919082B08, 0x0819191919190819, 0x0819191919191908,
        0x08191919192B0808, 0x081919192B080819, 0x081919192B081908, 0x081919192B190808,
        0x0819192B08080808, 0x0819192B08081919, 0x0819192B08082B08, 0x0819192B08190819,
        0x0819192B08191908, 0x0819192B082B0808, 0x0819192B19080819, 0x0819192B19081908,
        0x0819192B19190808, 0x0819192B2B080808, 0x0819192B2B2B2B2B, 0x08192B0808080819,
        0x08192B0808081908, 0x08192B080808192B, 0x08192B0808082B19, 0x08192B0808190808,
        0x08192B0808191919, 0x08192B0808192B08, 0x08192B08082B0819, 0x08192B0819080808,
        0x08192B081908082B, 0x08192B0819081919, 0x08192B0819082B08, 0x08192B0819190819,
        0x08192B0819191908, 0x08192B08192B0808, 0x08192B082B080819, 0x08192B082B081908,
        0x08192B1908080808, 0x08192B190808082B, 0x08192B1908081919, 0x08192B1908082B08,
        0x08192B1908190819, 0x08192B1908191908, 0x08192B19082B0808, 0x08192B1919080819,
        0x08192B1919081908, 0x08192B1919190808, 0x08192B19192B2B19, 0x08192B192B2B082B,
        0x08192B2B08081908, 0x08192B2B08190808, 0x08192B2B19080808, 0x08192B2B1919192B,
        0x082B080808080808, 0x082B08080808082B, 0x082B080808081919, 0x082B080808082B08,
        0x082B080808190819, 0x082B080808191908, 0x082B08080819192B, 0x082B080808192B19,
        0x082B0808082B0808, 0x082B0808082B1919, 0x082B0808082B2B2B, 0x082B080819080819,
        0x082B080819081908, 0x082B080819190808, 0x082B08081919082B, 0x082B080819191919,
        0x082B0808192B1908, 0x082B08082B080808, 0x082B08082B082B2B, 0x082B08082B191908,
        0x082B08082B2B2B2B, 0x082B081908080819, 0x082B081908081908, 0x082B081908190808,
        0x082B08190819082B, 0x082B081908191919, 0x082B0819082B0819, 0x082B081919080808,
        0x082B08191908082B, 0x082B081919081919, 0x082B081919190819, 0x082B081919191908,
        0x082B0819192B0808, 0x082B08192B080819, 0x082B08192B081908, 0x082B08192B190808,
        0x082B082B08080808, 0x082B082B08082B2B, 0x082B082B082B082B, 0x082B082B082B2B08,
        0x082B082B082B2B2B, 0x082B082B19081908, 0x082B082B19190808, 0x082B082B2B082B08,
        0x082B082B2B082B2B, 0x082B082B2B2B2B08, 0x082B190808080819, 0x082B190808081908,
        0x082B19080808192B, 0x082B190808082B19, 0x082B190808190808, 0x082B190808191919,
        0x082B190808192B08, 0x082B1908082B0819, 0x082B1908082B1908, 0x082B190819080808,
        0x082B19081908082B, 0x082B190819081919, 0x082B190819082B08, 0x082B190819190819,
        0x082B190819191908, 0x082B1908192B0808, 0x082B19082B080819, 0x082B19082B081908,
        0x082B19082B190808, 0x082B191908080808, 0x082B191908081919, 0x082B191908082B08,
        0x082B191908190819, 0x082B191908191908, 0x082B1919082B0808, 0x082B191919080819,
        0x082B191919081908, 0x082B191919190808, 0x082B1919192B192B, 0x082B19192B080808,
        0x082B192B08080819, 0x082B192B08081908, 0x082B192B08190808, 0x082B192B19080808,
        0x082B192B19192B19, 0x082B2B0808080808, 0x082B2B0808081919, 0x082B2B0808190819,
        0x082B2B0808191908, 0x082B2B0819080819, 0x082B2B0819081908, 0x082B2B0819190808,
        0x082B2B082B082B2B, 0x082B2B082B2B2B2B, 0x082B2B1908080819, 0x082B2B1908081908,
        0x082B2B1908190808, 0x082B2B192B191919, 0x082B2B2B08082B2B, 0x082B2B2B082B082B,
        0x082B2B2B192B1908, 0x082B2B2B2B082B08, 0x082B2B2B2B082B2B, 0x1908080808080819,
        0x1908080808081908, 0x190808080808192B, 0x1908080808082B19, 0x1908080808190808,
        0x190808080819082B, 0x1908080808191919, 0x1908080808192B08, 0x1908080808192B2B,
        0x19080808082B0819, 0x19080808082B1908, 0x19080808082B192B, 0x1908080819080808,
        0x190808081908082B, 0x1908080819081919, 0x1908080819082B08, 0x1908080819082B2B,
        0x1908080819190819, 0x1908080819191908, 0x190808081919192B, 0x1908080819192B19,
        0x19080808192B0808, 0x19080808192B082B, 0x19080808192B1919, 0x190808082B080819,
        0x190808082B081908, 0x190808082B190808, 0x190808082B191919, 0x190808082B192B08,
        0x190808082B2B0819, 0x190808082B2B1908, 0x1908081908080808, 0x190808190808082B,
        0x1908081908081919, 0x1908081908082B08, 0x1908081908190819, 0x1908081908191908,
        0x190808190819192B, 0x1908081908192B19, 0x19080819082B0808, 0x19080819082B082B,
        0x19080819082B1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192B,
        0x1908081919082B19, 0x1908081919190808, 0x190808191919082B, 0x1908081919191919,
        0x1908081919192B08, 0x19080819192B0819, 0x19080819192B1908, 0x190808192B080808,
        0x190808192B08082B, 0x190808192B081919, 0x190808192B082B08, 0x190808192B190819,
        0x190808192B191908, 0x190808192B2B0808, 0x1908082B08080819, 0x1908082B08081908,
        0x1908082B08190808, 0x1908082B0819082B, 0x1908082B08191919, 0x1908082B08192B08,
        0x1908082B082B1908, 0x1908082B19080808, 0x1908082B19081919, 0x1908082B19082B08,
        0x1908082B19190819, 0x1908082B19191908, 0x1908082B192B0808, 0x1908082B2B080819,
        0x1908082B2B081908, 0x1908190808080808, 0x190819080808082B, 0x1908190808081919,
        0x1908190808082B08, 0x1908190808082B2B, 0x1908190808190819, 0x1908190808191908,
        0x190819080819192B, 0x1908190808192B19, 0x19081908082B0808, 0x19081908082B082B,
        0x19081908082B1919, 0x19081908082B2B08, 0x1908190819080819, 0x1908190819081908,
        0x190819081908192B, 0x1908190819082B19, 0x1908190819190808, 0x190819081919082B,
        0x1908190819191919, 0x1908190819192B08, 0x19081908192B0819, 0x19081908192B1908,
        0x190819082B080808, 0x190819082B08082B, 0x190819082B081919, 0x190819082B082B08,
        0x190819082B190819, 0x190819082B191908, 0x190819082B2B0808, 0x1908191908080819,
        0x1908191908081908, 0x190819190808192B, 0x1908191908082B19, 0x1908191908190808,
        0x190819190819082B, 0x1908191908191919, 0x1908191908192B08, 0x19081919082B0819,
        0x19081919082B1908, 0x1908191919080808, 0x190819191908082B, 0x1908191919081919,
        0x1908191919082B08, 0x1908191919190819, 0x1908191919191908, 0x19081919192B0808,
        0x19081919192B2B2B, 0x190819192B080819, 0x190819192B081908, 0x190819192B190808,
        0x1908192B08080808, 0x1908192B0808082B, 0x1908192B08081919, 0x1908192B08082B08,
        0x1908192B08190819, 0x1908192B08191908, 0x1908192B082B0808, 0x1908192B19080819,
        0x1908192B19081908, 0x1908192B19190808, 0x1908192B2B080808, 0x1908192B2B2B1919,
        0x19082B0808080819, 0x19082B0808081908, 0x19082B0808082B19, 0x19082B0808190808,
        0x19082B080819082B, 0x19082B0808191919, 0x19082B0808192B08, 0x19082B08082B0819,
        0x19082B08082B1908, 0x19082B0819080808, 0x19082B081908082B, 0x19082B0819081919,
        0x19082B0819082B08, 0x19082B0819190819, 0x19082B0819191908, 0x19082B08192B0808,
        0x19082B082B081908, 0x19082B082B190808, 0x19082B1908080808, 0x19082B190808082B,
        0x19082B1908081919, 0x19082B1908082B08, 0x19082B1908190819, 0x19082B1908191908,
        0x19082B19082B0808, 0x19082B1919080819, 0x19082B1919081908, 0x19082B1919190808,
        0x19082B192B080808, 0x19082B192B19192B, 0x19082B2B08080819, 0x19082B2B08081908,
        0x19082B2B08190808, 0x19082B2B19080808, 0x1919080808080808, 0x191908080808082B,
        0x1919080808081919, 0x1919080808082B08, 0x1919080808190819, 0x1919080808191908,
        0x191908080819192B, 0x1919080808192B19, 0x19190808082B0808, 0x19190808082B082B,
        0x19190808082B1919, 0x19190808082B2B08, 0x1919080819080819, 0x1919080819081908,
        0x191908081908192B, 0x1919080819082B19, 0x1919080819190808, 0x191908081919082B,
        0x1919080819191919, 0x1919080819192B08, 0x19190808192B0819, 0x19190808192B1908,
        0x191908082B080808, 0x191908082B08082B, 0x191908082B081919, 0x191908082B082B08,
        0x191908082B190819, 0x191908082B191908, 0x1919081908080819, 0x1919081908081908,
        0x191908190808192B, 0x1919081908082B19, 0x1919081908190808, 0x191908190819082B,
        0x1919081908191919, 0x1919081908192B08, 0x19190819082B0819, 0x19190819082B1908,
        0x1919081919080808, 0x191908191908082B, 0x1919081919081919, 0x1919081919082B08,
        0x1919081919190819, 0x1919081919191908, 0x19190819192B0808, 0x191908192B080819,
        0x191908192B081908, 0x191908192B190808, 0x1919082B08080808, 0x1919082B08081919,
        0x1919082B08082B08, 0x1919082B08190819, 0x1919082B08191908, 0x1919082B082B0808,
        0x1919082B19080819, 0x1919082B19081908, 0x1919082B19190808, 0x1919082B192B2B19,
        0x1919082B2B080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192B,
        0x1919190808082B19, 0x1919190808190808, 0x191919080819082B, 0x1919190808191919,
        0x1919190808192B08, 0x19191908082B0819, 0x19191908082B1908, 0x1919190819080808,
        0x191919081908082B, 0x1919190819081919, 0x1919190819082B08, 0x1919190819190819,
        0x1919190819191908, 0x19191908192B0808, 0x191919082B080819, 0x191919082B081908,
        0x191919082B190808, 0x1919191908080808, 0x191919190808082B, 0x1919191908081919,
        0x1919191908082B08, 0x1919191908190819, 0x1919191908191908, 0x19191919082B0808,
        0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192B080808,
        0x1919192B08080819, 0x1919192B08081908, 0x1919192B08190808, 0x1919192B082B192B,
        0x1919192B19080808, 0x19192B0808080808, 0x19192B080808082B, 0x19192B0808081919,
        0x19192B0808082B08, 0x19192B0808190819, 0x19192B0808191908, 0x19192B08082B0808,
        0x19192B0819080819, 0x19192B0819081908, 0x19192B0819190808, 0x19192B0819192B2B,
        0x19192B082B080808, 0x19192B1908080819, 0x19192B1908081908, 0x19192B1908190808,
        0x19192B1919080808, 0x19192B2B08080808, 0x19192B2B08192B19, 0x19192B2B2B081919,
        0x19192B2B2B2B2B08, 0x192B080808080819, 0x192B080808081908, 0x192B08080808192B,
        0x192B080808190808, 0x192B08080819082B, 0x192B080808191919, 0x192B080808192B08,
        0x192B0808082B0819, 0x192B0808082B1908, 0x192B080819080808, 0x192B080819081919,
        0x192B080819082B08, 0x192B080819190819, 0x192B080819191908, 0x192B0808192B0808,
        0x192B08082B081908, 0x192B08082B190808, 0x192B081908080808, 0x192B08190808082B,
        0x192B081908081919, 0x192B081908082B08, 0x192B081908190819, 0x192B081908191908,
        0x192B0819082B0808, 0x192B081919080819, 0x192B081919081908, 0x192B081919190808,
        0x192B08192B080808, 0x192B08192B192B19, 0x192B082B08081908, 0x192B082B08190808,
        0x192B082B19080808, 0x192B082B1919192B, 0x192B082B2B2B0819, 0x192B190808080808,
        0x192B190808081919, 0x192B190808082B08, 0x192B190808190819, 0x192B190808191908,
        0x192B1908082B0808, 0x192B190819080819, 0x192B190819081908, 0x192B190819190808,
        0x192B19082B080808, 0x192B191908080819, 0x192B191908081908, 0x192B191908190808,
        0x192B191919080808, 0x192B191919082B2B, 0x192B1919192B2B08, 0x192B19192B19082B,
        0x192B192B08080808, 0x192B192B2B191908, 0x192B2B0808080819, 0x192B2B0808081908,
        0x192B2B0808190808, 0x192B2B08192B1919, 0x192B2B082B192B08, 0x192B2B1908080808,
        0x192B2B19082B2B2B, 0x192B2B2B1908082B, 0x192B2B2B2B2B0819, 0x2B08080808080808,
        0x2B0808080808082B, 0x2B08080808081919, 0x2B08080808082B08, 0x2B08080808190819,
        0x2B08080808191908, 0x2B08080808192B19, 0x2B080808082B0808, 0x2B080808082B1919,
        0x2B08080819080819, 0x2B08080819081908, 0x2B08080819190808, 0x2B0808081919082B,
        0x2B08080819191919, 0x2B08080819192B08, 0x2B080808192B0819, 0x2B0808082B080808,
        0x2B0808082B081919, 0x2B0808082B190819, 0x2B0808082B191908, 0x2B08081908080819,
        0x2B08081908081908, 0x2B08081908082B19, 0x2B08081908190808, 0x2B0808190819082B,
        0x2B08081908191919, 0x2B08081908192B08, 0x2B080819082B0819, 0x2B080819082B1908,
        0x2B08081919080808, 0x2B0808191908082B, 0x2B08081919081919, 0x2B08081919082B08,
        0x2B08081919190819, 0x2B08081919191908, 0x2B0808192B080819, 0x2B0808192B081908,
        0x2B0808192B190808, 0x2B0808192B2B2B19, 0x2B08082B08080808, 0x2B08082B08081919,
        0x2B08082B08082B2B, 0x2B08082B08190819, 0x2B08082B08191908, 0x2B08082B19080819,
        0x2B08082B19081908, 0x2B08082B19190808, 0x2B08190808080819, 0x2B08190808081908,
        0x2B0819080808192B, 0x2B08190808082B19, 0x2B08190808190808, 0x2B0819080819082B,
        0x2B08190808191919, 0x2B08190808192B08, 0x2B081908082B0819, 0x2B08190819080808,
        0x2B0819081908082B, 0x2B08190819081919, 0x2B08190819082B08, 0x2B08190819190819,
        0x2B08190819191908, 0x2B081908192B0808, 0x2B0819082B080819, 0x2B0819082B081908,
        0x2B0819082B190808, 0x2B08191908080808, 0x2B0819190808082B, 0x2B08191908081919,
        0x2B08191908082B08, 0x2B08191908190819, 0x2B08191908191908, 0x2B081919082B0808,
        0x2B08191919080819, 0x2B08191919081908, 0x2B08191919190808, 0x2B0819192B080808,
        0x2B0819192B082B2B, 0x2B08192B08080819, 0x2B08192B08081908, 0x2B08192B08190808,
        0x2B08192B082B2B19, 0x2B08192B19080808, 0x2B082B0808080808, 0x2B082B0808081919,
        0x2B082B0808190819, 0x2B082B0808191908, 0x2B082B0819080819, 0x2B082B0819081908,
        0x2B082B0819190808, 0x2B082B082B2B082B, 0x2B082B1908080819, 0x2B082B1908081908,
        0x2B082B1919080808, 0x2B082B19192B1919, 0x2B082B2B082B082B, 0x2B082B2B19192B08,
        0x2B082B2B19192B2B, 0x2B082B2B2B08082B, 0x2B082B2B2B2B082B, 0x2B19080808080819,
        0x2B19080808081908, 0x2B19080808082B19, 0x2B19080808190808, 0x2B1908080819082B,
        0x2B19080808191919, 0x2B19080808192B08, 0x2B190808082B1908, 0x2B19080819080808,
        0x2B1908081908082B, 0x2B19080819081919, 0x2B19080819082B08, 0x2B19080819190819,
        0x2B19080819191908, 0x2B190808192B0808, 0x2B1908082B080819, 0x2B1908082B081908,
        0x2B1908082B190808, 0x2B19081908080808, 0x2B19081908081919, 0x2B19081908190819,
        0x2B19081908191908, 0x2B19081919080819, 0x2B19081919081908, 0x2B19081919190808,
        0x2B19081919192B2B, 0x2B19082B08080819, 0x2B19082B08081908, 0x2B19082B08190808,
        0x2B19082B19080808, 0x2B19082B2B2B192B, 0x2B19190808080808, 0x2B1919080808082B,
        0x2B19190808081919, 0x2B19190808082B08, 0x2B19190808190819, 0x2B19190808191908,
        0x2B191908082B0808, 0x2B19190819080819, 0x2B19190819081908, 0x2B19190819190808,
        0x2B1919082B080808, 0x2B1919082B19192B, 0x2B19191908080819, 0x2B19191908081908,
        0x2B19191908190808, 0x2B19191919080808, 0x2B1919192B192B08, 0x2B1919192B2B0819,
        0x2B19192B08080808, 0x2B19192B1908192B, 0x2B19192B192B1908, 0x2B192B0808080819,
        0x2B192B0808081908, 0x2B192B0808190808, 0x2B192B08082B192B, 0x2B192B0819080808,
        0x2B192B082B2B2B19, 0x2B192B1908080808, 0x2B192B1919082B19, 0x2B192B191919082B,
        0x2B192B2B2B190808, 0x2B2B080808080808, 0x2B2B080808081919, 0x2B2B080808082B2B,
        0x2B2B080808191908, 0x2B2B0808082B082B, 0x2B2B0808082B2B2B, 0x2B2B080819080819,
        0x2B2B080819081908, 0x2B2B080819190808, 0x2B2B08082B2B082B, 0x2B2B08082B2B2B2B,
        0x2B2B081919080808, 0x2B2B0819192B1919, 0x2B2B082B0808082B, 0x2B2B082B08082B2B,
        0x2B2B082B082B082B, 0x2B2B082B082B2B08, 0x2B2B082B082B2B2B, 0x2B2B082B2B08082B,
        0x2B2B082B2B082B08, 0x2B2B082B2B082B2B, 0x2B2B082B2B2B2B08, 0x2B2B190808080819,
        0x2B2B190808081908, 0x2B2B190808190808, 0x2B2B190819080808, 0x2B2B19082B082B19,
        0x2B2B19082B2B1908, 0x2B2B191908080808, 0x2B2B191908192B19, 0x2B2B192B19190819,
        0x2B2B2B0808082B2B, 0x2B2B2B08082B2B08, 0x2B2B2B082B2B082B, 0x2B2B2B1919191908,
        0x2B2B2B192B08192B, 0x2B2B2B2B08082B08, 0x2B2B2B2B08082B2B, 0x2B2B2B2B082B0808,
        0x2B2B2B2B082B082B, 0x2B2B2B2B082B2B08, 0x2B2B2B2B2B082B08, 0x2B2B2B2B2B2B2B2B,
    ]

    public static let iq3XXSGrid: [UInt32] = [
        0x04040404, 0x04040414, 0x04040424, 0x04040C0C, 0x04040C1C, 0x04040C3E, 0x04041404, 0x04041414,
        0x04041C0C, 0x04042414, 0x04043E1C, 0x04043E2C, 0x040C040C, 0x040C041C, 0x040C0C04, 0x040C0C14,
        0x040C140C, 0x040C142C, 0x040C1C04, 0x040C1C14, 0x040C240C, 0x040C2C24, 0x040C3E04, 0x04140404,
        0x04140414, 0x04140424, 0x04140C0C, 0x04141404, 0x04141414, 0x04141C0C, 0x04141C1C, 0x04141C3E,
        0x04142C0C, 0x04142C3E, 0x04143E2C, 0x041C040C, 0x041C043E, 0x041C0C04, 0x041C0C14, 0x041C142C,
        0x041C3E04, 0x04240C1C, 0x04241C3E, 0x04242424, 0x04242C3E, 0x04243E1C, 0x04243E2C, 0x042C040C,
        0x042C043E, 0x042C1C14, 0x042C2C14, 0x04341C2C, 0x04343424, 0x043E0C04, 0x043E0C24, 0x043E0C34,
        0x043E241C, 0x043E340C, 0x0C04040C, 0x0C04041C, 0x0C040C04, 0x0C040C14, 0x0C04140C, 0x0C04141C,
        0x0C041C04, 0x0C041C14, 0x0C041C24, 0x0C04243E, 0x0C042C04, 0x0C0C0404, 0x0C0C0414, 0x0C0C0C0C,
        0x0C0C1404, 0x0C0C1414, 0x0C14040C, 0x0C14041C, 0x0C140C04, 0x0C140C14, 0x0C14140C, 0x0C141C04,
        0x0C143E14, 0x0C1C0404, 0x0C1C0414, 0x0C1C1404, 0x0C1C1C0C, 0x0C1C2434, 0x0C1C3434, 0x0C24040C,
        0x0C24042C, 0x0C242C04, 0x0C2C1404, 0x0C2C1424, 0x0C2C2434, 0x0C2C3E0C, 0x0C34042C, 0x0C3E1414,
        0x0C3E2404, 0x14040404, 0x14040414, 0x14040C0C, 0x14040C1C, 0x14041404, 0x14041414, 0x14041434,
        0x14041C0C, 0x14042414, 0x140C040C, 0x140C041C, 0x140C042C, 0x140C0C04, 0x140C0C14, 0x140C140C,
        0x140C1C04, 0x140C341C, 0x140C343E, 0x140C3E04, 0x14140404, 0x14140414, 0x14140C0C, 0x14140C3E,
        0x14141404, 0x14141414, 0x14141C3E, 0x14142404, 0x14142C2C, 0x141C040C, 0x141C0C04, 0x141C0C24,
        0x141C3E04, 0x141C3E24, 0x14241C2C, 0x14242C1C, 0x142C041C, 0x142C143E, 0x142C240C, 0x142C3E24,
        0x143E040C, 0x143E041C, 0x143E0C34, 0x143E242C, 0x1C04040C, 0x1C040C04, 0x1C040C14, 0x1C04140C,
        0x1C04141C, 0x1C042C04, 0x1C04342C, 0x1C043E14, 0x1C0C0404, 0x1C0C0414, 0x1C0C1404, 0x1C0C1C0C,
        0x1C0C2424, 0x1C0C2434, 0x1C14040C, 0x1C14041C, 0x1C140C04, 0x1C14142C, 0x1C142C14, 0x1C143E14,
        0x1C1C0C0C, 0x1C1C1C1C, 0x1C241C04, 0x1C24243E, 0x1C243E14, 0x1C2C0404, 0x1C2C0434, 0x1C2C1414,
        0x1C2C2C2C, 0x1C340C24, 0x1C341C34, 0x1C34341C, 0x1C3E1C1C, 0x1C3E3404, 0x24040424, 0x24040C3E,
        0x24041C2C, 0x24041C3E, 0x24042C1C, 0x24042C3E, 0x240C3E24, 0x24141404, 0x24141C3E, 0x24142404,
        0x24143404, 0x24143434, 0x241C043E, 0x241C242C, 0x24240424, 0x24242C0C, 0x24243424, 0x242C142C,
        0x242C241C, 0x242C3E04, 0x243E042C, 0x243E0C04, 0x243E0C14, 0x243E1C04, 0x2C040C14, 0x2C04240C,
        0x2C043E04, 0x2C0C0404, 0x2C0C0434, 0x2C0C1434, 0x2C0C2C2C, 0x2C140C24, 0x2C141C14, 0x2C143E14,
        0x2C1C0414, 0x2C1C2C1C, 0x2C240C04, 0x2C24141C, 0x2C24143E, 0x2C243E14, 0x2C2C0414, 0x2C2C1C0C,
        0x2C342C04, 0x2C3E1424, 0x2C3E2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340C140C,
        0x340C340C, 0x34140C3E, 0x34143424, 0x341C1C04, 0x341C1C34, 0x34242424, 0x342C042C, 0x342C2C14,
        0x34341C1C, 0x343E041C, 0x343E140C, 0x3E04041C, 0x3E04042C, 0x3E04043E, 0x3E040C04, 0x3E041C14,
        0x3E042C14, 0x3E0C1434, 0x3E0C2404, 0x3E140C14, 0x3E14242C, 0x3E142C14, 0x3E1C0404, 0x3E1C0C2C,
        0x3E1C1C1C, 0x3E1C3404, 0x3E24140C, 0x3E24240C, 0x3E2C0404, 0x3E2C0414, 0x3E2C1424, 0x3E341C04,
    ]

    public static let iq3SGrid: [UInt32] = [
        0x01010101, 0x01010103, 0x01010105, 0x0101010B, 0x0101010F, 0x01010301, 0x01010303, 0x01010305,
        0x01010309, 0x0101030D, 0x01010501, 0x01010503, 0x0101050B, 0x01010707, 0x01010901, 0x01010905,
        0x0101090B, 0x0101090F, 0x01010B03, 0x01010B07, 0x01010D01, 0x01010D05, 0x01010F03, 0x01010F09,
        0x01010F0F, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030B,
        0x01030501, 0x01030507, 0x0103050F, 0x01030703, 0x0103070B, 0x01030909, 0x01030D03, 0x01030D0B,
        0x01030F05, 0x01050101, 0x01050103, 0x0105010B, 0x0105010F, 0x01050301, 0x01050307, 0x0105030D,
        0x01050503, 0x0105050B, 0x01050701, 0x01050709, 0x01050905, 0x0105090B, 0x0105090F, 0x01050B03,
        0x01050B07, 0x01050F01, 0x01050F07, 0x01070107, 0x01070303, 0x0107030B, 0x01070501, 0x01070505,
        0x01070703, 0x01070707, 0x0107070D, 0x01070909, 0x01070B01, 0x01070B05, 0x01070D0F, 0x01070F03,
        0x01070F0B, 0x01090101, 0x01090307, 0x0109030F, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
        0x01090907, 0x01090B03, 0x01090F01, 0x010B0105, 0x010B0109, 0x010B0501, 0x010B0505, 0x010B050D,
        0x010B0707, 0x010B0903, 0x010B090B, 0x010B090F, 0x010B0D0D, 0x010B0F07, 0x010D010D, 0x010D0303,
        0x010D0307, 0x010D0703, 0x010D0B05, 0x010D0F03, 0x010F0101, 0x010F0105, 0x010F0109, 0x010F0501,
        0x010F0505, 0x010F050D, 0x010F0707, 0x010F0B01, 0x010F0B09, 0x03010101, 0x03010103, 0x03010105,
        0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030B, 0x0301030F, 0x03010501, 0x03010505,
        0x03010703, 0x03010709, 0x0301070D, 0x03010B09, 0x03010B0D, 0x03010D03, 0x03010F05, 0x03030101,
        0x03030103, 0x03030107, 0x0303010D, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
        0x03030903, 0x03030B01, 0x03030B05, 0x03030F01, 0x03030F0D, 0x03050101, 0x03050305, 0x0305030B,
        0x0305030F, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050B0B, 0x03050D01,
        0x03050F05, 0x03070103, 0x03070109, 0x0307010F, 0x03070301, 0x03070307, 0x03070503, 0x0307050F,
        0x03070701, 0x03070709, 0x03070903, 0x03070D05, 0x03070F01, 0x03090107, 0x0309010B, 0x03090305,
        0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090D, 0x03090B01, 0x03090B09, 0x030B0103,
        0x030B0301, 0x030B0307, 0x030B0503, 0x030B0701, 0x030B0705, 0x030B0B03, 0x030D0501, 0x030D0509,
        0x030D050F, 0x030D0909, 0x030D090D, 0x030F0103, 0x030F0107, 0x030F0301, 0x030F0305, 0x030F0503,
        0x030F070B, 0x030F0903, 0x030F0D05, 0x030F0F01, 0x05010101, 0x05010103, 0x05010107, 0x0501010B,
        0x0501010F, 0x05010301, 0x05010305, 0x05010309, 0x0501030D, 0x05010503, 0x05010507, 0x0501050F,
        0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090B, 0x05010B01, 0x05010B05, 0x05010D0F,
        0x05010F01, 0x05010F07, 0x05010F0B, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030F,
        0x05030505, 0x0503050B, 0x05030703, 0x05030709, 0x05030905, 0x05030B03, 0x05050103, 0x05050109,
        0x0505010F, 0x05050503, 0x05050507, 0x05050701, 0x0505070F, 0x05050903, 0x05050B07, 0x05050B0F,
        0x05050F03, 0x05050F09, 0x05070101, 0x05070105, 0x0507010B, 0x05070303, 0x05070505, 0x05070509,
        0x05070703, 0x05070707, 0x05070905, 0x05070B01, 0x05070D0D, 0x05090103, 0x0509010F, 0x05090501,
        0x05090507, 0x05090705, 0x0509070B, 0x05090903, 0x05090F05, 0x05090F0B, 0x050B0109, 0x050B0303,
        0x050B0505, 0x050B070F, 0x050B0901, 0x050B0B07, 0x050B0F01, 0x050D0101, 0x050D0105, 0x050D010F,
        0x050D0503, 0x050D0B0B, 0x050D0D03, 0x050F010B, 0x050F0303, 0x050F050D, 0x050F0701, 0x050F0907,
        0x050F0B01, 0x07010105, 0x07010303, 0x07010307, 0x0701030B, 0x0701030F, 0x07010505, 0x07010703,
        0x07010707, 0x0701070B, 0x07010905, 0x07010909, 0x0701090F, 0x07010B03, 0x07010D07, 0x07010F03,
        0x07030103, 0x07030107, 0x0703010B, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030D01,
        0x07030F05, 0x07030F0D, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050B01,
        0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050F, 0x07070701, 0x07070903,
        0x07070907, 0x0707090F, 0x07070B0B, 0x07070F07, 0x07090107, 0x07090303, 0x0709030D, 0x07090505,
        0x07090703, 0x07090B05, 0x07090D01, 0x07090D09, 0x070B0103, 0x070B0301, 0x070B0305, 0x070B050B,
        0x070B0705, 0x070B0909, 0x070B0B0D, 0x070B0F07, 0x070D030D, 0x070D0903, 0x070F0103, 0x070F0107,
        0x070F0501, 0x070F0505, 0x070F070B, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
        0x0901050F, 0x09010705, 0x09010903, 0x09010B01, 0x09010F01, 0x09030105, 0x0903010F, 0x09030303,
        0x09030307, 0x09030505, 0x09030701, 0x0903070B, 0x09030907, 0x09030B03, 0x09030B0B, 0x09050103,
        0x09050107, 0x09050301, 0x0905030B, 0x09050503, 0x09050707, 0x09050901, 0x09050B0F, 0x09050D05,
        0x09050F01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070B,
        0x09090101, 0x09090105, 0x09090509, 0x0909070F, 0x09090901, 0x09090F03, 0x090B010B, 0x090B010F,
        0x090B0503, 0x090B0D05, 0x090D0307, 0x090D0709, 0x090D0D01, 0x090F0301, 0x090F030B, 0x090F0701,
        0x090F0907, 0x090F0B03, 0x0B010105, 0x0B010301, 0x0B010309, 0x0B010505, 0x0B010901, 0x0B010909,
        0x0B01090F, 0x0B010B05, 0x0B010D0D, 0x0B010F09, 0x0B030103, 0x0B030107, 0x0B03010B, 0x0B030305,
        0x0B030503, 0x0B030705, 0x0B030F05, 0x0B050101, 0x0B050303, 0x0B050507, 0x0B050701, 0x0B05070D,
        0x0B050B07, 0x0B070105, 0x0B07010F, 0x0B070301, 0x0B07050F, 0x0B070909, 0x0B070B03, 0x0B070D0B,
        0x0B070F07, 0x0B090103, 0x0B090109, 0x0B090501, 0x0B090705, 0x0B09090D, 0x0B0B0305, 0x0B0B050D,
        0x0B0B0B03, 0x0B0B0B07, 0x0B0D0905, 0x0B0F0105, 0x0B0F0109, 0x0B0F0505, 0x0D010303, 0x0D010307,
        0x0D01030B, 0x0D010703, 0x0D010707, 0x0D010D01, 0x0D030101, 0x0D030501, 0x0D03050F, 0x0D030D09,
        0x0D050305, 0x0D050709, 0x0D050905, 0x0D050B0B, 0x0D050D05, 0x0D050F01, 0x0D070101, 0x0D070309,
        0x0D070503, 0x0D070901, 0x0D09050B, 0x0D090907, 0x0D090D05, 0x0D0B0101, 0x0D0B0107, 0x0D0B0709,
        0x0D0B0D01, 0x0D0D010B, 0x0D0D0901, 0x0D0F0303, 0x0D0F0307, 0x0F010101, 0x0F010109, 0x0F01010F,
        0x0F010501, 0x0F010505, 0x0F01070D, 0x0F010901, 0x0F010B09, 0x0F010D05, 0x0F030105, 0x0F030303,
        0x0F030509, 0x0F030907, 0x0F03090B, 0x0F050103, 0x0F050109, 0x0F050301, 0x0F05030D, 0x0F050503,
        0x0F050701, 0x0F050B03, 0x0F070105, 0x0F070705, 0x0F07070B, 0x0F070B07, 0x0F090103, 0x0F09010B,
        0x0F090307, 0x0F090501, 0x0F090B01, 0x0F0B0505, 0x0F0B0905, 0x0F0D0105, 0x0F0D0703, 0x0F0F0101,
    ]

    /// Packed GPU representation of `iq1s_grid` (`2048` entries; each byte `i`
    /// holds `(grid[i] + 1) | ((grid[i + 4] + 1) << 4)`).
    public static let iq1SGridGPU: [UInt32] = [
        0x00000000, 0x00000002, 0x00000101, 0x00000200, 0x00000202, 0x00010001, 0x00010101, 0x00020000,
        0x00020002, 0x00020200, 0x00020202, 0x01000101, 0x01010001, 0x01010100, 0x01010102, 0x01020101,
        0x02000000, 0x02000002, 0x02000200, 0x02000202, 0x02010101, 0x02020000, 0x02020002, 0x02020200,
        0x02020202, 0x00000110, 0x00000111, 0x00010011, 0x00010110, 0x00010112, 0x00010211, 0x00010212,
        0x00020111, 0x01000011, 0x01000112, 0x01000211, 0x01010012, 0x01010111, 0x01010212, 0x01020011,
        0x01020110, 0x01020112, 0x01020210, 0x02000111, 0x02010011, 0x02010110, 0x02010112, 0x02020111,
        0x00000020, 0x00000022, 0x00000220, 0x00000222, 0x00010121, 0x00020020, 0x00020022, 0x00020220,
        0x00020222, 0x01000121, 0x01010021, 0x01010221, 0x01020120, 0x01020221, 0x02000020, 0x02000022,
        0x02000220, 0x02000222, 0x02010021, 0x02010121, 0x02010221, 0x02020020, 0x02020022, 0x02020220,
        0x02020222, 0x00011001, 0x00011100, 0x00011102, 0x00021101, 0x01001001, 0x01001201, 0x01011101,
        0x01011202, 0x01021100, 0x01021101, 0x02011001, 0x02011201, 0x02021101, 0x00001011, 0x00001110,
        0x00001111, 0x00001112, 0x00011111, 0x00011210, 0x00011212, 0x00021211, 0x01001010, 0x01001111,
        0x01001212, 0x01011010, 0x01011011, 0x01011110, 0x01011111, 0x01011112, 0x01011211, 0x01021010,
        0x01021012, 0x01021111, 0x01021210, 0x01021212, 0x02001011, 0x02011011, 0x02011111, 0x02011210,
        0x02011212, 0x02021011, 0x02021110, 0x02021111, 0x02021112, 0x02021211, 0x00011120, 0x00011221,
        0x01001021, 0x01001120, 0x01011020, 0x01011022, 0x01011121, 0x01011220, 0x01021020, 0x01021021,
        0x01021122, 0x01021221, 0x02001121, 0x02011021, 0x02011120, 0x02011221, 0x00002000, 0x00002002,
        0x00002200, 0x00002202, 0x00012101, 0x00022000, 0x00022002, 0x00022200, 0x00022202, 0x01002101,
        0x01012001, 0x01012102, 0x01022101, 0x02002000, 0x02002002, 0x02002200, 0x02002202, 0x02012101,
        0x02022000, 0x02022002, 0x02022200, 0x02022202, 0x00002111, 0x00012011, 0x00012110, 0x00012211,
        0x00022110, 0x00022111, 0x01002011, 0x01012010, 0x01012011, 0x01012111, 0x01022011, 0x01022110,
        0x01022211, 0x02012011, 0x02012110, 0x02012112, 0x02012211, 0x02022111, 0x00002020, 0x00002022,
        0x00002220, 0x00002222, 0x00012121, 0x00022020, 0x00022022, 0x00022220, 0x00022222, 0x01002121,
        0x01012021, 0x01012221, 0x01022021, 0x01022121, 0x02002020, 0x02002022, 0x02002121, 0x02002220,
        0x02002222, 0x02012121, 0x02022020, 0x02022022, 0x02022220, 0x02022222, 0x00110000, 0x00110001,
        0x00110100, 0x00110201, 0x00120100, 0x00120101, 0x01100001, 0x01100100, 0x01110000, 0x01110101,
        0x01110200, 0x01120001, 0x01120100, 0x01120101, 0x01120201, 0x02110001, 0x02110100, 0x02110102,
        0x02120001, 0x02120101, 0x00100011, 0x00100110, 0x00100112, 0x00100211, 0x00110010, 0x00110012,
        0x00110111, 0x00110210, 0x00120011, 0x00120110, 0x00120211, 0x01100111, 0x01100212, 0x01110010,
        0x01110011, 0x01110012, 0x01110110, 0x01110111, 0x01110112, 0x01110211, 0x01120010, 0x01120111,
        0x02100110, 0x02110012, 0x02110111, 0x02120011, 0x02120110, 0x00110021, 0x00110120, 0x00110122,
        0x00120121, 0x01100020, 0x01100122, 0x01100221, 0x01110022, 0x01110121, 0x01110220, 0x01110222,
        0x01120120, 0x01120122, 0x02100121, 0x02110021, 0x02110120, 0x02110122, 0x02120121, 0x00101001,
        0x00101102, 0x00101201, 0x00111100, 0x00111101, 0x00111200, 0x00111201, 0x00121001, 0x00121102,
        0x01101001, 0x01101101, 0x01101102, 0x01101200, 0x01101202, 0x01111001, 0x01111100, 0x01111101,
        0x01111102, 0x01111201, 0x01121002, 0x01121101, 0x01121200, 0x02101100, 0x02101201, 0x02111000,
        0x02111100, 0x02111101, 0x02111200, 0x02111201, 0x02111202, 0x02121001, 0x02121100, 0x02121101,
        0x02121201, 0x00101012, 0x00101111, 0x00101212, 0x00111011, 0x00111110, 0x00111111, 0x00111112,
        0x00111211, 0x00121010, 0x00121012, 0x00121111, 0x00121210, 0x00121212, 0x01101011, 0x01101110,
        0x01101111, 0x01101112, 0x01111011, 0x01111012, 0x01111110, 0x01111111, 0x01111112, 0x01111211,
        0x01111212, 0x01121011, 0x01121110, 0x01121111, 0x01121112, 0x01121211, 0x02101010, 0x02101012,
        0x02101110, 0x02101111, 0x02101210, 0x02101212, 0x02111010, 0x02111011, 0x02111110, 0x02111111,
        0x02111112, 0x02111211, 0x02111212, 0x02121010, 0x02121012, 0x02121111, 0x00101021, 0x00101120,
        0x00101121, 0x00101122, 0x00111121, 0x00111122, 0x00111220, 0x00111222, 0x00121021, 0x00121122,
        0x01101020, 0x01101022, 0x01101120, 0x01101121, 0x01101220, 0x01101222, 0x01111021, 0x01111121,
        0x01111122, 0x01111220, 0x01111221, 0x01121021, 0x01121120, 0x01121121, 0x01121220, 0x01121221,
        0x01121222, 0x02101122, 0x02101222, 0x02111022, 0x02111121, 0x02121120, 0x02121221, 0x00112001,
        0x00112102, 0x00122101, 0x01102001, 0x01102100, 0x01102102, 0x01102201, 0x01112000, 0x01112101,
        0x01112200, 0x01112202, 0x01122000, 0x01122001, 0x01122100, 0x01122102, 0x01122201, 0x02102101,
        0x02112001, 0x02112100, 0x02122101, 0x00112010, 0x00112012, 0x00112111, 0x00112212, 0x00122011,
        0x00122111, 0x01102012, 0x01102110, 0x01102111, 0x01102210, 0x01112011, 0x01112110, 0x01112111,
        0x01112112, 0x01112211, 0x01112212, 0x01122010, 0x01122111, 0x01122212, 0x02102211, 0x02112011,
        0x02112012, 0x02112111, 0x02112210, 0x02122011, 0x02122112, 0x02122211, 0x00102221, 0x00112122,
        0x00122120, 0x00122122, 0x01102120, 0x01102122, 0x01102221, 0x01112020, 0x01112022, 0x01112121,
        0x01112220, 0x01122021, 0x01122122, 0x01122221, 0x02102121, 0x02112021, 0x02112122, 0x02112222,
        0x00200000, 0x00200002, 0x00200200, 0x00200202, 0x00210101, 0x00220000, 0x00220002, 0x00220101,
        0x00220200, 0x00220202, 0x01200101, 0x01210001, 0x01210201, 0x01220001, 0x01220101, 0x02200000,
        0x02200002, 0x02200200, 0x02200202, 0x02210101, 0x02220000, 0x02220002, 0x02220101, 0x02220200,
        0x02220202, 0x00200111, 0x00210011, 0x00210110, 0x00210211, 0x00220111, 0x01200012, 0x01200110,
        0x01200211, 0x01210111, 0x01210210, 0x01210212, 0x01220011, 0x01220110, 0x01220111, 0x01220112,
        0x02200111, 0x02210010, 0x02210112, 0x02210211, 0x02220111, 0x00200021, 0x00200220, 0x00200222,
        0x00210021, 0x00210121, 0x00220020, 0x00220022, 0x00220220, 0x00220222, 0x01200121, 0x01210021,
        0x01210122, 0x01210221, 0x01220121, 0x02200021, 0x02200220, 0x02200222, 0x02210021, 0x02210121,
        0x02220020, 0x02220022, 0x02220220, 0x02220222, 0x00201101, 0x00211100, 0x00211102, 0x00211201,
        0x00221101, 0x01201100, 0x01201101, 0x01201102, 0x01201201, 0x01211002, 0x01211101, 0x01211200,
        0x01211202, 0x01221102, 0x02201101, 0x02211001, 0x02211100, 0x02211201, 0x02221001, 0x02221101,
        0x00201211, 0x00211111, 0x00221011, 0x00221211, 0x01201010, 0x01201111, 0x01201210, 0x01211011,
        0x01211110, 0x01211111, 0x01211211, 0x01221012, 0x01221111, 0x01221210, 0x02201211, 0x02211010,
        0x02211110, 0x02211111, 0x02211210, 0x02211212, 0x02221011, 0x02221110, 0x02221112, 0x02221211,
        0x00201121, 0x00211020, 0x00211022, 0x00211221, 0x00221121, 0x01201021, 0x01201221, 0x01211121,
        0x01221020, 0x01221021, 0x01221221, 0x02201120, 0x02201122, 0x02211020, 0x02211222, 0x00202000,
        0x00202002, 0x00202200, 0x00202202, 0x00212101, 0x00222000, 0x00222002, 0x00222200, 0x00222202,
        0x01202101, 0x01212001, 0x01212100, 0x01222101, 0x02202000, 0x02202002, 0x02202200, 0x02202202,
        0x02222000, 0x02222002, 0x02222200, 0x02222202, 0x00202211, 0x00212011, 0x00212110, 0x00212211,
        0x00222111, 0x01202112, 0x01202211, 0x01212012, 0x01212111, 0x01222011, 0x01222110, 0x01222112,
        0x01222211, 0x02202111, 0x02212010, 0x02212112, 0x02212211, 0x02222110, 0x02222111, 0x00202020,
        0x00202022, 0x00202220, 0x00202222, 0x00222020, 0x00222022, 0x00222220, 0x00222222, 0x01202121,
        0x01212021, 0x01212122, 0x01212221, 0x01222121, 0x02202020, 0x02202022, 0x02202220, 0x02202222,
        0x02212121, 0x02222020, 0x02222022, 0x02222220, 0x02222222, 0x10000101, 0x10010001, 0x10010102,
        0x10020101, 0x11000201, 0x11010002, 0x11010101, 0x11010200, 0x11010202, 0x11020001, 0x11020100,
        0x11020102, 0x12010100, 0x12010201, 0x12020001, 0x12020102, 0x10000010, 0x10000011, 0x10000110,
        0x10000112, 0x10000211, 0x10010012, 0x10010111, 0x10010112, 0x10010210, 0x10010212, 0x10020011,
        0x10020112, 0x10020211, 0x11000111, 0x11000210, 0x11000212, 0x11010011, 0x11010110, 0x11010111,
        0x11010112, 0x11010211, 0x11010212, 0x11020111, 0x11020210, 0x11020212, 0x12000011, 0x12000110,
        0x12000112, 0x12010010, 0x12010012, 0x12010111, 0x12020010, 0x12020011, 0x12020012, 0x10000121,
        0x10010021, 0x10010120, 0x10010122, 0x10020121, 0x11000021, 0x11010022, 0x11010121, 0x11010222,
        0x11020120, 0x11020221, 0x12000221, 0x12010120, 0x12020121, 0x10001001, 0x10011101, 0x10011201,
        0x10021201, 0x11001101, 0x11001200, 0x11001202, 0x11011001, 0x11011100, 0x11011101, 0x11011102,
        0x11021001, 0x11021002, 0x11021101, 0x11021200, 0x11021202, 0x12001001, 0x12001102, 0x12001201,
        0x12011000, 0x12011002, 0x12011101, 0x12021000, 0x12021001, 0x12021201, 0x10001011, 0x10001012,
        0x10001111, 0x10001212, 0x10011011, 0x10011110, 0x10011111, 0x10011112, 0x10011211, 0x10021010,
        0x10021111, 0x10021212, 0x11001011, 0x11001110, 0x11001111, 0x11001112, 0x11001211, 0x11011010,
        0x11011011, 0x11011110, 0x11011111, 0x11011112, 0x11011210, 0x11011211, 0x11021011, 0x11021110,
        0x11021111, 0x11021112, 0x11021211, 0x12001012, 0x12001110, 0x12001111, 0x12001210, 0x12011011,
        0x12011110, 0x12011111, 0x12011112, 0x12011211, 0x12011212, 0x12021111, 0x12021210, 0x12021212,
        0x10001021, 0x10001121, 0x10001221, 0x10011120, 0x10011121, 0x10011220, 0x10011222, 0x10021021,
        0x10021120, 0x10021221, 0x11001020, 0x11001022, 0x11001121, 0x11001220, 0x11011020, 0x11011021,
        0x11011022, 0x11011121, 0x11011122, 0x11011221, 0x11021022, 0x11021121, 0x11021220, 0x12001021,
        0x12001121, 0x12001222, 0x12011120, 0x12011121, 0x12021021, 0x12021120, 0x12021122, 0x10002101,
        0x10012001, 0x10012101, 0x10012202, 0x10022101, 0x11002002, 0x11002201, 0x11012000, 0x11012101,
        0x11012200, 0x11022001, 0x11022100, 0x11022102, 0x11022201, 0x12002101, 0x12012001, 0x12012100,
        0x12012102, 0x12012201, 0x12022101, 0x10002011, 0x10002111, 0x10002112, 0x10002212, 0x10012010,
        0x10012110, 0x10012111, 0x10012210, 0x10022011, 0x10022110, 0x10022112, 0x11002010, 0x11002111,
        0x11002212, 0x11012011, 0x11012012, 0x11012110, 0x11012111, 0x11012112, 0x11012211, 0x11022010,
        0x11022012, 0x11022111, 0x11022112, 0x11022212, 0x12002112, 0x12002211, 0x12012012, 0x12012111,
        0x12012112, 0x12012210, 0x12022011, 0x12022110, 0x12022112, 0x12022211, 0x10012122, 0x11002120,
        0x11002122, 0x11002221, 0x11012121, 0x11012220, 0x11012222, 0x11022120, 0x11022221, 0x12012120,
        0x12022121, 0x10100001, 0x10100100, 0x10100101, 0x10100102, 0x10100201, 0x10110002, 0x10110101,
        0x10110202, 0x10120001, 0x10120100, 0x10120201, 0x11100000, 0x11100101, 0x11100200, 0x11110001,
        0x11110100, 0x11110101, 0x11110102, 0x11110201, 0x11120101, 0x11120200, 0x12100102, 0x12100201,
        0x12110101, 0x12110200, 0x12120000, 0x12120001, 0x12120102, 0x12120201, 0x10100111, 0x10100210,
        0x10100211, 0x10100212, 0x10110011, 0x10110110, 0x10110111, 0x10110112, 0x10110210, 0x10110211,
        0x10120010, 0x10120111, 0x10120112, 0x10120210, 0x10120212, 0x11100011, 0x11100110, 0x11100111,
        0x11100112, 0x11100211, 0x11110010, 0x11110011, 0x11110012, 0x11110110, 0x11110111, 0x11110112,
        0x11110210, 0x11110211, 0x11110212, 0x11120011, 0x11120110, 0x11120111, 0x11120112, 0x11120211,
        0x12100012, 0x12100111, 0x12110011, 0x12110110, 0x12110111, 0x12110112, 0x12110211, 0x12120010,
        0x12120111, 0x12120212, 0x10100021, 0x10100122, 0x10110022, 0x10110121, 0x10110222, 0x10120021,
        0x10120120, 0x11100022, 0x11100121, 0x11100222, 0x11110021, 0x11110120, 0x11110121, 0x11110122,
        0x11110221, 0x11120022, 0x11120121, 0x12100121, 0x12110020, 0x12110022, 0x12110121, 0x12110221,
        0x12110222, 0x12120120, 0x10101100, 0x10101101, 0x10111001, 0x10111100, 0x10111101, 0x10111102,
        0x10111200, 0x10111201, 0x10121001, 0x10121101, 0x10121200, 0x10121202, 0x11101001, 0x11101100,
        0x11101101, 0x11101102, 0x11101201, 0x11101202, 0x11111000, 0x11111001, 0x11111100, 0x11111101,
        0x11111102, 0x11111200, 0x11111201, 0x11111202, 0x11121001, 0x11121002, 0x11121100, 0x11121101,
        0x11121102, 0x11121201, 0x12101000, 0x12101200, 0x12101202, 0x12111001, 0x12111100, 0x12111101,
        0x12111102, 0x12111201, 0x12121001, 0x12121100, 0x12121101, 0x12121202, 0x10101011, 0x10101012,
        0x10101110, 0x10101111, 0x10101112, 0x10101211, 0x10111010, 0x10111011, 0x10111012, 0x10111110,
        0x10111111, 0x10111112, 0x10111211, 0x10111212, 0x10121011, 0x10121110, 0x10121111, 0x10121112,
        0x10121211, 0x11101010, 0x11101011, 0x11101012, 0x11101110, 0x11101111, 0x11101112, 0x11101210,
        0x11101211, 0x11111010, 0x11111011, 0x11111012, 0x11111110, 0x11111111, 0x11111112, 0x11111210,
        0x11111211, 0x11111212, 0x11121010, 0x11121011, 0x11121110, 0x11121111, 0x11121112, 0x11121210,
        0x11121211, 0x11121212, 0x12101011, 0x12101110, 0x12101111, 0x12101211, 0x12101212, 0x12111010,
        0x12111011, 0x12111110, 0x12111111, 0x12111112, 0x12111210, 0x12111211, 0x12121011, 0x12121110,
        0x12121111, 0x12121112, 0x12121211, 0x10101020, 0x10101021, 0x10101022, 0x10101120, 0x10101122,
        0x10101220, 0x10101221, 0x10111021, 0x10111120, 0x10111121, 0x10111220, 0x10111221, 0x10121020,
        0x10121021, 0x10121022, 0x10121120, 0x10121121, 0x10121122, 0x10121220, 0x10121221, 0x11101021,
        0x11101121, 0x11101122, 0x11101220, 0x11101221, 0x11101222, 0x11111020, 0x11111021, 0x11111022,
        0x11111120, 0x11111121, 0x11111122, 0x11111220, 0x11111221, 0x11111222, 0x11121021, 0x11121120,
        0x11121121, 0x11121221, 0x12101022, 0x12101121, 0x12101122, 0x12101220, 0x12101221, 0x12101222,
        0x12111021, 0x12111121, 0x12111222, 0x12121022, 0x12121121, 0x12121122, 0x12121220, 0x12121221,
        0x10102100, 0x10102101, 0x10102102, 0x10102201, 0x10112000, 0x10112101, 0x10112200, 0x10122001,
        0x10122202, 0x11102101, 0x11102200, 0x11102202, 0x11112001, 0x11112100, 0x11112101, 0x11112102,
        0x11112200, 0x11112201, 0x11122000, 0x11122002, 0x11122100, 0x11122101, 0x12102002, 0x12102201,
        0x12112000, 0x12112002, 0x12112101, 0x12112200, 0x12122001, 0x12122201, 0x10102011, 0x10102012,
        0x10102111, 0x10102212, 0x10112011, 0x10112110, 0x10112111, 0x10112112, 0x10112211, 0x10122111,
        0x11102011, 0x11102110, 0x11102111, 0x11102112, 0x11102211, 0x11112010, 0x11112011, 0x11112012,
        0x11112110, 0x11112111, 0x11112112, 0x11112210, 0x11112211, 0x11112212, 0x11122011, 0x11122110,
        0x11122111, 0x11122112, 0x11122211, 0x12102011, 0x12102111, 0x12102211, 0x12112011, 0x12112110,
        0x12112111, 0x12112112, 0x12112210, 0x12112211, 0x12122111, 0x10102120, 0x10102220, 0x10112121,
        0x10112222, 0x10122020, 0x10122121, 0x10122122, 0x10122221, 0x11102121, 0x11102220, 0x11102221,
        0x11112021, 0x11112121, 0x11112122, 0x11112220, 0x11112221, 0x11122022, 0x11122121, 0x11122220,
        0x11122222, 0x12102021, 0x12102222, 0x12112022, 0x12112121, 0x12112122, 0x12112220, 0x12112222,
        0x12122021, 0x10200101, 0x10210100, 0x10210102, 0x10210201, 0x10220101, 0x11200100, 0x11210000,
        0x11210101, 0x11210102, 0x11210200, 0x11210202, 0x11220001, 0x11220100, 0x11220102, 0x11220201,
        0x12200001, 0x12210102, 0x12220101, 0x10200011, 0x10200110, 0x10200112, 0x10200211, 0x10210012,
        0x10210111, 0x10220011, 0x10220012, 0x10220112, 0x10220211, 0x11200111, 0x11200211, 0x11210011,
        0x11210111, 0x11210112, 0x11210211, 0x11220111, 0x11220112, 0x11220212, 0x12200110, 0x12200212,
        0x12210012, 0x12210111, 0x12220011, 0x12220112, 0x12220211, 0x10210021, 0x10210122, 0x10210221,
        0x11200020, 0x11200021, 0x11200122, 0x11210121, 0x11210122, 0x11210220, 0x11220020, 0x12200121,
        0x12210021, 0x12210122, 0x12220121, 0x10211001, 0x10211002, 0x10211101, 0x10211102, 0x10211202,
        0x10221001, 0x10221102, 0x10221201, 0x11201000, 0x11201002, 0x11201101, 0x11201200, 0x11201202,
        0x11211001, 0x11211100, 0x11211101, 0x11211102, 0x11211201, 0x11211202, 0x11221000, 0x11221002,
        0x11221101, 0x12201100, 0x12201101, 0x12201201, 0x12211000, 0x12211002, 0x12211100, 0x12211101,
        0x12211102, 0x12211200, 0x12211202, 0x12221001, 0x12221100, 0x12221201, 0x10201111, 0x10201210,
        0x10201212, 0x10211011, 0x10211111, 0x10211112, 0x10211211, 0x11201110, 0x11201111, 0x11201112,
        0x11201211, 0x11211010, 0x11211011, 0x11211110, 0x11211111, 0x11211112, 0x11211211, 0x11221011,
        0x11221110, 0x11221111, 0x11221112, 0x11221211, 0x12201112, 0x12201211, 0x12201212, 0x12211011,
        0x12211111, 0x12211112, 0x12211211, 0x12211212, 0x12221012, 0x12221111, 0x12221112, 0x12221210,
        0x10201022, 0x10201221, 0x10211121, 0x10221020, 0x10221122, 0x10221220, 0x10221221, 0x11201020,
        0x11201121, 0x11201220, 0x11201222, 0x11211021, 0x11211120, 0x11211121, 0x11211122, 0x11211220,
        0x11211222, 0x11221020, 0x11221121, 0x11221220, 0x12201020, 0x12201022, 0x12201121, 0x12201222,
        0x12211120, 0x12211122, 0x12211220, 0x12211221, 0x12221020, 0x12221120, 0x12221122, 0x12221222,
        0x10212102, 0x10212201, 0x10222101, 0x11202001, 0x11212002, 0x11212101, 0x11212202, 0x11222001,
        0x11222201, 0x12202101, 0x12212001, 0x12212200, 0x12222102, 0x10202011, 0x10202110, 0x10212010,
        0x10212111, 0x10222011, 0x10222110, 0x10222112, 0x10222211, 0x11202010, 0x11202011, 0x11202111,
        0x11202112, 0x11202210, 0x11212011, 0x11212110, 0x11212111, 0x11212112, 0x11212211, 0x11222010,
        0x11222111, 0x11222212, 0x12202012, 0x12202110, 0x12202212, 0x12212111, 0x12222011, 0x12222110,
        0x12222111, 0x12222211, 0x10212021, 0x10212122, 0x10212220, 0x11202021, 0x11202120, 0x11202221,
        0x11212020, 0x11212121, 0x11212220, 0x11212222, 0x11222120, 0x11222121, 0x11222221, 0x12202122,
        0x12212120, 0x12212220, 0x12212222, 0x12222122, 0x20000000, 0x20000002, 0x20000200, 0x20000202,
        0x20020000, 0x20020002, 0x20020200, 0x20020202, 0x21000101, 0x21010000, 0x21010001, 0x21010100,
        0x21010102, 0x21010201, 0x21020101, 0x22000000, 0x22000002, 0x22000200, 0x22000202, 0x22010101,
        0x22020000, 0x22020002, 0x22020200, 0x22020202, 0x20000111, 0x20010011, 0x20010110, 0x20010112,
        0x20010211, 0x20020111, 0x21000011, 0x21000110, 0x21000211, 0x21010010, 0x21010012, 0x21010111,
        0x21010112, 0x21010210, 0x21010211, 0x21020110, 0x21020112, 0x21020211, 0x22000111, 0x22000211,
        0x22010110, 0x22010112, 0x22010211, 0x22020111, 0x20000020, 0x20000022, 0x20000220, 0x20000222,
        0x20010121, 0x20020020, 0x20020022, 0x20020220, 0x20020222, 0x21010021, 0x21010120, 0x21010221,
        0x21020121, 0x22000020, 0x22000022, 0x22000220, 0x22000222, 0x22010121, 0x22020020, 0x22020022,
        0x22020220, 0x22020222, 0x20011100, 0x20011201, 0x21001001, 0x21001100, 0x21011001, 0x21011101,
        0x21011202, 0x21021001, 0x21021100, 0x21021201, 0x22011100, 0x22011201, 0x20001011, 0x20001211,
        0x20011012, 0x20011111, 0x20011212, 0x20021112, 0x20021211, 0x21001010, 0x21001011, 0x21001111,
        0x21001210, 0x21011011, 0x21011110, 0x21011111, 0x21011112, 0x21011211, 0x21011212, 0x21021111,
        0x21021112, 0x21021210, 0x21021212, 0x22001011, 0x22001110, 0x22001112, 0x22001211, 0x22011010,
        0x22011012, 0x22011111, 0x22011210, 0x22021112, 0x20011021, 0x20011122, 0x20011221, 0x20021121,
        0x21001021, 0x21001120, 0x21001221, 0x21001222, 0x21011020, 0x21011121, 0x21011221, 0x21011222,
        0x21021021, 0x21021122, 0x21021222, 0x22001121, 0x22011021, 0x22011222, 0x22021120, 0x20002000,
        0x20002002, 0x20002200, 0x20002202, 0x20012101, 0x20022000, 0x20022002, 0x20022200, 0x20022202,
        0x21002001, 0x21002101, 0x21012001, 0x21012100, 0x21012201, 0x21022101, 0x21022201, 0x22002000,
        0x22002002, 0x22002200, 0x22002202, 0x22012101, 0x22022000, 0x22022002, 0x22022200, 0x22022202,
        0x20002111, 0x20002112, 0x20012011, 0x20012110, 0x20012112, 0x20022111, 0x21002011, 0x21002110,
        0x21002112, 0x21002211, 0x21012010, 0x21012012, 0x21012111, 0x21012212, 0x21022011, 0x21022110,
        0x22002111, 0x22012112, 0x22012211, 0x22022111, 0x20002020, 0x20002022, 0x20002220, 0x20002222,
        0x20012121, 0x20022020, 0x20022022, 0x20022220, 0x20022222, 0x21002121, 0x21012021, 0x21012120,
        0x21012122, 0x22002020, 0x22002022, 0x22002220, 0x22002222, 0x22012121, 0x22022020, 0x22022022,
        0x22022220, 0x22022222, 0x20100101, 0x20110001, 0x20110102, 0x20110200, 0x20110201, 0x20120101,
        0x21100001, 0x21100102, 0x21100201, 0x21110101, 0x21110200, 0x21110202, 0x21120201, 0x21120202,
        0x22100101, 0x22110001, 0x22110100, 0x22110102, 0x22110201, 0x22120101, 0x20100011, 0x20100110,
        0x20100112, 0x20100211, 0x20110010, 0x20110111, 0x20110210, 0x20110212, 0x20120011, 0x20120110,
        0x20120112, 0x20120211, 0x21100010, 0x21100111, 0x21110010, 0x21110011, 0x21110110, 0x21110111,
        0x21110112, 0x21110211, 0x21120012, 0x21120111, 0x22100110, 0x22100112, 0x22110012, 0x22110111,
        0x22110210, 0x22120011, 0x22120110, 0x22120112, 0x22120211, 0x20100121, 0x20110021, 0x20110120,
        0x20110221, 0x20120121, 0x21100120, 0x21100122, 0x21100221, 0x21110020, 0x21110022, 0x21110121,
        0x21110220, 0x21120122, 0x21120221, 0x22100121, 0x22110120, 0x22110122, 0x22120221, 0x20101001,
        0x20101100, 0x20101102, 0x20111000, 0x20111101, 0x20111200, 0x20121102, 0x21101000, 0x21101202,
        0x21111001, 0x21111100, 0x21111101, 0x21111102, 0x21111200, 0x21111201, 0x21121000, 0x21121001,
        0x21121002, 0x21121101, 0x22101100, 0x22101102, 0x22111002, 0x22111100, 0x22111101, 0x22111200,
        0x22121001, 0x22121201, 0x20101010, 0x20101111, 0x20101210, 0x20101212, 0x20111010, 0x20111011,
        0x20111110, 0x20111111, 0x20111112, 0x20111211, 0x20121011, 0x20121111, 0x20121211, 0x20121212,
        0x21101011, 0x21101110, 0x21101111, 0x21101112, 0x21101211, 0x21111010, 0x21111011, 0x21111012,
        0x21111110, 0x21111111, 0x21111112, 0x21111210, 0x21111211, 0x21111212, 0x21121011, 0x21121110,
        0x21121111, 0x21121112, 0x21121211, 0x22101011, 0x22101111, 0x22101210, 0x22111011, 0x22111012,
        0x22111110, 0x22111111, 0x22111112, 0x22111211, 0x22111212, 0x22121010, 0x22121012, 0x22121111,
        0x22121210, 0x22121212, 0x20101021, 0x20101120, 0x20111020, 0x20111121, 0x20111221, 0x20121020,
        0x20121122, 0x20121221, 0x21101121, 0x21101220, 0x21101221, 0x21111021, 0x21111022, 0x21111121,
        0x21111122, 0x21111221, 0x21121121, 0x21121220, 0x22101022, 0x22101120, 0x22101221, 0x22101222,
        0x22111022, 0x22111120, 0x22111121, 0x22121120, 0x22121122, 0x22121221, 0x20102101, 0x20112102,
        0x20112201, 0x20122101, 0x21102001, 0x21102102, 0x21112000, 0x21112002, 0x21112101, 0x21112102,
        0x21112202, 0x21122100, 0x21122101, 0x22102101, 0x22112001, 0x22112102, 0x22112201, 0x22122101,
        0x20102110, 0x20102112, 0x20102211, 0x20112010, 0x20112012, 0x20112111, 0x20112210, 0x20112212,
        0x20122010, 0x20122011, 0x20122110, 0x20122112, 0x21102010, 0x21102012, 0x21102111, 0x21102210,
        0x21102212, 0x21112011, 0x21112110, 0x21112111, 0x21112112, 0x21112211, 0x21122012, 0x21122111,
        0x21122112, 0x21122212, 0x22102011, 0x22102110, 0x22112010, 0x22112012, 0x22112111, 0x22112212,
        0x22122011, 0x22122112, 0x20102121, 0x20112121, 0x20122121, 0x21102120, 0x21102122, 0x21102221,
        0x21112020, 0x21112121, 0x21112220, 0x21122021, 0x22102121, 0x22112021, 0x22112120, 0x22112121,
        0x22112122, 0x20200000, 0x20200002, 0x20200200, 0x20200202, 0x20210101, 0x20220000, 0x20220002,
        0x20220200, 0x20220202, 0x21200101, 0x21210001, 0x21210100, 0x21210102, 0x21210201, 0x22200000,
        0x22200002, 0x22200200, 0x22200202, 0x22210101, 0x22220000, 0x22220002, 0x22220200, 0x22220202,
        0x20200111, 0x20200211, 0x20210011, 0x20210110, 0x20210112, 0x20210211, 0x20210212, 0x21200112,
        0x21200211, 0x21210011, 0x21210111, 0x21210210, 0x21210212, 0x21220011, 0x21220110, 0x22200111,
        0x22210010, 0x22210012, 0x22210112, 0x22210211, 0x20200022, 0x20200220, 0x20200222, 0x20210020,
        0x20210221, 0x20220022, 0x20220220, 0x20220222, 0x21200121, 0x21210021, 0x21210122, 0x21210221,
        0x21220121, 0x22200020, 0x22200022, 0x22200220, 0x22200222, 0x22210121, 0x22220020, 0x22220022,
        0x22220220, 0x22220222, 0x20211201, 0x20221101, 0x21201001, 0x21201100, 0x21211000, 0x21211100,
        0x21211101, 0x21211200, 0x21211202, 0x21221001, 0x21221101, 0x21221102, 0x21221200, 0x21221201,
        0x22201101, 0x20201112, 0x20201211, 0x20211010, 0x20211012, 0x20211111, 0x20211210, 0x20221112,
        0x20221211, 0x21201012, 0x21201111, 0x21211011, 0x21211110, 0x21211111, 0x21211112, 0x21211211,
        0x21221111, 0x21221212, 0x22201011, 0x22201110, 0x22201111, 0x22201112, 0x22201211, 0x22211012,
        0x22211111, 0x22211210, 0x20201121, 0x20211021, 0x20211122, 0x20211222, 0x20221021, 0x20221121,
        0x21201120, 0x21201122, 0x21201222, 0x21211022, 0x21211121, 0x21211122, 0x21211220, 0x21221020,
        0x21221022, 0x22201122, 0x22211020, 0x22211121, 0x22211122, 0x22211221, 0x22221021, 0x22221120,
        0x22221122, 0x20202000, 0x20202002, 0x20202200, 0x20202202, 0x20222000, 0x20222002, 0x20222200,
        0x20222202, 0x21212001, 0x21212100, 0x21212102, 0x21212201, 0x22202000, 0x22202002, 0x22202200,
        0x22202202, 0x22212101, 0x22222000, 0x22222002, 0x22222200, 0x22222202, 0x20202111, 0x20212110,
        0x20212211, 0x20222011, 0x20222111, 0x21202011, 0x21212010, 0x21212111, 0x21212212, 0x21222011,
        0x21222112, 0x21222211, 0x22212010, 0x22212112, 0x20202020, 0x20202022, 0x20202220, 0x20202222,
        0x20222020, 0x20222022, 0x20222220, 0x20222222, 0x21212021, 0x21212120, 0x21212122, 0x22202020,
        0x22202022, 0x22202220, 0x22202222, 0x22212121, 0x22222020, 0x22222022, 0x22222220, 0x22222222,
    ]

    /// CPU representation of `iq1s_grid` (`2048` entries; 8 signed `Int8` values
    /// in `{-1, 0, +1}` packed little-endian into each `UInt64`), derived
    /// losslessly from ``iq1SGridGPU``.
    public static let iq1SGrid: [UInt64] = iq1SGridGPU.map { packed in
        var word: UInt64 = 0
        for i in 0..<4 {
            let byte = (packed >> (8 * i)) & 0xFF
            let lo = Int8(Int(byte & 0x0F) - 1)
            let hi = Int8(Int(byte >> 4) - 1)
            word |= UInt64(UInt8(bitPattern: lo)) << (8 * i)
            word |= UInt64(UInt8(bitPattern: hi)) << (8 * (i + 4))
        }
        return word
    }
}

import Foundation

/// Errors thrown when computing byte sizes for a ``GGMLQuantType``.
public enum GGMLQuantTypeError: Error, CustomStringConvertible, LocalizedError, Equatable {
    case nonPositiveDimension(name: String, value: Int)
    case colsNotDivisibleByBlock(type: GGMLQuantType, cols: Int, blockElements: Int)
    case byteSizeOverflow(type: GGMLQuantType, rows: Int, cols: Int)

    public var description: String {
        switch self {
        case .nonPositiveDimension(let name, let value):
            return "\(name) must be positive, got \(value)"
        case .colsNotDivisibleByBlock(let type, let cols, let blockElements):
            return
                "\(type.name) requires cols (\(cols)) to be divisible by block size \(blockElements)"
        case .byteSizeOverflow(let type, let rows, let cols):
            return "byte size for \(type.name) [\(rows), \(cols)] overflows Int"
        }
    }

    public var errorDescription: String? { description }
}

/// Upstream `ggml_type` quantization descriptors used by GSQ-RCO containers
/// (`EXPB` v3 and `EngramRowPage` v3).
///
/// Raw IDs, ``blockElements`` (`blck_size`), and ``blockBytes`` (`type_size`)
/// match upstream `ggml.h` / `ggml-common.h` bit-for-bit. `StorageCore` links
/// Foundation and Darwin only, so this type carries pure integer geometry with
/// no MLX or Metal dependency.
public enum GGMLQuantType: UInt32, Sendable, Codable, CaseIterable, Hashable {
    case f32 = 0
    case q8_0 = 8
    case q2_k = 10
    case q3_k = 11
    case q4_k = 12
    case q5_k = 13
    case q6_k = 14
    case iq2_xxs = 16
    case iq2_xs = 17
    case iq3_xxs = 18
    case iq1_s = 19
    case iq4_nl = 20
    case iq3_s = 21
    case iq2_s = 22
    case iq4_xs = 23
    case iq1_m = 29
    case bf16 = 30

    /// Canonical upstream GGML type name.
    public var name: String {
        switch self {
        case .f32: return "F32"
        case .q8_0: return "Q8_0"
        case .q2_k: return "Q2_K"
        case .q3_k: return "Q3_K"
        case .q4_k: return "Q4_K"
        case .q5_k: return "Q5_K"
        case .q6_k: return "Q6_K"
        case .iq2_xxs: return "IQ2_XXS"
        case .iq2_xs: return "IQ2_XS"
        case .iq3_xxs: return "IQ3_XXS"
        case .iq1_s: return "IQ1_S"
        case .iq4_nl: return "IQ4_NL"
        case .iq3_s: return "IQ3_S"
        case .iq2_s: return "IQ2_S"
        case .iq4_xs: return "IQ4_XS"
        case .iq1_m: return "IQ1_M"
        case .bf16: return "BF16"
        }
    }

    /// Number of scalar elements per quantization block (`blck_size` in `ggml.c`).
    public var blockElements: Int {
        switch self {
        case .f32, .bf16:
            return 1
        case .q8_0, .iq4_nl:
            return 32
        case .q2_k, .q3_k, .q4_k, .q5_k, .q6_k,
            .iq2_xxs, .iq2_xs, .iq3_xxs, .iq1_s,
            .iq3_s, .iq2_s, .iq4_xs, .iq1_m:
            return 256
        }
    }

    /// Encoded size of one quantization block in bytes (`type_size` in `ggml.c`).
    public var blockBytes: Int {
        switch self {
        case .f32: return 4
        case .q8_0: return 34
        case .q2_k: return 84
        case .q3_k: return 110
        case .q4_k: return 144
        case .q5_k: return 176
        case .q6_k: return 210
        case .iq2_xxs: return 66
        case .iq2_xs: return 74
        case .iq3_xxs: return 98
        case .iq1_s: return 50
        case .iq4_nl: return 18
        case .iq3_s: return 110
        case .iq2_s: return 82
        case .iq4_xs: return 136
        case .iq1_m: return 56
        case .bf16: return 2
        }
    }

    /// Average storage bits per weight (`blockBytes * 8 / blockElements`).
    public var bitsPerWeight: Double {
        Double(blockBytes * 8) / Double(blockElements)
    }

    /// Parse a canonical GGML type name (case-insensitive, e.g. `"IQ3_XXS"`).
    public init?(name: String) {
        let upper = name.uppercased()
        guard let match = Self.allCases.first(where: { $0.name == upper }) else {
            return nil
        }
        self = match
    }

    /// Checked byte length of one contiguous row of `cols` elements.
    ///
    /// Throws ``GGMLQuantTypeError`` if `cols <= 0`, `cols` is not a multiple
    /// of ``blockElements``, or the resulting byte count overflows `Int`.
    public func rowBytes(cols: Int) throws -> Int {
        guard cols > 0 else {
            throw GGMLQuantTypeError.nonPositiveDimension(name: "cols", value: cols)
        }
        guard cols % blockElements == 0 else {
            throw GGMLQuantTypeError.colsNotDivisibleByBlock(
                type: self, cols: cols, blockElements: blockElements)
        }
        let blocks = cols / blockElements
        let (bytes, overflow) = blocks.multipliedReportingOverflow(by: blockBytes)
        guard !overflow else {
            throw GGMLQuantTypeError.byteSizeOverflow(type: self, rows: 1, cols: cols)
        }
        return bytes
    }

    /// Checked byte length of a `rows × cols` row-major quantized matrix.
    ///
    /// Throws ``GGMLQuantTypeError`` if `rows <= 0`, `cols <= 0`, `cols` is
    /// not a multiple of ``blockElements``, or the total byte count overflows
    /// `Int`.
    public func matrixBytes(rows: Int, cols: Int) throws -> Int {
        guard rows > 0 else {
            throw GGMLQuantTypeError.nonPositiveDimension(name: "rows", value: rows)
        }
        let perRow = try rowBytes(cols: cols)
        let (total, overflow) = rows.multipliedReportingOverflow(by: perRow)
        guard !overflow else {
            throw GGMLQuantTypeError.byteSizeOverflow(type: self, rows: rows, cols: cols)
        }
        return total
    }
}

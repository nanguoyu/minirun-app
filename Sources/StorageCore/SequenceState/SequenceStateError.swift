import Foundation

/// Why a sequence-state store, file or operation was refused, naming what was
/// refused (ADR 0027, decision 2: "refused by name").
///
/// POSIX failures and short transfers are reported as ``StorageCoreError``,
/// as everywhere else in this module.
public enum SequenceStateError: Error, Equatable, CustomStringConvertible, LocalizedError {
    /// A codec identifier and version this build does not know.
    case unknownCodec(stream: String, id: String, version: Int)
    /// A policy identifier and version this build does not know.
    case unknownPolicy(stream: String, id: String, version: Int)
    /// A known codec or policy given parameters it does not take.
    case unsupportedParameters(stream: String, layer: String, id: String, detail: String)
    /// A file or manifest of a format version this build does not read.
    case unknownFormatVersion(file: String, found: UInt64, known: UInt64)
    /// A header, manifest or argument that contradicts itself or the format.
    case malformed(file: String, detail: String)
    /// A file shorter than what its committed length requires.
    case shortFile(file: String, expectedBytes: UInt64, actualBytes: UInt64)
    /// A block whose bytes do not hash to the digest recorded for it.
    case digestMismatch(stream: String, block: Int)
    /// A digest table or tail whose chain does not end where the manifest says.
    case chainMismatch(stream: String, records: Int)
    /// A store opened or restored under a binding that differs in `field`.
    case bindingMismatch(field: String, stored: String, expected: String)
    /// A snapshot or a set of values that does not fit this store's configuration.
    case configurationMismatch(stream: String, field: String, detail: String)
    /// An operation outside what the store holds or accepts.
    case invalidOperation(String)
    /// Arithmetic on sizes or offsets that does not fit the integer type.
    case arithmeticOverflow(String)

    public var description: String {
        switch self {
        case .unknownCodec(let stream, let id, let version):
            return "stream \(stream): codec \(id) version \(version) is not known to this build"
        case .unknownPolicy(let stream, let id, let version):
            return "stream \(stream): policy \(id) version \(version) is not known to this build"
        case .unsupportedParameters(let stream, let layer, let id, let detail):
            return "stream \(stream): \(layer) \(id) \(detail)"
        case .unknownFormatVersion(let file, let found, let known):
            return "\(file): format version \(found) is not known to this build (it reads \(known))"
        case .malformed(let file, let detail):
            return "\(file): \(detail)"
        case .shortFile(let file, let expected, let actual):
            return "\(file) holds \(actual) bytes; its committed length needs \(expected)"
        case .digestMismatch(let stream, let block):
            return "stream \(stream): block \(block) does not match its digest"
        case .chainMismatch(let stream, let records):
            return "stream \(stream): the digest chain at \(records) records is not the "
                + "manifest's"
        case .bindingMismatch(let field, let stored, let expected):
            return "binding \(field) is \(stored), expected \(expected)"
        case .configurationMismatch(let stream, let field, let detail):
            return "stream \(stream): \(field) \(detail)"
        case .invalidOperation(let detail):
            return detail
        case .arithmeticOverflow(let detail):
            return "\(detail) does not fit in a 64-bit integer"
        }
    }

    public var errorDescription: String? { description }
}

/// Checked arithmetic for sizes and offsets read from files a store did not
/// necessarily write: a hostile value throws, never traps (the rule of
/// `QuantizedTileContainer.checkFileFits`).
enum SequenceArithmetic {
    static func product(_ factors: [Int], _ what: @autoclosure () -> String) throws -> Int {
        var result = 1
        for factor in factors {
            guard factor >= 0 else {
                throw SequenceStateError.arithmeticOverflow(what())
            }
            let next = result.multipliedReportingOverflow(by: factor)
            guard !next.overflow else { throw SequenceStateError.arithmeticOverflow(what()) }
            result = next.partialValue
        }
        return result
    }

    static func sum(_ terms: [Int], _ what: @autoclosure () -> String) throws -> Int {
        var result = 0
        for term in terms {
            let next = result.addingReportingOverflow(term)
            guard !next.overflow else { throw SequenceStateError.arithmeticOverflow(what()) }
            result = next.partialValue
        }
        return result
    }

    static func product64(_ factors: [UInt64], _ what: @autoclosure () -> String) throws
        -> UInt64
    {
        var result: UInt64 = 1
        for factor in factors {
            let next = result.multipliedReportingOverflow(by: factor)
            guard !next.overflow else { throw SequenceStateError.arithmeticOverflow(what()) }
            result = next.partialValue
        }
        return result
    }

    static func sum64(_ terms: [UInt64], _ what: @autoclosure () -> String) throws -> UInt64 {
        guard let total = UInt64Accounting.checkedSum(terms) else {
            throw SequenceStateError.arithmeticOverflow(what())
        }
        return total
    }

    /// `ceil(value / divisor)` for non-negative `value` and positive `divisor`,
    /// without the `value + divisor - 1` that overflows.
    static func ceilDivide(_ value: Int, _ divisor: Int) -> Int {
        value / divisor + (value % divisor == 0 ? 0 : 1)
    }

    /// `value` rounded up to a multiple of `alignment` (positive).
    static func roundUp(_ value: Int, _ alignment: Int, _ what: @autoclosure () -> String)
        throws -> Int
    {
        let remainder = value % alignment
        guard remainder != 0 else { return value }
        return try sum([value, alignment - remainder], what())
    }

    static func unsigned(_ value: Int) -> UInt64 { UInt64(Swift.max(value, 0)) }
}

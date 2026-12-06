import Foundation
import MLX
import StorageCore

/// The codec layer's MLX side: from one stream's component arrays to stored
/// records and back (design section 5.1). Each component array is
/// `[records * rowsPerRecord] + rowShape` in the component's dtype; the stored
/// bytes are whatever the codec writes, record after record.
public protocol SequenceArrayCodec {
    var identity: SequenceCodecIdentity { get }
    var isLossless: Bool { get }
    func encode(_ components: [MLXArray], records: Int, geometry: SequenceStreamGeometry) throws
        -> [UInt8]
    func decode(_ bytes: [UInt8], records: Int, geometry: SequenceStreamGeometry) throws
        -> [MLXArray]
}

/// `raw` version 1 on `MLXArray`s: each component's rows, interleaved into the
/// group-major raw layout of ``SequenceStreamGeometry`` and stored unchanged
/// by ``RawSequenceByteCodec``. Decoding is bit for bit.
public struct RawSequenceArrayCodec: SequenceArrayCodec {
    private let bytes = RawSequenceByteCodec()

    public init() {}

    public var identity: SequenceCodecIdentity { bytes.identity }
    public var isLossless: Bool { bytes.isLossless }

    public func encode(_ components: [MLXArray], records: Int, geometry: SequenceStreamGeometry)
        throws -> [UInt8]
    {
        let rows = try SequenceArrayShapes.rows(records: records, geometry: geometry)
        try SequenceArrayShapes.check(components, rows: rows, geometry: geometry, what: "encode")
        guard records > 0 else { return [] }
        let data = components.map { $0.asData(access: .copy).data }
        let raw = try SequenceArrayShapes.withBuffers(data) {
            try geometry.interleave($0, records: records)
        }
        return try raw.withUnsafeBytes {
            try bytes.encode($0, records: records, geometry: geometry)
        }
    }

    public func decode(_ stored: [UInt8], records: Int, geometry: SequenceStreamGeometry) throws
        -> [MLXArray]
    {
        let rows = try SequenceArrayShapes.rows(records: records, geometry: geometry)
        let raw = try stored.withUnsafeBytes {
            try bytes.decode($0, records: records, geometry: geometry)
        }
        guard records > 0 else {
            return try geometry.components.map {
                MLXArray.zeros([0] + $0.rowShape, dtype: try SequenceArrayShapes.dtype($0))
            }
        }
        let parts = try raw.withUnsafeBytes { try geometry.deinterleave($0, records: records) }
        return try zip(parts, geometry.components).map { part, component in
            MLXArray(
                Data(part), [rows] + component.rowShape,
                dtype: try SequenceArrayShapes.dtype(component))
        }
    }
}

/// Shapes and dtypes of a stream's component arrays.
enum SequenceArrayShapes {
    static let dtypes: [String: DType] = [
        "bool": .bool, "uint8": .uint8, "float16": .float16, "bfloat16": .bfloat16,
        "int32": .int32, "uint32": .uint32, "float32": .float32, "int64": .int64,
    ]

    static func dtype(_ component: SequenceComponent) throws -> DType {
        guard let dtype = dtypes[component.dtype] else {
            throw SequenceStateError.malformed(
                file: "configuration",
                detail: "component \(component.name): dtype \(component.dtype) has no MLX dtype")
        }
        return dtype
    }

    static func rows(records: Int, geometry: SequenceStreamGeometry) throws -> Int {
        guard records >= 0 else {
            throw SequenceStateError.invalidOperation("\(records) records")
        }
        let rows = records.multipliedReportingOverflow(by: geometry.rowsPerRecord)
        guard !rows.overflow else {
            throw SequenceStateError.arithmeticOverflow("rows of \(records) records")
        }
        return rows.partialValue
    }

    /// Refuse arrays that are not `rows` rows of each component, in order.
    static func check(
        _ arrays: [MLXArray], rows: Int, geometry: SequenceStreamGeometry, what: String,
        stream: String = "*"
    ) throws {
        guard arrays.count == geometry.components.count else {
            throw SequenceStateError.configurationMismatch(
                stream: stream, field: what,
                detail: "takes \(geometry.components.count) component arrays; given "
                    + "\(arrays.count)")
        }
        for (array, component) in zip(arrays, geometry.components) {
            let shape = [rows] + component.rowShape
            let dtype = try dtype(component)
            guard array.shape == shape, array.dtype == dtype else {
                throw SequenceStateError.configurationMismatch(
                    stream: stream, field: what,
                    detail: "component \(component.name) is \(array.shape) \(array.dtype); "
                        + "expected \(shape) \(dtype)")
            }
        }
    }

    static func withBuffers<R>(_ data: [Data], _ body: ([UnsafeRawBufferPointer]) throws -> R)
        throws -> R
    {
        func nest(_ i: Int, _ held: [UnsafeRawBufferPointer]) throws -> R {
            guard i < data.count else { return try body(held) }
            return try data[i].withUnsafeBytes { try nest(i + 1, held + [$0]) }
        }
        return try nest(0, [])
    }
}

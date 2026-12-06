import Foundation

// The contract of ADR 0027 and `docs/design/sequence-state-store.md`: one
// model-independent description of per-position sequence state, in five
// layers (codec, placement, policy, lifecycle, verification). This file holds
// the parts every placement shares; `SequenceStateFileFormat.swift` and
// `SequenceStateFileStore.swift` hold the paged placement's file layer, and
// `ModelAdapters/SequenceState` the resident placement and the MLX codec.

// MARK: - Names

enum SequenceNames {
    /// Stream, component, codec and policy names: lower-case ASCII letters and
    /// digits, then also `.`, `_` and `-`, at most 128 bytes. A stream name is
    /// part of a file name, so nothing else is accepted.
    static func check(_ name: String, _ what: String, file: String = "configuration") throws {
        let bytes = Array(name.utf8)
        func allowed(_ byte: UInt8, first: Bool) -> Bool {
            switch byte {
            case UInt8(ascii: "a")...UInt8(ascii: "z"), UInt8(ascii: "0")...UInt8(ascii: "9"):
                return true
            case UInt8(ascii: "."), UInt8(ascii: "_"), UInt8(ascii: "-"):
                return !first
            default:
                return false
            }
        }
        guard !bytes.isEmpty, bytes.count <= 128,
            bytes.enumerated().allSatisfy({ allowed($0.element, first: $0.offset == 0) })
        else {
            throw SequenceStateError.malformed(
                file: file,
                detail: "\(what) '\(name)' is not 1 to 128 of a-z, 0-9 and '.', '_', '-' "
                    + "(not first)")
        }
    }
}

// MARK: - Codec and policy identity (what a run record carries)

/// A codec's stable name, its version (bumped on any change to the bytes it
/// writes) and its parameters. Written into every stream file and every run
/// record.
public struct SequenceCodecIdentity: Codable, Hashable, Sendable, CustomStringConvertible {
    public let id: String
    public let version: Int
    public let parameters: [String: String]

    public init(id: String, version: Int, parameters: [String: String] = [:]) {
        self.id = id
        self.version = version
        self.parameters = parameters
    }

    /// The values in the operator's own dtype, little-endian: the reference.
    public static let raw = SequenceCodecIdentity(id: "raw", version: 1)

    public var description: String {
        parameters.isEmpty
            ? "\(id) v\(version)"
            : "\(id) v\(version) "
                + parameters.keys.sorted().map { "\($0)=\(parameters[$0]!)" }.joined(
                    separator: ",")
    }
}

/// A policy's stable name, version and parameters, carried as a codec's is.
public struct SequencePolicyIdentity: Codable, Hashable, Sendable, CustomStringConvertible {
    public let id: String
    public let version: Int
    public let parameters: [String: String]

    public init(id: String, version: Int, parameters: [String: String] = [:]) {
        self.id = id
        self.version = version
        self.parameters = parameters
    }

    /// Every record kept unchanged and every record a candidate: the reference.
    public static let keepAll = SequencePolicyIdentity(id: "keep-all", version: 1)

    public var description: String {
        parameters.isEmpty
            ? "\(id) v\(version)"
            : "\(id) v\(version) "
                + parameters.keys.sorted().map { "\($0)=\(parameters[$0]!)" }.joined(
                    separator: ",")
    }
}

// MARK: - Record geometry

/// One array a stream holds per row, for example a QSA layer's keys.
public struct SequenceComponent: Codable, Hashable, Sendable {
    public let name: String
    /// The dtype the operator holds and the raw codec stores: `bfloat16`,
    /// `float16`, `float32`, `int32`, `uint32`, `int64`, `uint8` or `bool`.
    public let dtype: String
    /// One row's shape, for example `[2, 256]` for two heads of 256.
    public let rowShape: [Int]
    /// Derived from `dtype`.
    public let elementBytes: Int
    /// Derived: `elementBytes` times the product of `rowShape`.
    public let rowBytes: Int

    /// Bytes of one element of each dtype a component may have.
    public static let elementBytesByDType: [String: Int] = [
        "bool": 1, "uint8": 1, "float16": 2, "bfloat16": 2, "int32": 4, "uint32": 4,
        "float32": 4, "int64": 8,
    ]

    public init(name: String, dtype: String, rowShape: [Int]) throws {
        try SequenceNames.check(name, "component name")
        guard let width = Self.elementBytesByDType[dtype] else {
            throw SequenceStateError.malformed(
                file: "configuration", detail: "component \(name): dtype '\(dtype)' is not known")
        }
        guard !rowShape.isEmpty, rowShape.count <= 8, rowShape.allSatisfy({ $0 > 0 }) else {
            throw SequenceStateError.malformed(
                file: "configuration",
                detail: "component \(name): row shape \(rowShape) is not 1 to 8 positive sizes")
        }
        self.name = name
        self.dtype = dtype
        self.rowShape = rowShape
        self.elementBytes = width
        self.rowBytes = try SequenceArithmetic.product(
            rowShape + [width], "a row of component \(name), \(rowShape) x \(width) B")
    }

    private enum CodingKeys: String, CodingKey { case name, dtype, rowShape }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            name: c.decode(String.self, forKey: .name), dtype: c.decode(String.self, forKey: .dtype),
            rowShape: c.decode([Int].self, forKey: .rowShape))
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(name, forKey: .name)
        try c.encode(dtype, forKey: .dtype)
        try c.encode(rowShape, forKey: .rowShape)
    }
}

/// What one record of a stream is: how many positions it covers, how many
/// rows of each component it holds, and the components.
///
/// A Qwen4 QSA layer's keys and values are one stream of records of one group
/// (four positions, four rows of keys and four of values, 8,192 B in BF16);
/// its group keys are another, one row per group. Rows are counted per
/// position as `rows(atPositions:)` says, so a stream whose record is one row
/// for several positions has no row until the record completes.
///
/// The raw layout of a record is **group-major**: record `r` is component 0's
/// rows `r * rowsPerRecord ..< (r + 1) * rowsPerRecord`, then component 1's
/// same rows, and so on, so one record is one contiguous read.
public struct SequenceStreamGeometry: Codable, Hashable, Sendable {
    public let positionsPerRecord: Int
    public let rowsPerRecord: Int
    public let components: [SequenceComponent]
    /// Derived: one row of every component.
    public let rowBytes: Int
    /// Derived: one record in the raw layout.
    public let rawRecordBytes: Int

    /// The largest record the format accepts, 64 MiB.
    public static let maximumRecordBytes = 64 << 20

    public init(positionsPerRecord: Int, rowsPerRecord: Int, components: [SequenceComponent])
        throws
    {
        func refuse(_ detail: String) -> SequenceStateError {
            .malformed(file: "configuration", detail: detail)
        }
        guard (1...65_536).contains(positionsPerRecord), (1...65_536).contains(rowsPerRecord)
        else {
            throw refuse(
                "\(positionsPerRecord) positions and \(rowsPerRecord) rows a record are not "
                    + "both 1 to 65,536")
        }
        guard rowsPerRecord % positionsPerRecord == 0 || positionsPerRecord % rowsPerRecord == 0
        else {
            throw refuse(
                "\(rowsPerRecord) rows for \(positionsPerRecord) positions: one must divide "
                    + "the other")
        }
        guard (1...16).contains(components.count),
            Set(components.map(\.name)).count == components.count
        else {
            throw refuse("a record needs 1 to 16 components with distinct names")
        }
        self.positionsPerRecord = positionsPerRecord
        self.rowsPerRecord = rowsPerRecord
        self.components = components
        rowBytes = try SequenceArithmetic.sum(components.map(\.rowBytes), "one row's bytes")
        rawRecordBytes = try SequenceArithmetic.product(
            [rowBytes, rowsPerRecord], "one record's bytes")
        guard rawRecordBytes <= Self.maximumRecordBytes else {
            throw refuse(
                "a record of \(rawRecordBytes) B is larger than \(Self.maximumRecordBytes) B")
        }
    }

    /// Records complete after `positions` positions.
    public func completeRecords(atPositions positions: Int) -> Int {
        positions / positionsPerRecord
    }

    /// Rows held after `positions` positions: every complete record's, and
    /// the open record's rows so far (none when a record is one row).
    public func rows(atPositions positions: Int) throws -> Int {
        let complete = try SequenceArithmetic.product(
            [positions / positionsPerRecord, rowsPerRecord], "rows at \(positions) positions")
        let open = (positions % positionsPerRecord) * rowsPerRecord / positionsPerRecord
        return try SequenceArithmetic.sum([complete, open], "rows at \(positions) positions")
    }

    /// The most rows `count` positions can add, wherever they start.
    public func maximumRowsAdded(byPositions count: Int) throws -> Int {
        SequenceArithmetic.ceilDivide(
            try SequenceArithmetic.product([count, rowsPerRecord], "rows of \(count) positions"),
            positionsPerRecord)
    }

    /// The most records `count` positions can complete, wherever they start.
    public func maximumRecordsCompleted(byPositions count: Int) -> Int {
        SequenceArithmetic.ceilDivide(count, positionsPerRecord)
    }

    private enum CodingKeys: String, CodingKey {
        case positionsPerRecord, rowsPerRecord, components
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            positionsPerRecord: c.decode(Int.self, forKey: .positionsPerRecord),
            rowsPerRecord: c.decode(Int.self, forKey: .rowsPerRecord),
            components: c.decode([SequenceComponent].self, forKey: .components))
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(positionsPerRecord, forKey: .positionsPerRecord)
        try c.encode(rowsPerRecord, forKey: .rowsPerRecord)
        try c.encode(components, forKey: .components)
    }

    // MARK: The raw, group-major layout

    /// Records in the raw layout from each component's rows, row-major:
    /// `components[c]` holds `records * rowsPerRecord` rows of that component.
    public func interleave(_ components: [UnsafeRawBufferPointer], records: Int) throws
        -> [UInt8]
    {
        guard components.count == self.components.count, records >= 0 else {
            throw SequenceStateError.invalidOperation(
                "\(components.count) component buffers for \(self.components.count) components")
        }
        let total = try SequenceArithmetic.product([records, rawRecordBytes], "\(records) records")
        for (buffer, component) in zip(components, self.components) {
            let need = try SequenceArithmetic.product(
                [records, rowsPerRecord, component.rowBytes], "component \(component.name)")
            guard buffer.count == need else {
                throw SequenceStateError.invalidOperation(
                    "component \(component.name): \(buffer.count) B for \(records) records, "
                        + "expected \(need)")
            }
        }
        var output = [UInt8](repeating: 0, count: total)
        guard records > 0 else { return output }
        output.withUnsafeMutableBytes { out in
            var cursor = 0
            for r in 0..<records {
                for (buffer, component) in zip(components, self.components) {
                    let run = rowsPerRecord * component.rowBytes
                    out.baseAddress!.advanced(by: cursor).copyMemory(
                        from: buffer.baseAddress!.advanced(by: r * run), byteCount: run)
                    cursor += run
                }
            }
        }
        return output
    }

    /// Each component's rows, row-major, from records in the raw layout.
    public func deinterleave(_ bytes: UnsafeRawBufferPointer, records: Int) throws -> [[UInt8]] {
        let total = try SequenceArithmetic.product([records, rawRecordBytes], "\(records) records")
        guard records >= 0, bytes.count == total else {
            throw SequenceStateError.invalidOperation(
                "\(bytes.count) B are not \(records) records of \(rawRecordBytes) B")
        }
        var outputs = components.map {
            [UInt8](repeating: 0, count: records * rowsPerRecord * $0.rowBytes)
        }
        guard records > 0 else { return outputs }
        var cursor = 0
        for r in 0..<records {
            for c in components.indices {
                let run = rowsPerRecord * components[c].rowBytes
                outputs[c].withUnsafeMutableBytes { out in
                    out.baseAddress!.advanced(by: r * run).copyMemory(
                        from: bytes.baseAddress!.advanced(by: cursor), byteCount: run)
                }
                cursor += run
            }
        }
        return outputs
    }
}

// MARK: - Streams and stores

/// One stream: its name, record geometry, codec and policy.
public struct SequenceStreamDescriptor: Codable, Hashable, Sendable {
    /// For example `qsa.03.kv`; part of the stream's file names.
    public let name: String
    public let geometry: SequenceStreamGeometry
    public let codec: SequenceCodecIdentity
    public let policy: SequencePolicyIdentity

    public init(
        name: String, geometry: SequenceStreamGeometry, codec: SequenceCodecIdentity = .raw,
        policy: SequencePolicyIdentity = .keepAll
    ) throws {
        try SequenceNames.check(name, "stream name")
        self.name = name
        self.geometry = geometry
        self.codec = codec
        self.policy = policy
    }

    private enum CodingKeys: String, CodingKey { case name, geometry, codec, policy }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            name: c.decode(String.self, forKey: .name),
            geometry: c.decode(SequenceStreamGeometry.self, forKey: .geometry),
            codec: c.decode(SequenceCodecIdentity.self, forKey: .codec),
            policy: c.decode(SequencePolicyIdentity.self, forKey: .policy))
    }
}

/// Every stream of one sequence, and the binding it was computed under (the
/// model and artifact, as `DeepSeekV41SessionBinding` binds a V4.1 session).
public struct SequenceStoreConfiguration: Codable, Equatable, Sendable {
    public let binding: [String: String]
    public let streams: [SequenceStreamDescriptor]

    public init(binding: [String: String], streams: [SequenceStreamDescriptor]) throws {
        guard !streams.isEmpty, streams.count <= 1_024,
            Set(streams.map(\.name)).count == streams.count
        else {
            throw SequenceStateError.malformed(
                file: "configuration", detail: "a store needs 1 to 1,024 distinctly named streams")
        }
        for key in binding.keys { try SequenceNames.check(key, "binding field") }
        self.binding = binding
        self.streams = streams
    }

    private enum CodingKeys: String, CodingKey { case binding, streams }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            binding: c.decode([String: String].self, forKey: .binding),
            streams: c.decode([SequenceStreamDescriptor].self, forKey: .streams))
    }

    public func stream(_ name: String) throws -> SequenceStreamDescriptor {
        guard let stream = streams.first(where: { $0.name == name }) else {
            throw SequenceStateError.invalidOperation("the store has no stream \(name)")
        }
        return stream
    }

    /// The first field in which `other` differs from this configuration, named;
    /// nil when they are equal.
    public func firstDifference(from other: SequenceStoreConfiguration) -> SequenceStateError? {
        for key in Set(binding.keys).union(other.binding.keys).sorted()
        where binding[key] != other.binding[key] {
            return .bindingMismatch(
                field: key, stored: other.binding[key] ?? "absent",
                expected: binding[key] ?? "absent")
        }
        guard streams.map(\.name) == other.streams.map(\.name) else {
            return .configurationMismatch(
                stream: "*", field: "streams",
                detail: "are \(other.streams.map(\.name)), expected \(streams.map(\.name))")
        }
        for (mine, theirs) in zip(streams, other.streams) where mine != theirs {
            if mine.codec != theirs.codec {
                return .configurationMismatch(
                    stream: mine.name, field: "codec",
                    detail: "is \(theirs.codec), expected \(mine.codec)")
            }
            if mine.policy != theirs.policy {
                return .configurationMismatch(
                    stream: mine.name, field: "policy",
                    detail: "is \(theirs.policy), expected \(mine.policy)")
            }
            return .configurationMismatch(
                stream: mine.name, field: "geometry", detail: "differs")
        }
        return nil
    }
}

// MARK: - Selections

/// Records selected for a read: ascending, disjoint and coalesced ranges.
public struct SequenceRecordRanges: Equatable, Sendable {
    public let ranges: [Range<Int>]

    public static let empty = SequenceRecordRanges(normalized: [])

    /// Sorts, drops empty ranges and merges overlapping or adjacent ones.
    public init(_ ranges: [Range<Int>]) throws {
        guard ranges.allSatisfy({ $0.lowerBound >= 0 }) else {
            throw SequenceStateError.invalidOperation("a record range starts below 0")
        }
        var merged = [Range<Int>]()
        for range in ranges.filter({ !$0.isEmpty }).sorted(by: { $0.lowerBound < $1.lowerBound })
        {
            if let last = merged.last, range.lowerBound <= last.upperBound {
                merged[merged.count - 1] = last.lowerBound..<Swift.max(
                    last.upperBound, range.upperBound)
            } else {
                merged.append(range)
            }
        }
        self.init(normalized: merged)
    }

    /// From record indices, in any order; repeats are read once.
    public init(records: [Int]) throws {
        try self.init(records.map { $0..<($0 + 1) })
    }

    private init(normalized: [Range<Int>]) { ranges = normalized }

    /// Records `0 ..< count`.
    public static func all(_ count: Int) -> SequenceRecordRanges {
        count <= 0 ? .empty : SequenceRecordRanges(normalized: [0..<count])
    }

    public var recordCount: Int { ranges.reduce(0) { $0 + $1.count } }
    /// One past the last record selected; 0 when empty.
    public var end: Int { ranges.last?.upperBound ?? 0 }
    public var isEmpty: Bool { ranges.isEmpty }

    /// Whether every record selected here is selected in `other`.
    public func isSubset(of other: SequenceRecordRanges) -> Bool {
        ranges.allSatisfy { range in
            other.ranges.contains { $0.lowerBound <= range.lowerBound
                && range.upperBound <= $0.upperBound }
        }
    }

    /// Every record, ascending.
    public var records: [Int] { ranges.flatMap { Array($0) } }
}

// MARK: - Placement: what a store states to the memory plan

/// Where a stream's bytes are.
public enum SequencePlacementKind: String, Codable, Sendable {
    /// In memory, as the operators hold them today. The reference.
    case resident
    /// Committed records in files, read back with bounded `pread`s.
    case paged
    /// The most recent positions resident, older ones paged.
    case tiered
}

/// The question a memory plan asks a store (design section 6.1).
public struct SequenceStateTermsRequest: Equatable, Sendable {
    /// Positions the sequence holds at its longest.
    public let positions: Int
    /// The most positions one pass appends.
    public let passPositions: Int
    /// The most records of each stream one decode token reads; nil when a
    /// token reads every record (a dense regime).
    public let selectedRecordsPerToken: Int?

    public init(positions: Int, passPositions: Int, selectedRecordsPerToken: Int? = nil) throws {
        guard positions >= 0, passPositions >= 0, (selectedRecordsPerToken ?? 0) >= 0 else {
            throw SequenceStateError.invalidOperation(
                "terms asked for \(positions) positions, \(passPositions) a pass and "
                    + "\(selectedRecordsPerToken.map(String.init) ?? "every") record a token")
        }
        self.positions = positions
        self.passPositions = passPositions
        self.selectedRecordsPerToken = selectedRecordsPerToken
    }
}

/// What a store costs, as named terms a plan adds (ADR 0027, decision 5).
public struct SequenceStateTerms: Codable, Equatable, Sendable {
    public let placement: SequencePlacementKind
    /// Bytes held in memory between passes.
    public let residentBytes: UInt64
    /// Bytes on storage, every file of the store but the manifest.
    public let storedBytes: UInt64
    /// Bytes one decode token reads from storage, at worst.
    public let readBytesPerToken: UInt64
    /// Reads one decode token issues, at worst.
    public let readsPerToken: UInt64
    /// Bytes written to storage when one more position is committed, at
    /// worst, besides the manifest.
    public let writeBytesPerCommittedPosition: UInt64
    /// Bytes held beyond `residentBytes` inside one pass, at worst: an
    /// append's staging and a read's staging and result.
    public let transientBytes: UInt64

    public init(
        placement: SequencePlacementKind, residentBytes: UInt64, storedBytes: UInt64,
        readBytesPerToken: UInt64, readsPerToken: UInt64, writeBytesPerCommittedPosition: UInt64,
        transientBytes: UInt64
    ) {
        self.placement = placement
        self.residentBytes = residentBytes
        self.storedBytes = storedBytes
        self.readBytesPerToken = readBytesPerToken
        self.readsPerToken = readsPerToken
        self.writeBytesPerCommittedPosition = writeBytesPerCommittedPosition
        self.transientBytes = transientBytes
    }
}

// MARK: - Codec layer

/// A codec over bytes: from records in the raw, group-major layout of a
/// stream's geometry to stored records and back. Codecs that compute on the
/// GPU, and the step from `MLXArray`s to the raw layout, live in
/// `ModelAdapters` (`SequenceArrayCodec`).
public protocol SequenceByteCodec: Sendable {
    var identity: SequenceCodecIdentity { get }
    /// Declared, and tested: a lossless codec decodes bit for bit.
    var isLossless: Bool { get }
    /// Bytes of one encoded record. Every codec of this version is fixed-size.
    func encodedRecordBytes(_ geometry: SequenceStreamGeometry) throws -> Int
    func encode(_ values: UnsafeRawBufferPointer, records: Int, geometry: SequenceStreamGeometry)
        throws -> [UInt8]
    func decode(_ bytes: UnsafeRawBufferPointer, records: Int, geometry: SequenceStreamGeometry)
        throws -> [UInt8]
}

/// `raw` version 1: a record's stored bytes are its raw layout, unchanged.
public struct RawSequenceByteCodec: SequenceByteCodec {
    public init() {}

    public var identity: SequenceCodecIdentity { .raw }
    public var isLossless: Bool { true }

    public func encodedRecordBytes(_ geometry: SequenceStreamGeometry) throws -> Int {
        geometry.rawRecordBytes
    }

    public func encode(
        _ values: UnsafeRawBufferPointer, records: Int, geometry: SequenceStreamGeometry
    ) throws -> [UInt8] {
        try check(values.count, records: records, geometry: geometry)
        return Array(values)
    }

    public func decode(
        _ bytes: UnsafeRawBufferPointer, records: Int, geometry: SequenceStreamGeometry
    ) throws -> [UInt8] {
        try check(bytes.count, records: records, geometry: geometry)
        return Array(bytes)
    }

    private func check(_ count: Int, records: Int, geometry: SequenceStreamGeometry) throws {
        let need = try SequenceArithmetic.product(
            [records, geometry.rawRecordBytes], "\(records) raw records")
        guard records >= 0, count == need else {
            throw SequenceStateError.invalidOperation(
                "raw codec: \(count) B are not \(records) records of \(geometry.rawRecordBytes) B")
        }
    }
}

// MARK: - Policy layer

/// What is kept and which candidates a reader sees. Deterministic: the same
/// held records give the same candidates. Dropping and merging actions arrive
/// with the first policy that takes them (`window`, design stage 5).
public protocol SequencePolicy: Sendable {
    var identity: SequencePolicyIdentity { get }
    /// Declared, and tested: every record kept unchanged.
    var keepsEverything: Bool { get }
    /// The records a reader may select from when `heldRecords` are held.
    func candidates(heldRecords: Int) -> SequenceRecordRanges
}

/// `keep-all` version 1: every record is kept and every record is a candidate.
public struct KeepAllSequencePolicy: SequencePolicy {
    public init() {}
    public var identity: SequencePolicyIdentity { .keepAll }
    public var keepsEverything: Bool { true }
    public func candidates(heldRecords: Int) -> SequenceRecordRanges { .all(heldRecords) }
}

// MARK: - Verification: what this build knows, refused by name otherwise

/// A codec this build can store and read.
public struct SequenceCodecDefinition: Sendable {
    public let id: String
    public let version: Int
    public let isLossless: Bool
    /// Bytes of one encoded record of `stream`; throws for parameters the codec
    /// does not take.
    public let encodedRecordBytes: @Sendable (SequenceStreamDescriptor) throws -> Int

    public init(
        id: String, version: Int, isLossless: Bool,
        encodedRecordBytes: @escaping @Sendable (SequenceStreamDescriptor) throws -> Int
    ) {
        self.id = id
        self.version = version
        self.isLossless = isLossless
        self.encodedRecordBytes = encodedRecordBytes
    }
}

/// A policy this build can apply.
public struct SequencePolicyDefinition: Sendable {
    public let id: String
    public let version: Int
    /// The policy of `stream`; throws for parameters it does not take.
    public let make: @Sendable (SequenceStreamDescriptor) throws -> any SequencePolicy

    public init(
        id: String, version: Int,
        make: @escaping @Sendable (SequenceStreamDescriptor) throws -> any SequencePolicy
    ) {
        self.id = id
        self.version = version
        self.make = make
    }
}

/// The codecs and policies a build knows, by identifier and version. A file,
/// manifest or configuration naming anything else is refused by name; a
/// version a build retired is not listed, so it is refused the same way and
/// never reinterpreted.
public struct SequenceStateRegistry: Sendable {
    public let codecs: [SequenceCodecDefinition]
    public let policies: [SequencePolicyDefinition]

    public init(codecs: [SequenceCodecDefinition], policies: [SequencePolicyDefinition]) {
        self.codecs = codecs
        self.policies = policies
    }

    /// `raw` v1 and `keep-all` v1, the reference configuration's.
    public static let standard = SequenceStateRegistry(
        codecs: [
            SequenceCodecDefinition(id: "raw", version: 1, isLossless: true) { stream in
                try requireNoParameters(stream.codec.parameters, stream, "codec", "raw")
                return stream.geometry.rawRecordBytes
            }
        ],
        policies: [
            SequencePolicyDefinition(id: "keep-all", version: 1) { stream in
                try requireNoParameters(stream.policy.parameters, stream, "policy", "keep-all")
                return KeepAllSequencePolicy()
            }
        ])

    public func codec(for stream: SequenceStreamDescriptor) throws -> SequenceCodecDefinition {
        guard
            let definition = codecs.first(where: {
                $0.id == stream.codec.id && $0.version == stream.codec.version
            })
        else {
            throw SequenceStateError.unknownCodec(
                stream: stream.name, id: stream.codec.id, version: stream.codec.version)
        }
        return definition
    }

    public func encodedRecordBytes(_ stream: SequenceStreamDescriptor) throws -> Int {
        let bytes = try codec(for: stream).encodedRecordBytes(stream)
        guard bytes > 0, bytes <= SequenceStreamGeometry.maximumRecordBytes else {
            throw SequenceStateError.malformed(
                file: "configuration",
                detail: "stream \(stream.name): codec \(stream.codec) gives \(bytes) B a record")
        }
        return bytes
    }

    public func policy(for stream: SequenceStreamDescriptor) throws -> any SequencePolicy {
        guard
            let definition = policies.first(where: {
                $0.id == stream.policy.id && $0.version == stream.policy.version
            })
        else {
            throw SequenceStateError.unknownPolicy(
                stream: stream.name, id: stream.policy.id, version: stream.policy.version)
        }
        return try definition.make(stream)
    }

    /// Refuses, by name, any stream whose codec or policy this build lacks.
    public func check(_ configuration: SequenceStoreConfiguration) throws {
        for stream in configuration.streams {
            _ = try encodedRecordBytes(stream)
            _ = try policy(for: stream)
        }
    }

    static func requireNoParameters(
        _ parameters: [String: String], _ stream: SequenceStreamDescriptor, _ layer: String,
        _ id: String
    ) throws {
        guard parameters.isEmpty else {
            throw SequenceStateError.unsupportedParameters(
                stream: stream.name, layer: layer, id: id,
                detail: "takes no parameters; given \(parameters.keys.sorted())")
        }
    }
}

// MARK: - Lifecycle

/// One sequence's per-position state behind the contract: append, read
/// selected, commit, truncate, snapshot and restore, and the terms a memory
/// plan prices it at.
///
/// `Values` is what a placement takes and returns: `[MLXArray]`, one per
/// component, for the resident placement; encoded record bytes for the paged
/// file layer. Placement never changes content: for one codec and policy,
/// every placement returns the same values for the same reads.
public protocol SequenceStateStore {
    associatedtype Values
    associatedtype Snapshot

    var configuration: SequenceStoreConfiguration { get }
    var placement: SequencePlacementKind { get }
    /// Positions appended, committed or not.
    var positions: Int { get }
    /// Positions a crash or a rollback past the last commit cannot lose.
    var committedPositions: Int { get }

    /// Append `count` positions. `values[stream]` holds what they add to each
    /// stream; a stream they add nothing to may be absent.
    mutating func append(positions count: Int, values: [String: Values]) throws
    /// The selected records of `stream`, ascending.
    func read(_ stream: String, records: SequenceRecordRanges) throws -> Values
    /// Make every appended position committed.
    mutating func commit() throws
    /// Return to the state at `position`, which is at most ``positions``.
    mutating func truncate(to position: Int) throws
    func snapshot() throws -> Snapshot
    /// Return to `snapshot`, refusing by name one of another configuration.
    mutating func restore(_ snapshot: Snapshot) throws
    func terms(_ request: SequenceStateTermsRequest) throws -> SequenceStateTerms
}

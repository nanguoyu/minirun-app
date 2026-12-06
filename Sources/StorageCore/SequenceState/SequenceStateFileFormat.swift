import Foundation

/// The stored files of a sequence-state store, format version 1.
///
/// A store is one directory:
///
/// ```text
/// manifest.json        the commit point, replaced atomically
/// <stream>.records     16 KiB header, then records in blocks
/// <stream>.digests     64 B header, then 64 B for every complete block
/// ```
///
/// ## `<stream>.records`
///
/// ```text
///      0  char[8]  magic "MRSEQ\n\0\0"
///      8  uint32   formatVersion = 1
///     12  uint32   headerBytes   = 16384
///     16  uint64   jsonBytes
///     24  JSON     ``SequenceStreamFileHeader``, sorted keys, unescaped slashes
///         zero to byte 16384
///  16384  block 0, block 1, ...  each `blockStride` bytes apart
/// ```
///
/// A block is `recordsPerBlock` records of `recordBytes`, in record order, and
/// then zero padding to `blockStride` (`blockBytes` rounded up to
/// `blockAlignment`). Record `r` is at `16384 + (r / recordsPerBlock) *
/// blockStride + (r % recordsPerBlock) * recordBytes`. Every record holds one
/// record of the stream's geometry as its codec encoded it; for `raw` that is
/// the group-major raw layout of ``SequenceStreamGeometry``. The file ends at
/// the last committed record, with no padding after it.
///
/// ## `<stream>.digests`
///
/// ```text
///      0  char[8]  magic "MRSEQDG\n"
///      8  uint32   formatVersion = 1
///     12  uint32   entryBytes    = 64
///     16  byte[32] SHA-256 of the records file's 16384-byte header
///     48  zero to byte 64
///     64  entry b: d_b = SHA-256(block b's records), then
///                  H_b = SHA-256(H_{b-1} || d_b), H_{-1} = 32 zero bytes
/// ```
///
/// Only complete blocks have an entry, so an entry is written once and never
/// rewritten. The digest of a partial last block, and the chain value after
/// the last complete one, are in the manifest.
///
/// ## `manifest.json`
///
/// ``SequenceStateManifest``: the committed length, and for every stream its
/// record count, its header's SHA-256, the chain value and the partial block's
/// digest. A commit writes records and digest entries, issues
/// `F_BARRIERFSYNC` on both files, then writes the manifest to
/// `manifest.json.new`, issues a barrier on it and renames it over
/// `manifest.json`. On open the manifest is the truth: bytes past its length in
/// either file are cut off, so a torn commit loses only the batch in flight.
///
/// Every reader refuses, by name, a magic, format version, codec or policy it
/// does not know, a header or manifest that is not this build's canonical
/// encoding of itself, and any size or offset whose arithmetic overflows.
public enum SequenceStateFileFormat {
    public static let magic: [UInt8] = Array("MRSEQ\n".utf8) + [0, 0]
    public static let digestsMagic: [UInt8] = Array("MRSEQDG\n".utf8)
    public static let formatVersion: UInt32 = 1
    public static let headerBytes = 16_384
    public static let headerFieldBytes = 24
    public static let digestsHeaderBytes = 64
    public static let digestEntryBytes = 64
    public static let digestAlgorithm = "sha256"
    public static let recordsFormat = "minirun.sequence-state.records"
    public static let manifestFormat = "minirun.sequence-state.manifest"
    public static let manifestName = "manifest.json"
    static let manifestTemporaryName = "manifest.json.new"

    public static func recordsFileName(_ stream: String) -> String { stream + ".records" }
    public static func digestsFileName(_ stream: String) -> String { stream + ".digests" }

    /// H_{-1}: the chain value before any block.
    public static let emptyChain = [UInt8](repeating: 0, count: 32)

    /// H_b from H_{b-1} and d_b.
    public static func chain(_ previous: [UInt8], _ digest: [UInt8]) -> [UInt8] {
        [UInt8](SHA256.hash(previous + digest))
    }

    public static func digest(_ bytes: UnsafeRawBufferPointer) -> [UInt8] {
        [UInt8](SHA256.hash(bytes))
    }

    public static func digest(_ bytes: [UInt8]) -> [UInt8] {
        [UInt8](SHA256.hash(bytes))
    }

    public static func hex(_ bytes: [UInt8]) -> String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    static func bytes(hex: String, file: String, field: String) throws -> [UInt8] {
        let scalars = Array(hex.utf8)
        func value(_ c: UInt8) -> UInt8? {
            switch c {
            case UInt8(ascii: "0")...UInt8(ascii: "9"): return c - UInt8(ascii: "0")
            case UInt8(ascii: "a")...UInt8(ascii: "f"): return c - UInt8(ascii: "a") + 10
            default: return nil
            }
        }
        guard scalars.count == 64 else {
            throw SequenceStateError.malformed(
                file: file, detail: "\(field) is not 64 lower-case hex digits")
        }
        var result = [UInt8]()
        result.reserveCapacity(32)
        for i in stride(from: 0, to: 64, by: 2) {
            guard let high = value(scalars[i]), let low = value(scalars[i + 1]) else {
                throw SequenceStateError.malformed(
                    file: file, detail: "\(field) is not 64 lower-case hex digits")
            }
            result.append(high << 4 | low)
        }
        return result
    }

    static func canonicalJSON<T: Encodable>(_ value: T) throws -> [UInt8] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return [UInt8](try encoder.encode(value))
    }

    /// Decode `json` as `T` and refuse it unless it is exactly this build's
    /// encoding of what it decodes to: an unknown field, a duplicate key or a
    /// different writer's spacing is a disagreement, not padding.
    static func decodeCanonical<T: Codable>(_ type: T.Type, _ json: [UInt8], file: String) throws
        -> T
    {
        let value: T
        do {
            value = try JSONDecoder().decode(T.self, from: Data(json))
        } catch let error as SequenceStateError {
            throw error
        } catch {
            throw SequenceStateError.malformed(file: file, detail: "JSON does not decode: \(error)")
        }
        guard try canonicalJSON(value) == json else {
            throw SequenceStateError.malformed(
                file: file, detail: "JSON is not this build's canonical encoding of its fields")
        }
        return value
    }
}

// MARK: - Block layout

/// Where a paged stream's records and blocks are in its files.
public struct SequenceStreamFileLayout: Codable, Hashable, Sendable {
    /// One encoded record.
    public let recordBytes: Int
    /// Records a digest covers.
    public let recordsPerBlock: Int
    /// A power of two from 1 to 16,384; blocks start at multiples of it.
    public let blockAlignment: Int
    /// Derived: `recordsPerBlock * recordBytes`.
    public let blockBytes: Int
    /// Derived: `blockBytes` rounded up to `blockAlignment`.
    public let blockStride: Int

    /// The largest block stride accepted, 64 MiB.
    public static let maximumBlockStride = 64 << 20

    public init(recordBytes: Int, recordsPerBlock: Int, blockAlignment: Int) throws {
        func refuse(_ detail: String) -> SequenceStateError {
            .malformed(file: "layout", detail: detail)
        }
        guard recordBytes > 0, recordBytes <= SequenceStreamGeometry.maximumRecordBytes else {
            throw refuse("a record of \(recordBytes) B is outside 1 B to 64 MiB")
        }
        guard (1...65_536).contains(recordsPerBlock) else {
            throw refuse("\(recordsPerBlock) records a block is outside 1 to 65,536")
        }
        guard blockAlignment > 0, blockAlignment <= SequenceStateFileFormat.headerBytes,
            blockAlignment & (blockAlignment - 1) == 0
        else {
            throw refuse("block alignment \(blockAlignment) is not a power of two up to 16,384")
        }
        self.recordBytes = recordBytes
        self.recordsPerBlock = recordsPerBlock
        self.blockAlignment = blockAlignment
        blockBytes = try SequenceArithmetic.product([recordsPerBlock, recordBytes], "a block")
        blockStride = try SequenceArithmetic.roundUp(blockBytes, blockAlignment, "a block stride")
        guard blockStride <= Self.maximumBlockStride else {
            throw refuse("a block stride of \(blockStride) B is larger than 64 MiB")
        }
    }

    private enum CodingKeys: String, CodingKey { case recordBytes, recordsPerBlock, blockAlignment }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            recordBytes: c.decode(Int.self, forKey: .recordBytes),
            recordsPerBlock: c.decode(Int.self, forKey: .recordsPerBlock),
            blockAlignment: c.decode(Int.self, forKey: .blockAlignment))
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(recordBytes, forKey: .recordBytes)
        try c.encode(recordsPerBlock, forKey: .recordsPerBlock)
        try c.encode(blockAlignment, forKey: .blockAlignment)
    }

    /// Complete blocks among `records` records.
    public func completeBlocks(_ records: Int) -> Int { records / recordsPerBlock }

    /// Blocks `records` records touch, the partial one included.
    public func blocks(_ records: Int) -> Int {
        SequenceArithmetic.ceilDivide(records, recordsPerBlock)
    }

    public func blockOffset(_ block: Int) throws -> Int {
        try SequenceArithmetic.sum(
            [
                SequenceStateFileFormat.headerBytes,
                SequenceArithmetic.product([block, blockStride], "block \(block)'s offset"),
            ], "block \(block)'s offset")
    }

    public func recordOffset(_ record: Int) throws -> Int {
        try SequenceArithmetic.sum(
            [
                blockOffset(record / recordsPerBlock),
                (record % recordsPerBlock) * recordBytes,
            ], "record \(record)'s offset")
    }

    /// The records file's length with `records` committed: it ends at the
    /// last committed record, with no padding after it.
    public func recordsFileBytes(records: Int) throws -> Int {
        guard records > 0 else { return SequenceStateFileFormat.headerBytes }
        return try SequenceArithmetic.sum(
            [recordOffset(records - 1), recordBytes], "\(records) records")
    }

    /// The digests file's length with `records` committed.
    public func digestsFileBytes(records: Int) throws -> Int {
        try digestEntryOffset(completeBlocks(records))
    }

    public func digestEntryOffset(_ block: Int) throws -> Int {
        try SequenceArithmetic.sum(
            [
                SequenceStateFileFormat.digestsHeaderBytes,
                SequenceArithmetic.product(
                    [block, SequenceStateFileFormat.digestEntryBytes], "digest entry \(block)"),
            ], "digest entry \(block)")
    }
}

// MARK: - Records file header

/// The JSON part of a records file's header.
public struct SequenceStreamFileHeader: Codable, Equatable, Sendable {
    public let format: String
    public let formatVersion: Int
    public let stream: SequenceStreamDescriptor
    public let binding: [String: String]
    /// The codec's declaration, as the registry states it.
    public let isLossless: Bool
    public let layout: SequenceStreamFileLayout
    public let digestAlgorithm: String

    public init(
        stream: SequenceStreamDescriptor, binding: [String: String], isLossless: Bool,
        layout: SequenceStreamFileLayout
    ) {
        format = SequenceStateFileFormat.recordsFormat
        formatVersion = Int(SequenceStateFileFormat.formatVersion)
        self.stream = stream
        self.binding = binding
        self.isLossless = isLossless
        self.layout = layout
        digestAlgorithm = SequenceStateFileFormat.digestAlgorithm
    }
}

extension SequenceStateFileFormat {
    /// The 16,384 bytes of a records file's header.
    public static func encodeHeader(_ header: SequenceStreamFileHeader) throws -> [UInt8] {
        let json = try canonicalJSON(header)
        guard json.count <= headerBytes - headerFieldBytes else {
            throw SequenceStateError.malformed(
                file: recordsFileName(header.stream.name),
                detail: "a \(json.count)-byte header does not fit in \(headerBytes) bytes")
        }
        var bytes = [UInt8](repeating: 0, count: headerBytes)
        bytes.replaceSubrange(0..<8, with: magic)
        put(formatVersion, at: 8, in: &bytes)
        put(UInt32(headerBytes), at: 12, in: &bytes)
        put(UInt64(json.count), at: 16, in: &bytes)
        bytes.replaceSubrange(headerFieldBytes..<(headerFieldBytes + json.count), with: json)
        return bytes
    }

    /// Read a records file's header, refusing by name whatever this build does
    /// not know and whatever contradicts itself.
    public static func decodeHeader(
        _ bytes: [UInt8], file: String, registry: SequenceStateRegistry
    ) throws -> SequenceStreamFileHeader {
        guard bytes.count >= headerBytes else {
            throw SequenceStateError.shortFile(
                file: file, expectedBytes: UInt64(headerBytes), actualBytes: UInt64(bytes.count))
        }
        guard Array(bytes[0..<8]) == magic else {
            throw SequenceStateError.malformed(file: file, detail: "magic is not MRSEQ")
        }
        let version = UInt64(get(UInt32.self, at: 8, in: bytes))
        guard version == UInt64(formatVersion) else {
            throw SequenceStateError.unknownFormatVersion(
                file: file, found: version, known: UInt64(formatVersion))
        }
        let declared = get(UInt32.self, at: 12, in: bytes)
        guard declared == UInt32(headerBytes) else {
            throw SequenceStateError.malformed(
                file: file, detail: "headerBytes \(declared) is not \(headerBytes)")
        }
        let jsonBytes = get(UInt64.self, at: 16, in: bytes)
        guard jsonBytes > 0, jsonBytes <= UInt64(headerBytes - headerFieldBytes) else {
            throw SequenceStateError.malformed(
                file: file,
                detail: "a \(jsonBytes)-byte JSON header does not fit in \(headerBytes) bytes")
        }
        let end = headerFieldBytes + Int(jsonBytes)
        guard bytes[end..<headerBytes].allSatisfy({ $0 == 0 }) else {
            throw SequenceStateError.malformed(file: file, detail: "reserved header bytes are not zero")
        }
        let header = try decodeCanonical(
            SequenceStreamFileHeader.self, Array(bytes[headerFieldBytes..<end]), file: file)
        guard header.format == recordsFormat else {
            throw SequenceStateError.malformed(
                file: file, detail: "format '\(header.format)' is not \(recordsFormat)")
        }
        guard header.formatVersion == Int(formatVersion) else {
            throw SequenceStateError.unknownFormatVersion(
                file: file, found: UInt64(max(header.formatVersion, 0)),
                known: UInt64(formatVersion))
        }
        guard header.digestAlgorithm == digestAlgorithm else {
            throw SequenceStateError.malformed(
                file: file,
                detail: "digest algorithm '\(header.digestAlgorithm)' is not known to this build")
        }
        guard recordsFileName(header.stream.name) == (file as NSString).lastPathComponent else {
            throw SequenceStateError.malformed(
                file: file, detail: "holds stream \(header.stream.name)")
        }
        let definition = try registry.codec(for: header.stream)
        let recordBytes = try registry.encodedRecordBytes(header.stream)
        _ = try registry.policy(for: header.stream)
        guard header.layout.recordBytes == recordBytes,
            header.isLossless == definition.isLossless
        else {
            throw SequenceStateError.malformed(
                file: file,
                detail: "states \(header.layout.recordBytes) B a record, lossless "
                    + "\(header.isLossless); codec \(header.stream.codec) gives \(recordBytes) B, "
                    + "lossless \(definition.isLossless)")
        }
        return header
    }

    /// The 64 bytes of a digests file's header, bound to its records file's
    /// header.
    public static func encodeDigestsHeader(recordsHeader: [UInt8]) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: digestsHeaderBytes)
        bytes.replaceSubrange(0..<8, with: digestsMagic)
        put(formatVersion, at: 8, in: &bytes)
        put(UInt32(digestEntryBytes), at: 12, in: &bytes)
        bytes.replaceSubrange(16..<48, with: digest(recordsHeader))
        return bytes
    }

    public static func checkDigestsHeader(_ bytes: [UInt8], file: String, recordsHeader: [UInt8])
        throws
    {
        guard bytes.count >= digestsHeaderBytes else {
            throw SequenceStateError.shortFile(
                file: file, expectedBytes: UInt64(digestsHeaderBytes),
                actualBytes: UInt64(bytes.count))
        }
        guard Array(bytes[0..<8]) == digestsMagic else {
            throw SequenceStateError.malformed(file: file, detail: "magic is not MRSEQDG")
        }
        let version = UInt64(get(UInt32.self, at: 8, in: bytes))
        guard version == UInt64(formatVersion) else {
            throw SequenceStateError.unknownFormatVersion(
                file: file, found: version, known: UInt64(formatVersion))
        }
        guard Array(bytes[0..<digestsHeaderBytes]) == encodeDigestsHeader(recordsHeader: recordsHeader)
        else {
            throw SequenceStateError.malformed(
                file: file, detail: "header does not name its records file's header")
        }
    }

    static func put<T: FixedWidthInteger>(_ value: T, at offset: Int, in bytes: inout [UInt8]) {
        withUnsafeBytes(of: value.littleEndian) { source in
            bytes.replaceSubrange(offset..<(offset + source.count), with: source)
        }
    }

    static func get<T: FixedWidthInteger>(_ type: T.Type, at offset: Int, in bytes: [UInt8]) -> T {
        bytes.withUnsafeBytes {
            T(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: T.self))
        }
    }
}

// MARK: - Manifest

/// The commit point of a store: what is committed, and the digests that prove
/// the files hold it.
public struct SequenceStateManifest: Codable, Equatable, Sendable {
    public struct Stream: Codable, Equatable, Sendable {
        public let name: String
        /// Committed records: `committedPositions / positionsPerRecord`.
        public let records: Int
        /// SHA-256 of the stream's 16,384-byte records header.
        public let headerSHA256: String
        /// H after the last complete block; 64 zeros when there is none.
        public let chainSHA256: String
        /// SHA-256 of the partial last block's committed records; nil when
        /// every committed block is complete.
        public let tailSHA256: String?
    }

    public let format: String
    public let formatVersion: Int
    /// Bumped by every commit and truncation.
    public let generation: Int
    public let committedPositions: Int
    public let binding: [String: String]
    public let streams: [Stream]

    init(generation: Int, committedPositions: Int, binding: [String: String], streams: [Stream]) {
        format = SequenceStateFileFormat.manifestFormat
        formatVersion = Int(SequenceStateFileFormat.formatVersion)
        self.generation = generation
        self.committedPositions = committedPositions
        self.binding = binding
        self.streams = streams
    }

    public func stream(_ name: String) -> Stream? { streams.first { $0.name == name } }

    static func decode(_ bytes: [UInt8], file: String) throws -> SequenceStateManifest {
        let manifest = try SequenceStateFileFormat.decodeCanonical(
            SequenceStateManifest.self, bytes, file: file)
        guard manifest.format == SequenceStateFileFormat.manifestFormat else {
            throw SequenceStateError.malformed(
                file: file, detail: "format '\(manifest.format)' is not "
                    + SequenceStateFileFormat.manifestFormat)
        }
        guard manifest.formatVersion == Int(SequenceStateFileFormat.formatVersion) else {
            throw SequenceStateError.unknownFormatVersion(
                file: file, found: UInt64(max(manifest.formatVersion, 0)),
                known: UInt64(SequenceStateFileFormat.formatVersion))
        }
        guard manifest.generation >= 0, manifest.committedPositions >= 0,
            !manifest.streams.isEmpty,
            Set(manifest.streams.map(\.name)).count == manifest.streams.count
        else {
            throw SequenceStateError.malformed(
                file: file,
                detail: "generation, committed positions or stream names are not valid")
        }
        for stream in manifest.streams {
            try SequenceNames.check(stream.name, "stream name", file: file)
            guard stream.records >= 0 else {
                throw SequenceStateError.malformed(
                    file: file, detail: "stream \(stream.name) has \(stream.records) records")
            }
            _ = try SequenceStateFileFormat.bytes(
                hex: stream.headerSHA256, file: file, field: "\(stream.name).headerSHA256")
            _ = try SequenceStateFileFormat.bytes(
                hex: stream.chainSHA256, file: file, field: "\(stream.name).chainSHA256")
            if let tail = stream.tailSHA256 {
                _ = try SequenceStateFileFormat.bytes(
                    hex: tail, file: file, field: "\(stream.name).tailSHA256")
            }
        }
        return manifest
    }
}

import Darwin
import Foundation
import XCTest

@testable import StorageCore

/// The sequence-state contract's file layer (ADR 0027, design sections 8 to
/// 10): the header and manifest, refusal by name, append and commit, bounded
/// reads, truncation, snapshot and restore, a crash between the data and the
/// manifest, and corruption found by digest.
final class SequenceStateFileStoreTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "sequence-state-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: - Fixtures

    /// A QSA-shaped pair of streams at a small width: keys and values of one
    /// group of four positions in a record, and one group key a group.
    private func smallConfiguration(
        binding: [String: String] = ["model": "fixture", "artifact": "a"]
    ) throws -> SequenceStoreConfiguration {
        try SequenceStoreConfiguration(
            binding: binding,
            streams: [
                SequenceStreamDescriptor(
                    name: "qsa.03.kv",
                    geometry: SequenceStreamGeometry(
                        positionsPerRecord: 4, rowsPerRecord: 4,
                        components: [
                            SequenceComponent(name: "keys", dtype: "bfloat16", rowShape: [2, 4]),
                            SequenceComponent(name: "values", dtype: "bfloat16", rowShape: [2, 4]),
                        ])),
                SequenceStreamDescriptor(
                    name: "qsa.03.group-key",
                    geometry: SequenceStreamGeometry(
                        positionsPerRecord: 4, rowsPerRecord: 1,
                        components: [
                            SequenceComponent(name: "key", dtype: "bfloat16", rowShape: [8])
                        ])),
            ])
    }

    /// The released QSA layer's keys and values: 8,192 B a group.
    private func qwen4KeyValueConfiguration() throws -> SequenceStoreConfiguration {
        try SequenceStoreConfiguration(
            binding: ["model": "qwen4-fixture"],
            streams: [
                SequenceStreamDescriptor(
                    name: "qsa.00.kv",
                    geometry: SequenceStreamGeometry(
                        positionsPerRecord: 4, rowsPerRecord: 4,
                        components: [
                            SequenceComponent(name: "keys", dtype: "bfloat16", rowShape: [2, 256]),
                            SequenceComponent(
                                name: "values", dtype: "bfloat16", rowShape: [2, 256]),
                        ]))
            ])
    }

    /// Record `record` of `stream` under `seed`: a pure function, so any read
    /// can be checked against it.
    private func record(_ stream: String, _ record: Int, bytes: Int, seed: UInt64 = 1) -> [UInt8] {
        let base = SplitMix64.derive(seed: seed, label: UInt64(stream.utf8.reduce(0) { $0 &* 31 &+ UInt64($1) }))
        var generator = SplitMix64(seed: SplitMix64.value(seed: base, index: UInt64(record)))
        let words = (0..<((bytes + 7) / 8)).map { _ in generator.next().littleEndian }
        return Array(words.withUnsafeBytes { $0.prefix(bytes) })
    }

    private func records(_ stream: String, _ range: Range<Int>, bytes: Int, seed: UInt64 = 1)
        -> [UInt8]
    {
        range.flatMap { record(stream, $0, bytes: bytes, seed: seed) }
    }

    /// Append positions `from ..< to` with every stream's records under `seed`.
    private func append(
        _ store: SequenceStateFileStore, to end: Int, seed: UInt64 = 1
    ) throws {
        var values = [String: [UInt8]]()
        for stream in store.configuration.streams {
            let g = stream.geometry
            let first = g.completeRecords(atPositions: store.positions)
            let last = g.completeRecords(atPositions: end)
            values[stream.name] = records(
                stream.name, first..<last, bytes: g.rawRecordBytes, seed: seed)
        }
        try store.append(positions: end - store.positions, values: values)
    }

    private func path(_ name: String, in directory: URL? = nil) -> String {
        (directory ?? root).appendingPathComponent(name).path
    }

    private func size(_ name: String, in directory: URL? = nil) throws -> Int {
        let attributes = try FileManager.default.attributesOfItem(atPath: path(name, in: directory))
        return (attributes[.size] as! NSNumber).intValue
    }

    private func patch(_ name: String, at offset: Int, xor mask: UInt8) throws {
        let fd = open(path(name), O_RDWR)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { close(fd) }
        var byte: UInt8 = 0
        XCTAssertEqual(pread(fd, &byte, 1, off_t(offset)), 1)
        byte ^= mask
        XCTAssertEqual(pwrite(fd, &byte, 1, off_t(offset)), 1)
    }

    private func assertThrows(
        _ expected: SequenceStateError, file: StaticString = #filePath, line: UInt = #line,
        _ body: () throws -> Void
    ) {
        XCTAssertThrowsError(try body(), file: file, line: line) { error in
            XCTAssertEqual(error as? SequenceStateError, expected, "\(error)", file: file, line: line)
        }
    }

    // MARK: - Geometry, ranges, codec

    func testGeometryCountsRowsAndRecordsPerPosition() throws {
        let configuration = try smallConfiguration()
        let kv = configuration.streams[0].geometry
        let groupKey = configuration.streams[1].geometry
        XCTAssertEqual(kv.rawRecordBytes, 4 * (16 + 16))
        XCTAssertEqual(groupKey.rawRecordBytes, 16)
        XCTAssertEqual(try (0...9).map { try kv.rows(atPositions: $0) }, Array(0...9))
        XCTAssertEqual(
            try (0...9).map { try groupKey.rows(atPositions: $0) }, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
        XCTAssertEqual(try kv.maximumRowsAdded(byPositions: 5), 5)
        XCTAssertEqual(try groupKey.maximumRowsAdded(byPositions: 5), 2)
        XCTAssertEqual(kv.maximumRecordsCompleted(byPositions: 1), 1)
        let wide = try SequenceStreamGeometry(
            positionsPerRecord: 1, rowsPerRecord: 2,
            components: [SequenceComponent(name: "x", dtype: "uint8", rowShape: [1])])
        XCTAssertThrowsError(try wide.rows(atPositions: Int.max))
    }

    func testRawLayoutIsGroupMajor() throws {
        let geometry = try smallConfiguration().streams[0].geometry
        // Two records: keys rows 0..<8 are bytes 0..<128, values 128..<256.
        let keys = (0..<128).map { UInt8($0) }
        let values = (0..<128).map { UInt8(128 + $0) }
        let raw = try keys.withUnsafeBytes { k in
            try values.withUnsafeBytes { v in try geometry.interleave([k, v], records: 2) }
        }
        // Record 0: keys rows 0..<4, values rows 0..<4; record 1: rows 4..<8.
        XCTAssertEqual(Array(raw[0..<64]), Array(keys[0..<64]))
        XCTAssertEqual(Array(raw[64..<128]), Array(values[0..<64]))
        XCTAssertEqual(Array(raw[128..<192]), Array(keys[64..<128]))
        XCTAssertEqual(Array(raw[192..<256]), Array(values[64..<128]))
        let back = try raw.withUnsafeBytes { try geometry.deinterleave($0, records: 2) }
        XCTAssertEqual(back, [keys, values])
        let codec = RawSequenceByteCodec()
        let encoded = try raw.withUnsafeBytes { try codec.encode($0, records: 2, geometry: geometry) }
        XCTAssertEqual(encoded, raw)
        XCTAssertEqual(
            try encoded.withUnsafeBytes { try codec.decode($0, records: 2, geometry: geometry) }, raw)
        XCTAssertThrowsError(
            try encoded.withUnsafeBytes { try codec.decode($0, records: 3, geometry: geometry) })
    }

    func testRecordRangesSortMergeAndCount() throws {
        let ranges = try SequenceRecordRanges([7..<9, 0..<2, 1..<3, 3..<4, 12..<12, 20..<21])
        XCTAssertEqual(ranges.ranges, [0..<4, 7..<9, 20..<21])
        XCTAssertEqual(ranges.recordCount, 7)
        XCTAssertEqual(ranges.end, 21)
        XCTAssertEqual(try SequenceRecordRanges(records: [5, 3, 4, 9, 4]).ranges, [3..<6, 9..<10])
        XCTAssertTrue(ranges.isSubset(of: .all(21)))
        XCTAssertFalse(ranges.isSubset(of: .all(20)))
        XCTAssertThrowsError(try SequenceRecordRanges([-1..<2]))
        XCTAssertEqual(KeepAllSequencePolicy().candidates(heldRecords: 5), .all(5))
    }

    // MARK: - Refusal by name

    func testUnknownCodecAndPolicyAreRefusedByName() throws {
        let geometry = try smallConfiguration().streams[0].geometry
        let int4 = try SequenceStoreConfiguration(
            binding: [:],
            streams: [
                SequenceStreamDescriptor(
                    name: "qsa.03.kv", geometry: geometry,
                    codec: SequenceCodecIdentity(id: "affine-int4", version: 2))
            ])
        XCTAssertThrowsError(try SequenceStateFileStore.create(directory: root, configuration: int4))
        { error in
            XCTAssertEqual(
                "\(error)", "stream qsa.03.kv: codec affine-int4 version 2 is not known to this build")
        }
        let rawTwo = try SequenceStoreConfiguration(
            binding: [:],
            streams: [
                SequenceStreamDescriptor(
                    name: "qsa.03.kv", geometry: geometry,
                    codec: SequenceCodecIdentity(id: "raw", version: 2))
            ])
        assertThrows(.unknownCodec(stream: "qsa.03.kv", id: "raw", version: 2)) {
            _ = try SequenceStateFileStore.create(directory: root, configuration: rawTwo)
        }
        let window = try SequenceStoreConfiguration(
            binding: [:],
            streams: [
                SequenceStreamDescriptor(
                    name: "qsa.03.kv", geometry: geometry,
                    policy: SequencePolicyIdentity(id: "window", version: 1, parameters: ["w": "64"]))
            ])
        assertThrows(.unknownPolicy(stream: "qsa.03.kv", id: "window", version: 1)) {
            _ = try SequenceStateFileStore.create(directory: root, configuration: window)
        }
        let rawWithParameters = try SequenceStoreConfiguration(
            binding: [:],
            streams: [
                SequenceStreamDescriptor(
                    name: "qsa.03.kv", geometry: geometry,
                    codec: SequenceCodecIdentity(id: "raw", version: 1, parameters: ["group": "64"]))
            ])
        XCTAssertThrowsError(
            try SequenceStateFileStore.create(directory: root, configuration: rawWithParameters)
        ) { error in
            guard case .unsupportedParameters(let stream, let layer, let id, _)? =
                error as? SequenceStateError
            else { return XCTFail("\(error)") }
            XCTAssertEqual([stream, layer, id], ["qsa.03.kv", "codec", "raw"])
        }
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: path(SequenceStateFileFormat.manifestName)))
    }

    func testHeaderRoundTripsAndRefusesWhatItDoesNotKnow() throws {
        let stream = try smallConfiguration().streams[0]
        let layout = try SequenceStreamFileLayout(
            recordBytes: stream.geometry.rawRecordBytes, recordsPerBlock: 2, blockAlignment: 256)
        let header = SequenceStreamFileHeader(
            stream: stream, binding: ["model": "fixture"], isLossless: true, layout: layout)
        let bytes = try SequenceStateFileFormat.encodeHeader(header)
        let file = "/x/qsa.03.kv.records"
        XCTAssertEqual(bytes.count, 16_384)
        XCTAssertEqual(Array(bytes[0..<8]), Array("MRSEQ\n".utf8) + [0, 0])
        XCTAssertEqual(
            try SequenceStateFileFormat.decodeHeader(bytes, file: file, registry: .standard), header)
        XCTAssertEqual(layout.blockBytes, 256)
        XCTAssertEqual(layout.blockStride, 256)
        XCTAssertEqual(try layout.recordOffset(3), 16_384 + 256 + 128)

        var version = bytes
        SequenceStateFileFormat.put(UInt32(2), at: 8, in: &version)
        assertThrows(.unknownFormatVersion(file: file, found: 2, known: 1)) {
            _ = try SequenceStateFileFormat.decodeHeader(version, file: file, registry: .standard)
        }
        var magic = bytes
        magic[0] = UInt8(ascii: "X")
        XCTAssertThrowsError(
            try SequenceStateFileFormat.decodeHeader(magic, file: file, registry: .standard))
        var reserved = bytes
        reserved[16_000] = 1
        XCTAssertThrowsError(
            try SequenceStateFileFormat.decodeHeader(reserved, file: file, registry: .standard))
        XCTAssertThrowsError(
            try SequenceStateFileFormat.decodeHeader(
                Array(bytes[0..<100]), file: file, registry: .standard))
        // Another file's name.
        XCTAssertThrowsError(
            try SequenceStateFileFormat.decodeHeader(
                bytes, file: "/x/qsa.04.kv.records", registry: .standard))

        // A codec this build does not know, inside an otherwise valid header.
        let json = String(decoding: try SequenceStateFileFormat.canonicalJSON(header), as: UTF8.self)
        let int8 = json.replacingOccurrences(
            of: #""codec":{"id":"raw","parameters":{},"version":1}"#,
            with: #""codec":{"id":"affine-int8","parameters":{},"version":1}"#)
        XCTAssertNotEqual(int8, json)
        assertThrows(.unknownCodec(stream: "qsa.03.kv", id: "affine-int8", version: 1)) {
            _ = try SequenceStateFileFormat.decodeHeader(
                self.headerBytes(int8), file: file, registry: .standard)
        }
        let policy = json.replacingOccurrences(
            of: #""policy":{"id":"keep-all","parameters":{},"version":1}"#,
            with: #""policy":{"id":"keep-all","parameters":{},"version":7}"#)
        XCTAssertNotEqual(policy, json)
        assertThrows(.unknownPolicy(stream: "qsa.03.kv", id: "keep-all", version: 7)) {
            _ = try SequenceStateFileFormat.decodeHeader(
                self.headerBytes(policy), file: file, registry: .standard)
        }
        // A field this build does not know is not padding.
        let extra = json.replacingOccurrences(
            of: #""digestAlgorithm""#, with: #""compression":"zstd","digestAlgorithm""#)
        XCTAssertThrowsError(
            try SequenceStateFileFormat.decodeHeader(
                headerBytes(extra), file: file, registry: .standard))
        // A record size the codec does not give.
        let size = json.replacingOccurrences(of: #""recordBytes":128"#, with: #""recordBytes":64"#)
        XCTAssertNotEqual(size, json)
        XCTAssertThrowsError(
            try SequenceStateFileFormat.decodeHeader(
                headerBytes(size), file: file, registry: .standard))
    }

    /// A records header around `json`, as the writer frames it.
    private func headerBytes(_ json: String, jsonBytes: UInt64? = nil) -> [UInt8] {
        let body = Array(json.utf8)
        var bytes = [UInt8](repeating: 0, count: 16_384)
        bytes.replaceSubrange(0..<8, with: SequenceStateFileFormat.magic)
        SequenceStateFileFormat.put(UInt32(1), at: 8, in: &bytes)
        SequenceStateFileFormat.put(UInt32(16_384), at: 12, in: &bytes)
        SequenceStateFileFormat.put(jsonBytes ?? UInt64(body.count), at: 16, in: &bytes)
        bytes.replaceSubrange(24..<(24 + body.count), with: body)
        return bytes
    }

    func testHostileHeaderThrowsAndNeverTraps() throws {
        let stream = try smallConfiguration().streams[0]
        let header = SequenceStreamFileHeader(
            stream: stream, binding: [:], isLossless: true,
            layout: try SequenceStreamFileLayout(
                recordBytes: stream.geometry.rawRecordBytes, recordsPerBlock: 1,
                blockAlignment: 128))
        let json = String(decoding: try SequenceStateFileFormat.canonicalJSON(header), as: UTF8.self)
        let file = "/x/qsa.03.kv.records"
        let hostile: [(String, String)] = [
            (#""rowShape":[2,4]"#, #""rowShape":[9223372036854775807,4]"#),
            (#""rowShape":[2,4]"#, #""rowShape":[4294967296,4294967296]"#),
            (#""rowShape":[2,4]"#, #""rowShape":[-2,4]"#),
            (#""rowsPerRecord":4"#, #""rowsPerRecord":9223372036854775807"#),
            (#""positionsPerRecord":4"#, #""positionsPerRecord":0"#),
            (#""recordsPerBlock":1"#, #""recordsPerBlock":65537"#),
            (#""recordsPerBlock":1"#, #""recordsPerBlock":-1"#),
            (#""blockAlignment":128"#, #""blockAlignment":3"#),
            (#""recordBytes":128"#, #""recordBytes":9223372036854775807"#),
            (#""name":"qsa.03.kv""#, #""name":"../../etc/passwd""#),
        ]
        for (from, to) in hostile {
            let text = json.replacingOccurrences(of: from, with: to)
            XCTAssertNotEqual(text, json, to)
            XCTAssertThrowsError(
                try SequenceStateFileFormat.decodeHeader(
                    headerBytes(text), file: file, registry: .standard), to)
        }
        for length in [UInt64.max, UInt64(Int.max), 16_361, 0] {
            XCTAssertThrowsError(
                try SequenceStateFileFormat.decodeHeader(
                    headerBytes(json, jsonBytes: length), file: file, registry: .standard))
        }
        XCTAssertThrowsError(
            try SequenceStreamFileLayout(
                recordBytes: 64 << 20, recordsPerBlock: 65_536, blockAlignment: 1))
    }

    func testHostileManifestThrowsAndNeverTraps() throws {
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: try smallConfiguration())
        try append(store, to: 16)
        try store.commit()
        let good = try store.snapshot()
        store.close()
        let manifest = path(SequenceStateFileFormat.manifestName)
        func write(_ value: SequenceStateManifest) throws {
            try Data(try SequenceStateFileFormat.canonicalJSON(value)).write(
                to: URL(fileURLWithPath: manifest))
        }
        func with(positions: Int, records: [Int]) -> SequenceStateManifest {
            SequenceStateManifest(
                generation: good.generation, committedPositions: positions, binding: good.binding,
                streams: zip(good.streams, records).map {
                    SequenceStateManifest.Stream(
                        name: $0.name, records: $1, headerSHA256: $0.headerSHA256,
                        chainSHA256: $0.chainSHA256, tailSHA256: $0.tailSHA256)
                })
        }
        for (positions, records) in [
            (Int.max, [Int.max / 4, Int.max / 4]), (Int.max - 3, [Int.max / 4, Int.max / 4]),
            (64, [16, 16]), (16, [5, 4]), (-4, [-1, -1]),
        ] {
            try write(with(positions: positions, records: records))
            XCTAssertThrowsError(try SequenceStateFileStore.open(directory: root), "\(positions)")
        }
        let text = String(decoding: try SequenceStateFileFormat.canonicalJSON(good), as: UTF8.self)
        for (from, to) in [
            (#""formatVersion":1"#, #""formatVersion":2"#),
            (#""generation":1"#, #""generation":-1"#),
            (good.streams[0].chainSHA256, String(repeating: "g", count: 64)),
            (#""name":"qsa.03.kv""#, #""name":"../qsa.03.kv""#),
        ] {
            let changed = text.replacingOccurrences(of: from, with: to)
            XCTAssertNotEqual(changed, text, to)
            try Data(changed.utf8).write(to: URL(fileURLWithPath: manifest))
            XCTAssertThrowsError(try SequenceStateFileStore.open(directory: root), to)
        }
        try Data("{\"format\":".utf8).write(to: URL(fileURLWithPath: manifest))
        XCTAssertThrowsError(try SequenceStateFileStore.open(directory: root))
        try write(good)
        XCTAssertEqual(try SequenceStateFileStore.open(directory: root).positions, 16)
    }

    // MARK: - Append, commit, read, reopen

    func testCommittedRecordsReadBackAfterReopen() throws {
        let configuration = try smallConfiguration()
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: configuration,
            options: .init(recordsPerBlock: 3, blockAlignment: 512, maximumReadBytes: 2_048))
        XCTAssertEqual(store.placement, .paged)
        try append(store, to: 10)
        try store.commit()
        try append(store, to: 31)
        XCTAssertEqual(store.positions, 31)
        XCTAssertEqual(store.committedPositions, 10)
        // Uncommitted records read from memory, before and after the commit.
        let kv = configuration.streams[0]
        let bytes = kv.geometry.rawRecordBytes
        let selection = try SequenceRecordRanges([0..<1, 2..<5, 6..<7])
        XCTAssertEqual(
            try store.read("qsa.03.kv", records: selection),
            selection.records.flatMap { record("qsa.03.kv", $0, bytes: bytes) })
        try store.commit()
        XCTAssertEqual(store.generation, 2)
        store.close()

        let reopened = try SequenceStateFileStore.open(
            directory: root, binding: configuration.binding)
        XCTAssertEqual(reopened.positions, 28 + 3)
        XCTAssertEqual(reopened.committedPositions, 31)
        XCTAssertEqual(reopened.configuration, configuration)
        for stream in configuration.streams {
            let held = stream.geometry.completeRecords(atPositions: 31)
            XCTAssertEqual(
                try reopened.read(stream.name, records: .all(held)),
                records(stream.name, 0..<held, bytes: stream.geometry.rawRecordBytes))
        }
        XCTAssertEqual(
            try reopened.read("qsa.03.kv", records: selection),
            selection.records.flatMap { record("qsa.03.kv", $0, bytes: bytes) })
        XCTAssertEqual(
            try reopened.verify().map(\.records), [7, 7])
        XCTAssertEqual(try reopened.verify().map(\.partialBlockRecords), [1, 1])
        // Lengths are exactly what the layout says.
        let layout = try reopened.layout("qsa.03.kv")
        XCTAssertEqual(try size("qsa.03.kv.records"), try layout.recordsFileBytes(records: 7))
        XCTAssertEqual(try size("qsa.03.kv.digests"), 64 + 2 * 64)
        let terms = try reopened.terms(
            SequenceStateTermsRequest(positions: 31, passPositions: 1, selectedRecordsPerToken: 2))
        XCTAssertEqual(
            terms.storedBytes,
            UInt64(
                try size("qsa.03.kv.records") + size("qsa.03.kv.digests")
                    + size("qsa.03.group-key.records") + size("qsa.03.group-key.digests")))
        XCTAssertEqual(terms.placement, .paged)
        XCTAssertEqual(terms.readsPerToken, 2 * 2 + 2 * 2)

        assertThrows(.bindingMismatch(field: "artifact", stored: "a", expected: "b")) {
            _ = try SequenceStateFileStore.open(
                directory: root, binding: ["model": "fixture", "artifact": "b"])
        }
        assertThrows(.invalidOperation("stream qsa.03.kv: records up to 8 asked, 7 held")) {
            _ = try reopened.read("qsa.03.kv", records: .all(8))
        }
        XCTAssertThrowsError(try reopened.append(positions: 1, values: ["qsa.03.kv": [1]]))
        XCTAssertThrowsError(
            try SequenceStateFileStore.create(directory: root, configuration: configuration))
    }

    /// Design section 8.5: a crash after the records and digests are written
    /// and ordered, before the manifest names them, opens at the last commit;
    /// the uncommitted tail is cut and the next append overwrites it.
    func testUncommittedTailIsIgnoredAfterACrashAndThenOverwritten() throws {
        let configuration = try smallConfiguration()
        let options = SequenceStateFileStore.Options(
            recordsPerBlock: 2, blockAlignment: 1, maximumReadBytes: 4_096)
        var store: SequenceStateFileStore? = try SequenceStateFileStore.create(
            directory: root, configuration: configuration, options: options)
        try append(store!, to: 12)
        try store!.commit()
        let committedRecords = try size("qsa.03.kv.records")
        let committedDigests = try size("qsa.03.kv.digests")
        try append(store!, to: 36, seed: 2)
        XCTAssertThrowsError(try store!.commit(fault: .beforeManifest))
        XCTAssertGreaterThan(try size("qsa.03.kv.records"), committedRecords)
        XCTAssertGreaterThan(try size("qsa.03.kv.digests"), committedDigests)
        store = nil  // the process "dies"

        let reopened = try SequenceStateFileStore.open(directory: root)
        XCTAssertEqual(reopened.committedPositions, 12)
        XCTAssertEqual(try size("qsa.03.kv.records"), committedRecords)
        XCTAssertEqual(try size("qsa.03.kv.digests"), committedDigests)
        let bytes = configuration.streams[0].geometry.rawRecordBytes
        XCTAssertEqual(
            try reopened.read("qsa.03.kv", records: .all(3)), records("qsa.03.kv", 0..<3, bytes: bytes))
        XCTAssertThrowsError(try reopened.read("qsa.03.kv", records: .all(4)))

        // Different records where the torn ones were.
        try append(reopened, to: 36, seed: 3)
        try reopened.commit()
        let expected = records("qsa.03.kv", 0..<3, bytes: bytes)
            + records("qsa.03.kv", 3..<9, bytes: bytes, seed: 3)
        XCTAssertEqual(try reopened.read("qsa.03.kv", records: .all(9)), expected)
        _ = try reopened.verify()
        reopened.close()
        let again = try SequenceStateFileStore.open(directory: root)
        XCTAssertEqual(try again.read("qsa.03.kv", records: .all(9)), expected)
        XCTAssertEqual(try again.verify().first?.completeBlocks, 4)
    }

    func testACorruptedBlockIsRefusedByDigest() throws {
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: try smallConfiguration(),
            options: .init(recordsPerBlock: 2, blockAlignment: 64, maximumReadBytes: 4_096))
        try append(store, to: 40)
        try store.commit()
        let layout = try store.layout("qsa.03.kv")
        store.close()
        // One bit inside block 2 (records 4 and 5).
        try patch("qsa.03.kv.records", at: try layout.blockOffset(2) + 77, xor: 0x10)

        let reopened = try SequenceStateFileStore.open(directory: root)
        XCTAssertNoThrow(try reopened.read("qsa.03.kv", records: .all(4)))
        assertThrows(.digestMismatch(stream: "qsa.03.kv", block: 2)) {
            _ = try reopened.read("qsa.03.kv", records: try SequenceRecordRanges(records: [5]))
        }
        assertThrows(.digestMismatch(stream: "qsa.03.kv", block: 2)) {
            _ = try reopened.verify()
        }
        // A corrupted chain value in the table is found by verification.
        try patch("qsa.03.kv.digests", at: 64 + 64 * 1 + 40, xor: 0x01)
        XCTAssertThrowsError(try reopened.verify())
        // A corrupted last entry, or the partial block, stops the open itself.
        try patch("qsa.03.group-key.digests", at: 64 + 64 * 4 + 40, xor: 0x01)
        assertThrows(.chainMismatch(stream: "qsa.03.group-key", records: 10)) {
            _ = try SequenceStateFileStore.open(directory: root)
        }
    }

    func testAShortFileIsRefusedByName() throws {
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: try smallConfiguration(),
            options: .init(recordsPerBlock: 1, blockAlignment: 1, maximumReadBytes: 4_096))
        try append(store, to: 20)
        try store.commit()
        store.close()
        let records = path("qsa.03.kv.records")
        let full = try size("qsa.03.kv.records")
        XCTAssertEqual(truncate(records, off_t(full - 1)), 0)
        assertThrows(
            .shortFile(file: records, expectedBytes: UInt64(full), actualBytes: UInt64(full - 1))
        ) {
            _ = try SequenceStateFileStore.open(directory: root)
        }
        XCTAssertEqual(truncate(records, 100), 0)
        XCTAssertThrowsError(try SequenceStateFileStore.open(directory: root))
        let digests = path("qsa.03.group-key.digests")
        XCTAssertEqual(truncate(digests, 10), 0)
        XCTAssertThrowsError(try SequenceStateFileStore.open(directory: root))
        try FileManager.default.removeItem(atPath: digests)
        XCTAssertThrowsError(try SequenceStateFileStore.open(directory: root))
    }

    // MARK: - Truncate, snapshot, restore

    func testTruncationIsAManifestUpdateAndReadsAtMostOneBlock() throws {
        let configuration = try smallConfiguration()
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: configuration,
            options: .init(recordsPerBlock: 4, blockAlignment: 1, maximumReadBytes: 4_096))
        try append(store, to: 40)
        try store.commit()
        let bytes = configuration.streams[0].geometry.rawRecordBytes

        // Inside the pending tail: nothing written.
        try append(store, to: 48, seed: 9)
        let generation = store.generation
        try store.truncate(to: 44)
        XCTAssertEqual(store.positions, 44)
        XCTAssertEqual(store.generation, generation)

        // Into a complete block: a stream reads the chain value before it, the
        // block, and the block's own digest entry, whatever the length.
        let before = store.counters
        try store.truncate(to: 22)
        let after = store.counters
        XCTAssertEqual(after.digestReads - before.digestReads, 2 * 2)
        XCTAssertEqual(after.recordReads - before.recordReads, 2 * 1)
        XCTAssertEqual(store.positions, 22)
        XCTAssertEqual(store.committedPositions, 22)
        XCTAssertEqual(store.generation, generation + 1)
        XCTAssertEqual(
            try store.read("qsa.03.kv", records: .all(5)), records("qsa.03.kv", 0..<5, bytes: bytes))
        let layout = try store.layout("qsa.03.kv")
        XCTAssertEqual(try size("qsa.03.kv.records"), try layout.recordsFileBytes(records: 5))
        XCTAssertEqual(try size("qsa.03.kv.digests"), 64 + 64)
        XCTAssertEqual(try store.verify().map(\.records), [5, 5])

        // Continue with other records, and the reopened store agrees.
        try append(store, to: 40, seed: 4)
        try store.commit()
        let expected = records("qsa.03.kv", 0..<5, bytes: bytes)
            + records("qsa.03.kv", 5..<10, bytes: bytes, seed: 4)
        XCTAssertEqual(try store.read("qsa.03.kv", records: .all(10)), expected)
        store.close()
        let reopened = try SequenceStateFileStore.open(directory: root)
        XCTAssertEqual(try reopened.read("qsa.03.kv", records: .all(10)), expected)
        _ = try reopened.verify()
        try reopened.truncate(to: 0)
        XCTAssertEqual(try size("qsa.03.kv.records"), 16_384)
        XCTAssertEqual(try size("qsa.03.kv.digests"), 64)
        XCTAssertThrowsError(try reopened.truncate(to: 1))
    }

    func testSnapshotRestoresAndRefusesWhatItCannotProve() throws {
        let configuration = try smallConfiguration()
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: configuration,
            options: .init(recordsPerBlock: 2, blockAlignment: 1, maximumReadBytes: 4_096))
        try append(store, to: 20)
        try store.commit()
        let early = try store.snapshot()
        XCTAssertEqual(early.committedPositions, 20)
        try append(store, to: 52)
        try store.commit()
        let late = try store.snapshot()
        try append(store, to: 60)  // uncommitted, dropped by a restore

        try store.restore(early)
        XCTAssertEqual(store.positions, 20)
        XCTAssertEqual(try store.snapshot(), SequenceStateManifest(
            generation: store.generation, committedPositions: 20, binding: early.binding,
            streams: early.streams))
        let bytes = configuration.streams[0].geometry.rawRecordBytes
        XCTAssertEqual(
            try store.read("qsa.03.kv", records: .all(5)), records("qsa.03.kv", 0..<5, bytes: bytes))

        // The longer snapshot's records are gone.
        XCTAssertThrowsError(try store.restore(late))
        // Different records at the same length: the chain says so.
        try store.truncate(to: 12)
        try append(store, to: 20, seed: 5)
        try store.commit()
        assertThrows(.chainMismatch(stream: "qsa.03.kv", records: 5)) {
            try store.restore(early)
        }
        // Another binding.
        let other = SequenceStateManifest(
            generation: early.generation, committedPositions: early.committedPositions,
            binding: ["model": "other", "artifact": "a"], streams: early.streams)
        assertThrows(.bindingMismatch(field: "model", stored: "other", expected: "fixture")) {
            try store.restore(other)
        }
        // A snapshot at the same records restores to itself.
        let now = try store.snapshot()
        try store.restore(now)
        XCTAssertEqual(store.positions, 20)
    }

    // MARK: - Bounded reads

    /// Design section 3.1's read pattern past the dense regime: 512 selected
    /// groups of four positions, one 8,192-byte record each, in one layer.
    func testFiveHundredTwelveGroupsOfFourAreFiveHundredTwelveBoundedReads() throws {
        let configuration = try qwen4KeyValueConfiguration()
        let store = try SequenceStateFileStore.create(
            directory: root, configuration: configuration,
            options: .init(recordsPerBlock: 1, blockAlignment: 4_096, maximumReadBytes: 1 << 20))
        let bytes = configuration.streams[0].geometry.rawRecordBytes
        XCTAssertEqual(bytes, 8_192)
        for end in stride(from: 512, through: 4_096, by: 512) {
            try append(store, to: end)
            try store.commit()
        }
        let even = try SequenceRecordRanges(records: (0..<512).map { 2 * $0 })
        let got = try store.read("qsa.00.kv", records: even)
        XCTAssertEqual(got, even.records.flatMap { record("qsa.00.kv", $0, bytes: bytes) })
        XCTAssertEqual(store.counters.recordReads, 512)
        XCTAssertEqual(store.counters.recordReadBytes, 512 * 8_192)
        XCTAssertEqual(store.counters.largestRead, 8_192)
        XCTAssertEqual(store.counters.digestReads, 512)
        XCTAssertEqual(store.counters.blocksVerified, 512)

        // Read again: verified once a process, so no digest reads.
        _ = try store.read("qsa.00.kv", records: even)
        XCTAssertEqual(store.counters.recordReads, 1_024)
        XCTAssertEqual(store.counters.digestReads, 512)

        // 512 adjacent groups: coalesced into 1 MiB reads.
        let before = store.counters
        let run = try store.read("qsa.00.kv", records: try SequenceRecordRanges([0..<512]))
        XCTAssertEqual(run, records("qsa.00.kv", 0..<512, bytes: bytes))
        XCTAssertEqual(store.counters.recordReads - before.recordReads, 4)
        XCTAssertEqual(store.counters.largestRead, 1 << 20)
        XCTAssertEqual(store.counters.digestReads - before.digestReads, 4)
        XCTAssertEqual(store.counters.blocksVerified, 512 + 256)

        let terms = try store.terms(
            SequenceStateTermsRequest(
                positions: 4_096, passPositions: 1, selectedRecordsPerToken: 512))
        XCTAssertEqual(terms.readBytesPerToken, 512 * (8_192 + 64))
        XCTAssertEqual(terms.readsPerToken, 1_024)
        XCTAssertEqual(terms.writeBytesPerCommittedPosition, 8_192 + 64)
        let stored: Int = 16_384 + 1_024 * 8_192 + 64 + 1_024 * 64
        XCTAssertEqual(terms.storedBytes, UInt64(stored))
        let bitmap: Int = 1_024 / 64 * 8
        XCTAssertEqual(terms.residentBytes, UInt64(bitmap))
        let append: Int = 8_192
        let staging: Int = 1 << 20
        let result: Int = 512 * 8_192
        let entries: Int = 128 * 64
        XCTAssertEqual(terms.transientBytes, UInt64(append + staging + result + entries))
    }
}

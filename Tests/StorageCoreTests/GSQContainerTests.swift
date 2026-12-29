import Darwin
import Foundation
import Testing

@testable import StorageCore

@Suite("GSQContainerTests")
struct GSQContainerTests {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gsq-container-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// Matches `Tools/gsq_rco/container/make_fixtures.py:deterministic_bytes` byte for byte.
    private func deterministicBytes(count: Int, seed: Int) -> Data {
        var bytes = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            bytes[i] = UInt8(truncatingIfNeeded: seed &+ (i &* 31) &+ (i >> 4))
        }
        return Data(bytes)
    }

    private func hex(_ bytes: some Sequence<UInt8>) -> String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    private func decodeHex(_ string: String) -> [UInt8] {
        var out = [UInt8]()
        out.reserveCapacity(string.count / 2)
        var index = string.startIndex
        while index < string.endIndex {
            let next = string.index(index, offsetBy: 2)
            out.append(UInt8(string[index..<next], radix: 16) ?? 0)
            index = next
        }
        return out
    }

    private func storeUInt32(_ value: UInt32, at offset: Int, in buffer: inout [UInt8]) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { (raw: UnsafeRawBufferPointer) -> Void in
            for (i, byte) in raw.enumerated() { buffer[offset + i] = byte }
        }
    }

    private func storeUInt64(_ value: UInt64, at offset: Int, in buffer: inout [UInt8]) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { (raw: UnsafeRawBufferPointer) -> Void in
            for (i, byte) in raw.enumerated() { buffer[offset + i] = byte }
        }
    }

    // MARK: - GGMLQuantType

    @Test("GGMLQuantType matches upstream ggml_type IDs, block elements, and block bytes")
    func ggmlQuantTypeConstants() throws {
        let expected: [(GGMLQuantType, UInt32, String, Int, Int)] = [
            (.f32, 0, "F32", 1, 4),
            (.q8_0, 8, "Q8_0", 32, 34),
            (.q2_k, 10, "Q2_K", 256, 84),
            (.q3_k, 11, "Q3_K", 256, 110),
            (.q4_k, 12, "Q4_K", 256, 144),
            (.q5_k, 13, "Q5_K", 256, 176),
            (.q6_k, 14, "Q6_K", 256, 210),
            (.iq2_xxs, 16, "IQ2_XXS", 256, 66),
            (.iq2_xs, 17, "IQ2_XS", 256, 74),
            (.iq3_xxs, 18, "IQ3_XXS", 256, 98),
            (.iq1_s, 19, "IQ1_S", 256, 50),
            (.iq4_nl, 20, "IQ4_NL", 32, 18),
            (.iq3_s, 21, "IQ3_S", 256, 110),
            (.iq2_s, 22, "IQ2_S", 256, 82),
            (.iq4_xs, 23, "IQ4_XS", 256, 136),
            (.iq1_m, 29, "IQ1_M", 256, 56),
            (.bf16, 30, "BF16", 1, 2),
        ]
        #expect(GGMLQuantType.allCases.count == expected.count)
        for (qtype, rawID, name, blkElems, blkBytes) in expected {
            #expect(qtype.rawValue == rawID)
            #expect(GGMLQuantType(rawValue: rawID) == qtype)
            #expect(qtype.name == name)
            #expect(GGMLQuantType(name: name.lowercased()) == qtype)
            #expect(qtype.blockElements == blkElems)
            #expect(qtype.blockBytes == blkBytes)
            #expect(try qtype.rowBytes(cols: blkElems) == blkBytes)
            #expect(try qtype.matrixBytes(rows: 3, cols: blkElems * 2) == 6 * blkBytes)
        }
        #expect(GGMLQuantType(name: "NOT_A_TYPE") == nil)
    }

    @Test("GGMLQuantType rowBytes and matrixBytes check real shapes, divisibility, and overflow")
    func ggmlQuantTypeSizingAndErrors() throws {
        // Real Qwen4 & DeepSeek V4.1 dimensions
        #expect(try GGMLQuantType.iq4_nl.rowBytes(cols: 256) == 144)
        #expect(try GGMLQuantType.q8_0.rowBytes(cols: 128) == 136)
        #expect(try GGMLQuantType.iq3_xxs.matrixBytes(rows: 512, cols: 2048) == 512 * 8 * 98)
        #expect(try GGMLQuantType.iq1_m.matrixBytes(rows: 2048, cols: 7168) == 2048 * 28 * 56)

        #expect(throws: GGMLQuantTypeError.nonPositiveDimension(name: "cols", value: 0)) {
            _ = try GGMLQuantType.iq3_xxs.rowBytes(cols: 0)
        }
        #expect(throws: GGMLQuantTypeError.nonPositiveDimension(name: "rows", value: -1)) {
            _ = try GGMLQuantType.iq3_xxs.matrixBytes(rows: -1, cols: 256)
        }
        #expect(
            throws: GGMLQuantTypeError.colsNotDivisibleByBlock(
                type: .iq3_xxs, cols: 128, blockElements: 256)
        ) {
            _ = try GGMLQuantType.iq3_xxs.rowBytes(cols: 128)
        }
        #expect(
            throws: GGMLQuantTypeError.colsNotDivisibleByBlock(
                type: .iq4_nl, cols: 48, blockElements: 32)
        ) {
            _ = try GGMLQuantType.iq4_nl.rowBytes(cols: 48)
        }
        #expect(
            throws: GGMLQuantTypeError.byteSizeOverflow(
                type: .f32, rows: 1, cols: Int.max)
        ) {
            _ = try GGMLQuantType.f32.rowBytes(cols: Int.max)
        }
        #expect(
            throws: GGMLQuantTypeError.byteSizeOverflow(
                type: .iq3_xxs, rows: Int.max / 2, cols: 256)
        ) {
            _ = try GGMLQuantType.iq3_xxs.matrixBytes(rows: Int.max / 2, cols: 256)
        }
    }

    // MARK: - ExpertBundleContainer v3

    @Test("EXPB v3 round-trip with heterogeneous Qwen4 and V4.1 GGML geometries")
    func expbV3RoundTripAndSinglePread() throws {
        #expect(ExpertBundleContainer.currentVersion == 3)
        #expect(ExpertBundleContainer.readableVersions == [1, 2, 3])
        #expect(ExpertBundleContainer.ggmlVersion == 3)

        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // Qwen4-like IQ3_XXS layer: gate/up IQ2_XXS, down IQ3_S
        let qwenPath = dir.appendingPathComponent("qwen4-layer.expb").path
        let gateSpec = ExpertBundleContainer.GGMLProjectionSpec(
            ggmlType: .iq2_xxs, rows: 512, cols: 2048)
        let upSpec = ExpertBundleContainer.GGMLProjectionSpec(
            ggmlType: .iq2_xxs, rows: 512, cols: 2048)
        let downSpec = ExpertBundleContainer.GGMLProjectionSpec(
            ggmlType: .iq3_s, rows: 2048, cols: 512)

        let expertCount = 3
        let expected: [(gate: Data, up: Data, down: Data)] = try (0..<expertCount).map { e in
            (
                gate: deterministicBytes(count: try gateSpec.payloadBytes(), seed: 10 + e * 7),
                up: deterministicBytes(count: try upSpec.payloadBytes(), seed: 30 + e * 7),
                down: deterministicBytes(count: try downSpec.payloadBytes(), seed: 50 + e * 7)
            )
        }

        let written = try ExpertBundleContainer.writeGGML(
            path: qwenPath,
            gate: gateSpec,
            up: upSpec,
            down: downSpec,
            expertCount: expertCount,
            contentKind: .checkpointDerived,
            includeDigests: true
        ) { expected[$0] }

        #expect(written.formatVersion == 3)
        #expect(written.featureFlags == [.ggmlSuperblock, .expertDigests])
        #expect(written.headerBytes == ExpertBundleContainer.regionAlignment)
        #expect(written.bundleStride % ExpertBundleContainer.regionAlignment == 0)
        #expect(written.gate.offsetInBundle == 0)
        #expect(written.up.offsetInBundle == written.gate.payloadBytes)
        #expect(written.down.offsetInBundle == written.gate.payloadBytes + written.up.payloadBytes)
        #expect(written.bundlePayloadBytes == 512 * 8 * 66 + 512 * 8 * 66 + 2048 * 2 * 110)

        #expect(try ExpertBundleContainer.peekVersion(path: qwenPath) == 3)
        let reopened = try ExpertBundleContainer.openGGML(path: qwenPath)
        #expect(reopened == written)

        // Single contiguous pread + SHA-256 verification (contiguous and 3-segment)
        let fd = Darwin.open(qwenPath, O_RDONLY | O_CLOEXEC)
        #expect(fd >= 0)
        defer { if fd >= 0 { close(fd) } }

        let fileData = try Data(contentsOf: URL(fileURLWithPath: qwenPath))
        #expect(UInt64(fileData.count) == reopened.totalBytes)

        for e in 0..<expertCount {
            let bundleStart = Int(reopened.bundleOffset(e))
            let padStart = bundleStart + reopened.bundlePayloadBytes
            let padEnd = bundleStart + reopened.bundleStride
            #expect(fileData[padStart..<padEnd].allSatisfy { $0 == 0 })

            let raw = try ExpertBundleContainer.readGGMLBundle(
                fileDescriptor: fd, path: qwenPath, layout: reopened, expert: e)
            #expect(raw.count == reopened.bundlePayloadBytes)

            try raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) throws -> Void in
                try ExpertBundleContainer.verifyExpertDigest(buf, layout: reopened, expert: e)
            }

            let gSlice = Data(raw[reopened.gate.offsetInBundle..<(reopened.gate.offsetInBundle + reopened.gate.payloadBytes)])
            let uSlice = Data(raw[reopened.up.offsetInBundle..<(reopened.up.offsetInBundle + reopened.up.payloadBytes)])
            let dSlice = Data(raw[reopened.down.offsetInBundle..<(reopened.down.offsetInBundle + reopened.down.payloadBytes)])
            #expect(gSlice == expected[e].gate)
            #expect(uSlice == expected[e].up)
            #expect(dSlice == expected[e].down)

            try gSlice.withUnsafeBytes { (gBuf: UnsafeRawBufferPointer) throws -> Void in
                try uSlice.withUnsafeBytes { (uBuf: UnsafeRawBufferPointer) throws -> Void in
                    try dSlice.withUnsafeBytes { (dBuf: UnsafeRawBufferPointer) throws -> Void in
                        try ExpertBundleContainer.verifyExpertDigest(
                            segments: [gBuf, uBuf, dBuf], layout: reopened, expert: e)
                    }
                }
            }
        }
    }

    @Test("EXPB v3 multi-page digest header and v1/v2/v3 cross-version isolation")
    func expbV3MultiPageAndVersionIsolation() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // Multi-page header (> 504 experts -> 32 KiB header)
        let manyPath = dir.appendingPathComponent("many-v3.expb").path
        let spec = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq1_m, rows: 1, cols: 256)
        let payload = Data(repeating: 0x3A, count: try spec.payloadBytes())
        let many = try ExpertBundleContainer.writeGGML(
            path: manyPath, gate: spec, up: spec, down: spec,
            expertCount: 520, includeDigests: true
        ) { _ in (payload, payload, payload) }
        #expect(many.headerBytes == 2 * ExpertBundleContainer.regionAlignment)
        #expect(try ExpertBundleContainer.openGGML(path: manyPath) == many)

        // v1/v2 open refuses v3 cleanly
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: manyPath)
        }
        // v1/v2 layout refuses explicit formatVersion: 3
        let affineGeom = TileGeometry(
            rows: 8, cols: 64, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.layout(
                gate: affineGeom, up: affineGeom, down: affineGeom, expertCount: 1, formatVersion: 3)
        }

        // v3 openGGML refuses v1 and v2 files cleanly
        let v1Path = dir.appendingPathComponent("v1.bundle").path
        let v1Payload = ExpertBundleContainer.ProjectionPayload(
            packed: Data(repeating: 1, count: affineGeom.packedBytes),
            scales: Data(repeating: 2, count: affineGeom.scaleBytes),
            biases: Data(repeating: 3, count: affineGeom.biasBytes))
        let v1 = try ExpertBundleContainer.write(
            path: v1Path, gate: affineGeom, up: affineGeom, down: affineGeom,
            expertCount: 1, includeDigests: false
        ) { _ in (v1Payload, v1Payload, v1Payload) }
        #expect(v1.formatVersion == 1)
        #expect(try ExpertBundleContainer.peekVersion(path: v1Path) == 1)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.openGGML(path: v1Path)
        }

        let v2Path = dir.appendingPathComponent("v2.bundle").path
        let mxfp4 = TileGeometry(
            rows: 8, cols: 64, groupSize: 32, bits: 4, quantMode: .mxfp4, scaleDType: .uint8E8M0)
        let v2Payload = ExpertBundleContainer.ProjectionPayload(
            packed: Data(repeating: 4, count: mxfp4.packedBytes),
            scales: Data(repeating: 5, count: mxfp4.scaleBytes))
        let v2 = try ExpertBundleContainer.write(
            path: v2Path, gate: mxfp4, up: mxfp4, down: mxfp4,
            expertCount: 1, includeDigests: false
        ) { _ in (v2Payload, v2Payload, v2Payload) }
        #expect(v2.formatVersion == 2)
        #expect(try ExpertBundleContainer.peekVersion(path: v2Path) == 2)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.openGGML(path: v2Path)
        }

        // Setting ggmlSuperblock flag on a v2 header is refused by v1/v2 open
        var v2BadFlag = try Data(contentsOf: URL(fileURLWithPath: v2Path))
        v2BadFlag[12] |= UInt8(ExpertBundleContainer.FeatureFlags.ggmlSuperblock.rawValue)
        let v2BadFlagPath = dir.appendingPathComponent("v2-bad-flag.bundle")
        try v2BadFlag.write(to: v2BadFlagPath)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: v2BadFlagPath.path)
        }
    }

    @Test("EXPB v3 refuses corrupted headers, unknown types/flags, truncation, overflow, and digest mismatch")
    func expbV3Refusals() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // Non-divisible cols % blockElements and invalid expertCount rejected cleanly
        let badCols = ExpertBundleContainer.GGMLProjectionSpec(
            ggmlType: .iq3_xxs, rows: 4, cols: 128)
        let goodSpec = ExpertBundleContainer.GGMLProjectionSpec(
            ggmlType: .iq3_xxs, rows: 4, cols: 256)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.ggmlLayout(
                gate: badCols, up: goodSpec, down: goodSpec, expertCount: 1)
        }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.writeGGML(
                path: dir.appendingPathComponent("neg.expb").path,
                gate: goodSpec, up: goodSpec, down: goodSpec,
                expertCount: -1, includeDigests: true
            ) { _ in (Data(), Data(), Data()) }
        }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.writeGGML(
                path: dir.appendingPathComponent("huge.expb").path,
                gate: goodSpec, up: goodSpec, down: goodSpec,
                expertCount: 1_000_000, includeDigests: true
            ) { _ in (Data(), Data(), Data()) }
        }

        let validPath = dir.appendingPathComponent("valid-v3.expb").path
        let payload = deterministicBytes(count: try goodSpec.payloadBytes(), seed: 7)
        let layout = try ExpertBundleContainer.writeGGML(
            path: validPath, gate: goodSpec, up: goodSpec, down: goodSpec,
            expertCount: 2, includeDigests: true
        ) { _ in (payload, payload, payload) }
        let validBytes = [UInt8](try Data(contentsOf: URL(fileURLWithPath: validPath)))

        func assertOpenRefused(_ name: String, mutate: (inout [UInt8]) -> Void) throws {
            var copy = validBytes
            mutate(&copy)
            let url = dir.appendingPathComponent("\(name).expb")
            try Data(copy).write(to: url)
            #expect(throws: ExpertBundleContainerError.self) {
                _ = try ExpertBundleContainer.openGGML(path: url.path)
            }
        }

        try assertOpenRefused("bad-magic") { $0[0] = UInt8(ascii: "X") }
        try assertOpenRefused("unsupported-version") { $0[4] = 99 }
        try assertOpenRefused("missing-ggml-flag") {
            $0[12] &= ~UInt8(ExpertBundleContainer.FeatureFlags.ggmlSuperblock.rawValue)
        }
        try assertOpenRefused("forbidden-block2d-flag") {
            $0[12] |= UInt8(ExpertBundleContainer.FeatureFlags.blockScales2D.rawValue)
        }
        try assertOpenRefused("unknown-flag") { $0[12] |= 0x80 }
        try assertOpenRefused("nonzero-reserved0") { $0[28] = 1 }
        try assertOpenRefused("nonzero-reserved1") { $0[64] = 1 }
        try assertOpenRefused("unknown-ggml-type") { $0[72 + 16] = 250 }
        try assertOpenRefused("bad-block-elements") { $0[72 + 8] = 64 }
        try assertOpenRefused("bad-block-bytes") { $0[72 + 12] = 1 }
        try assertOpenRefused("nonzero-reserved-proj") { $0[72 + 20] = 1 }
        try assertOpenRefused("nonzero-scale-bytes") { $0[72 + 40] = 1 }
        try assertOpenRefused("nonzero-bias-bytes") { $0[72 + 48] = 1 }
        try assertOpenRefused("bad-offset-in-bundle") { $0[72 + 56 + 24] ^= 1 }
        try assertOpenRefused("bad-payload-bytes") { $0[32] ^= 1 }
        try assertOpenRefused("nonzero-tail-reserved2") { $0[240] = 1 }
        try assertOpenRefused("nonzero-header-pad") { $0[layout.headerBytes - 1] = 1 }
        try assertOpenRefused("truncated-header") { $0 = Array($0.prefix(64)) }
        try assertOpenRefused("truncated-payload") { $0.removeLast() }

        // Hostile overflow header: expertCount = UInt32.max, no digests, huge rows -> throws, never traps
        var hostileHeader = Array(validBytes.prefix(layout.headerBytes))
        storeUInt32(ExpertBundleContainer.FeatureFlags.ggmlSuperblock.rawValue, at: 12, in: &hostileHeader)
        storeUInt32(UInt32.max, at: 20, in: &hostileHeader)
        storeUInt64(0, at: 56, in: &hostileHeader)
        storeUInt32(1 << 20, at: 72, in: &hostileHeader)
        for i in ExpertBundleContainer.fixedHeaderBytes..<hostileHeader.count { hostileHeader[i] = 0 }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.decodeGGMLHeader(hostileHeader)
        }

        // Digest mismatch on 1-bit flip
        var bundle = Array(
            validBytes[
                Int(layout.bundleOffset(0))..<(Int(layout.bundleOffset(0)) + layout.bundlePayloadBytes)
            ])
        bundle[0] ^= 0x01
        #expect(throws: ExpertBundleContainerError.self) {
            try bundle.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> Void in
                try ExpertBundleContainer.verifyExpertDigest(raw, layout: layout, expert: 0)
            }
        }
        #expect(throws: ExpertBundleContainerError.self) {
            try bundle.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> Void in
                try ExpertBundleContainer.verifyExpertDigest(raw, layout: layout, expert: 2)
            }
        }
    }

    // MARK: - EngramRowPageContainer v3

    @Test("EngramRowPage v3 round-trip for IQ4_NL (256-dim), Q8_0 (128-dim), and BF16 (256-dim)")
    func engramV3RoundTrip() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let cases: [(String, GGMLQuantType, Int, Int, Int, Int, UInt64, UInt64)] = [
            // (name, type, dim, rowBytes, rowsPerPage, pad, tableRows, rowBase)
            ("iq4nl", .iq4_nl, 256, 144, 28, 64, 100, 28),
            ("q80", .q8_0, 128, 136, 30, 16, 100, 30),
            ("bf16", .bf16, 256, 512, 8, 0, 50, 8),
        ]

        for (name, qtype, dim, expRowBytes, expRPP, expPad, tableRows, rowBase) in cases {
            let partRows: UInt64 = 35
            let layout = try EngramRowPageContainer.ggmlLayout(
                tableRows: tableRows,
                rowBase: rowBase,
                partRows: partRows,
                rowValues: dim,
                ggmlType: qtype,
                partIndex: 1)
            #expect(layout.rowBytes == expRowBytes)
            #expect(layout.rowsPerPage == expRPP)
            #expect(layout.padBytesPerPage == expPad)
            #expect(layout.firstPageOffset == UInt64(EngramRowPageContainer.headerBytes))

            let path = dir.appendingPathComponent("\(name)-p001.engrampage").path
            let written = try EngramRowPageContainer.writeGGML(path: path, layout: layout) { row in
                deterministicBytes(count: expRowBytes, seed: Int(row) * 11 + 3)
            }
            #expect(written == layout)

            let reopened = try EngramRowPageContainer.openGGML(path: path)
            #expect(reopened == layout)

            // Verify zero trailing padding in every page on disk
            let fileData = try Data(contentsOf: URL(fileURLWithPath: path))
            #expect(UInt64(fileData.count) == reopened.totalBytes)
            for page in 0..<reopened.pageCount {
                let pageStart = Int(try reopened.pageOffset(page))
                let localStart = page * UInt64(reopened.rowsPerPage)
                let liveRows = Int(min(UInt64(reopened.rowsPerPage), reopened.partRows - localStart))
                let liveEnd = pageStart + liveRows * reopened.rowBytes
                let pageEnd = pageStart + reopened.pageBytes
                #expect(fileData[liveEnd..<pageEnd].allSatisfy { $0 == 0 })
            }

            let fd = Darwin.open(path, O_RDONLY | O_CLOEXEC)
            #expect(fd >= 0)
            defer { if fd >= 0 { close(fd) } }

            // Check every row in part, verifying alignment and zero straddling
            for globalRow in reopened.rowBase..<reopened.rowEnd {
                let loc = try reopened.locate(row: globalRow)
                #expect(loc.pageOffset % 4096 == 0)
                #expect(loc.rowOffsetInPage + expRowBytes <= reopened.pageBytes)
                let row = try EngramRowPageContainer.readGGMLRow(
                    fileDescriptor: fd, path: path, layout: reopened, row: globalRow)
                #expect(row.row == globalRow)
                #expect(Data(row.bytes) == deterministicBytes(count: expRowBytes, seed: Int(globalRow) * 11 + 3))
            }

            // Batch read (unsorted + duplicate) matches single reads
            let query: [UInt64] = [
                reopened.rowEnd - 1, reopened.rowBase, reopened.rowBase + UInt64(expRPP - 1),
                reopened.rowBase + UInt64(expRPP), reopened.rowBase,
            ]
            let batch = try EngramRowPageContainer.readGGMLRows(
                fileDescriptor: fd, path: path, layout: reopened, rows: query)
            #expect(batch.map(\.row) == query)
            for item in batch {
                let single = try EngramRowPageContainer.readGGMLRow(
                    fileDescriptor: fd, path: path, layout: reopened, row: item.row)
                #expect(item == single)
            }
            let offsets = try EngramRowPageContainer.ggmlPageOffsets(layout: reopened, rows: query)
            #expect(offsets == offsets.sorted())
            #expect(offsets.allSatisfy { $0 % 4096 == 0 })

            // Out-of-range row refused
            #expect(throws: EngramContainerError.self) {
                _ = try reopened.locate(row: reopened.rowBase - 1)
            }
            #expect(throws: EngramContainerError.self) {
                _ = try reopened.locate(row: reopened.rowEnd)
            }

            // v1 and v2 readers refuse v3 cleanly
            #expect(throws: EngramContainerError.self) {
                _ = try EngramRowPageContainer.open(path: path)
            }
            #expect(throws: EngramContainerError.self) {
                _ = try EngramRowPageContainer.openAffine(path: path)
            }
        }
    }

    @Test("EngramRowPage v3 refuses v1/v2 headers, contradictions, truncation, and overflow")
    func engramV3Refusals() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // Unsupported GGML type (e.g. IQ3_XXS) refused
        #expect(throws: EngramContainerError.self) {
            _ = try EngramRowPageContainer.ggmlLayout(
                tableRows: 10, rowValues: 256, ggmlType: .iq3_xxs)
        }

        let layout = try EngramRowPageContainer.ggmlLayout(
            tableRows: 35, rowValues: 256, ggmlType: .iq4_nl)
        let validHeader = EngramRowPageContainer.encodedGGMLHeader(layout)
        #expect(try EngramRowPageContainer.decodeGGMLHeader(validHeader) == layout)

        func assertHeaderRefused(_ mutate: (inout [UInt8]) -> Void) {
            var copy = validHeader
            mutate(&copy)
            #expect(throws: EngramContainerError.self) {
                _ = try EngramRowPageContainer.decodeGGMLHeader(copy)
            }
        }

        assertHeaderRefused { $0[0] = UInt8(ascii: "X") }  // bad magic
        assertHeaderRefused { self.storeUInt32(1, at: 8, in: &$0) }  // v1 refused by v3
        assertHeaderRefused { self.storeUInt32(2, at: 8, in: &$0) }  // v2 refused by v3
        assertHeaderRefused { self.storeUInt32(8, at: 44, in: &$0) }  // rowScaleBytes != 0
        assertHeaderRefused { self.storeUInt32(1, at: 72, in: &$0) }  // wrong weightDType
        assertHeaderRefused { self.storeUInt32(18, at: 76, in: &$0) }  // unsupported IQ3_XXS
        assertHeaderRefused { self.storeUInt32(250, at: 76, in: &$0) }  // unknown ggml_type
        assertHeaderRefused { self.storeUInt32(16, at: 80, in: &$0) }  // bad blockElements
        assertHeaderRefused { self.storeUInt32(99, at: 92, in: &$0) }  // bad blockBytes
        assertHeaderRefused { self.storeUInt32(27, at: 52, in: &$0) }  // rowsPerPage != densest
        assertHeaderRefused { self.storeUInt64(99, at: 56, in: &$0) }  // pageCount contradicts
        assertHeaderRefused { $0[EngramRowPageContainer.headerBytes - 1] = 1 }  // reserved byte
        // Hostile overflow: UInt64.max rows -> throws, never traps
        assertHeaderRefused {
            let maxRows = UInt64.max
            let pages = maxRows / 28 + (maxRows % 28 == 0 ? 0 : 1)
            self.storeUInt64(maxRows, at: 16, in: &$0)
            self.storeUInt64(maxRows, at: 32, in: &$0)
            self.storeUInt64(pages, at: 56, in: &$0)
        }

        // Truncated header, truncated payload, and overlong files refused with .truncated
        let path = dir.appendingPathComponent("valid.engrampage").path
        _ = try EngramRowPageContainer.writeGGML(path: path, layout: layout) { _ in
            Data(repeating: 0x42, count: layout.rowBytes)
        }
        let source = try Data(contentsOf: URL(fileURLWithPath: path))
        let shortHeaderURL = dir.appendingPathComponent("short-header.engrampage")
        try source.prefix(64).write(to: shortHeaderURL)
        do {
            _ = try EngramRowPageContainer.openGGML(path: shortHeaderURL.path)
            Issue.record("expected EngramContainerError.truncated for short header")
        } catch EngramContainerError.truncated(_, let expected, let actual) {
            #expect(expected == UInt64(EngramRowPageContainer.headerBytes))
            #expect(actual == 64)
        }
        for mutated in [source.dropLast(4096), source + Data(count: 4096)] {
            let badURL = dir.appendingPathComponent("len-\(mutated.count).engrampage")
            try mutated.write(to: badURL)
            do {
                _ = try EngramRowPageContainer.openGGML(path: badURL.path)
                Issue.record("expected EngramContainerError.truncated for wrong length")
            } catch EngramContainerError.truncated {
                // expected
            }
        }

        // Invalid descriptor surfaces StorageCoreError.posix(operation: "pread", code: EBADF)
        // rather than misreporting a POSIX error as truncation.
        do {
            _ = try EngramRowPageContainer.openGGML(fileDescriptor: -1, path: "<bad-fd>")
            Issue.record("expected StorageCoreError.posix for invalid descriptor")
        } catch StorageCoreError.posix(let operation, let errPath, let code) {
            #expect(operation == "pread")
            #expect(errPath == "<bad-fd>")
            #expect(code == EBADF)
        }
    }

    // MARK: - Cross-language Swift <-> Python byte-exact verification

    @Test("Swift writers match Python expb_v3.py and engram_v3.py whole-file SHA-256 byte for byte")
    func crossLanguageGoldenByteExactAgreement() throws {
        // Golden whole-file SHA-256 digests produced by
        // `Tools/gsq_rco/container/make_fixtures.py` through `expb_v3.py` and `engram_v3.py`.
        // Running this check directly in Swift guarantees byte-exact cross-language
        // agreement even when running in stripped source trees without fixture files.
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // 1. Qwen4-like EXPB v3 (IQ2_XXS / IQ2_XXS / IQ3_S)
        let qwenPath = dir.appendingPathComponent("qwen4.expb").path
        let qwenGate = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq2_xxs, rows: 4, cols: 256)
        let qwenUp = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq2_xxs, rows: 4, cols: 256)
        let qwenDown = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq3_s, rows: 4, cols: 256)
        _ = try ExpertBundleContainer.writeGGML(
            path: qwenPath, gate: qwenGate, up: qwenUp, down: qwenDown,
            expertCount: 2, contentKind: .checkpointDerived, includeDigests: true
        ) { e in
            (
                gate: deterministicBytes(count: try qwenGate.payloadBytes(), seed: 11 + e * 13),
                up: deterministicBytes(count: try qwenUp.payloadBytes(), seed: 29 + e * 13),
                down: deterministicBytes(count: try qwenDown.payloadBytes(), seed: 47 + e * 13)
            )
        }
        let qwenBytes = try Data(contentsOf: URL(fileURLWithPath: qwenPath))
        #expect(
            SHA256.hexString(SHA256.hash(qwenBytes))
                == "0915b599dc97e17b97d6ded7d1b3da3b41f8882be95430d19d701971796a1afe")

        // 2. V4.1-like EXPB v3 (IQ1_S / IQ1_M / IQ2_XXS)
        let v41Path = dir.appendingPathComponent("v41.expb").path
        let v41Gate = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq1_s, rows: 4, cols: 256)
        let v41Up = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq1_m, rows: 4, cols: 256)
        let v41Down = ExpertBundleContainer.GGMLProjectionSpec(ggmlType: .iq2_xxs, rows: 8, cols: 256)
        _ = try ExpertBundleContainer.writeGGML(
            path: v41Path, gate: v41Gate, up: v41Up, down: v41Down,
            expertCount: 2, contentKind: .checkpointDerived, includeDigests: true
        ) { e in
            (
                gate: deterministicBytes(count: try v41Gate.payloadBytes(), seed: 71 + e * 19),
                up: deterministicBytes(count: try v41Up.payloadBytes(), seed: 89 + e * 19),
                down: deterministicBytes(count: try v41Down.payloadBytes(), seed: 107 + e * 19)
            )
        }
        let v41Bytes = try Data(contentsOf: URL(fileURLWithPath: v41Path))
        #expect(
            SHA256.hexString(SHA256.hash(v41Bytes))
                == "a33ecae3b1eac9bfe92e78937ef375fb0f053a094b968772294c788d39a5f274")

        // 3. EngramRowPage v3 IQ4_NL (256-dim, 35 rows)
        let iq4Path = dir.appendingPathComponent("iq4nl.engrampage").path
        let iq4Layout = try EngramRowPageContainer.ggmlLayout(
            tableRows: 35, rowValues: 256, ggmlType: .iq4_nl)
        _ = try EngramRowPageContainer.writeGGML(path: iq4Path, layout: iq4Layout) { row in
            deterministicBytes(count: iq4Layout.rowBytes, seed: 131 + Int(row) * 7)
        }
        let iq4Bytes = try Data(contentsOf: URL(fileURLWithPath: iq4Path))
        #expect(
            SHA256.hexString(SHA256.hash(iq4Bytes))
                == "30fca00bd17f033a281f51bc280ddf2d45a02a187e6e48b716d7329ecd1ae681")

        // 4. EngramRowPage v3 Q8_0 (128-dim, 35 rows)
        let q8Path = dir.appendingPathComponent("q80.engrampage").path
        let q8Layout = try EngramRowPageContainer.ggmlLayout(
            tableRows: 35, rowValues: 128, ggmlType: .q8_0)
        _ = try EngramRowPageContainer.writeGGML(path: q8Path, layout: q8Layout) { row in
            deterministicBytes(count: q8Layout.rowBytes, seed: 173 + Int(row) * 5)
        }
        let q8Bytes = try Data(contentsOf: URL(fileURLWithPath: q8Path))
        #expect(
            SHA256.hexString(SHA256.hash(q8Bytes))
                == "a1f319b5e316b39445dfaa670403d5c07d926a516daddea04df1f819a47e2233")
    }

    @Test("Swift readers open and verify Python-generated EXPB v3 and EngramRowPage v3 disk fixtures")
    func pythonDiskFixturesRoundTrip() throws {
        let fixtureDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Tests/StorageCoreTests
            .deletingLastPathComponent()  // Tests
            .appendingPathComponent("Fixtures/gsq-rco")
        let manifestURL = fixtureDir.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            return
        }

        struct Manifest: Decodable {
            struct Projection: Decodable {
                let name: String
                let ggml_type: UInt32
                let ggml_type_name: String
                let rows: Int
                let cols: Int
                let offset_in_bundle: Int
                let payload_bytes: Int
            }
            struct ExpbFixture: Decodable {
                let file: String
                let sha256: String
                let format_version: UInt32
                let header_bytes: Int
                let feature_flags: UInt32
                let content_kind: UInt32
                let expert_count: Int
                let bundle_payload_bytes: Int
                let bundle_stride: Int
                let first_bundle_offset: UInt64
                let total_bytes: UInt64
                let header_prefix_hex: String
                let projections: [Projection]
                let expert_digests_sha256: [String]
                let expert_projection_sha256: [[String: String]]
            }
            struct SampleRow: Decodable {
                let row: UInt64
                let page_offset: UInt64
                let row_offset_in_page: Int
                let bytes_hex: String
            }
            struct EngramFixture: Decodable {
                let file: String
                let sha256: String
                let version: UInt32
                let table_rows: UInt64
                let row_base: UInt64
                let part_rows: UInt64
                let row_values: Int
                let ggml_type: UInt32
                let ggml_type_name: String
                let row_bytes: Int
                let page_bytes: Int
                let rows_per_page: Int
                let pad_bytes_per_page: Int
                let page_count: UInt64
                let first_page_offset: UInt64
                let part_index: Int
                let total_bytes: UInt64
                let header_prefix_hex: String
                let sample_rows: [SampleRow]
            }
            let expb_v3: [ExpbFixture]
            let engram_v3: [EngramFixture]
        }

        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        #expect(manifest.expb_v3.count == 2)
        #expect(manifest.engram_v3.count == 2)

        for entry in manifest.expb_v3 {
            let fileURL = fixtureDir.appendingPathComponent(entry.file)
            let rawFile = try Data(contentsOf: fileURL)
            #expect(SHA256.hexString(SHA256.hash(rawFile)) == entry.sha256)

            let layout = try ExpertBundleContainer.openGGML(path: fileURL.path)
            #expect(layout.formatVersion == entry.format_version)
            #expect(layout.headerBytes == entry.header_bytes)
            #expect(layout.featureFlags.rawValue == entry.feature_flags)
            #expect(layout.contentKind.rawValue == entry.content_kind)
            #expect(layout.expertCount == entry.expert_count)
            #expect(layout.bundlePayloadBytes == entry.bundle_payload_bytes)
            #expect(layout.bundleStride == entry.bundle_stride)
            #expect(layout.firstBundleOffset == entry.first_bundle_offset)
            #expect(layout.totalBytes == entry.total_bytes)

            let encoded = ExpertBundleContainer.encodedGGMLHeader(layout)
            let prefixLen = entry.header_prefix_hex.count / 2
            #expect(hex(encoded.prefix(prefixLen)) == entry.header_prefix_hex)

            for (proj, exp) in zip(layout.projections, entry.projections) {
                #expect(proj.slot.name == exp.name)
                #expect(proj.ggmlType.rawValue == exp.ggml_type)
                #expect(proj.ggmlType.name == exp.ggml_type_name)
                #expect(proj.rows == exp.rows)
                #expect(proj.cols == exp.cols)
                #expect(proj.offsetInBundle == exp.offset_in_bundle)
                #expect(proj.payloadBytes == exp.payload_bytes)
            }

            let fd = Darwin.open(fileURL.path, O_RDONLY | O_CLOEXEC)
            #expect(fd >= 0)
            defer { if fd >= 0 { close(fd) } }
            for e in 0..<layout.expertCount {
                let raw = try ExpertBundleContainer.readGGMLBundle(
                    fileDescriptor: fd, path: fileURL.path, layout: layout, expert: e)
                try raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) throws -> Void in
                    try ExpertBundleContainer.verifyExpertDigest(buf, layout: layout, expert: e)
                }
                #expect(SHA256.hexString(SHA256.hash(raw)) == entry.expert_digests_sha256[e])
                for proj in layout.projections {
                    let slice = Array(
                        raw[proj.offsetInBundle..<(proj.offsetInBundle + proj.payloadBytes)])
                    #expect(
                        SHA256.hexString(SHA256.hash(slice))
                            == entry.expert_projection_sha256[e][proj.slot.name])
                }
            }
        }

        for entry in manifest.engram_v3 {
            let fileURL = fixtureDir.appendingPathComponent(entry.file)
            let rawFile = try Data(contentsOf: fileURL)
            #expect(SHA256.hexString(SHA256.hash(rawFile)) == entry.sha256)

            let layout = try EngramRowPageContainer.openGGML(path: fileURL.path)
            #expect(layout.tableRows == entry.table_rows)
            #expect(layout.rowBase == entry.row_base)
            #expect(layout.partRows == entry.part_rows)
            #expect(layout.rowValues == entry.row_values)
            #expect(layout.ggmlType.rawValue == entry.ggml_type)
            #expect(layout.ggmlType.name == entry.ggml_type_name)
            #expect(layout.rowBytes == entry.row_bytes)
            #expect(layout.pageBytes == entry.page_bytes)
            #expect(layout.rowsPerPage == entry.rows_per_page)
            #expect(layout.padBytesPerPage == entry.pad_bytes_per_page)
            #expect(layout.pageCount == entry.page_count)
            #expect(layout.firstPageOffset == entry.first_page_offset)
            #expect(layout.partIndex == entry.part_index)
            #expect(layout.totalBytes == entry.total_bytes)

            let encoded = EngramRowPageContainer.encodedGGMLHeader(layout)
            let prefixLen = entry.header_prefix_hex.count / 2
            #expect(hex(encoded.prefix(prefixLen)) == entry.header_prefix_hex)

            let fd = Darwin.open(fileURL.path, O_RDONLY | O_CLOEXEC)
            #expect(fd >= 0)
            defer { if fd >= 0 { close(fd) } }
            for sample in entry.sample_rows {
                let loc = try layout.locate(row: sample.row)
                #expect(loc.pageOffset == sample.page_offset)
                #expect(loc.rowOffsetInPage == sample.row_offset_in_page)
                let row = try EngramRowPageContainer.readGGMLRow(
                    fileDescriptor: fd, path: fileURL.path, layout: layout, row: sample.row)
                #expect(row.bytes == decodeHex(sample.bytes_hex))
            }
        }
    }

    #if os(macOS)
    @Test("Swift StorageCore reads EXPB v3 and EngramRowPage v3 files emitted by Qwen4 GSQ builder")
    func qwen4GSQBuilderEndToEndRoundTrip() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Tests/StorageCoreTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // repo root
        let scriptURL = repoRoot
            .appendingPathComponent("Tools/gsq_rco/test_build_qwen4_gsq_artifact.py")
        guard FileManager.default.fileExists(atPath: scriptURL.path) else {
            // Public export excludes Tools/gsq_rco; skip cleanly there.
            return
        }

        let workDir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: workDir) }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["python3", scriptURL.path, "--emit-fixture", workDir.path]
        let stderrPipe = Pipe()
        process.standardOutput = FileHandle.nullDevice
        process.standardError = stderrPipe
        try process.run()
        let stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let stderrText = String(decoding: stderrData, as: UTF8.self)
        #expect(process.terminationStatus == 0, "fixture emitter failed: \(stderrText)")

        struct SampleRow: Decodable {
            let row: UInt64
            let bytes_hex: String
        }
        struct FixtureSummary: Decodable {
            let container_dir: String
            let expb_files: [String]
            let engram_file: String
            let engram_sample_rows: [SampleRow]
            let layer00_expert0_gate_sha256: String
            let layer00_expert3_down_sha256: String
            let mtp00_expert2_up_sha256: String
        }

        let summaryData = try Data(
            contentsOf: workDir.appendingPathComponent("fixture_summary.json"))
        let summary = try JSONDecoder().decode(FixtureSummary.self, from: summaryData)
        let containerURL = URL(fileURLWithPath: summary.container_dir)

        // Verify manifest header fields
        let manifestData = try Data(
            contentsOf: containerURL.appendingPathComponent("manifest.json"))
        let manifestObj = try #require(
            try JSONSerialization.jsonObject(with: manifestData) as? [String: Any])
        #expect(manifestObj["format"] as? String == "qwen4_moe_container")
        #expect(manifestObj["format_version"] as? Int == 3)
        let sourceObj = try #require(manifestObj["source"] as? [String: Any])
        #expect(sourceObj["layout"] as? String == "gguf")

        // Verify every emitted EXPB v3 file (layer00..layer03 + mtp00) via StorageCore
        #expect(summary.expb_files.count == 5)
        for rel in summary.expb_files {
            let fileURL = containerURL.appendingPathComponent(rel)
            #expect(try ExpertBundleContainer.peekVersion(path: fileURL.path) == 3)
            let layout = try ExpertBundleContainer.openGGML(path: fileURL.path)
            #expect(layout.formatVersion == 3)
            #expect(layout.featureFlags == [.ggmlSuperblock, .expertDigests])
            #expect(layout.expertCount == 4)

            let fd = Darwin.open(fileURL.path, O_RDONLY | O_CLOEXEC)
            #expect(fd >= 0)
            defer { if fd >= 0 { close(fd) } }
            for e in 0..<layout.expertCount {
                let raw = try ExpertBundleContainer.readGGMLBundle(
                    fileDescriptor: fd, path: fileURL.path, layout: layout, expert: e)
                try raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) throws -> Void in
                    try ExpertBundleContainer.verifyExpertDigest(buf, layout: layout, expert: e)
                }
                if rel == "layer00/layer00-experts.expb", e == 0 {
                    let g = Array(
                        raw[layout.gate.offsetInBundle..<(layout.gate.offsetInBundle + layout.gate.payloadBytes)])
                    #expect(SHA256.hexString(SHA256.hash(g)) == summary.layer00_expert0_gate_sha256)
                }
                if rel == "layer00/layer00-experts.expb", e == 3 {
                    let d = Array(
                        raw[layout.down.offsetInBundle..<(layout.down.offsetInBundle + layout.down.payloadBytes)])
                    #expect(SHA256.hexString(SHA256.hash(d)) == summary.layer00_expert3_down_sha256)
                }
                if rel == "mtp00/mtp00-experts.expb", e == 2 {
                    let u = Array(
                        raw[layout.up.offsetInBundle..<(layout.up.offsetInBundle + layout.up.payloadBytes)])
                    #expect(SHA256.hexString(SHA256.hash(u)) == summary.mtp00_expert2_up_sha256)
                }
            }
        }

        // Verify emitted MNRNENG1 v3 Q8_0 file (136 B/row, 30 rows/page) via StorageCore
        let engramURL = containerURL.appendingPathComponent(summary.engram_file)
        let engramLayout = try EngramRowPageContainer.openGGML(path: engramURL.path)
        #expect(engramLayout.ggmlType == .q8_0)
        #expect(engramLayout.rowValues == 128)
        #expect(engramLayout.rowBytes == 136)
        #expect(engramLayout.rowsPerPage == 30)
        #expect(engramLayout.pageBytes == 4096)
        #expect(engramLayout.padBytesPerPage == 16)

        let engramFD = Darwin.open(engramURL.path, O_RDONLY | O_CLOEXEC)
        #expect(engramFD >= 0)
        defer { if engramFD >= 0 { close(engramFD) } }
        for sample in summary.engram_sample_rows {
            let row = try EngramRowPageContainer.readGGMLRow(
                fileDescriptor: engramFD, path: engramURL.path, layout: engramLayout, row: sample.row)
            #expect(row.bytes == decodeHex(sample.bytes_hex))
        }
    }
    #endif
}

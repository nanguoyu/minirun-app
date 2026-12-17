import Darwin
import Foundation
import Testing

@testable import StorageCore

@Suite("ExpertBundleContainer")
struct ExpertBundleContainerTests {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("expert-bundle-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func makeBytes(count: Int, seed: UInt8) -> Data {
        var bytes = [UInt8](repeating: 0, count: count)
        for index in 0..<count {
            bytes[index] = seed &+ UInt8(truncatingIfNeeded: index &* 31 &+ (index >> 4))
        }
        return Data(bytes)
    }

    @Test("Write, open, preadv scatter, and SHA-256 round-trip with Qwen4-like mixed bit widths")
    func roundTripMixedAffine() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("layer00-experts.bundle").path

        // 4-bit gate/up and 5-bit down, affine bfloat16 scales + biases,
        // non-16 KiB payload to also exercise trailing zero-padding to 16 KiB.
        let gate = TileGeometry(
            rows: 32, cols: 128, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        let up = TileGeometry(
            rows: 32, cols: 128, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        let down = TileGeometry(
            rows: 128, cols: 64, groupSize: 64, bits: 5, quantMode: .affine, scaleDType: .bfloat16)

        let expertCount = 4
        var expected: [(
            gate: ExpertBundleContainer.ProjectionPayload,
            up: ExpertBundleContainer.ProjectionPayload,
            down: ExpertBundleContainer.ProjectionPayload
        )] = []
        for expert in 0..<expertCount {
            let base = UInt8(expert * 17 + 3)
            expected.append((
                gate: .init(
                    packed: makeBytes(count: gate.packedBytes, seed: base),
                    scales: makeBytes(count: gate.scaleBytes, seed: base &+ 1),
                    biases: makeBytes(count: gate.biasBytes, seed: base &+ 2)),
                up: .init(
                    packed: makeBytes(count: up.packedBytes, seed: base &+ 3),
                    scales: makeBytes(count: up.scaleBytes, seed: base &+ 4),
                    biases: makeBytes(count: up.biasBytes, seed: base &+ 5)),
                down: .init(
                    packed: makeBytes(count: down.packedBytes, seed: base &+ 6),
                    scales: makeBytes(count: down.scaleBytes, seed: base &+ 7),
                    biases: makeBytes(count: down.biasBytes, seed: base &+ 8))
            ))
        }

        let written = try ExpertBundleContainer.write(
            path: path,
            gate: gate,
            up: up,
            down: down,
            expertCount: expertCount,
            contentKind: .checkpointDerived,
            includeDigests: true
        ) { expected[$0] }

        #expect(written.headerBytes == ExpertBundleContainer.regionAlignment)
        #expect(written.firstBundleOffset == UInt64(ExpertBundleContainer.regionAlignment))
        #expect(written.bundleStride % ExpertBundleContainer.regionAlignment == 0)
        #expect(written.bundleStride > written.bundlePayloadBytes)
        #expect(written.gate.offsetInBundle == 0)
        #expect(written.up.offsetInBundle == written.gate.payloadBytes)
        #expect(written.down.offsetInBundle == written.gate.payloadBytes + written.up.payloadBytes)
        #expect(written.expertDigests?.count == expertCount)

        let reopened = try ExpertBundleContainer.open(path: path)
        #expect(reopened == written)

        // Verify trailing zero padding on disk and 9-iovec preadv scatter + digest check.
        let fd = Darwin.open(path, O_RDONLY)
        #expect(fd >= 0)
        defer { if fd >= 0 { close(fd) } }

        let fileData = try Data(contentsOf: URL(fileURLWithPath: path))
        #expect(UInt64(fileData.count) == reopened.totalBytes)

        for expert in 0..<expertCount {
            let start = Int(reopened.bundleOffset(expert))
            let padStart = start + reopened.bundlePayloadBytes
            let padEnd = start + reopened.bundleStride
            #expect(fileData[padStart..<padEnd].allSatisfy { $0 == 0 })

            var gP = [UInt8](repeating: 0, count: gate.packedBytes)
            var gS = [UInt8](repeating: 0, count: gate.scaleBytes)
            var gB = [UInt8](repeating: 0, count: gate.biasBytes)
            var uP = [UInt8](repeating: 0, count: up.packedBytes)
            var uS = [UInt8](repeating: 0, count: up.scaleBytes)
            var uB = [UInt8](repeating: 0, count: up.biasBytes)
            var dP = [UInt8](repeating: 0, count: down.packedBytes)
            var dS = [UInt8](repeating: 0, count: down.scaleBytes)
            var dB = [UInt8](repeating: 0, count: down.biasBytes)

            try gP.withUnsafeMutableBytes { gPBuf in
                try gS.withUnsafeMutableBytes { gSBuf in
                    try gB.withUnsafeMutableBytes { gBBuf in
                        try uP.withUnsafeMutableBytes { uPBuf in
                            try uS.withUnsafeMutableBytes { uSBuf in
                                try uB.withUnsafeMutableBytes { uBBuf in
                                    try dP.withUnsafeMutableBytes { dPBuf in
                                        try dS.withUnsafeMutableBytes { dSBuf in
                                            try dB.withUnsafeMutableBytes { dBBuf in
                                                var iov = [
                                                    iovec(iov_base: gPBuf.baseAddress, iov_len: gPBuf.count),
                                                    iovec(iov_base: gSBuf.baseAddress, iov_len: gSBuf.count),
                                                    iovec(iov_base: gBBuf.baseAddress, iov_len: gBBuf.count),
                                                    iovec(iov_base: uPBuf.baseAddress, iov_len: uPBuf.count),
                                                    iovec(iov_base: uSBuf.baseAddress, iov_len: uSBuf.count),
                                                    iovec(iov_base: uBBuf.baseAddress, iov_len: uBBuf.count),
                                                    iovec(iov_base: dPBuf.baseAddress, iov_len: dPBuf.count),
                                                    iovec(iov_base: dSBuf.baseAddress, iov_len: dSBuf.count),
                                                    iovec(iov_base: dBBuf.baseAddress, iov_len: dBBuf.count),
                                                ]
                                                let got = iov.withUnsafeMutableBufferPointer { buf in
                                                    preadv(
                                                        fd, buf.baseAddress, Int32(buf.count),
                                                        off_t(reopened.bundleOffset(expert)))
                                                }
                                                #expect(got == reopened.bundlePayloadBytes)
                                                try ExpertBundleContainer.verifyExpertDigest(
                                                    segments: [
                                                        UnsafeRawBufferPointer(gPBuf),
                                                        UnsafeRawBufferPointer(gSBuf),
                                                        UnsafeRawBufferPointer(gBBuf),
                                                        UnsafeRawBufferPointer(uPBuf),
                                                        UnsafeRawBufferPointer(uSBuf),
                                                        UnsafeRawBufferPointer(uBBuf),
                                                        UnsafeRawBufferPointer(dPBuf),
                                                        UnsafeRawBufferPointer(dSBuf),
                                                        UnsafeRawBufferPointer(dBBuf),
                                                    ],
                                                    layout: reopened,
                                                    expert: expert)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            #expect(Data(gP) == expected[expert].gate.packed)
            #expect(Data(gS) == expected[expert].gate.scales)
            #expect(Data(gB) == expected[expert].gate.biases)
            #expect(Data(uP) == expected[expert].up.packed)
            #expect(Data(uS) == expected[expert].up.scales)
            #expect(Data(uB) == expected[expert].up.biases)
            #expect(Data(dP) == expected[expert].down.packed)
            #expect(Data(dS) == expected[expert].down.scales)
            #expect(Data(dB) == expected[expert].down.biases)
        }
    }

    @Test("Header expands beyond 16 KiB cleanly when digest table exceeds one page")
    func multiPageDigestHeader() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("many-experts.bundle").path

        let geom = TileGeometry(
            rows: 4, cols: 64, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        let expertCount = 520  // 256 + 520 * 32 = 16896 > 16384 -> headerBytes = 32768
        let payload = ExpertBundleContainer.ProjectionPayload(
            packed: Data(repeating: 0x5A, count: geom.packedBytes),
            scales: Data(repeating: 0x3C, count: geom.scaleBytes),
            biases: Data(repeating: 0x00, count: geom.biasBytes))

        let written = try ExpertBundleContainer.write(
            path: path, gate: geom, up: geom, down: geom,
            expertCount: expertCount, includeDigests: true
        ) { _ in (payload, payload, payload) }

        #expect(written.headerBytes == 2 * ExpertBundleContainer.regionAlignment)
        let reopened = try ExpertBundleContainer.open(path: path)
        #expect(reopened == written)
    }

    @Test("Refuses bad magic, unsupported version, unknown flags, truncation, and digest mismatch")
    func refusals() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("valid.bundle").path

        let geom = TileGeometry(
            rows: 8, cols: 64, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        let payload = ExpertBundleContainer.ProjectionPayload(
            packed: makeBytes(count: geom.packedBytes, seed: 11),
            scales: makeBytes(count: geom.scaleBytes, seed: 22),
            biases: makeBytes(count: geom.biasBytes, seed: 33))

        let layout = try ExpertBundleContainer.write(
            path: path, gate: geom, up: geom, down: geom,
            expertCount: 2, includeDigests: true
        ) { _ in (payload, payload, payload) }

        let validBytes = try Data(contentsOf: URL(fileURLWithPath: path))

        func writeVariant(_ name: String, mutate: (inout Data) -> Void) throws -> String {
            var copy = validBytes
            mutate(&copy)
            let url = dir.appendingPathComponent(name)
            try copy.write(to: url)
            return url.path
        }

        // Bad magic
        let badMagicPath = try writeVariant("bad-magic.bundle") { $0[0] = UInt8(ascii: "X") }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badMagicPath)
        }

        // Unsupported version
        let badVersionPath = try writeVariant("bad-version.bundle") { $0[4] = 99 }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badVersionPath)
        }

        // Unknown feature flag (bit 7)
        let badFlagPath = try writeVariant("bad-flag.bundle") { $0[12] |= 0x80 }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badFlagPath)
        }

        // Non-zero reserved word (reserved0 at byte 28)
        let badReservedPath = try writeVariant("bad-reserved.bundle") { $0[28] = 1 }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badReservedPath)
        }

        // Truncated header (< 256 B)
        let truncHeaderPath = try writeVariant("trunc-header.bundle") { $0 = $0.prefix(64) }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: truncHeaderPath)
        }

        // Truncated payload
        let truncPayloadPath = try writeVariant("trunc-payload.bundle") { $0 = $0.dropLast(1) }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: truncPayloadPath)
        }

        // Corrupted bundlePayloadBytes contradicting geometry (byte 32)
        let badPayloadLenPath = try writeVariant("bad-payload-len.bundle") { $0[32] ^= 1 }
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badPayloadLenPath)
        }

        // Digest mismatch on 1-bit flip
        var corrupted = Data(
            validBytes[
                Int(layout.bundleOffset(0))..<(Int(layout.bundleOffset(0)) + layout.bundlePayloadBytes)
            ])
        corrupted[0] ^= 0x01
        #expect(throws: ExpertBundleContainerError.self) {
            try corrupted.withUnsafeBytes {
                try ExpertBundleContainer.verifyExpertDigest($0, layout: layout, expert: 0)
            }
        }

        // Out-of-range expert index
        #expect(throws: ExpertBundleContainerError.self) {
            try corrupted.withUnsafeBytes {
                try ExpertBundleContainer.verifyExpertDigest($0, layout: layout, expert: 2)
            }
        }

        // No digests carried -> contentKindMismatch
        let noDigestPath = dir.appendingPathComponent("no-digest.bundle").path
        let noDigestLayout = try ExpertBundleContainer.write(
            path: noDigestPath, gate: geom, up: geom, down: geom,
            expertCount: 1, includeDigests: false
        ) { _ in (payload, payload, payload) }
        #expect(noDigestLayout.expertDigests == nil)
        #expect(throws: ExpertBundleContainerError.self) {
            try corrupted.withUnsafeBytes {
                try ExpertBundleContainer.verifyExpertDigest($0, layout: noDigestLayout, expert: 0)
            }
        }
    }

    @Test("EXPB v2 round-trip for explicit affine, biasless MXFP4, and 2-D Block-FP8")
    func roundTripV2Modes() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        // 1. Explicit v2 affine
        let affinePath = dir.appendingPathComponent("v2-affine.bundle").path
        let affineGeom = TileGeometry(
            rows: 32, cols: 128, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        let affinePayload = ExpertBundleContainer.ProjectionPayload(
            packed: makeBytes(count: affineGeom.packedBytes, seed: 5),
            scales: makeBytes(count: affineGeom.scaleBytes, seed: 6),
            biases: makeBytes(count: affineGeom.biasBytes, seed: 7))
        let affineWritten = try ExpertBundleContainer.write(
            path: affinePath, gate: affineGeom, up: affineGeom, down: affineGeom,
            expertCount: 2, includeDigests: true, formatVersion: 2
        ) { _ in (affinePayload, affinePayload, affinePayload) }
        #expect(affineWritten.formatVersion == 2)
        #expect(!affineWritten.featureFlags.contains(.blockScales2D))
        let affineReopened = try ExpertBundleContainer.open(path: affinePath)
        #expect(affineReopened == affineWritten)

        // 2. Biasless MXFP4 (auto-selects v2, 6-iovec preadv, biasBytes == 0)
        let mxfp4Path = dir.appendingPathComponent("v2-mxfp4.bundle").path
        let mxfp4Gate = TileGeometry(
            rows: 64, cols: 256, groupSize: 32, bits: 4, quantMode: .mxfp4, scaleDType: .uint8E8M0)
        let mxfp4Up = TileGeometry(
            rows: 64, cols: 256, groupSize: 32, bits: 4, quantMode: .mxfp4, scaleDType: .uint8E8M0)
        let mxfp4Down = TileGeometry(
            rows: 256, cols: 64, groupSize: 32, bits: 4, quantMode: .mxfp4, scaleDType: .uint8E8M0)
        let mxfp4Expected: [(
            gate: ExpertBundleContainer.ProjectionPayload,
            up: ExpertBundleContainer.ProjectionPayload,
            down: ExpertBundleContainer.ProjectionPayload
        )] = (0..<3).map { e in
            let s = UInt8(e * 23 + 1)
            return (
                gate: .init(
                    packed: makeBytes(count: mxfp4Gate.packedBytes, seed: s),
                    scales: makeBytes(count: mxfp4Gate.scaleBytes, seed: s &+ 1)),
                up: .init(
                    packed: makeBytes(count: mxfp4Up.packedBytes, seed: s &+ 2),
                    scales: makeBytes(count: mxfp4Up.scaleBytes, seed: s &+ 3)),
                down: .init(
                    packed: makeBytes(count: mxfp4Down.packedBytes, seed: s &+ 4),
                    scales: makeBytes(count: mxfp4Down.scaleBytes, seed: s &+ 5))
            )
        }
        let mxfp4Written = try ExpertBundleContainer.write(
            path: mxfp4Path, gate: mxfp4Gate, up: mxfp4Up, down: mxfp4Down,
            expertCount: mxfp4Expected.count, includeDigests: true
        ) { mxfp4Expected[$0] }
        #expect(mxfp4Written.formatVersion == 2)
        #expect(!mxfp4Written.featureFlags.contains(.blockScales2D))
        #expect(mxfp4Written.gate.biasBytes == 0)
        #expect(mxfp4Written.gate.biasOffsetInBundle == nil)
        #expect(mxfp4Written.up.biasBytes == 0)
        #expect(mxfp4Written.down.biasBytes == 0)
        let mxfp4Reopened = try ExpertBundleContainer.open(path: mxfp4Path)
        #expect(mxfp4Reopened == mxfp4Written)

        // 6-iovec preadv scatter + digest check for MXFP4
        let mxfp4Fd = Darwin.open(mxfp4Path, O_RDONLY)
        #expect(mxfp4Fd >= 0)
        defer { if mxfp4Fd >= 0 { close(mxfp4Fd) } }
        for expert in 0..<mxfp4Expected.count {
            var gP = [UInt8](repeating: 0, count: mxfp4Gate.packedBytes)
            var gS = [UInt8](repeating: 0, count: mxfp4Gate.scaleBytes)
            var uP = [UInt8](repeating: 0, count: mxfp4Up.packedBytes)
            var uS = [UInt8](repeating: 0, count: mxfp4Up.scaleBytes)
            var dP = [UInt8](repeating: 0, count: mxfp4Down.packedBytes)
            var dS = [UInt8](repeating: 0, count: mxfp4Down.scaleBytes)
            try gP.withUnsafeMutableBytes { gPB in
                try gS.withUnsafeMutableBytes { gSB in
                    try uP.withUnsafeMutableBytes { uPB in
                        try uS.withUnsafeMutableBytes { uSB in
                            try dP.withUnsafeMutableBytes { dPB in
                                try dS.withUnsafeMutableBytes { dSB in
                                    var iov = [
                                        iovec(iov_base: gPB.baseAddress, iov_len: gPB.count),
                                        iovec(iov_base: gSB.baseAddress, iov_len: gSB.count),
                                        iovec(iov_base: uPB.baseAddress, iov_len: uPB.count),
                                        iovec(iov_base: uSB.baseAddress, iov_len: uSB.count),
                                        iovec(iov_base: dPB.baseAddress, iov_len: dPB.count),
                                        iovec(iov_base: dSB.baseAddress, iov_len: dSB.count),
                                    ]
                                    let got = iov.withUnsafeMutableBufferPointer { buf in
                                        preadv(
                                            mxfp4Fd, buf.baseAddress, Int32(buf.count),
                                            off_t(mxfp4Reopened.bundleOffset(expert)))
                                    }
                                    #expect(got == mxfp4Reopened.bundlePayloadBytes)
                                    try ExpertBundleContainer.verifyExpertDigest(
                                        segments: [
                                            UnsafeRawBufferPointer(gPB),
                                            UnsafeRawBufferPointer(gSB),
                                            UnsafeRawBufferPointer(uPB),
                                            UnsafeRawBufferPointer(uSB),
                                            UnsafeRawBufferPointer(dPB),
                                            UnsafeRawBufferPointer(dSB),
                                        ],
                                        layout: mxfp4Reopened, expert: expert)
                                }
                            }
                        }
                    }
                }
            }
            #expect(Data(gP) == mxfp4Expected[expert].gate.packed)
            #expect(Data(gS) == mxfp4Expected[expert].gate.scales)
            #expect(Data(uP) == mxfp4Expected[expert].up.packed)
            #expect(Data(uS) == mxfp4Expected[expert].up.scales)
            #expect(Data(dP) == mxfp4Expected[expert].down.packed)
            #expect(Data(dS) == mxfp4Expected[expert].down.scales)
        }

        // 3. 2-D Block-FP8 (32x32 and 128x128 mixed block scales, auto-selects v2 + blockScales2D)
        let fp8Path = dir.appendingPathComponent("v2-block-fp8.bundle").path
        let fp8Gate = TileGeometry(
            rows: 64, cols: 128, groupSize: 32, bits: 8, quantMode: .fp8E4M3Block,
            scaleDType: .uint8E8M0, scaleBlockRows: 32)
        let fp8Up = TileGeometry(
            rows: 128, cols: 128, groupSize: 128, bits: 8, quantMode: .fp8E4M3Block,
            scaleDType: .uint8E8M0, scaleBlockRows: 128)
        let fp8Down = TileGeometry(
            rows: 128, cols: 64, groupSize: 32, bits: 8, quantMode: .fp8E4M3Block,
            scaleDType: .uint8E8M0, scaleBlockRows: 32)
        let fp8Written = try ExpertBundleContainer.write(
            path: fp8Path, gate: fp8Gate, up: fp8Up, down: fp8Down,
            expertCount: 2, includeDigests: true
        ) { e in
            let s = UInt8(e * 41 + 9)
            return (
                gate: .init(
                    packed: makeBytes(count: fp8Gate.packedBytes, seed: s),
                    scales: makeBytes(count: fp8Gate.scaleBytes, seed: s &+ 1)),
                up: .init(
                    packed: makeBytes(count: fp8Up.packedBytes, seed: s &+ 2),
                    scales: makeBytes(count: fp8Up.scaleBytes, seed: s &+ 3)),
                down: .init(
                    packed: makeBytes(count: fp8Down.packedBytes, seed: s &+ 4),
                    scales: makeBytes(count: fp8Down.scaleBytes, seed: s &+ 5))
            )
        }
        #expect(fp8Written.formatVersion == 2)
        #expect(fp8Written.featureFlags.contains(.blockScales2D))
        #expect(fp8Written.gate.geometry.scaleBlockRows == 32)
        #expect(fp8Written.up.geometry.scaleBlockRows == 128)
        #expect(fp8Written.down.geometry.scaleBlockRows == 32)
        #expect(fp8Written.gate.scaleBytes == 2 * 4)  // (64/32) * (128/32)
        #expect(fp8Written.up.scaleBytes == 1 * 1)  // (128/128) * (128/128)
        #expect(fp8Written.down.scaleBytes == 4 * 2)  // (128/32) * (64/32)
        let fp8Reopened = try ExpertBundleContainer.open(path: fp8Path)
        #expect(fp8Reopened == fp8Written)
    }

    @Test("EXPB v2 refuses malformed 2-D block scale geometries and headers")
    func v2Refusals() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let goodFP8 = TileGeometry(
            rows: 64, cols: 128, groupSize: 32, bits: 8, quantMode: .fp8E4M3Block,
            scaleDType: .uint8E8M0, scaleBlockRows: 32)

        // 2-D block mode with scaleBlockRows == 1 is refused.
        let badFP8One = TileGeometry(
            rows: 64, cols: 128, groupSize: 32, bits: 8, quantMode: .fp8E4M3Block,
            scaleDType: .uint8E8M0, scaleBlockRows: 1)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.layout(
                gate: badFP8One, up: goodFP8, down: goodFP8, expertCount: 1)
        }

        // 1-D mode with scaleBlockRows > 1 is refused.
        let badMXFP4Block = TileGeometry(
            rows: 64, cols: 128, groupSize: 32, bits: 4, quantMode: .mxfp4,
            scaleDType: .uint8E8M0, scaleBlockRows: 32)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.layout(
                gate: badMXFP4Block, up: goodFP8, down: goodFP8, expertCount: 1)
        }

        // rows not divisible by scaleBlockRows is refused.
        let badDiv = TileGeometry(
            rows: 48, cols: 128, groupSize: 32, bits: 8, quantMode: .fp8E4M3Block,
            scaleDType: .uint8E8M0, scaleBlockRows: 32)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.layout(
                gate: badDiv, up: goodFP8, down: goodFP8, expertCount: 1)
        }

        // Requesting v1 for 2-D block scales is refused.
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.layout(
                gate: goodFP8, up: goodFP8, down: goodFP8, expertCount: 1, formatVersion: 1)
        }

        // Corrupting reserved4 (byte 252) or scaleBlockRows in v2 header is refused on open.
        let validPath = dir.appendingPathComponent("valid-v2.bundle").path
        let payload = ExpertBundleContainer.ProjectionPayload(
            packed: Data(repeating: 0x11, count: goodFP8.packedBytes),
            scales: Data(repeating: 0x7F, count: goodFP8.scaleBytes))
        _ = try ExpertBundleContainer.write(
            path: validPath, gate: goodFP8, up: goodFP8, down: goodFP8,
            expertCount: 1, includeDigests: true
        ) { _ in (payload, payload, payload) }
        let validBytes = try Data(contentsOf: URL(fileURLWithPath: validPath))

        var badReserved4 = validBytes
        badReserved4[252] = 1
        let badReserved4Path = dir.appendingPathComponent("bad-reserved4.bundle")
        try badReserved4.write(to: badReserved4Path)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badReserved4Path.path)
        }

        // Corrupting gate scaleBlockRows (byte 240) to 16 contradicts declared scaleBytes.
        var badSBR = validBytes
        badSBR[240] = 16
        let badSBRPath = dir.appendingPathComponent("bad-sbr.bundle")
        try badSBR.write(to: badSBRPath)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badSBRPath.path)
        }

        // Setting blockScales2D flag in a v1 header is refused.
        let v1Path = dir.appendingPathComponent("v1.bundle").path
        let v1Geom = TileGeometry(
            rows: 8, cols: 64, groupSize: 64, bits: 4, quantMode: .affine, scaleDType: .bfloat16)
        let v1Payload = ExpertBundleContainer.ProjectionPayload(
            packed: Data(repeating: 1, count: v1Geom.packedBytes),
            scales: Data(repeating: 2, count: v1Geom.scaleBytes),
            biases: Data(repeating: 3, count: v1Geom.biasBytes))
        _ = try ExpertBundleContainer.write(
            path: v1Path, gate: v1Geom, up: v1Geom, down: v1Geom,
            expertCount: 1, includeDigests: false
        ) { _ in (v1Payload, v1Payload, v1Payload) }
        var badV1Flag = try Data(contentsOf: URL(fileURLWithPath: v1Path))
        badV1Flag[12] |= UInt8(ExpertBundleContainer.FeatureFlags.blockScales2D.rawValue)
        let badV1FlagPath = dir.appendingPathComponent("bad-v1-flag.bundle")
        try badV1Flag.write(to: badV1FlagPath)
        #expect(throws: ExpertBundleContainerError.self) {
            _ = try ExpertBundleContainer.open(path: badV1FlagPath.path)
        }
    }
}

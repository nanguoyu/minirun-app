import Darwin
import Foundation

/// Single-plane heterogeneous GGML superblock mode of `EXPB` (format version 3).
///
/// ## On-disk layout
///
/// ```text
/// [ fixed header (256 B) | optional per-expert SHA-256 table (expertCount * 32 B) | zero pad to 16 KiB ]
/// [ expert 0: gate(raw GGML blocks) | up(raw GGML blocks) | down(raw GGML blocks) | zero pad to 16 KiB ]
/// [ expert 1: gate(raw GGML blocks) | up(raw GGML blocks) | down(raw GGML blocks) | zero pad to 16 KiB ]
/// ...
/// ```
///
/// Each projection (`gate`, `up`, `down`) stores its own ``GGMLQuantType`` so
/// mixed-precision layers (for example Qwen4 `IQ2_XXS`/`IQ2_XXS`/`IQ3_S` or
/// DeepSeek V4.1 `IQ1_S`/`IQ1_S`/`IQ2_XXS`) pack into one contiguous record
/// readable with a single `pread` of `bundlePayloadBytes`.
///
/// ## Fixed header (256 bytes, little-endian)
///
/// Bytes `0..<72` match v1/v2 with `formatVersion = 3` and
/// ``ExpertBundleContainer/FeatureFlags/ggmlSuperblock`` (`1 << 2`) set in
/// `featureFlags`. Bytes `72..<240` hold three 56-byte projection descriptors
/// in `[gate, up, down]` order:
///
/// ```text
/// +0   uint32  rows
/// +4   uint32  cols
/// +8   uint32  blockElements    (= ggmlType.blockElements)
/// +12  uint32  blockBytes       (= ggmlType.blockBytes)
/// +16  uint32  ggmlType         (upstream ggml_type raw ID)
/// +20  uint32  reservedProj     (= 0)
/// +24  uint64  offsetInBundle
/// +32  uint64  payloadBytes     (= ggmlType.matrixBytes(rows: rows, cols: cols))
/// +40  uint64  scaleBytes       (= 0; inline in GGML superblocks)
/// +48  uint64  biasBytes        (= 0)
/// ```
///
/// Bytes `240..<256` (`reserved2`, `reserved3`) and all header padding bytes
/// after the digest table (or after byte 256 when no digests are present) are
/// zero and strictly validated on open.
extension ExpertBundleContainer {

    /// Input specification for one GGML superblock projection (`gate`, `up`, or `down`).
    public struct GGMLProjectionSpec: Sendable, Equatable, Codable {
        public let ggmlType: GGMLQuantType
        public let rows: Int
        public let cols: Int

        public init(ggmlType: GGMLQuantType, rows: Int, cols: Int) {
            self.ggmlType = ggmlType
            self.rows = rows
            self.cols = cols
        }

        public func payloadBytes() throws -> Int {
            try ggmlType.matrixBytes(rows: rows, cols: cols)
        }
    }

    /// Validated single-plane layout of one projection inside an `EXPB` v3 bundle.
    public struct GGMLProjectionLayout: Sendable, Equatable, Codable {
        public let slot: ProjectionSlot
        public let ggmlType: GGMLQuantType
        public let rows: Int
        public let cols: Int
        /// Byte offset of this projection relative to the start of one expert bundle.
        public let offsetInBundle: Int
        /// Single-plane payload bytes (`ggmlType.matrixBytes(rows: rows, cols: cols)`).
        public let payloadBytes: Int

        public var blockElements: Int { ggmlType.blockElements }
        public var blockBytes: Int { ggmlType.blockBytes }
        public var rowBytes: Int { payloadBytes / rows }
    }

    /// Complete validated description of an `EXPB` v3 file.
    public struct GGMLLayout: Sendable, Equatable, Codable {
        public let formatVersion: UInt32
        public let headerBytes: Int
        public let featureFlags: FeatureFlags
        public let contentKind: TileContentKind
        public let expertCount: Int
        /// Exactly three projections in `[gate, up, down]` order.
        public let projections: [GGMLProjectionLayout]
        /// Unpadded bytes of one expert (`gate + up + down`).
        public let bundlePayloadBytes: Int
        /// 16 KiB-aligned distance between consecutive experts.
        public let bundleStride: Int
        /// Byte offset of expert 0 in the file (equals `headerBytes`, 16 KiB-aligned).
        public let firstBundleOffset: UInt64
        /// Per-expert SHA-256 over `bundlePayloadBytes`, when `.expertDigests` is set.
        public let expertDigests: [Data]?

        public var gate: GGMLProjectionLayout { projections[ProjectionSlot.gate.rawValue] }
        public var up: GGMLProjectionLayout { projections[ProjectionSlot.up.rawValue] }
        public var down: GGMLProjectionLayout { projections[ProjectionSlot.down.rawValue] }

        public func projection(_ slot: ProjectionSlot) -> GGMLProjectionLayout {
            projections[slot.rawValue]
        }

        public var totalBytes: UInt64 {
            firstBundleOffset + UInt64(expertCount) * UInt64(bundleStride)
        }

        public var payloadBytes: UInt64 {
            UInt64(expertCount) * UInt64(bundleStride)
        }

        public func bundleOffset(_ expert: Int) -> UInt64 {
            firstBundleOffset + UInt64(expert) * UInt64(bundleStride)
        }
    }

    // MARK: - Version peeking

    /// Inspect an `EXPB` file's magic and format version without decoding the full layout.
    public static func peekVersion(path: String) throws -> UInt32 {
        let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }
        return try peekVersion(fileDescriptor: descriptor, path: path)
    }

    /// Inspect an `EXPB` file's magic and format version through an open descriptor.
    public static func peekVersion(fileDescriptor descriptor: Int32, path: String) throws -> UInt32 {
        var prefix = [UInt8](repeating: 0, count: 8)
        try readExactly(descriptor, into: &prefix, at: 0, path: path)
        let found = String(decoding: prefix[0..<4], as: UTF8.self)
        guard found == magic else {
            throw ExpertBundleContainerError.badMagic(found: found)
        }
        let fileVersion = prefix.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> UInt32 in
            UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
        }
        guard readableVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.unsupportedVersion(fileVersion)
        }
        return fileVersion
    }

    // MARK: - Layout

    /// Validate three GGML projection specs (`[gate, up, down]`) and compute the
    /// deterministic `EXPB` v3 container layout.
    public static func ggmlLayout(
        gate: GGMLProjectionSpec,
        up: GGMLProjectionSpec,
        down: GGMLProjectionSpec,
        expertCount: Int,
        contentKind: TileContentKind = .checkpointDerived,
        expertDigests: [Data]? = nil
    ) throws -> GGMLLayout {
        guard expertCount > 0, expertCount <= Int(UInt32.max) else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "expertCount \(expertCount) must be in 1...\(UInt32.max)")
        }

        let ordered: [(ProjectionSlot, GGMLProjectionSpec)] = [
            (.gate, gate),
            (.up, up),
            (.down, down),
        ]
        var projections: [GGMLProjectionLayout] = []
        projections.reserveCapacity(projectionCount)
        var offset = 0

        for (slot, spec) in ordered {
            guard spec.rows > 0, spec.rows <= Int(UInt32.max),
                spec.cols > 0, spec.cols <= Int(UInt32.max)
            else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "\(slot.name): rows (\(spec.rows)) and cols (\(spec.cols)) must be in 1...\(UInt32.max)")
            }
            let payload: Int
            do {
                payload = try spec.ggmlType.matrixBytes(rows: spec.rows, cols: spec.cols)
            } catch {
                throw ExpertBundleContainerError.geometryUnsupported("\(slot.name): \(error)")
            }
            let (nextOffset, addOverflow) = offset.addingReportingOverflow(payload)
            guard !addOverflow else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "bundle payload bytes overflow Int")
            }
            projections.append(
                GGMLProjectionLayout(
                    slot: slot,
                    ggmlType: spec.ggmlType,
                    rows: spec.rows,
                    cols: spec.cols,
                    offsetInBundle: offset,
                    payloadBytes: payload))
            offset = nextOffset
        }

        let bundlePayloadBytes = offset
        let (stridePreAlign, padOverflow) = bundlePayloadBytes.addingReportingOverflow(
            regionAlignment - 1)
        guard !padOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("bundleStride overflows Int")
        }
        let bundleStride = (stridePreAlign / regionAlignment) * regionAlignment

        var flags: FeatureFlags = [.ggmlSuperblock]
        var headerEnd = fixedHeaderBytes
        if let expertDigests {
            guard expertDigests.count == expertCount else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "\(expertDigests.count) expert digests for \(expertCount) experts")
            }
            guard expertDigests.allSatisfy({ $0.count == digestBytes }) else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "every expert digest must be \(digestBytes) bytes of SHA-256")
            }
            flags.insert(.expertDigests)
            let (tableBytes, tOverflow) = expertCount.multipliedReportingOverflow(by: digestBytes)
            let (end, eOverflow) = fixedHeaderBytes.addingReportingOverflow(tableBytes)
            guard !tOverflow, !eOverflow else {
                throw ExpertBundleContainerError.geometryUnsupported("digest table size overflows")
            }
            headerEnd = end
        }
        let headerBytes = alignUp(headerEnd, regionAlignment)
        guard headerBytes <= maximumHeaderBytes else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "header size \(headerBytes) exceeds limit \(maximumHeaderBytes)")
        }

        let (allPayload, pOverflow) = UInt64(expertCount).multipliedReportingOverflow(
            by: UInt64(bundleStride))
        let (totalBytes, totalOverflow) = UInt64(headerBytes).addingReportingOverflow(allPayload)
        guard !pOverflow, !totalOverflow, totalBytes <= UInt64(Int64.max) else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "total file size does not fit in a file offset")
        }

        return GGMLLayout(
            formatVersion: ggmlVersion,
            headerBytes: headerBytes,
            featureFlags: flags,
            contentKind: contentKind,
            expertCount: expertCount,
            projections: projections,
            bundlePayloadBytes: bundlePayloadBytes,
            bundleStride: bundleStride,
            firstBundleOffset: UInt64(headerBytes),
            expertDigests: expertDigests)
    }

    // MARK: - Header encoding / decoding

    public static func encodedGGMLHeader(_ layout: GGMLLayout) -> [UInt8] {
        var header = [UInt8](repeating: 0, count: layout.headerBytes)
        var cursor = 0
        func put<T: FixedWidthInteger>(_ value: T) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { (bytes: UnsafeRawBufferPointer) -> Void in
                for byte in bytes {
                    header[cursor] = byte
                    cursor += 1
                }
            }
        }
        for (index, scalar) in magic.utf8.enumerated() { header[index] = scalar }
        cursor = 4
        put(layout.formatVersion)
        put(UInt32(layout.headerBytes))
        put(layout.featureFlags.rawValue)
        put(layout.contentKind.rawValue)
        put(UInt32(layout.expertCount))
        put(UInt32(projectionCount))
        put(UInt32(0))  // reserved0
        put(UInt64(layout.bundlePayloadBytes))
        put(UInt64(layout.bundleStride))
        put(layout.firstBundleOffset)
        let digestOffset: UInt64 =
            layout.featureFlags.contains(.expertDigests) ? UInt64(fixedHeaderBytes) : 0
        put(digestOffset)
        put(UInt64(0))  // reserved1
        for projection in layout.projections {
            put(UInt32(projection.rows))
            put(UInt32(projection.cols))
            put(UInt32(projection.ggmlType.blockElements))
            put(UInt32(projection.ggmlType.blockBytes))
            put(projection.ggmlType.rawValue)
            put(UInt32(0))  // reservedProj
            put(UInt64(projection.offsetInBundle))
            put(UInt64(projection.payloadBytes))
            put(UInt64(0))  // scaleBytes (inline in GGML superblocks)
            put(UInt64(0))  // biasBytes
        }
        put(UInt64(0))  // reserved2
        put(UInt64(0))  // reserved3
        precondition(cursor == fixedHeaderBytes)

        if let digests = layout.expertDigests {
            var at = fixedHeaderBytes
            for digest in digests {
                for byte in digest {
                    header[at] = byte
                    at += 1
                }
            }
        }
        return header
    }

    static func decodeGGMLHeader(_ header: [UInt8]) throws -> GGMLLayout {
        guard header.count >= fixedHeaderBytes else {
            throw ExpertBundleContainerError.malformedHeader(
                "header is \(header.count) bytes, need at least \(fixedHeaderBytes)")
        }
        let found = String(decoding: header[0..<4], as: UTF8.self)
        guard found == magic else {
            throw ExpertBundleContainerError.badMagic(found: found)
        }
        var cursor = 4
        func take<T: FixedWidthInteger>(_ type: T.Type) -> T {
            let size = MemoryLayout<T>.size
            let value = header.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> T in
                T(littleEndian: raw.loadUnaligned(fromByteOffset: cursor, as: T.self))
            }
            cursor += size
            return value
        }

        let fileVersion = take(UInt32.self)
        guard readableVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.unsupportedVersion(fileVersion)
        }
        guard fileVersion == ggmlVersion else {
            throw ExpertBundleContainerError.contentKindMismatch(
                "EXPB v\(fileVersion) is not a GGML superblock bundle; open with ExpertBundleContainer.open")
        }
        let declaredHeaderBytes = Int(take(UInt32.self))
        guard declaredHeaderBytes >= fixedHeaderBytes,
            declaredHeaderBytes <= maximumHeaderBytes,
            declaredHeaderBytes % regionAlignment == 0,
            header.count >= declaredHeaderBytes
        else {
            throw ExpertBundleContainerError.malformedHeader(
                "headerBytes \(declaredHeaderBytes) is invalid for buffer of \(header.count) bytes")
        }

        let rawFlags = take(UInt32.self)
        let flags = FeatureFlags(rawValue: rawFlags)
        guard FeatureFlags(rawValue: rawFlags & ~FeatureFlags.known.rawValue).isEmpty else {
            throw ExpertBundleContainerError.malformedHeader(
                "feature flags 0x\(String(rawFlags, radix: 16)) include unknown bits")
        }
        guard flags.contains(.ggmlSuperblock) else {
            throw ExpertBundleContainerError.malformedHeader(
                "EXPB v3 requires the ggmlSuperblock feature flag")
        }
        guard !flags.contains(.blockScales2D) else {
            throw ExpertBundleContainerError.malformedHeader(
                "blockScales2D feature flag is not permitted in EXPB v3")
        }

        let rawContentKind = take(UInt32.self)
        guard let contentKind = TileContentKind(rawValue: rawContentKind) else {
            throw ExpertBundleContainerError.malformedHeader(
                "unknown content kind \(rawContentKind)")
        }

        let expertCount = Int(take(UInt32.self))
        let declaredProjectionCount = Int(take(UInt32.self))
        guard declaredProjectionCount == projectionCount else {
            throw ExpertBundleContainerError.malformedHeader(
                "projectionCount \(declaredProjectionCount) != \(projectionCount)")
        }
        let reserved0 = take(UInt32.self)
        guard reserved0 == 0 else {
            throw ExpertBundleContainerError.malformedHeader("reserved0 is \(reserved0), not zero")
        }

        let declaredPayloadBytes = take(UInt64.self)
        let declaredBundleStride = take(UInt64.self)
        let declaredFirstBundleOffset = take(UInt64.self)
        let declaredDigestOffset = take(UInt64.self)
        let reserved1 = take(UInt64.self)
        guard reserved1 == 0 else {
            throw ExpertBundleContainerError.malformedHeader("reserved1 is \(reserved1), not zero")
        }

        struct RawGGMLProjection {
            let rows: Int
            let cols: Int
            let blockElements: Int
            let blockBytes: Int
            let ggmlType: GGMLQuantType
            let offsetInBundle: UInt64
            let payloadBytes: UInt64
            let scaleBytes: UInt64
            let biasBytes: UInt64
        }
        var rawProjections: [RawGGMLProjection] = []
        rawProjections.reserveCapacity(projectionCount)

        for index in 0..<projectionCount {
            let rows = Int(take(UInt32.self))
            let cols = Int(take(UInt32.self))
            let blockElements = Int(take(UInt32.self))
            let blockBytes = Int(take(UInt32.self))
            let rawGGMLType = take(UInt32.self)
            guard let ggmlType = GGMLQuantType(rawValue: rawGGMLType) else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(index): unknown ggml_type \(rawGGMLType)")
            }
            let reservedProj = take(UInt32.self)
            guard reservedProj == 0 else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(index): reserved word is \(reservedProj), not zero")
            }
            guard blockElements == ggmlType.blockElements,
                blockBytes == ggmlType.blockBytes
            else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(index): block geometry (\(blockElements), \(blockBytes)) "
                        + "contradicts \(ggmlType.name) (\(ggmlType.blockElements), \(ggmlType.blockBytes))")
            }
            let offsetInBundle = take(UInt64.self)
            let payloadBytes = take(UInt64.self)
            let scaleBytes = take(UInt64.self)
            let biasBytes = take(UInt64.self)
            guard scaleBytes == 0, biasBytes == 0 else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(index): EXPB v3 requires scaleBytes == 0 and biasBytes == 0, "
                        + "got (\(scaleBytes), \(biasBytes))")
            }
            rawProjections.append(
                RawGGMLProjection(
                    rows: rows,
                    cols: cols,
                    blockElements: blockElements,
                    blockBytes: blockBytes,
                    ggmlType: ggmlType,
                    offsetInBundle: offsetInBundle,
                    payloadBytes: payloadBytes,
                    scaleBytes: scaleBytes,
                    biasBytes: biasBytes))
        }

        let reserved2 = take(UInt64.self)
        let reserved3 = take(UInt64.self)
        guard reserved2 == 0, reserved3 == 0 else {
            throw ExpertBundleContainerError.malformedHeader(
                "reserved trailing header words are not zero")
        }
        precondition(cursor == fixedHeaderBytes)

        var digests: [Data]?
        var headerDataEnd = fixedHeaderBytes
        if flags.contains(.expertDigests) {
            guard declaredDigestOffset == UInt64(fixedHeaderBytes) else {
                throw ExpertBundleContainerError.malformedHeader(
                    "digestTableOffset \(declaredDigestOffset) != \(fixedHeaderBytes)")
            }
            let (tableBytes, tOverflow) = expertCount.multipliedReportingOverflow(by: digestBytes)
            let (tableEnd, eOverflow) = fixedHeaderBytes.addingReportingOverflow(tableBytes)
            guard !tOverflow, !eOverflow, tableEnd <= declaredHeaderBytes else {
                throw ExpertBundleContainerError.malformedHeader(
                    "digest table for \(expertCount) experts exceeds headerBytes \(declaredHeaderBytes)")
            }
            digests = (0..<expertCount).map { expert in
                let start = fixedHeaderBytes + expert * digestBytes
                return Data(header[start..<(start + digestBytes)])
            }
            headerDataEnd = tableEnd
        } else if declaredDigestOffset != 0 {
            throw ExpertBundleContainerError.malformedHeader(
                "digestTableOffset is \(declaredDigestOffset) but expertDigests flag is unset")
        }

        guard header[headerDataEnd..<declaredHeaderBytes].allSatisfy({ $0 == 0 }) else {
            throw ExpertBundleContainerError.malformedHeader(
                "header padding bytes after offset \(headerDataEnd) are not zero")
        }

        let specs = rawProjections.map {
            GGMLProjectionSpec(ggmlType: $0.ggmlType, rows: $0.rows, cols: $0.cols)
        }
        let expected = try ggmlLayout(
            gate: specs[0],
            up: specs[1],
            down: specs[2],
            expertCount: expertCount,
            contentKind: contentKind,
            expertDigests: digests)

        guard expected.headerBytes == declaredHeaderBytes,
            UInt64(expected.bundlePayloadBytes) == declaredPayloadBytes,
            UInt64(expected.bundleStride) == declaredBundleStride,
            expected.firstBundleOffset == declaredFirstBundleOffset,
            expected.featureFlags == flags
        else {
            throw ExpertBundleContainerError.malformedHeader(
                "header layout fields contradict geometry: headerBytes \(declaredHeaderBytes) "
                    + "(expected \(expected.headerBytes)), payload \(declaredPayloadBytes) "
                    + "(expected \(expected.bundlePayloadBytes)), stride \(declaredBundleStride) "
                    + "(expected \(expected.bundleStride)), firstBundle \(declaredFirstBundleOffset) "
                    + "(expected \(expected.firstBundleOffset))")
        }

        for (index, raw) in rawProjections.enumerated() {
            let exp = expected.projections[index]
            guard UInt64(exp.offsetInBundle) == raw.offsetInBundle,
                UInt64(exp.payloadBytes) == raw.payloadBytes
            else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(exp.slot.name) header fields contradict geometry: "
                        + "offset \(raw.offsetInBundle) (expected \(exp.offsetInBundle)), "
                        + "payload \(raw.payloadBytes) (expected \(exp.payloadBytes))")
            }
        }

        return expected
    }

    // MARK: - Reading

    /// Open, parse, and validate an `EXPB` v3 file at `path`.
    public static func openGGML(path: String) throws -> GGMLLayout {
        let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }
        return try openGGML(fileDescriptor: descriptor, path: path)
    }

    /// Open, parse, and validate an `EXPB` v3 file through an already-open descriptor.
    public static func openGGML(fileDescriptor descriptor: Int32, path: String) throws -> GGMLLayout {
        var prefix = [UInt8](repeating: 0, count: fixedHeaderBytes)
        try readExactly(descriptor, into: &prefix, at: 0, path: path)

        let found = String(decoding: prefix[0..<4], as: UTF8.self)
        guard found == magic else {
            throw ExpertBundleContainerError.badMagic(found: found)
        }
        let fileVersion = prefix.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> UInt32 in
            UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
        }
        guard readableVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.unsupportedVersion(fileVersion)
        }
        guard fileVersion == ggmlVersion else {
            throw ExpertBundleContainerError.contentKindMismatch(
                "EXPB v\(fileVersion) is not a GGML superblock bundle; open with ExpertBundleContainer.open")
        }
        let declaredHeaderBytes = Int(
            prefix.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> UInt32 in
                UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
            })
        guard declaredHeaderBytes >= fixedHeaderBytes,
            declaredHeaderBytes <= maximumHeaderBytes,
            declaredHeaderBytes % regionAlignment == 0
        else {
            throw ExpertBundleContainerError.malformedHeader(
                "declared headerBytes \(declaredHeaderBytes) is invalid")
        }

        var header = [UInt8](repeating: 0, count: declaredHeaderBytes)
        try readExactly(descriptor, into: &header, at: 0, path: path)
        let layout = try decodeGGMLHeader(header)

        var status = stat()
        guard fstat(descriptor, &status) == 0 else {
            throw StorageCoreError.posix(operation: "fstat", path: path, code: errno)
        }
        let actual = UInt64(max(status.st_size, 0))
        guard actual >= layout.totalBytes else {
            throw ExpertBundleContainerError.truncated(
                path: path, expectedBytes: layout.totalBytes, actualBytes: actual)
        }
        return layout
    }

    /// Read one expert's entire single-plane payload (`bundlePayloadBytes`) in a
    /// single contiguous `pread` into `destination`.
    public static func readGGMLBundle(
        fileDescriptor descriptor: Int32,
        path: String,
        layout: GGMLLayout,
        expert: Int,
        into destination: UnsafeMutableRawBufferPointer
    ) throws {
        guard expert >= 0, expert < layout.expertCount else {
            throw ExpertBundleContainerError.expertOutOfRange(
                index: expert, expertCount: layout.expertCount)
        }
        let expected = layout.bundlePayloadBytes
        guard destination.count >= expected else {
            throw ExpertBundleContainerError.truncated(
                path: "<memory>",
                expectedBytes: UInt64(expected),
                actualBytes: UInt64(destination.count))
        }
        guard let base = destination.baseAddress else { return }
        let fileOffset = layout.bundleOffset(expert)
        var done = 0
        while done < expected {
            let got = pread(
                descriptor, base + done, expected - done, off_t(fileOffset) + off_t(done))
            if got < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
            }
            if got == 0 {
                throw ExpertBundleContainerError.truncated(
                    path: path,
                    expectedBytes: fileOffset + UInt64(expected),
                    actualBytes: fileOffset + UInt64(done))
            }
            done += got
        }
    }

    /// Convenience returning one expert's contiguous `[gate | up | down]` payload
    /// (`bundlePayloadBytes`) read with a single `pread`.
    public static func readGGMLBundle(
        fileDescriptor descriptor: Int32,
        path: String,
        layout: GGMLLayout,
        expert: Int
    ) throws -> [UInt8] {
        guard expert >= 0, expert < layout.expertCount else {
            throw ExpertBundleContainerError.expertOutOfRange(
                index: expert, expertCount: layout.expertCount)
        }
        var buffer = [UInt8](repeating: 0, count: layout.bundlePayloadBytes)
        try buffer.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) throws -> Void in
            try readGGMLBundle(
                fileDescriptor: descriptor,
                path: path,
                layout: layout,
                expert: expert,
                into: raw)
        }
        return buffer
    }

    // MARK: - Writing

    /// Stream-write an `EXPB` v3 file by pulling each expert's `(gate, up, down)`
    /// single-plane GGML superblock payloads from `provider`.
    @discardableResult
    public static func writeGGML(
        path: String,
        gate: GGMLProjectionSpec,
        up: GGMLProjectionSpec,
        down: GGMLProjectionSpec,
        expertCount: Int,
        contentKind: TileContentKind = .checkpointDerived,
        includeDigests: Bool = true,
        uncached: Bool = false,
        provider: (Int) throws -> (gate: Data, up: Data, down: Data)
    ) throws -> GGMLLayout {
        guard expertCount > 0, expertCount <= Int(UInt32.max) else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "expertCount \(expertCount) must be in 1...\(UInt32.max)")
        }
        if includeDigests {
            let (tableBytes, tOverflow) = expertCount.multipliedReportingOverflow(by: digestBytes)
            let (headerEnd, eOverflow) = fixedHeaderBytes.addingReportingOverflow(tableBytes)
            guard !tOverflow, !eOverflow,
                alignUp(headerEnd, regionAlignment) <= maximumHeaderBytes
            else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "digest table for \(expertCount) experts exceeds header limit \(maximumHeaderBytes)")
            }
        }
        let placeholderDigests: [Data]? =
            includeDigests ? Array(repeating: Data(count: digestBytes), count: expertCount) : nil
        let initialLayout = try ggmlLayout(
            gate: gate,
            up: up,
            down: down,
            expertCount: expertCount,
            contentKind: contentKind,
            expertDigests: placeholderDigests)

        let descriptor = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o644)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }

        let placeholderHeader = [UInt8](repeating: 0, count: initialLayout.headerBytes)
        try writeAll(descriptor, placeholderHeader, at: 0, path: path)
        if uncached {
            _ = fcntl(descriptor, F_NOCACHE, 1)
        }

        let paddingBytes = initialLayout.bundleStride - initialLayout.bundlePayloadBytes
        let padding = paddingBytes > 0 ? [UInt8](repeating: 0, count: paddingBytes) : []
        var computedDigests: [Data] = []
        if includeDigests { computedDigests.reserveCapacity(expertCount) }

        for expert in 0..<expertCount {
            let bundle = try provider(expert)
            let payloads = [bundle.gate, bundle.up, bundle.down]
            var hasher = SHA256.Hasher()
            var cursor = initialLayout.bundleOffset(expert)

            for (index, projLayout) in initialLayout.projections.enumerated() {
                let payload = payloads[index]
                guard payload.count == projLayout.payloadBytes else {
                    throw ExpertBundleContainerError.geometryUnsupported(
                        "expert \(expert) \(projLayout.slot.name): payload size \(payload.count) "
                            + "does not match layout \(projLayout.payloadBytes)")
                }
                if includeDigests {
                    hasher.update(payload)
                }
                try writeData(descriptor, payload, at: cursor, path: path)
                cursor += UInt64(projLayout.payloadBytes)
            }
            if !padding.isEmpty {
                try writeAll(descriptor, padding, at: cursor, path: path)
            }
            if includeDigests {
                computedDigests.append(hasher.finalize())
            }
        }

        let finalLayout = try ggmlLayout(
            gate: gate,
            up: up,
            down: down,
            expertCount: expertCount,
            contentKind: contentKind,
            expertDigests: includeDigests ? computedDigests : nil)
        let header = encodedGGMLHeader(finalLayout)
        try writeAll(descriptor, header, at: 0, path: path)
        return finalLayout
    }

    // MARK: - Verification

    /// Verify a contiguous `EXPB` v3 expert bundle buffer against its recorded SHA-256.
    public static func verifyExpertDigest(
        _ bytes: UnsafeRawBufferPointer,
        layout: GGMLLayout,
        expert: Int
    ) throws {
        guard bytes.count >= layout.bundlePayloadBytes else {
            throw ExpertBundleContainerError.truncated(
                path: "<memory>",
                expectedBytes: UInt64(layout.bundlePayloadBytes),
                actualBytes: UInt64(bytes.count))
        }
        try verifyExpertDigest(
            segments: [
                UnsafeRawBufferPointer(start: bytes.baseAddress, count: layout.bundlePayloadBytes)
            ],
            layout: layout,
            expert: expert)
    }

    /// Verify scattered segments (e.g. `[gate, up, down]`) against an `EXPB` v3
    /// expert's recorded SHA-256.
    public static func verifyExpertDigest(
        segments: [UnsafeRawBufferPointer],
        layout: GGMLLayout,
        expert: Int
    ) throws {
        guard let digests = layout.expertDigests else {
            throw ExpertBundleContainerError.contentKindMismatch(
                "this expert bundle container carries no per-expert digests")
        }
        guard expert >= 0, expert < digests.count else {
            throw ExpertBundleContainerError.expertOutOfRange(
                index: expert, expertCount: layout.expertCount)
        }
        var total = 0
        var hasher = SHA256.Hasher()
        for segment in segments {
            let (nextTotal, overflow) = total.addingReportingOverflow(segment.count)
            guard !overflow else {
                throw ExpertBundleContainerError.truncated(
                    path: "<memory>",
                    expectedBytes: UInt64(layout.bundlePayloadBytes),
                    actualBytes: UInt64.max)
            }
            total = nextTotal
            hasher.update(segment)
        }
        guard total == layout.bundlePayloadBytes else {
            throw ExpertBundleContainerError.truncated(
                path: "<memory>",
                expectedBytes: UInt64(layout.bundlePayloadBytes),
                actualBytes: UInt64(total))
        }
        let actual = hasher.finalize()
        guard actual == digests[expert] else {
            throw ExpertBundleContainerError.digestMismatch(
                expert: expert,
                expected: SHA256.hexString(digests[expert]),
                actual: SHA256.hexString(actual))
        }
    }
}

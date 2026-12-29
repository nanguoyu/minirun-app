import Darwin
import Foundation

/// Errors specific to the co-located routed-expert bundle container (`EXPB`).
public enum ExpertBundleContainerError: Error, CustomStringConvertible, LocalizedError {
    case badMagic(found: String)
    case unsupportedVersion(UInt32)
    case malformedHeader(String)
    case geometryUnsupported(String)
    case truncated(path: String, expectedBytes: UInt64, actualBytes: UInt64)
    case expertOutOfRange(index: Int, expertCount: Int)
    case contentKindMismatch(String)
    case digestMismatch(expert: Int, expected: String, actual: String)

    public var description: String {
        switch self {
        case .badMagic(let found):
            return "not a minirun expert bundle container: magic was '\(found)'"
        case .unsupportedVersion(let version):
            return
                "expert bundle container version \(version) is not supported (this build reads "
                + "\(ExpertBundleContainer.readableVersions.map(String.init).joined(separator: ", ")))"
        case .malformedHeader(let detail):
            return "expert bundle container header is malformed: \(detail)"
        case .geometryUnsupported(let detail):
            return "expert bundle geometry is not supported: \(detail)"
        case .truncated(let path, let expected, let actual):
            return
                "expert bundle container '\(path)' is truncated: header describes \(expected) bytes, "
                + "file is \(actual)"
        case .expertOutOfRange(let index, let count):
            return "expert \(index) requested from a bundle container of \(count) experts"
        case .contentKindMismatch(let detail):
            return "expert bundle container does not permit this operation: \(detail)"
        case .digestMismatch(let expert, let expected, let actual):
            return
                "expert \(expert) bundle fails its recorded SHA-256: header says \(expected), "
                + "bytes hash to \(actual)"
        }
    }

    public var errorDescription: String? { description }
}

/// A 16 KiB-aligned binary container co-locating all three routed-expert
/// projections (`gate`, `up`, `down`) for each expert contiguously on disk.
///
/// ## Layout
///
/// ```text
/// [ fixed header (256 B) | optional per-expert SHA-256 table (expertCount * 32 B) | zero pad to 16 KiB ]
/// [ expert 0: gate(packed|scales|biases?) | up(packed|scales|biases?) | down(packed|scales|biases?) | zero pad to 16 KiB ]
/// [ expert 1: gate(packed|scales|biases?) | up(packed|scales|biases?) | down(packed|scales|biases?) | zero pad to 16 KiB ]
/// ...
/// ```
///
/// Putting `gate`, `up` and `down` side by side inside one 16 KiB-aligned
/// record lets the runtime fetch one missed expert with a single contiguous
/// `preadv` (9 iovecs for biased affine or 6 iovecs for biasless MXFP4 /
/// 2-D Block-FP8, 1 file descriptor, 1 GCD task) instead of three separate
/// random reads across three tile files.
///
/// ## Versions
///
/// - **v1** — 1-D per-row-group scales (`scaleBlockRows == 1` for all three
///   projections); bytes `240..<256` of the 256-byte fixed header are zero.
/// - **v2** — generalizes `EXPB` to carry per-projection `scaleBlockRows`
///   (`UInt32 × 3` at bytes `240..<252`, `reserved4 == 0` at `252..<256`) and
///   ``FeatureFlags/blockScales2D``, supporting affine, biasless `MXFP4`, and
///   2-D Block-FP8 (`scaleBlockRows > 1`). Emitted automatically when any
///   projection uses 2-D block scales or has no biases, or when explicitly
///   requested via `formatVersion: 2`.
/// - **v3** — single-plane heterogeneous GGML superblock bundles
///   (``ExpertBundleContainer+GGML.swift``), marked by
///   ``FeatureFlags/ggmlSuperblock``. Each projection carries its own
///   ``GGMLQuantType`` with inline scales (`scaleBytes == 0`, `biasBytes == 0`),
///   opened and written through ``openGGML(path:)`` and ``writeGGML(path:gate:up:down:expertCount:contentKind:includeDigests:uncached:provider:)``.
///
/// Per-expert SHA-256 digests cover the contiguous unpadded payload
/// (`bundlePayloadBytes` bytes in `[gate, up, down]` order), so verification
/// requires no extra read of the trailing alignment padding.
public enum ExpertBundleContainer {
    public static let magic = "EXPB"
    /// Format version emitted by default for 1-D biased affine bundles.
    public static let version: UInt32 = 1
    /// Format version emitted for 2-D block-scale and biasless tile-geometry bundles.
    public static let blockScaleVersion: UInt32 = 2
    /// Format version emitted for single-plane GGML superblock bundles.
    public static let ggmlVersion: UInt32 = 3
    /// Newest format version this build writes.
    public static let currentVersion: UInt32 = 3
    /// Every format version this build reads.
    public static let readableVersions: [UInt32] = [1, 2, 3]
    /// Format versions readable through the v1/v2 `TileGeometry` API.
    static let tileGeometryVersions: [UInt32] = [1, 2]
    public static let projectionCount = 3
    public static let regionAlignment = QuantizedTileContainer.regionAlignment  // 16384
    public static let fixedHeaderBytes = 256
    public static let projectionDescriptorBytes = 56
    public static let digestBytes = 32
    /// Upper bound on header size (16 MiB) so a corrupted header length cannot
    /// trigger an unbounded allocation during `open`.
    static let maximumHeaderBytes = 16 * 1024 * 1024

    /// Feature flags carried in the header. Unknown bits are rejected on open.
    public struct FeatureFlags: OptionSet, Sendable, Codable, Equatable {
        public let rawValue: UInt32
        public init(rawValue: UInt32) { self.rawValue = rawValue }

        /// The header carries one 32-byte SHA-256 per expert at offset 256.
        public static let expertDigests = FeatureFlags(rawValue: 1 << 0)
        /// At least one projection uses a 2-D block scale grid (`scaleBlockRows > 1`).
        /// Version 2 only.
        public static let blockScales2D = FeatureFlags(rawValue: 1 << 1)
        /// Projections store single-plane GGML superblocks (``GGMLQuantType``).
        /// Version 3 only.
        public static let ggmlSuperblock = FeatureFlags(rawValue: 1 << 2)

        public static let known: FeatureFlags = [.expertDigests, .blockScales2D, .ggmlSuperblock]
    }

    /// Fixed slot index for each routed-expert projection inside a bundle.
    public enum ProjectionSlot: Int, CaseIterable, Sendable, Codable {
        case gate = 0
        case up = 1
        case down = 2

        public var name: String {
            switch self {
            case .gate: return "gate"
            case .up: return "up"
            case .down: return "down"
            }
        }
    }

    /// Layout of one projection inside an expert bundle.
    public struct ProjectionLayout: Sendable, Equatable, Codable {
        public let slot: ProjectionSlot
        public let geometry: TileGeometry
        /// Byte offset of this projection's packed sub-region relative to the
        /// start of one expert bundle.
        public let offsetInBundle: Int
        public let packedBytes: Int
        public let scaleBytes: Int
        public let biasBytes: Int

        public var scaleOffsetInBundle: Int { offsetInBundle + packedBytes }
        public var biasOffsetInBundle: Int? {
            geometry.quantMode.hasBiases ? offsetInBundle + packedBytes + scaleBytes : nil
        }
        public var payloadBytes: Int { packedBytes + scaleBytes + biasBytes }
    }

    /// Complete validated description of an `EXPB` file.
    public struct Layout: Sendable, Equatable, Codable {
        public let formatVersion: UInt32
        public let headerBytes: Int
        public let featureFlags: FeatureFlags
        public let contentKind: TileContentKind
        public let expertCount: Int
        /// Exactly three projections in `[gate, up, down]` order.
        public let projections: [ProjectionLayout]
        /// Unpadded bytes of one expert (`gate + up + down`).
        public let bundlePayloadBytes: Int
        /// 16 KiB-aligned distance between consecutive experts.
        public let bundleStride: Int
        /// Byte offset of expert 0 in the file (equals `headerBytes`, 16 KiB-aligned).
        public let firstBundleOffset: UInt64
        /// Per-expert SHA-256 over `bundlePayloadBytes`, when `.expertDigests` is set.
        public let expertDigests: [Data]?

        public var gate: ProjectionLayout { projections[ProjectionSlot.gate.rawValue] }
        public var up: ProjectionLayout { projections[ProjectionSlot.up.rawValue] }
        public var down: ProjectionLayout { projections[ProjectionSlot.down.rawValue] }

        public func projection(_ slot: ProjectionSlot) -> ProjectionLayout {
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

    /// Raw bytes for one projection of one expert, passed to `write`.
    public struct ProjectionPayload {
        public let packed: Data
        public let scales: Data
        public let biases: Data

        public init(packed: Data, scales: Data, biases: Data = Data()) {
            self.packed = packed
            self.scales = scales
            self.biases = biases
        }
    }

    static func alignUp(_ value: Int, _ alignment: Int) -> Int {
        let remainder = value % alignment
        return remainder == 0 ? value : value + (alignment - remainder)
    }

    private static func validateProjectionGeometry(_ geometry: TileGeometry, slot: ProjectionSlot) throws {
        guard geometry.rows > 0, geometry.cols > 0 else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): rows and cols must be positive")
        }
        let allowedBits = geometry.quantMode.supportedBits
        guard allowedBits.contains(geometry.bits) else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): bits \(geometry.bits) is not supported for \(geometry.quantMode.name)")
        }
        guard geometry.groupSize > 0, geometry.groupSize & (geometry.groupSize - 1) == 0 else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): groupSize \(geometry.groupSize) must be a positive power of two")
        }
        if let mandatory = geometry.quantMode.mandatoryGroupSize, geometry.groupSize != mandatory {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): \(geometry.quantMode.name) requires groupSize \(mandatory), got \(geometry.groupSize)")
        }
        if let mandatory = geometry.quantMode.mandatoryScaleDType, geometry.scaleDType != mandatory {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): \(geometry.quantMode.name) requires \(mandatory.name) scales, got \(geometry.scaleDType.name)")
        }
        if let mandatory = geometry.quantMode.mandatoryBits, geometry.bits != mandatory {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): \(geometry.quantMode.name) requires \(mandatory)-bit elements, got \(geometry.bits)")
        }
        guard geometry.scaleBlockRows > 0 else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): scaleBlockRows must be positive")
        }
        if geometry.quantMode.usesBlockScales {
            guard geometry.scaleBlockRows > 1 else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "\(slot.name): \(geometry.quantMode.name) requires scaleBlockRows > 1")
            }
        } else {
            guard geometry.scaleBlockRows == 1 else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "\(slot.name): \(geometry.quantMode.name) requires scaleBlockRows == 1, got \(geometry.scaleBlockRows)")
            }
        }
        guard geometry.rows % geometry.scaleBlockRows == 0 else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): rows \(geometry.rows) must be a multiple of scaleBlockRows \(geometry.scaleBlockRows)")
        }
        if geometry.quantMode == .affine, geometry.scaleDType == .uint8E8M0 {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): affine scales must be a floating-point dtype")
        }
        guard geometry.cols % geometry.groupSize == 0 else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): cols \(geometry.cols) must be a multiple of groupSize \(geometry.groupSize)")
        }
        guard (geometry.cols * geometry.bits) % 32 == 0 else {
            throw ExpertBundleContainerError.geometryUnsupported(
                "\(slot.name): cols \(geometry.cols) at \(geometry.bits) bits is not a whole number of uint32 words")
        }
        // Overflow check on per-projection sizes.
        let (rowsCols, rcOverflow) = geometry.rows.multipliedReportingOverflow(by: geometry.cols)
        guard !rcOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("\(slot.name): rows * cols overflows")
        }
        let (_, bitsOverflow) = rowsCols.multipliedReportingOverflow(by: geometry.bits)
        guard !bitsOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("\(slot.name): packed bits overflow")
        }
        let groups = geometry.cols / geometry.groupSize
        let (rg, rgOverflow) = geometry.scaleGridRows.multipliedReportingOverflow(by: groups)
        guard !rgOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("\(slot.name): scale count overflows")
        }
        let (_, sbOverflow) = rg.multipliedReportingOverflow(by: geometry.scaleDType.elementBytes)
        guard !sbOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("\(slot.name): scale bytes overflow")
        }
    }

    /// Validate three projection geometries (`[gate, up, down]`) and compute the
    /// deterministic container layout.
    public static func layout(
        gate: TileGeometry,
        up: TileGeometry,
        down: TileGeometry,
        expertCount: Int,
        contentKind: TileContentKind = .checkpointDerived,
        expertDigests: [Data]? = nil,
        formatVersion requestedVersion: UInt32? = nil
    ) throws -> Layout {
        guard expertCount > 0 else {
            throw ExpertBundleContainerError.geometryUnsupported("expertCount must be positive")
        }
        let ordered: [(ProjectionSlot, TileGeometry)] = [
            (.gate, gate),
            (.up, up),
            (.down, down),
        ]
        var projections: [ProjectionLayout] = []
        projections.reserveCapacity(projectionCount)
        var offset = 0
        var hasBlockScales2D = false
        var hasBiasless = false
        for (slot, geometry) in ordered {
            try validateProjectionGeometry(geometry, slot: slot)
            if geometry.scaleBlockRows > 1 || geometry.quantMode.usesBlockScales {
                hasBlockScales2D = true
            }
            if !geometry.quantMode.hasBiases {
                hasBiasless = true
            }
            let packed = geometry.packedBytes
            let scales = geometry.scaleBytes
            let biases = geometry.biasBytes
            let (ps, o1) = packed.addingReportingOverflow(scales)
            let (payload, o2) = ps.addingReportingOverflow(biases)
            let (nextOffset, o3) = offset.addingReportingOverflow(payload)
            guard !o1, !o2, !o3 else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "bundle payload bytes overflow Int")
            }
            projections.append(
                ProjectionLayout(
                    slot: slot,
                    geometry: geometry,
                    offsetInBundle: offset,
                    packedBytes: packed,
                    scaleBytes: scales,
                    biasBytes: biases))
            offset = nextOffset
        }

        let resolvedVersion: UInt32
        if let requestedVersion {
            guard readableVersions.contains(requestedVersion) else {
                throw ExpertBundleContainerError.unsupportedVersion(requestedVersion)
            }
            guard tileGeometryVersions.contains(requestedVersion) else {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "EXPB v\(requestedVersion) carries GGML superblocks; use ggmlLayout/writeGGML")
            }
            if hasBlockScales2D && requestedVersion < 2 {
                throw ExpertBundleContainerError.geometryUnsupported(
                    "2-D block scales require EXPB v2")
            }
            resolvedVersion = requestedVersion
        } else if hasBlockScales2D || hasBiasless {
            resolvedVersion = blockScaleVersion
        } else {
            resolvedVersion = version
        }

        let bundlePayloadBytes = offset
        let (stridePreAlign, padOverflow) = bundlePayloadBytes.addingReportingOverflow(regionAlignment - 1)
        guard !padOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("bundleStride overflows Int")
        }
        let bundleStride = (stridePreAlign / regionAlignment) * regionAlignment

        var flags: FeatureFlags = []
        if hasBlockScales2D {
            flags.insert(.blockScales2D)
        }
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
        let (allPayload, pOverflow) = expertCount.multipliedReportingOverflow(by: bundleStride)
        let (_, totalOverflow) = headerBytes.addingReportingOverflow(allPayload)
        guard !pOverflow, !totalOverflow else {
            throw ExpertBundleContainerError.geometryUnsupported("total file size overflows Int")
        }

        return Layout(
            formatVersion: resolvedVersion,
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

    public static func encodedHeader(_ layout: Layout) -> [UInt8] {
        var header = [UInt8](repeating: 0, count: layout.headerBytes)
        var cursor = 0
        func put<T: FixedWidthInteger>(_ value: T) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { bytes in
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
            put(UInt32(projection.geometry.rows))
            put(UInt32(projection.geometry.cols))
            put(UInt32(projection.geometry.groupSize))
            put(UInt32(projection.geometry.bits))
            put(projection.geometry.quantMode.rawValue)
            put(projection.geometry.scaleDType.rawValue)
            put(UInt64(projection.offsetInBundle))
            put(UInt64(projection.packedBytes))
            put(UInt64(projection.scaleBytes))
            put(UInt64(projection.biasBytes))
        }
        if layout.formatVersion >= 2 {
            for projection in layout.projections {
                put(UInt32(projection.geometry.scaleBlockRows))
            }
            put(UInt32(0))  // reserved4
        } else {
            put(UInt64(0))  // reserved2
            put(UInt64(0))  // reserved3
        }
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

    static func decodeHeader(_ header: [UInt8]) throws -> Layout {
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
            let value = header.withUnsafeBytes {
                T(littleEndian: $0.loadUnaligned(fromByteOffset: cursor, as: T.self))
            }
            cursor += size
            return value
        }

        let fileVersion = take(UInt32.self)
        guard readableVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.unsupportedVersion(fileVersion)
        }
        guard tileGeometryVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.contentKindMismatch(
                "EXPB v\(fileVersion) carries GGML superblock projections; open with ExpertBundleContainer.openGGML")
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
        guard !flags.contains(.ggmlSuperblock) else {
            throw ExpertBundleContainerError.malformedHeader(
                "ggmlSuperblock feature flag is not permitted in EXPB v\(fileVersion)")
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

        struct RawProjection {
            let rows: Int
            let cols: Int
            let groupSize: Int
            let bits: Int
            let quantMode: TileQuantMode
            let scaleDType: TileScaleDType
            let offsetInBundle: UInt64
            let packedBytes: UInt64
            let scaleBytes: UInt64
            let biasBytes: UInt64
        }
        var rawProjections: [RawProjection] = []
        rawProjections.reserveCapacity(projectionCount)
        for index in 0..<projectionCount {
            let rows = Int(take(UInt32.self))
            let cols = Int(take(UInt32.self))
            let groupSize = Int(take(UInt32.self))
            let bits = Int(take(UInt32.self))
            let rawMode = take(UInt32.self)
            guard let quantMode = TileQuantMode(rawValue: rawMode) else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(index): unknown quantization mode \(rawMode)")
            }
            let rawScaleDType = take(UInt32.self)
            guard let scaleDType = TileScaleDType(rawValue: rawScaleDType) else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(index): unknown scale dtype \(rawScaleDType)")
            }
            let offsetInBundle = take(UInt64.self)
            let packedBytes = take(UInt64.self)
            let scaleBytes = take(UInt64.self)
            let biasBytes = take(UInt64.self)
            rawProjections.append(
                RawProjection(
                    rows: rows,
                    cols: cols,
                    groupSize: groupSize,
                    bits: bits,
                    quantMode: quantMode,
                    scaleDType: scaleDType,
                    offsetInBundle: offsetInBundle,
                    packedBytes: packedBytes,
                    scaleBytes: scaleBytes,
                    biasBytes: biasBytes))
        }
        let scaleBlockRows: [Int]
        if fileVersion >= 2 {
            let sbr0 = Int(take(UInt32.self))
            let sbr1 = Int(take(UInt32.self))
            let sbr2 = Int(take(UInt32.self))
            let reserved4 = take(UInt32.self)
            guard reserved4 == 0 else {
                throw ExpertBundleContainerError.malformedHeader(
                    "reserved4 header word is \(reserved4), not zero")
            }
            scaleBlockRows = [sbr0, sbr1, sbr2]
        } else {
            guard !flags.contains(.blockScales2D) else {
                throw ExpertBundleContainerError.malformedHeader(
                    "blockScales2D feature flag is not permitted in EXPB v1")
            }
            let reserved2 = take(UInt64.self)
            let reserved3 = take(UInt64.self)
            guard reserved2 == 0, reserved3 == 0 else {
                throw ExpertBundleContainerError.malformedHeader(
                    "reserved header words are not zero")
            }
            scaleBlockRows = [1, 1, 1]
        }
        precondition(cursor == fixedHeaderBytes)

        let geometries = rawProjections.enumerated().map { index, raw in
            TileGeometry(
                rows: raw.rows,
                cols: raw.cols,
                groupSize: raw.groupSize,
                bits: raw.bits,
                quantMode: raw.quantMode,
                scaleDType: raw.scaleDType,
                scaleBlockRows: scaleBlockRows[index])
        }

        var digests: [Data]?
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
        } else if declaredDigestOffset != 0 {
            throw ExpertBundleContainerError.malformedHeader(
                "digestTableOffset is \(declaredDigestOffset) but expertDigests flag is unset")
        }

        let expected = try layout(
            gate: geometries[0],
            up: geometries[1],
            down: geometries[2],
            expertCount: expertCount,
            contentKind: contentKind,
            expertDigests: digests,
            formatVersion: fileVersion)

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
                UInt64(exp.packedBytes) == raw.packedBytes,
                UInt64(exp.scaleBytes) == raw.scaleBytes,
                UInt64(exp.biasBytes) == raw.biasBytes
            else {
                throw ExpertBundleContainerError.malformedHeader(
                    "projection \(exp.slot.name) header fields contradict geometry: "
                        + "offset \(raw.offsetInBundle) (expected \(exp.offsetInBundle)), "
                        + "packed \(raw.packedBytes) (expected \(exp.packedBytes)), "
                        + "scales \(raw.scaleBytes) (expected \(exp.scaleBytes)), "
                        + "biases \(raw.biasBytes) (expected \(exp.biasBytes))")
            }
        }

        return expected
    }

    // MARK: - Reading

    /// Open, parse, and validate an `EXPB` file at `path`.
    public static func open(path: String) throws -> Layout {
        let descriptor = Darwin.open(path, O_RDONLY)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }
        return try open(fileDescriptor: descriptor, path: path)
    }

    /// Open, parse, and validate an `EXPB` file through an already-open descriptor.
    public static func open(fileDescriptor descriptor: Int32, path: String) throws -> Layout {
        var prefix = [UInt8](repeating: 0, count: fixedHeaderBytes)
        try readExactly(descriptor, into: &prefix, at: 0, path: path)

        let found = String(decoding: prefix[0..<4], as: UTF8.self)
        guard found == magic else {
            throw ExpertBundleContainerError.badMagic(found: found)
        }
        let fileVersion = prefix.withUnsafeBytes {
            UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self))
        }
        guard readableVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.unsupportedVersion(fileVersion)
        }
        guard tileGeometryVersions.contains(fileVersion) else {
            throw ExpertBundleContainerError.contentKindMismatch(
                "EXPB v\(fileVersion) carries GGML superblock projections; open with ExpertBundleContainer.openGGML")
        }
        let declaredHeaderBytes = Int(
            prefix.withUnsafeBytes {
                UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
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
        let layout = try decodeHeader(header)

        var status = stat()
        guard fstat(descriptor, &status) == 0 else {
            throw StorageCoreError.posix(operation: "fstat", path: path, code: errno)
        }
        let actual = UInt64(status.st_size)
        guard actual >= layout.totalBytes else {
            throw ExpertBundleContainerError.truncated(
                path: path, expectedBytes: layout.totalBytes, actualBytes: actual)
        }
        return layout
    }

    static func readExactly(
        _ descriptor: Int32,
        into buffer: inout [UInt8],
        at offset: UInt64,
        path: String
    ) throws {
        let expected = buffer.count
        var done = 0
        try buffer.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            while done < expected {
                let got = pread(descriptor, base + done, expected - done, off_t(offset) + off_t(done))
                if got < 0 {
                    if errno == EINTR { continue }
                    throw StorageCoreError.posix(operation: "pread", path: path, code: errno)
                }
                if got == 0 {
                    throw ExpertBundleContainerError.truncated(
                        path: path,
                        expectedBytes: offset + UInt64(expected),
                        actualBytes: offset + UInt64(done))
                }
                done += got
            }
        }
    }

    // MARK: - Writing

    /// Write an `EXPB` file by pulling each expert's `(gate, up, down)` payloads
    /// from `provider`. When `includeDigests` is true, computes and writes the
    /// per-expert SHA-256 table in the header.
    @discardableResult
    public static func write(
        path: String,
        gate: TileGeometry,
        up: TileGeometry,
        down: TileGeometry,
        expertCount: Int,
        contentKind: TileContentKind = .checkpointDerived,
        includeDigests: Bool = true,
        uncached: Bool = false,
        formatVersion: UInt32? = nil,
        provider: (Int) throws -> (gate: ProjectionPayload, up: ProjectionPayload, down: ProjectionPayload)
    ) throws -> Layout {
        let placeholderDigests: [Data]? =
            includeDigests ? Array(repeating: Data(count: digestBytes), count: expertCount) : nil
        let initialLayout = try layout(
            gate: gate,
            up: up,
            down: down,
            expertCount: expertCount,
            contentKind: contentKind,
            expertDigests: placeholderDigests,
            formatVersion: formatVersion)

        let descriptor = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }

        // Reserve header space; final header (with digests) is written after payloads.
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
                guard payload.packed.count == projLayout.packedBytes,
                    payload.scales.count == projLayout.scaleBytes,
                    payload.biases.count == projLayout.biasBytes
                else {
                    throw ExpertBundleContainerError.geometryUnsupported(
                        "expert \(expert) \(projLayout.slot.name): payload sizes "
                            + "(\(payload.packed.count), \(payload.scales.count), \(payload.biases.count)) "
                            + "do not match layout "
                            + "(\(projLayout.packedBytes), \(projLayout.scaleBytes), \(projLayout.biasBytes))")
                }
                if includeDigests {
                    hasher.update(payload.packed)
                    hasher.update(payload.scales)
                    if projLayout.biasBytes > 0 { hasher.update(payload.biases) }
                }
                try writeData(descriptor, payload.packed, at: cursor, path: path)
                cursor += UInt64(projLayout.packedBytes)
                try writeData(descriptor, payload.scales, at: cursor, path: path)
                cursor += UInt64(projLayout.scaleBytes)
                if projLayout.biasBytes > 0 {
                    try writeData(descriptor, payload.biases, at: cursor, path: path)
                    cursor += UInt64(projLayout.biasBytes)
                }
            }
            if !padding.isEmpty {
                try writeAll(descriptor, padding, at: cursor, path: path)
            }
            if includeDigests {
                computedDigests.append(hasher.finalize())
            }
        }

        let finalLayout = try layout(
            gate: gate,
            up: up,
            down: down,
            expertCount: expertCount,
            contentKind: contentKind,
            expertDigests: includeDigests ? computedDigests : nil,
            formatVersion: formatVersion)
        let header = encodedHeader(finalLayout)
        try writeAll(descriptor, header, at: 0, path: path)
        return finalLayout
    }

    static func writeData(
        _ descriptor: Int32, _ data: Data, at offset: UInt64, path: String
    ) throws {
        try data.withUnsafeBytes { try writeAll(descriptor, $0, at: offset, path: path) }
    }

    static func writeAll(
        _ descriptor: Int32, _ bytes: [UInt8], at offset: UInt64, path: String
    ) throws {
        try bytes.withUnsafeBytes { try writeAll(descriptor, $0, at: offset, path: path) }
    }

    static func writeAll(
        _ descriptor: Int32, _ bytes: UnsafeRawBufferPointer, at offset: UInt64, path: String
    ) throws {
        guard let base = bytes.baseAddress, bytes.count > 0 else { return }
        var written = 0
        while written < bytes.count {
            let result = pwrite(
                descriptor, base + written, bytes.count - written, off_t(offset) + off_t(written))
            if result < 0 {
                if errno == EINTR { continue }
                throw StorageCoreError.posix(operation: "pwrite", path: path, code: errno)
            }
            if result == 0 {
                throw StorageCoreError.shortTransfer(
                    operation: "pwrite", path: path, offset: offset,
                    expected: bytes.count, actual: written)
            }
            written += result
        }
    }

    // MARK: - Verification

    /// Verify a contiguous bundle buffer against the expert's recorded SHA-256.
    public static func verifyExpertDigest(
        _ bytes: UnsafeRawBufferPointer,
        layout: Layout,
        expert: Int
    ) throws {
        guard bytes.count >= layout.bundlePayloadBytes else {
            throw ExpertBundleContainerError.truncated(
                path: "<memory>",
                expectedBytes: UInt64(layout.bundlePayloadBytes),
                actualBytes: UInt64(bytes.count))
        }
        try verifyExpertDigest(
            segments: [UnsafeRawBufferPointer(start: bytes.baseAddress, count: layout.bundlePayloadBytes)],
            layout: layout,
            expert: expert)
    }

    /// Verify scattered bundle segments (for example the 9 `preadv` destination
    /// buffers in `[gate(p,s,b), up(p,s,b), down(p,s,b)]` order) against the
    /// expert's recorded SHA-256 without copying them into a flat buffer.
    public static func verifyExpertDigest(
        segments: [UnsafeRawBufferPointer],
        layout: Layout,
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
            total += segment.count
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

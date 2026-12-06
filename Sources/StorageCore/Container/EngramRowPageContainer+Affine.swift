import Darwin
import Foundation

/// The affine mode of the row-page container: version 2 of `MNRNENG1`.
///
/// Qwen4's hashed n-gram table is MLX affine, not FP8: each row is
/// `rowValues` values packed at `bits` bits, with one scale and one bias per
/// group of `groupSize` values. ADR 0026 extends the V4.1 layout by a bias run,
/// so a page is
///
/// ```text
/// [ row 0 packed | ... | row R-1 packed ]   R × rowPackedBytes
/// [ row 0 scales | ... | row R-1 scales ]   R × rowScaleBytes
/// [ row 0 biases | ... | row R-1 biases ]   R × rowBiasBytes
/// [ zero padding to pageBytes ]
/// ```
///
/// and any row's packed values, scales and biases are inside one aligned read.
///
/// ## Header, little-endian, 16384 bytes with everything after byte 108 zero
///
/// Bytes 0 to 87 keep version 1's fields with version 1's meaning, except that
/// byte 40 names the packed row width where version 1 named the FP8 row width,
/// and the dtype words use the affine codes:
///
/// ```text
///   0  char[8]  magic "MNRNENG1"
///   8  uint32   version              = 2
///  12  uint32   headerBytes          = 16384
///  16  uint64   tableRows
///  24  uint64   rowBase
///  32  uint64   partRows
///  40  uint32   rowPackedBytes       rowValues * bits / 8
///  44  uint32   rowScaleBytes        rowValues / groupSize * 2
///  48  uint32   pageBytes
///  52  uint32   rowsPerPage          the densest packing of whole rows
///  56  uint64   pageCount            ceil(partRows / rowsPerPage)
///  64  uint64   firstPageOffset      = 16384
///  72  uint32   weightDType          1 = affine
///  76  uint32   scaleDType           2 = bfloat16 (the tile container's codes)
///  80  uint32   scaleGroupSize
///  84  uint32   partIndex
///  88  uint32   bits
///  92  uint32   rowValues
///  96  uint32   rowBiasBytes         = rowScaleBytes
/// 100  uint32   scaleOffsetInPage    rowsPerPage * rowPackedBytes
/// 104  uint32   biasOffsetInPage     scaleOffsetInPage + rowsPerPage * rowScaleBytes
/// ```
///
/// The writer is `Tools/qwen4/affine_rowpage.py`; this reader re-derives every
/// derivable field and refuses a header that contradicts its own geometry, as
/// that module's reader does. The two readers are separate entry points: the
/// FP8 reader (``EngramRowPageContainer/open(path:)``) refuses a version-2 file
/// by its version word and this one refuses a version-1 file the same way, so
/// no caller can read affine bytes as FP8 or the reverse.
extension EngramRowPageContainer {
    /// The version of an affine row-page file.
    public static let affineVersion: UInt32 = 2
    /// Bytes of the fixed part of a version-2 header. Everything after is zero.
    static let affineHeaderFieldBytes = 108
    /// The weight dtype code version 2 writes at byte 72.
    public static let affineWeightDType: UInt32 = 1

    /// One affine part file's geometry. Every field is in that file's header.
    public struct AffineLayout: Sendable, Equatable, Codable {
        public let tableRows: UInt64
        public let rowBase: UInt64
        public let partRows: UInt64
        public let rowValues: Int
        public let bits: Int
        public let groupSize: Int
        public let rowPackedBytes: Int
        public let rowScaleBytes: Int
        public let rowBiasBytes: Int
        public let pageBytes: Int
        public let rowsPerPage: Int
        public let pageCount: UInt64
        public let firstPageOffset: UInt64
        public let scaleDType: TileScaleDType
        public let partIndex: Int
        /// Where a page's scale run begins, relative to the page.
        public let scaleOffsetInPage: Int
        /// Where a page's bias run begins, relative to the page.
        public let biasOffsetInPage: Int

        public var rowBytes: Int { rowPackedBytes + rowScaleBytes + rowBiasBytes }
        /// Zero bytes at the end of every page.
        public var padBytesPerPage: Int { pageBytes - rowsPerPage * rowBytes }
        public var payloadBytes: UInt64 { pageCount * UInt64(pageBytes) }
        public var totalBytes: UInt64 { firstPageOffset + payloadBytes }
        /// One past the last table row this part holds.
        public var rowEnd: UInt64 { rowBase + partRows }

        public func contains(row: UInt64) -> Bool {
            row >= rowBase && row < rowEnd
        }

        public func pageOffset(_ page: UInt64) throws -> UInt64 {
            guard page < pageCount else {
                throw EngramContainerError.pageOutOfRange(page: page, pageCount: pageCount)
            }
            return firstPageOffset + page * UInt64(pageBytes)
        }

        /// The aligned page holding one table row, and the three offsets of
        /// its runs inside that page.
        public func locate(row: UInt64) throws -> AffineRowLocation {
            guard contains(row: row) else {
                throw EngramContainerError.rowOutOfRange(
                    row: row, rowBase: rowBase, rows: partRows)
            }
            let local = row - rowBase
            let page = local / UInt64(rowsPerPage)
            let within = Int(local % UInt64(rowsPerPage))
            return AffineRowLocation(
                page: page,
                pageOffset: try pageOffset(page),
                packedOffsetInPage: within * rowPackedBytes,
                scaleOffsetInPage: scaleOffsetInPage + within * rowScaleBytes,
                biasOffsetInPage: biasOffsetInPage + within * rowBiasBytes)
        }
    }

    /// The address arithmetic for one affine row, resolved.
    public struct AffineRowLocation: Sendable, Equatable {
        public let page: UInt64
        /// Aligned file offset of the page holding the row.
        public let pageOffset: UInt64
        public let packedOffsetInPage: Int
        public let scaleOffsetInPage: Int
        public let biasOffsetInPage: Int
    }

    /// One row's packed values, scales and biases, from one aligned page read.
    public struct AffineRow: Sendable, Equatable {
        public let row: UInt64
        public let packed: [UInt8]
        public let scales: [UInt8]
        public let biases: [UInt8]

        public init(row: UInt64, packed: [UInt8], scales: [UInt8], biases: [UInt8]) {
            self.row = row
            self.packed = packed
            self.scales = scales
            self.biases = biases
        }
    }

    // MARK: - Opening

    /// Read and validate an affine part header, and check the file is exactly
    /// as long as that header describes.
    public static func openAffine(path: String) throws -> AffineLayout {
        let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }
        return try openAffine(fileDescriptor: descriptor, path: path)
    }

    /// Read an affine part through an already-authorized descriptor, which the
    /// caller keeps owning.
    public static func openAffine(fileDescriptor descriptor: Int32, path: String) throws
        -> AffineLayout
    {
        let layout = try decodeAffineHeader(readHeader(fileDescriptor: descriptor, path: path))
        try checkLength(fileDescriptor: descriptor, path: path, expected: layout.totalBytes)
        return layout
    }

    static func decodeAffineHeader(_ header: [UInt8]) throws -> AffineLayout {
        guard header.count >= headerBytes else {
            throw EngramContainerError.malformedHeader(
                "header is \(header.count) bytes; the format reserves \(headerBytes)")
        }
        let found = String(decoding: header[0..<8], as: UTF8.self)
        guard found == magic else {
            throw EngramContainerError.badMagic(found: found)
        }
        var cursor = 8
        func take<T: FixedWidthInteger>(_ type: T.Type) -> T {
            let value = header.withUnsafeBytes {
                T(littleEndian: $0.loadUnaligned(fromByteOffset: cursor, as: T.self))
            }
            cursor += MemoryLayout<T>.size
            return value
        }

        let fileVersion = take(UInt32.self)
        guard fileVersion == affineVersion else {
            throw EngramContainerError.unsupportedVersion(fileVersion)
        }
        let declaredHeaderBytes = take(UInt32.self)
        let tableRows = take(UInt64.self)
        let rowBase = take(UInt64.self)
        let partRows = take(UInt64.self)
        let rowPackedBytes = Int(take(UInt32.self))
        let rowScaleBytes = Int(take(UInt32.self))
        let pageBytes = Int(take(UInt32.self))
        let rowsPerPage = Int(take(UInt32.self))
        let pageCount = take(UInt64.self)
        let firstPageOffset = take(UInt64.self)
        let rawWeightDType = take(UInt32.self)
        let rawScaleDType = take(UInt32.self)
        let groupSize = Int(take(UInt32.self))
        let partIndex = Int(take(UInt32.self))
        let bits = Int(take(UInt32.self))
        let rowValues = Int(take(UInt32.self))
        let rowBiasBytes = Int(take(UInt32.self))
        let scaleOffsetInPage = Int(take(UInt32.self))
        let biasOffsetInPage = Int(take(UInt32.self))
        precondition(cursor == affineHeaderFieldBytes)

        guard declaredHeaderBytes == UInt32(headerBytes),
            firstPageOffset == UInt64(headerBytes)
        else {
            throw EngramContainerError.malformedHeader(
                "headerBytes \(declaredHeaderBytes) or firstPageOffset \(firstPageOffset) "
                    + "is not \(headerBytes)")
        }
        guard rawWeightDType == affineWeightDType else {
            throw EngramContainerError.geometryUnsupported(
                "weight dtype \(rawWeightDType) is not affine (\(affineWeightDType))")
        }
        // Reserved bytes are checked, not skipped: a future field written by a
        // producer this build does not understand must not be read as padding.
        guard header[affineHeaderFieldBytes..<headerBytes].allSatisfy({ $0 == 0 }) else {
            throw EngramContainerError.malformedHeader("reserved header bytes are not zero")
        }

        // The checks of `affine_rowpage.validate`, in its order.
        let affineBits = TileQuantMode.affine.supportedBits
        guard affineBits.contains(bits) else {
            throw EngramContainerError.geometryUnsupported(
                "bits \(bits) is not an affine width "
                    + affineBits.map(String.init).joined(separator: ", "))
        }
        // BF16 only, as the writer: MLX returns affine scales in the source
        // tensor's dtype, and both Qwen4 sources are BF16.
        guard let scaleDType = TileScaleDType(rawValue: rawScaleDType),
            scaleDType == .bfloat16
        else {
            throw EngramContainerError.geometryUnsupported(
                "scale dtype \(rawScaleDType) is not bfloat16 "
                    + "(\(TileScaleDType.bfloat16.rawValue))")
        }
        guard groupSize > 0, rowValues > 0, rowValues % groupSize == 0 else {
            throw EngramContainerError.geometryUnsupported(
                "\(rowValues) values a row are not whole groups of \(groupSize)")
        }
        guard (rowValues * bits) % 32 == 0 else {
            throw EngramContainerError.geometryUnsupported(
                "\(rowValues) values at \(bits) bits are not a whole number of uint32 words")
        }
        guard pageBytes > 0, pageBytes % 4096 == 0, headerBytes % pageBytes == 0 else {
            throw EngramContainerError.geometryUnsupported(
                "pageBytes \(pageBytes) is not an aligned read that divides the "
                    + "\(headerBytes)-byte header")
        }
        let derivedPacked = rowValues * bits / 8
        let derivedScale = rowValues / groupSize * scaleDType.elementBytes
        let derivedBias = derivedScale
        let rowBytes = derivedPacked + derivedScale + derivedBias
        guard rowBytes <= pageBytes else {
            throw EngramContainerError.geometryUnsupported(
                "a \(rowBytes)-byte row does not fit in a \(pageBytes)-byte page")
        }
        guard tableRows > 0, partRows > 0 else {
            throw EngramContainerError.geometryUnsupported(
                "a table and a part must both have rows")
        }
        let end = rowBase.addingReportingOverflow(partRows)
        guard !end.overflow, end.partialValue <= tableRows else {
            throw EngramContainerError.geometryUnsupported(
                "part rows [\(rowBase), \(rowBase)+\(partRows)) fall outside a table "
                    + "of \(tableRows)")
        }

        // Everything derivable is re-derived and compared.
        // Every step below is bounded: the 32-bit header words make the row
        // sizes at most a few times 2^35, `densest` is at least 1 because the
        // row fits in a page, and the 64-bit row count is only divided. The
        // file length is checked for overflow before it is accepted.
        let densest = pageBytes / rowBytes
        let derivedPages = pagesHolding(partRows, rowsPerPage: densest)
        let derivedScaleAt = densest * derivedPacked
        let derivedBiasAt = derivedScaleAt + densest * derivedScale
        let stated = [
            rowPackedBytes, rowScaleBytes, rowBiasBytes, rowsPerPage,
            scaleOffsetInPage, biasOffsetInPage,
        ]
        let derived = [
            derivedPacked, derivedScale, derivedBias, densest, derivedScaleAt, derivedBiasAt,
        ]
        guard stated == derived, pageCount == derivedPages else {
            throw EngramContainerError.malformedHeader(
                "header fields (packed, scales, biases, rows a page, scale at, bias at) "
                    + "\(stated) and \(pageCount) pages contradict the geometry \(derived) and "
                    + "\(derivedPages) pages")
        }
        try checkFileBytes(
            pageCount: pageCount, pageBytes: pageBytes, firstPageOffset: firstPageOffset)

        return AffineLayout(
            tableRows: tableRows,
            rowBase: rowBase,
            partRows: partRows,
            rowValues: rowValues,
            bits: bits,
            groupSize: groupSize,
            rowPackedBytes: rowPackedBytes,
            rowScaleBytes: rowScaleBytes,
            rowBiasBytes: rowBiasBytes,
            pageBytes: pageBytes,
            rowsPerPage: rowsPerPage,
            pageCount: pageCount,
            firstPageOffset: firstPageOffset,
            scaleDType: scaleDType,
            partIndex: partIndex,
            scaleOffsetInPage: scaleOffsetInPage,
            biasOffsetInPage: biasOffsetInPage)
    }

    // MARK: - Reading

    /// One affine row, in one aligned `pageBytes` read. The caller keeps
    /// owning `descriptor`.
    public static func readAffineRow(
        fileDescriptor descriptor: Int32,
        path: String,
        layout: AffineLayout,
        row: UInt64
    ) throws -> AffineRow {
        let location = try layout.locate(row: row)
        var page = [UInt8](repeating: 0, count: layout.pageBytes)
        try readPage(
            fileDescriptor: descriptor, path: path, pageBytes: layout.pageBytes,
            offset: location.pageOffset, into: &page)
        return makeAffineRow(row, from: page, at: location, layout: layout)
    }

    /// A batch of affine rows, in one aligned page read per distinct page,
    /// ascending. Results come back in the caller's order, including repeats.
    public static func readAffineRows(
        fileDescriptor descriptor: Int32,
        path: String,
        layout: AffineLayout,
        rows: [UInt64]
    ) throws -> [AffineRow] {
        guard !rows.isEmpty else { return [] }
        let locations = try rows.map { try layout.locate(row: $0) }
        var pages = [UInt64: [UInt8]]()
        pages.reserveCapacity(locations.count)
        for offset in Set(locations.map(\.pageOffset)).sorted() {
            var page = [UInt8](repeating: 0, count: layout.pageBytes)
            try readPage(
                fileDescriptor: descriptor, path: path, pageBytes: layout.pageBytes,
                offset: offset, into: &page)
            pages[offset] = page
        }
        return zip(rows, locations).map { row, location in
            makeAffineRow(row, from: pages[location.pageOffset]!, at: location, layout: layout)
        }
    }

    private static func makeAffineRow(
        _ row: UInt64, from page: [UInt8], at location: AffineRowLocation,
        layout: AffineLayout
    ) -> AffineRow {
        let packed = location.packedOffsetInPage
        let scales = location.scaleOffsetInPage
        let biases = location.biasOffsetInPage
        return AffineRow(
            row: row,
            packed: Array(page[packed..<(packed + layout.rowPackedBytes)]),
            scales: Array(page[scales..<(scales + layout.rowScaleBytes)]),
            biases: Array(page[biases..<(biases + layout.rowBiasBytes)]))
    }
}

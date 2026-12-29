import Darwin
import Foundation

/// The single-plane GGML mode of the row-page container: version 3 of `MNRNENG1`.
///
/// GSQ-RCO embeds lookup tables (`per_layer_token_embd.weight` / Engram tables)
/// as single-plane GGML blocks (`IQ4_NL`, `Q8_0`, or `BF16`) where each row's
/// scales live inline inside its quantization blocks. A 4 KiB page holds
/// `rowsPerPage = pageBytes / rowBytes` whole rows contiguously with zero row
/// straddling:
///
/// ```text
/// [ row 0 | row 1 | ... | row R-1 | zero padding to pageBytes ]
/// ```
///
/// Examples at `pageBytes = 4096`:
/// - `IQ4_NL`, `dim = 256`: `rowBytes = 144` B -> `28` rows/page, `64` B pad.
/// - `Q8_0`, `dim = 128`: `rowBytes = 136` B -> `30` rows/page, `16` B pad.
/// - `BF16`, `dim = 256`: `rowBytes = 512` B -> `8` rows/page, `0` B pad.
///
/// ## Header, little-endian, 16384 bytes with everything after byte 96 zero
///
/// ```text
///   0  char[8]  magic "MNRNENG1"
///   8  uint32   version          = 3
///  12  uint32   headerBytes      = 16384
///  16  uint64   tableRows        rows in the whole table across all parts
///  24  uint64   rowBase          first table row in this part
///  32  uint64   partRows         rows in this part
///  40  uint32   rowBytes         = ggmlType.rowBytes(cols: rowValues)
///  44  uint32   rowScaleBytes    = 0 (scales are inline in GGML blocks)
///  48  uint32   pageBytes        4096 (positive multiple of 4096 dividing 16384)
///  52  uint32   rowsPerPage      = pageBytes / rowBytes
///  56  uint64   pageCount        = ceil(partRows / rowsPerPage)
///  64  uint64   firstPageOffset  = 16384
///  72  uint32   weightDType      = 2 (ggml)
///  76  uint32   ggmlType         upstream ggml_type raw ID (20=IQ4_NL, 8=Q8_0, 30=BF16)
///  80  uint32   blockElements    = ggmlType.blockElements
///  84  uint32   partIndex
///  88  uint32   rowValues        embedding dimension (cols)
///  92  uint32   blockBytes       = ggmlType.blockBytes
/// ```
///
/// Mirrors `Tools/gsq_rco/container/engram_v3.py` byte for byte. Version-1
/// (`open`) and version-2 (`openAffine`) readers refuse version 3 cleanly, and
/// `openGGML` refuses versions 1 and 2 cleanly.
extension EngramRowPageContainer {
    /// Format version for single-plane GGML row-page files.
    public static let ggmlVersion: UInt32 = 3
    /// Bytes of the fixed part of a version-3 header. Everything after is zero.
    static let ggmlHeaderFieldBytes = 96
    /// Weight dtype code version 3 writes at byte 72.
    public static let ggmlWeightDType: UInt32 = 2
    /// GGML quantization types permitted in version-3 row-page files.
    public static let supportedGGMLTypes: [GGMLQuantType] = [.iq4_nl, .q8_0, .bf16]

    /// One GGML row-page part file's geometry. Every field is in that file's header.
    public struct GGMLLayout: Sendable, Equatable, Codable {
        public let tableRows: UInt64
        public let rowBase: UInt64
        public let partRows: UInt64
        public let rowValues: Int
        public let ggmlType: GGMLQuantType
        public let rowBytes: Int
        public let pageBytes: Int
        public let rowsPerPage: Int
        public let pageCount: UInt64
        public let firstPageOffset: UInt64
        public let partIndex: Int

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

        /// The aligned page holding one table row, and its byte offset inside that page.
        public func locate(row: UInt64) throws -> GGMLRowLocation {
            guard contains(row: row) else {
                throw EngramContainerError.rowOutOfRange(
                    row: row, rowBase: rowBase, rows: partRows)
            }
            let local = row - rowBase
            let page = local / UInt64(rowsPerPage)
            let within = Int(local % UInt64(rowsPerPage))
            return GGMLRowLocation(
                page: page,
                pageOffset: try pageOffset(page),
                rowOffsetInPage: within * rowBytes)
        }
    }

    /// The address arithmetic for one GGML row, resolved.
    public struct GGMLRowLocation: Sendable, Equatable {
        public let page: UInt64
        /// 4 KiB-aligned file offset of the page holding the row.
        public let pageOffset: UInt64
        /// Byte offset of the row within the page (`within * rowBytes`).
        public let rowOffsetInPage: Int
    }

    /// One row's single-plane GGML bytes, from one aligned page read.
    public struct GGMLRow: Sendable, Equatable {
        public let row: UInt64
        public let bytes: [UInt8]

        public init(row: UInt64, bytes: [UInt8]) {
            self.row = row
            self.bytes = bytes
        }
    }

    // MARK: - Layout & Header

    /// Validate parameters and build a deterministic GGML row-page part layout.
    public static func ggmlLayout(
        tableRows: UInt64,
        rowBase: UInt64 = 0,
        partRows: UInt64? = nil,
        rowValues: Int,
        ggmlType: GGMLQuantType,
        pageBytes: Int = defaultPageBytes,
        partIndex: Int = 0
    ) throws -> GGMLLayout {
        guard supportedGGMLTypes.contains(ggmlType) else {
            throw EngramContainerError.geometryUnsupported(
                "ggml type \(ggmlType.name) is not supported for GGML row pages "
                    + "(supported: \(supportedGGMLTypes.map(\.name).joined(separator: ", ")))")
        }
        guard rowValues > 0, rowValues <= Int(UInt32.max) else {
            throw EngramContainerError.geometryUnsupported(
                "rowValues \(rowValues) must be in 1...\(UInt32.max)")
        }
        let derivedRowBytes: Int
        do {
            derivedRowBytes = try ggmlType.rowBytes(cols: rowValues)
        } catch {
            throw EngramContainerError.geometryUnsupported("\(error)")
        }
        guard pageBytes > 0, pageBytes <= Int(UInt32.max),
            pageBytes % 4096 == 0, headerBytes % pageBytes == 0
        else {
            throw EngramContainerError.geometryUnsupported(
                "pageBytes \(pageBytes) is not an aligned read that divides the "
                    + "\(headerBytes)-byte header")
        }
        guard derivedRowBytes <= pageBytes else {
            throw EngramContainerError.geometryUnsupported(
                "a \(derivedRowBytes)-byte \(ggmlType.name) row does not fit in a "
                    + "\(pageBytes)-byte page")
        }
        guard partIndex >= 0, partIndex <= Int(UInt32.max) else {
            throw EngramContainerError.geometryUnsupported(
                "partIndex \(partIndex) must be in 0...\(UInt32.max)")
        }
        let resolvedPartRows: UInt64
        if let partRows {
            resolvedPartRows = partRows
        } else {
            guard rowBase <= tableRows else {
                throw EngramContainerError.geometryUnsupported(
                    "rowBase \(rowBase) exceeds tableRows \(tableRows)")
            }
            resolvedPartRows = tableRows - rowBase
        }
        guard tableRows > 0, resolvedPartRows > 0 else {
            throw EngramContainerError.geometryUnsupported(
                "a table and a part must both have rows")
        }
        let end = rowBase.addingReportingOverflow(resolvedPartRows)
        guard !end.overflow, end.partialValue <= tableRows else {
            throw EngramContainerError.geometryUnsupported(
                "part rows [\(rowBase), \(rowBase)+\(resolvedPartRows)) fall outside a table "
                    + "of \(tableRows)")
        }
        let densest = pageBytes / derivedRowBytes
        let pageCount = pagesHolding(resolvedPartRows, rowsPerPage: densest)
        let firstPageOffset = UInt64(headerBytes)
        try checkFileBytes(
            pageCount: pageCount, pageBytes: pageBytes, firstPageOffset: firstPageOffset)

        return GGMLLayout(
            tableRows: tableRows,
            rowBase: rowBase,
            partRows: resolvedPartRows,
            rowValues: rowValues,
            ggmlType: ggmlType,
            rowBytes: derivedRowBytes,
            pageBytes: pageBytes,
            rowsPerPage: densest,
            pageCount: pageCount,
            firstPageOffset: firstPageOffset,
            partIndex: partIndex)
    }

    public static func encodedGGMLHeader(_ layout: GGMLLayout) -> [UInt8] {
        var header = [UInt8](repeating: 0, count: headerBytes)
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
        cursor = 8
        put(ggmlVersion)
        put(UInt32(headerBytes))
        put(layout.tableRows)
        put(layout.rowBase)
        put(layout.partRows)
        put(UInt32(layout.rowBytes))
        put(UInt32(0))  // rowScaleBytes == 0 (single-plane)
        put(UInt32(layout.pageBytes))
        put(UInt32(layout.rowsPerPage))
        put(layout.pageCount)
        put(layout.firstPageOffset)
        put(ggmlWeightDType)
        put(layout.ggmlType.rawValue)
        put(UInt32(layout.ggmlType.blockElements))
        put(UInt32(layout.partIndex))
        put(UInt32(layout.rowValues))
        put(UInt32(layout.ggmlType.blockBytes))
        precondition(cursor == ggmlHeaderFieldBytes)
        return header
    }

    // MARK: - Opening

    /// Read and validate a GGML row-page part header, and check that the file is
    /// exactly as long as its header describes.
    public static func openGGML(path: String) throws -> GGMLLayout {
        let descriptor = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }
        return try openGGML(fileDescriptor: descriptor, path: path)
    }

    /// Read a GGML row-page part through an already-open descriptor.
    public static func openGGML(fileDescriptor descriptor: Int32, path: String) throws
        -> GGMLLayout
    {
        let layout = try decodeGGMLHeader(readHeader(fileDescriptor: descriptor, path: path))
        try checkLength(fileDescriptor: descriptor, path: path, expected: layout.totalBytes)
        return layout
    }

    static func decodeGGMLHeader(_ header: [UInt8]) throws -> GGMLLayout {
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
            let value = header.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> T in
                T(littleEndian: raw.loadUnaligned(fromByteOffset: cursor, as: T.self))
            }
            cursor += MemoryLayout<T>.size
            return value
        }

        let fileVersion = take(UInt32.self)
        guard fileVersion == ggmlVersion else {
            throw EngramContainerError.unsupportedVersion(fileVersion)
        }
        let declaredHeaderBytes = take(UInt32.self)
        let tableRows = take(UInt64.self)
        let rowBase = take(UInt64.self)
        let partRows = take(UInt64.self)
        let declaredRowBytes = Int(take(UInt32.self))
        let declaredRowScaleBytes = take(UInt32.self)
        let pageBytes = Int(take(UInt32.self))
        let declaredRowsPerPage = Int(take(UInt32.self))
        let declaredPageCount = take(UInt64.self)
        let firstPageOffset = take(UInt64.self)
        let rawWeightDType = take(UInt32.self)
        let rawGGMLType = take(UInt32.self)
        let declaredBlockElements = Int(take(UInt32.self))
        let partIndex = Int(take(UInt32.self))
        let rowValues = Int(take(UInt32.self))
        let declaredBlockBytes = Int(take(UInt32.self))
        precondition(cursor == ggmlHeaderFieldBytes)

        guard declaredHeaderBytes == UInt32(headerBytes),
            firstPageOffset == UInt64(headerBytes)
        else {
            throw EngramContainerError.malformedHeader(
                "headerBytes \(declaredHeaderBytes) or firstPageOffset \(firstPageOffset) "
                    + "is not \(headerBytes)")
        }
        guard declaredRowScaleBytes == 0 else {
            throw EngramContainerError.malformedHeader(
                "GGML row page requires rowScaleBytes == 0, got \(declaredRowScaleBytes)")
        }
        guard header[ggmlHeaderFieldBytes..<headerBytes].allSatisfy({ $0 == 0 }) else {
            throw EngramContainerError.malformedHeader("reserved header bytes are not zero")
        }
        guard rawWeightDType == ggmlWeightDType else {
            throw EngramContainerError.geometryUnsupported(
                "weight dtype \(rawWeightDType) is not ggml (\(ggmlWeightDType))")
        }
        guard let ggmlType = GGMLQuantType(rawValue: rawGGMLType) else {
            throw EngramContainerError.geometryUnsupported(
                "unknown ggml type \(rawGGMLType)")
        }
        guard declaredBlockElements == ggmlType.blockElements,
            declaredBlockBytes == ggmlType.blockBytes
        else {
            throw EngramContainerError.malformedHeader(
                "block geometry (\(declaredBlockElements), \(declaredBlockBytes)) contradicts "
                    + "\(ggmlType.name) (\(ggmlType.blockElements), \(ggmlType.blockBytes))")
        }

        let derived = try ggmlLayout(
            tableRows: tableRows,
            rowBase: rowBase,
            partRows: partRows,
            rowValues: rowValues,
            ggmlType: ggmlType,
            pageBytes: pageBytes,
            partIndex: partIndex)

        guard declaredRowBytes == derived.rowBytes,
            declaredRowsPerPage == derived.rowsPerPage,
            declaredPageCount == derived.pageCount
        else {
            throw EngramContainerError.malformedHeader(
                "header fields (rowBytes, rowsPerPage, pageCount) "
                    + "(\(declaredRowBytes), \(declaredRowsPerPage), \(declaredPageCount)) "
                    + "contradict derived (\(derived.rowBytes), \(derived.rowsPerPage), \(derived.pageCount))")
        }

        return derived
    }

    // MARK: - Reading

    /// One GGML row, in one aligned `pageBytes` read.
    public static func readGGMLRow(
        fileDescriptor descriptor: Int32,
        path: String,
        layout: GGMLLayout,
        row: UInt64
    ) throws -> GGMLRow {
        let location = try layout.locate(row: row)
        var page = [UInt8](repeating: 0, count: layout.pageBytes)
        try readPage(
            fileDescriptor: descriptor, path: path, pageBytes: layout.pageBytes,
            offset: location.pageOffset, into: &page)
        return makeGGMLRow(row, from: page, at: location, layout: layout)
    }

    /// A batch of GGML rows, in one aligned page read per distinct page,
    /// ascending. Results come back in the caller's order, including repeats.
    public static func readGGMLRows(
        fileDescriptor descriptor: Int32,
        path: String,
        layout: GGMLLayout,
        rows: [UInt64]
    ) throws -> [GGMLRow] {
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
            makeGGMLRow(row, from: pages[location.pageOffset]!, at: location, layout: layout)
        }
    }

    /// Distinct aligned page offsets touched by `rows`, ascending.
    public static func ggmlPageOffsets(layout: GGMLLayout, rows: [UInt64]) throws -> [UInt64] {
        var seen = Set<UInt64>()
        var offsets = [UInt64]()
        for row in rows {
            let offset = try layout.locate(row: row).pageOffset
            if seen.insert(offset).inserted { offsets.append(offset) }
        }
        return offsets.sorted()
    }

    private static func makeGGMLRow(
        _ row: UInt64, from page: [UInt8], at location: GGMLRowLocation, layout: GGMLLayout
    ) -> GGMLRow {
        let start = location.rowOffsetInPage
        return GGMLRow(
            row: row,
            bytes: Array(page[start..<(start + layout.rowBytes)]))
    }

    // MARK: - Writing

    /// Write a GGML row-page part file by pulling each global table row's raw
    /// GGML bytes (`layout.rowBytes` long) from `provider`.
    @discardableResult
    public static func writeGGML(
        path: String,
        layout: GGMLLayout,
        uncached: Bool = false,
        provider: (UInt64) throws -> Data
    ) throws -> GGMLLayout {
        // Re-validate the caller's layout through ggmlLayout so direct struct
        // values cannot emit a contradictory header.
        let validated = try ggmlLayout(
            tableRows: layout.tableRows,
            rowBase: layout.rowBase,
            partRows: layout.partRows,
            rowValues: layout.rowValues,
            ggmlType: layout.ggmlType,
            pageBytes: layout.pageBytes,
            partIndex: layout.partIndex)
        guard validated == layout else {
            throw EngramContainerError.malformedHeader(
                "GGMLLayout fields contradict its geometry")
        }

        let descriptor = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o644)
        guard descriptor >= 0 else {
            throw StorageCoreError.posix(operation: "open", path: path, code: errno)
        }
        defer { close(descriptor) }

        let header = encodedGGMLHeader(validated)
        try writeAllGGML(descriptor, header, at: 0, path: path)
        if uncached {
            _ = fcntl(descriptor, F_NOCACHE, 1)
        }

        var pageBuffer = [UInt8](repeating: 0, count: validated.pageBytes)
        let perPage = UInt64(validated.rowsPerPage)
        for page in 0..<validated.pageCount {
            // Zero the entire page before filling so trailing pad and partial
            // final pages are deterministically zeroed.
            pageBuffer.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) -> Void in
                raw.initializeMemory(as: UInt8.self, repeating: 0)
            }
            let localStart = page * perPage
            let take = Int(min(perPage, validated.partRows - localStart))
            for slot in 0..<take {
                let globalRow = validated.rowBase + localStart + UInt64(slot)
                let rowData = try provider(globalRow)
                guard rowData.count == validated.rowBytes else {
                    throw EngramContainerError.geometryUnsupported(
                        "row \(globalRow): got \(rowData.count) bytes, expected \(validated.rowBytes)")
                }
                let dstOffset = slot * validated.rowBytes
                rowData.withUnsafeBytes { (src: UnsafeRawBufferPointer) -> Void in
                    guard let srcBase = src.baseAddress else { return }
                    pageBuffer.withUnsafeMutableBytes {
                        (dst: UnsafeMutableRawBufferPointer) -> Void in
                        guard let dstBase = dst.baseAddress else { return }
                        memcpy(dstBase + dstOffset, srcBase, validated.rowBytes)
                    }
                }
            }
            let offset = try validated.pageOffset(page)
            try writeAllGGML(descriptor, pageBuffer, at: offset, path: path)
        }

        return validated
    }

    private static func writeAllGGML(
        _ descriptor: Int32, _ bytes: [UInt8], at offset: UInt64, path: String
    ) throws {
        guard let position = off_t(exactly: offset) else {
            throw EngramContainerError.malformedHeader(
                "page offset \(offset) is not representable by this process")
        }
        try bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> Void in
            guard let base = raw.baseAddress, raw.count > 0 else { return }
            var written = 0
            while written < raw.count {
                let result = pwrite(
                    descriptor, base + written, raw.count - written,
                    position + off_t(written))
                if result < 0 {
                    if errno == EINTR { continue }
                    throw StorageCoreError.posix(operation: "pwrite", path: path, code: errno)
                }
                if result == 0 {
                    throw StorageCoreError.shortTransfer(
                        operation: "pwrite", path: path, offset: offset + UInt64(written),
                        expected: raw.count - written, actual: 0)
                }
                written += result
            }
        }
    }
}

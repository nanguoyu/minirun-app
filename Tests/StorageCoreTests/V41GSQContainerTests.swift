import Darwin
import Foundation
import Testing

@testable import StorageCore

/// Python-to-Swift round-trip tests verifying that real containers emitted by
/// `Tools/gsq_rco/build_v41_gsq_artifact.py` open and verify cleanly through
/// `ExpertBundleContainer` v3 and `EngramRowPageContainer` v3 (`IQ4_NL`).
@Suite("V41GSQContainerTests")
struct V41GSQContainerTests {
    #if os(macOS)
    private static func repoRoot() -> URL {
        // Tests/StorageCoreTests/V41GSQContainerTests.swift -> repo root
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    @Test("Python V4.1 GSQ builder EXPB v3 and EngramRowPage v3 IQ4_NL load cleanly in StorageCore")
    func pythonEmittedV41ContainerLoadsInStorageCore() throws {
        let root = Self.repoRoot()
        let script = root
            .appendingPathComponent("Tools")
            .appendingPathComponent("gsq_rco")
            .appendingPathComponent("test_build_v41_gsq_artifact.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            // Public export excludes Tools/gsq_rco; skip cleanly without failing.
            return
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("v41-gsq-swift-roundtrip-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["python3", script.path, "--emit-synthetic-container", tmp.path]
        let stderrPipe = Pipe()
        process.standardError = stderrPipe
        try process.run()
        process.waitUntilExit()
        let stderrText =
            String(data: stderrPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)
            ?? ""
        #expect(
            process.terminationStatus == 0,
            "synthetic container emission failed (\(process.terminationStatus)): \(stderrText)")

        let containerDir = tmp.appendingPathComponent("container", isDirectory: true)
        let manifestURL = containerDir.appendingPathComponent("manifest.json")

        struct ProjectionEntry: Decodable {
            let ggml_type: String
            let ggml_type_id: UInt32
            let rows: Int
            let cols: Int
            let offset_in_bundle: Int
            let payload_bytes: Int
        }
        struct FileEntry: Decodable {
            let kind: String
            let bytes: UInt64
            let sha256: String
            let experts: Int?
            let bundle_payload_bytes: Int?
            let bundle_stride: Int?
            let projections: [String: ProjectionEntry]?
            let table_rows: UInt64?
            let row_base: UInt64?
            let part_rows: UInt64?
            let row_values: Int?
            let ggml_type_id: UInt32?
            let row_bytes: Int?
            let page_bytes: Int?
            let rows_per_page: Int?
            let pages: UInt64?
            let source_sha256: String?
        }
        struct Manifest: Decodable {
            let format: String
            let format_version: Int
            let layout: String
            let files: [String: FileEntry]
        }

        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        #expect(manifest.format == "v41_flash_layer_streams")
        #expect(manifest.format_version == 2)
        #expect(manifest.layout == "gguf")

        var verifiedExpbCount = 0
        var verifiedEngramCount = 0

        for (relPath, entry) in manifest.files.sorted(by: { $0.key < $1.key }) {
            let fileURL = containerDir.appendingPathComponent(relPath)
            if entry.kind == "expert_bundle" {
                let layout = try ExpertBundleContainer.openGGML(path: fileURL.path)
                #expect(layout.formatVersion == 3)
                #expect(layout.totalBytes == entry.bytes)
                #expect(layout.expertCount == entry.experts)
                #expect(layout.bundlePayloadBytes == entry.bundle_payload_bytes)
                #expect(layout.bundleStride == entry.bundle_stride)

                for proj in layout.projections {
                    let expected = try #require(entry.projections?[proj.slot.name])
                    #expect(proj.ggmlType.name == expected.ggml_type)
                    #expect(proj.ggmlType.rawValue == expected.ggml_type_id)
                    #expect(proj.rows == expected.rows)
                    #expect(proj.cols == expected.cols)
                    #expect(proj.offsetInBundle == expected.offset_in_bundle)
                    #expect(proj.payloadBytes == expected.payload_bytes)
                }

                let fd = Darwin.open(fileURL.path, O_RDONLY | O_CLOEXEC)
                #expect(fd >= 0)
                defer { if fd >= 0 { close(fd) } }
                for expert in 0..<layout.expertCount {
                    let raw = try ExpertBundleContainer.readGGMLBundle(
                        fileDescriptor: fd, path: fileURL.path, layout: layout, expert: expert)
                    try raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) throws -> Void in
                        try ExpertBundleContainer.verifyExpertDigest(
                            buf, layout: layout, expert: expert)
                    }
                }
                verifiedExpbCount += 1
            } else if entry.kind == "engram_rowpage" {
                let layout = try EngramRowPageContainer.openGGML(path: fileURL.path)
                #expect(layout.ggmlType == .iq4_nl)
                #expect(layout.ggmlType.rawValue == entry.ggml_type_id)
                #expect(layout.tableRows == entry.table_rows)
                #expect(layout.rowBase == entry.row_base)
                #expect(layout.partRows == entry.part_rows)
                #expect(layout.rowValues == entry.row_values)
                #expect(layout.rowBytes == entry.row_bytes)
                #expect(layout.pageBytes == entry.page_bytes)
                #expect(layout.rowsPerPage == entry.rows_per_page)
                #expect(layout.pageCount == entry.pages)
                #expect(layout.totalBytes == entry.bytes)

                let fd = Darwin.open(fileURL.path, O_RDONLY | O_CLOEXEC)
                #expect(fd >= 0)
                defer { if fd >= 0 { close(fd) } }

                // Reconstruct every row via StorageCore's aligned page reader and
                // check its SHA-256 equals the source slice SHA-256 recorded in manifest.
                let allRowIndices = (0..<layout.tableRows).map { $0 }
                let rows = try EngramRowPageContainer.readGGMLRows(
                    fileDescriptor: fd, path: fileURL.path, layout: layout, rows: allRowIndices)
                #expect(rows.count == Int(layout.tableRows))

                var hasher = SHA256.Hasher()
                for row in rows {
                    #expect(row.bytes.count == layout.rowBytes)
                    row.bytes.withUnsafeBytes { (buf: UnsafeRawBufferPointer) -> Void in
                        hasher.update(buf)
                    }
                }
                let digest = SHA256.hexString(hasher.finalize())
                #expect(digest == entry.source_sha256)
                verifiedEngramCount += 1
            }
        }

        #expect(verifiedExpbCount == 15)
        #expect(verifiedEngramCount == 2)
    }
    #endif
}

import Foundation
import XCTest

@testable import MinirunKit

/// A file recorded without a document ID is reported, never failed
/// (``ArtifactDocumentIDs``), and the report that says so still reads every
/// report written before it could.
final class DocumentIDNotesTests: XCTestCase {
    private func report(notes: [String: String]?) -> VerificationReport {
        VerificationReport(
            job: DownloadJobID(), model: .kimiK3, depth: .digestEverything,
            checkedAt: Date(timeIntervalSince1970: 1_796_000_000),
            ok: ["README.md", "index.json"], missing: [], wrongSize: [], wrongDigest: [],
            unreadable: [:], extraneous: [], documentIDNotes: notes)
    }

    func testANoteIsReportedAndDoesNotFailThePass() {
        let noted = report(notes: ["index.json": "no document ID: denied", "README.md": "no document ID: gone"])
        XCTAssertTrue(noted.isComplete)
        XCTAssertEqual(
            noted.documentIDSentence,
            "Recorded without a document ID: 2 files (README.md: no document ID: gone).")
        XCTAssertNil(report(notes: [:]).documentIDNotes)
        XCTAssertNil(report(notes: nil).documentIDSentence)
    }

    func testAReportWrittenBeforeTheNotesExistedStillDecodes() throws {
        let encoded = try MinirunKitJSON.encoder(pretty: false).encode(report(notes: nil))
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertNil(object["documentIDNotes"])
        object.removeValue(forKey: "documentIDNotes")
        let old = try JSONSerialization.data(withJSONObject: object)
        let decoded = try MinirunKitJSON.decoder().decode(VerificationReport.self, from: old)
        XCTAssertNil(decoded.documentIDNotes)

        let noted = report(notes: ["index.json": "no document ID: denied"])
        XCTAssertEqual(
            try MinirunKitJSON.decoder().decode(
                VerificationReport.self,
                from: try MinirunKitJSON.encoder(pretty: false).encode(noted)),
            noted)
    }

    func testTheHandOffSentenceCarriesTheClosingPassNote() {
        let repository = HuggingFaceRepoRef(
            repoID: "fixture/K3-minirun", revision: String(repeating: "c", count: 40))
        let plain = DownloadVerificationProof(
            model: .kimiK3, repository: repository, rootPath: "/copy", files: [],
            checkedAt: Date())
        XCTAssertEqual(
            plain.ledgerSentence,
            "every published file matched the digests kimi-k3 publishes, "
                + "read by the transfer that fetched them.")
        let noted = DownloadVerificationProof(
            model: .kimiK3, repository: repository, rootPath: "/copy", files: [],
            checkedAt: Date(), documentIDNotes: ["index.json": "no document ID: denied"])
        XCTAssertEqual(
            noted.ledgerSentence,
            "every published file matched the digests kimi-k3 publishes, "
                + "read by the transfer that fetched them. "
                + "Recorded without a document ID: 1 file (index.json: no document ID: denied).")
    }

    /// Off iOS nothing is asked: the identity a record keeps is exactly the
    /// one a comparison reads.
    func testOffIOSTheStepChangesNothing() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("document-id-\(UUID().uuidString).bin")
        try Data("x".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let descriptor = open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        XCTAssertGreaterThanOrEqual(descriptor, 0)
        defer { _ = close(descriptor) }
        let before = try ArtifactFilesystemEvidence.identity(
            of: descriptor, path: "x", expectedDirectory: false)
        var notes: [String: String] = [:]
        let recorded = try ArtifactFilesystemEvidence.identityForRecord(
            of: descriptor, path: "x", documentIDNotes: &notes)
        #if !os(iOS)
            XCTAssertEqual(recorded, before)
            XCTAssertEqual(notes, [:])
        #endif
    }
}

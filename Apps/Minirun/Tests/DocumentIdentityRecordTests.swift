import Darwin
import Foundation
import MinirunKit
import XCTest

/// Serves one K3-shaped fixture as the Hub would: its tree, its revision's
/// sibling list, and its files by byte range.
private struct FixtureHubTransport: HTTPTransport {
    let revision: String
    let files: [String: Data]

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if request.url.path.contains("/revision/") {
            let body = try JSONSerialization.data(withJSONObject: [
                "sha": revision, "siblings": files.keys.sorted().map { ["rfilename": $0] },
            ] as [String: Any])
            return HTTPResponse(statusCode: 200, headers: [:], body: body)
        }
        let entries: [[String: Any]] = files.keys.sorted().map { path in
            let data = files[path]!
            var entry: [String: Any] = [
                "type": "file", "path": path, "size": NSNumber(value: data.count),
            ]
            if RepoFileClassification.isPayload(path: path) {
                entry["lfs"] = [
                    "oid": FileDigestComputer.sha256(of: data), "size": NSNumber(value: data.count),
                ]
            } else {
                entry["oid"] = FileDigestComputer.gitBlobSHA1(of: data)
            }
            return entry
        }
        return HTTPResponse(
            statusCode: 200, headers: [:],
            body: try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys]))
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        let requested = request.url.path.removingPercentEncoding ?? request.url.path
        guard
            let path = files.keys.filter({ requested.hasSuffix("/" + $0) })
                .max(by: { $0.count < $1.count }),
            let bytes = files[path]
        else {
            throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
        }
        let range = request.byteRange ?? 0...UInt64(max(bytes.count - 1, 0))
        let lower = Int(range.lowerBound)
        let upper = min(Int(range.upperBound), bytes.count - 1)
        let chunk = bytes.subdata(in: lower..<(upper + 1))
        let response = HTTPResponse(
            statusCode: 206,
            headers: [
                "x-repo-commit": revision,
                "x-linked-size": String(bytes.count),
                "content-range": "bytes \(lower)-\(upper)/\(bytes.count)",
                "content-length": String(chunk.count),
            ], body: nil)
        try sink.admit(response)
        try sink.write(chunk)
        try sink.seal()
        return response
    }
}

/// A record of a copy's files must survive the system's own document
/// tracking. On iOS, in a Documents folder the App exposes
/// (`UIFileSharingEnabled`, `LSSupportsOpeningDocumentsInPlace`), the system
/// gives every visible file a document ID a few seconds after it lands
/// (UF_TRACKED, 0x40), which moves the file's status-change time once; the
/// owner's iPhone 16 Pro did it 5.6 s after each write
/// (`docs/experiments/2026-12-08-document-ids-and-recorded-identity.md`).
/// A record taken in those seconds was contradicted by the next scan, and the
/// copy read *Not verified*.
///
/// Each test here records a copy through the real transfer or the real
/// verifier, then makes that pass happen at once, the way the system would
/// later: a first bookmark of every file assigns its document ID. The record
/// must still hold. On a Mac the bookmark assigns nothing and the tests pin
/// that nothing changed there.
final class DocumentIdentityRecordTests: XCTestCase {
    private static let revision = String(repeating: "d", count: 40)
    private static let repository = HuggingFaceRepoRef(
        repoID: "fixture/Kimi-K3-document-ids", revision: revision)
    private static let k3Index = """
        {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
         "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
         "files":372,"bytes":1559976181760}
        """

    private var location: URL!
    private var artifactURL: URL!
    private var jobs: URL!

    override func setUpWithError() throws {
        let fileManager = FileManager.default
        #if os(iOS)
            // Where a phone keeps its copies: the App's own Documents.
            let base = try fileManager.url(
                for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        #else
            let base = fileManager.temporaryDirectory
        #endif
        location = base.appendingPathComponent(
            "DocumentIdentityRecord-\(UUID().uuidString)", isDirectory: true)
        artifactURL = location.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        jobs = fileManager.temporaryDirectory.appendingPathComponent(
            "DocumentIdentityRecordJobs-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: artifactURL, withIntermediateDirectories: true)
        try fileManager.createDirectory(at: jobs, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let location { try? FileManager.default.removeItem(at: location) }
        if let jobs { try? FileManager.default.removeItem(at: jobs) }
    }

    // MARK: The two ways a record is written

    /// A download that has just finished files its own proof, and the copy
    /// stays verified once the system has given its files document IDs.
    func testAFinishedTransfersRecordSurvivesTheSystemsDocumentIDs() async throws {
        let files = Self.files()
        let transport = FixtureHubTransport(revision: Self.revision, files: files)
        let manager = DownloadManager(
            transport: transport, storage: StorageManager(),
            stateStore: FileDownloadStateStore(directory: jobs),
            catalogEndpoint: Self.endpoint)
        let plan = try await manager.plan(for: descriptor(files))
        var options = DownloadOptions()
        options.chunkBytes = 1 << 20
        options.freeSpaceHeadroomOverrideBytes = 1 << 20
        let job = try await manager.start(
            plan, into: DownloadDestination(directory: artifactURL), options: options)
        let summary = try await finished(manager, job)
        XCTAssertTrue(summary.verification.isComplete, "\(summary.verification)")

        let ledger = InMemoryVerificationLedger()
        let record = try await verifier(files, ledger: ledger).recordEvidence(
            fromDownload: try DownloadVerificationProof(plan: plan, summary: summary),
            index: ArtifactIndexIdentity.parse(Data(Self.k3Index.utf8)))
        XCTAssertEqual(record.state, .fullyVerified)
        XCTAssertEqual(try scanned(files, ledger: ledger), .fullyVerified)

        let moved = assignDocumentIDs(to: files.keys.sorted())
        print("[document-ids] transfer: the first bookmark moved \(moved.count) of \(files.count) files \(moved)")
        XCTAssertEqual(
            try scanned(files, ledger: ledger), .fullyVerified,
            "the transfer's record did not survive document IDs on \(moved)")
    }

    /// A full verification's record survives the same.
    func testAVerifiersRecordSurvivesTheSystemsDocumentIDs() async throws {
        let files = Self.files()
        for (path, data) in files {
            let url = artifactURL.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        let ledger = InMemoryVerificationLedger()
        let artifact = try discovered(files, ledger: ledger)
        let report = try await verifier(files, ledger: ledger).verify(artifact, .full)
        XCTAssertTrue(report.isComplete, "\(report)")
        XCTAssertEqual(try scanned(files, ledger: ledger), .fullyVerified)

        let moved = assignDocumentIDs(to: files.keys.sorted())
        print("[document-ids] verifier: the first bookmark moved \(moved.count) of \(files.count) files \(moved)")
        XCTAssertEqual(
            try scanned(files, ledger: ledger), .fullyVerified,
            "the verifier's record did not survive document IDs on \(moved)")
    }

    // MARK: The system's pass, at once

    /// Bookmark each file once, as the system's tracking would assign its
    /// document ID, and return the files whose status-change time moved.
    private func assignDocumentIDs(to paths: [String]) -> [String] {
        paths.filter { path in
            let url = artifactURL.appendingPathComponent(path)
            let before = Self.statusChange(of: url)
            _ = try? url.bookmarkData()
            return Self.statusChange(of: url) != before
        }
    }

    private static func statusChange(of url: URL) -> [Int] {
        var status = stat()
        guard lstat(url.path, &status) == 0 else { return [] }
        return [
            Int(status.st_ctimespec.tv_sec), Int(status.st_ctimespec.tv_nsec),
            Int(status.st_flags),
        ]
    }

    // MARK: Fixture

    private static let endpoint = URL(string: "https://document-ids.invalid")!

    private static func files() -> [String: Data] {
        var files: [String: Data] = [:]
        files["index.json"] = Data(k3Index.utf8)
        files["README.md"] = Data("# Kimi K3\n\nA model card.\n".utf8)
        files[".gitattributes"] = Data("*.bin filter=lfs diff=lfs merge=lfs -text\n".utf8)
        for (offset, path) in ["global/embed_tokens.bin", "layer00/weights.bin"].enumerated() {
            files[path] = Data((0..<8192).map { UInt8(truncatingIfNeeded: $0 &* (offset + 3)) })
        }
        return files
    }

    private func descriptor(_ files: [String: Data]) -> ModelDescriptor {
        let payload = files.filter { RepoFileClassification.isPayload(path: $0.key) }
        let metadata = files.filter { !RepoFileClassification.isPayload(path: $0.key) }
        let base = ModelCatalog.bundled.descriptor(.kimiK3)!
        return ModelDescriptor(
            id: base.id, displayName: base.displayName, architecture: base.architecture,
            layout: base.layout, source: .huggingFaceRepo(Self.repository),
            payloadBytes: payload.values.reduce(0) { $0 + UInt64($1.count) },
            metadataBytes: metadata.values.reduce(0) { $0 + UInt64($1.count) },
            payloadFileCount: payload.count, metadataFileCount: metadata.count,
            largestFileBytes: files.values.map { UInt64($0.count) }.max() ?? 0,
            minimumBudgetBytes: base.minimumBudgetBytes, runner: base.runner,
            licenseName: base.licenseName,
            licenseAcknowledgementRequired: base.licenseAcknowledgementRequired,
            notes: base.notes)
    }

    private func catalog(_ files: [String: Data]) -> ModelCatalogSnapshot {
        ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [descriptor(files)])
    }

    private func verifier(_ files: [String: Data], ledger: any ArtifactVerificationLedger)
        -> ArtifactVerifier
    {
        ArtifactVerifier(
            tree: HuggingFaceTreeClient(
                transport: FixtureHubTransport(revision: Self.revision, files: files),
                endpoint: Self.endpoint),
            catalog: catalog(files), ledger: ledger)
    }

    private func discovered(_ files: [String: Data], ledger: any ArtifactVerificationLedger)
        throws -> DiscoveredArtifact
    {
        let artifacts = ArtifactLocator(catalog: catalog(files), verificationLedger: ledger)
            .scan(location).artifacts
        XCTAssertEqual(artifacts.count, 1)
        return try XCTUnwrap(artifacts.first)
    }

    private func scanned(_ files: [String: Data], ledger: any ArtifactVerificationLedger)
        throws -> ArtifactVerification
    {
        try discovered(files, ledger: ledger).verification
    }

    private func finished(_ manager: DownloadManager, _ job: DownloadJobID) async throws
        -> DownloadSummary
    {
        let collector = Task { () -> DownloadSummary? in
            for await event in manager.events(for: job) {
                switch event {
                case .finished(let summary): return summary
                case .failed(let error, _):
                    XCTFail("the transfer failed: \(error)")
                    return nil
                default: continue
                }
            }
            return nil
        }
        let watchdog = Task {
            try? await Task.sleep(for: .seconds(60))
            collector.cancel()
        }
        defer { watchdog.cancel() }
        let summary = await collector.value
        return try XCTUnwrap(summary, "the transfer did not finish")
    }
}

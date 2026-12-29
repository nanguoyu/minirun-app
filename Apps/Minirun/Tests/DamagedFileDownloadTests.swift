import Foundation
import MinirunKit
import StorageCore
import XCTest
import iOSBench

@testable import MinirunApp

/// A folder that holds a damaged file of the right size, taken up by a download
/// through the real manager over a stub of the Hub. The closing check names the
/// damaged files, and the page's action fetches exactly those again.
@MainActor
final class DamagedFileDownloadTests: XCTestCase {
    private static let revision = String(repeating: "e", count: 40)
    private static let repository = HuggingFaceRepoRef(
        repoID: "fixture/Kimi-K3-minirun", revision: revision)
    private static let id = ModelID.kimiK3

    private let good = "layer00/weights.bin"
    private let short = "layer01/weights.bin"
    private let damaged = "layer02/weights.bin"
    private let missing = "layer03/weights.bin"
    private let damagedMetadata = "README.md"

    private var root: URL!
    private var location: URL!
    private var folder: URL!
    private var files: [String: Data] = [:]
    private var hub: LoggingHubTransport!

    override func setUp() async throws {
        try await super.setUp()
        root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "DamagedFileDownload-\(UUID().uuidString)", isDirectory: true)
        location = root.appendingPathComponent("drive", isDirectory: true)
        folder = location.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        files["index.json"] = Data(
            """
            {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
             "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
             "files":372,"bytes":1559976181760}
            """.utf8)
        files[damagedMetadata] = Data("# Kimi K3\n\nA model card.\n".utf8)
        for (offset, path) in [good, short, damaged, missing].enumerated() {
            files[path] = Data((0..<8192).map { UInt8(truncatingIfNeeded: $0 &* (offset + 3)) })
        }
        hub = LoggingHubTransport(revision: Self.revision, files: files)
    }

    override func tearDown() async throws {
        if let root { try? FileManager.default.removeItem(at: root) }
        try await super.tearDown()
    }

    /// The good file stays, the short and the missing one arrive, and the two
    /// damaged ones, payload and metadata, are fetched by Download Again.
    func testDownloadAgainFetchesExactlyTheDamagedFilesOfAnExistingFolder() async throws {
        try place("index.json")
        try place(good)
        try place(short, as: files[short]!.prefix(100))
        try placeDamaged(damaged)
        try placeDamaged(damagedMetadata)
        let kept = [try inode(good), try inode("index.json")]
        let model = makeModel()
        try await addLocation(to: model)

        let download = try XCTUnwrap(model.prepareDownload(for: Self.id))
        let started = await download.start(
            destination: location, scope: nil, options: Self.options())
        XCTAssertTrue(started, download.operationError ?? "")
        try await until("the closing check ended") { Self.hasEnded(download) }
        XCTAssertEqual(hub.fetched, [short, missing], "only what the folder lacked")

        guard case .incomplete(let count, let bytes) = download.state else {
            return XCTFail("the page has no way to the damaged files: \(download.state)")
        }
        XCTAssertEqual(count, 2)
        XCTAssertEqual(
            bytes, UInt64(files[damaged]!.count + files[damagedMetadata]!.count))
        XCTAssertEqual(
            DownloadWords.action(model.downloadPhase(of: Self.id)), .downloadAgain)

        hub.forgetRequests()
        await download.repair()
        try await until("the download ended") { download.state.isReady || Self.hasStopped(download) }
        XCTAssertTrue(download.state.isReady, "\(download.state)")
        XCTAssertEqual(hub.fetched, [damaged, damagedMetadata])
        XCTAssertEqual([try inode(good), try inode("index.json")], kept, "good files stay")
        try assertEveryFileIsRight()
        try await until("the copy is verified") {
            model.installed.preferredArtifact(for: Self.id)?.verification == .fullyVerified
        }
    }

    /// Check Files finds damage in a copy no download is about. Download Again
    /// on its notice mends the copy in one tap.
    func testDownloadAgainOnACheckedCopyFetchesItsDamagedFiles() async throws {
        for path in files.keys { try place(path) }
        try placeDamaged(damaged)
        try placeDamaged(damagedMetadata)
        let kept = try inode(good)
        let model = makeModel()
        try await addLocation(to: model)
        let copy = try XCTUnwrap(model.installed.preferredArtifact(for: Self.id))
        await model.installed.verify(copy, .full)

        let state = ModelPagePresentation.state(of: Self.id, in: model)
        XCTAssertEqual(ModelPagePresentation.primary(for: state), .checkFiles)
        let notice = try XCTUnwrap(model.installed.verificationNotices[copy.rootPath])
        XCTAssertEqual(
            ModelPagePresentation.checkNotice(notice, for: state).action, .downloadAgain)
        XCTAssertNil(
            ModelPagePresentation.checkNotice(
                UserNotice("Stopped", action: .checkFiles), for: state
            ).action, "the button under the notice is Check Files")

        hub.forgetRequests()
        await model.downloadAgain(copy)
        try await until("the copy is verified") {
            model.installed.preferredArtifact(for: Self.id)?.verification == .fullyVerified
        }
        XCTAssertEqual(hub.fetched, [damaged, damagedMetadata])
        XCTAssertEqual(try inode(good), kept)
        XCTAssertNil(model.installed.verificationNotices[copy.rootPath])
        XCTAssertNil(model.copyDownloadingAgain)
        try assertEveryFileIsRight()
    }

    /// When Download Again cannot start, the notice says so and still offers it.
    func testDownloadAgainThatCannotStartSaysSo() async throws {
        for path in files.keys { try place(path) }
        try placeDamaged(damaged)
        let model = makeModel()
        try await addLocation(to: model)
        let copy = try XCTUnwrap(model.installed.preferredArtifact(for: Self.id))
        await model.installed.verify(copy, .full)
        let before = model.installed.verificationNotices[copy.rootPath]
        try FileManager.default.removeItem(at: folder)

        await model.downloadAgain(copy)

        let after = try XCTUnwrap(model.installed.verificationNotices[copy.rootPath])
        XCTAssertNotEqual(after, before)
        XCTAssertEqual(after.action, .downloadAgain)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
    }

    /// The preview's manager ends a job as the real one does: the report, then
    /// the failure, and the page still offers Download Again.
    func testThePreviewManagerEndsADamagedDownloadInTheRealOrder() async throws {
        let manager = MockDownloadManager()
        manager.reviewSeconds = 0.2
        manager.digestFault = MockDownloadManager.DigestFault(pathIndex: 0)
        let plan = try await manager.plan(for: CatalogFixtures.kimiK3.descriptor)
        let job = try await manager.start(
            plan, into: DownloadDestination(directory: folder), options: DownloadOptions())
        var last: [String] = []
        for await event in manager.events(for: job) {
            switch event {
            case .verificationStarted: last.append("started")
            case .verificationFinished(let report):
                last.append("report")
                XCTAssertEqual(report.pathsToRefetch, [plan.files[0].path])
            case .failed(let error, _):
                last.append("failed")
                guard case .digestMismatch = error else { return XCTFail("\(error)") }
            case .finished: last.append("finished")
            default: continue
            }
            if last.last == "failed" || last.last == "finished" { break }
        }
        XCTAssertEqual(last, ["started", "report", "failed"])

        manager.digestFault = MockDownloadManager.DigestFault(pathIndex: 0)
        let download = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)
        let started = await download.start(
            destination: location, scope: nil, options: DownloadOptions())
        XCTAssertTrue(started, download.operationError ?? "")
        try await until("the closing check ended") { Self.hasEnded(download) }
        guard case .incomplete(let count, _) = download.state else {
            return XCTFail("\(download.state)")
        }
        XCTAssertEqual(count, 1)
        await download.repair()
        try await until("the download ended") { download.state.isReady }
    }

    // MARK: Fixture

    private func place(_ path: String, as data: Data? = nil) throws {
        let url = folder.appendingPathComponent(path)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try (data ?? files[path]!).write(to: url)
    }

    /// The right size, with one byte turned.
    private func placeDamaged(_ path: String) throws {
        var data = files[path]!
        data[data.startIndex + 5] ^= 0xFF
        try place(path, as: data)
    }

    private func inode(_ path: String) throws -> UInt64 {
        let attributes = try FileManager.default.attributesOfItem(
            atPath: folder.appendingPathComponent(path).path)
        return try XCTUnwrap(attributes[.systemFileNumber] as? UInt64)
    }

    private func assertEveryFileIsRight() throws {
        for (path, data) in files {
            XCTAssertEqual(
                try Data(contentsOf: folder.appendingPathComponent(path)), data, path)
        }
    }

    private static func options() -> DownloadOptions {
        var options = DownloadOptions()
        options.chunkBytes = 1 << 20
        options.freeSpaceHeadroomOverrideBytes = 1 << 20
        return options
    }

    private static func hasStopped(_ download: DownloadController) -> Bool {
        if case .incomplete = download.state { return !download.isAwaitingTransfer }
        return download.state.hasStopped
    }

    /// The manager has said its last word: the controller has the failure that
    /// follows the report, not only the report.
    private static func hasEnded(_ download: DownloadController) -> Bool {
        download.state.isReady || (hasStopped(download) && download.lastError != nil)
    }

    private func makeModel() -> AppModel {
        let base = ModelCatalog.bundled.descriptor(Self.id)!
        let payload = files.filter { RepoFileClassification.isPayload(path: $0.key) }
        let metadata = files.filter { !RepoFileClassification.isPayload(path: $0.key) }
        let descriptor = ModelDescriptor(
            id: base.id, displayName: base.displayName, architecture: base.architecture,
            layout: base.layout, source: .huggingFaceRepo(Self.repository),
            payloadBytes: payload.values.reduce(0) { $0 + UInt64($1.count) },
            metadataBytes: metadata.values.reduce(0) { $0 + UInt64($1.count) },
            payloadFileCount: payload.count, metadataFileCount: metadata.count,
            largestFileBytes: 8192, minimumBudgetBytes: base.minimumBudgetBytes,
            runner: base.runner, licenseName: base.licenseName,
            licenseAcknowledgementRequired: base.licenseAcknowledgementRequired,
            notes: base.notes)
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [descriptor])
        let storage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let store = InMemoryDownloadStateStore()
        return AppModel(
            entries: AppCatalogAdapter.entries(from: snapshot), catalogSnapshot: snapshot,
            store: ConversationStore(
                directory: root.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: DownloadManager(
                    transport: hub, storage: storage, stateStore: store,
                    catalogEndpoint: URL(string: "https://damaged-files.invalid")!),
                stateStore: store, restoresPersistedJobs: true, setupError: nil),
            installed: InstalledModels(
                storage: storage, catalog: snapshot, ledger: InMemoryVerificationLedger(),
                treeTransport: hub),
            seedRecordedRuns: false, startDiscovery: false)
    }

    private func addLocation(to model: AppModel) async throws {
        model.installed.addLocation(location)
        try await until("the scan ended") {
            !model.installed.isScanning && model.installed.isInstalled(Self.id)
        }
        await model.restoreDownloads()
    }

    private func until(
        _ what: String, seconds: Double = 20, file: StaticString = #filePath,
        line: UInt = #line, _ condition: @MainActor () -> Bool
    ) async throws {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() {
            guard Date() < deadline else {
                XCTFail("timed out before \(what)", file: file, line: line)
                throw CancellationError()
            }
            try await Task.sleep(for: .milliseconds(10))
        }
    }
}

/// Serves a fixture as the Hub would, its tree, its revision's list of files
/// and its files by byte range, and keeps which files were asked for.
private final class LoggingHubTransport: HTTPTransport, @unchecked Sendable {
    private let revision: String
    private let files: [String: Data]
    private let lock = NSLock()
    private var requested: Set<String> = []

    init(revision: String, files: [String: Data]) {
        self.revision = revision
        self.files = files
    }

    var fetched: Set<String> { lock.withLock { requested } }
    func forgetRequests() { lock.withLock { requested = [] } }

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
        let asked = request.url.path.removingPercentEncoding ?? request.url.path
        guard let path = files.keys.first(where: { asked.hasSuffix("/" + $0) }),
            let bytes = files[path]
        else { throw HTTPTransportError.notHTTP(url: request.url.absoluteString) }
        lock.withLock { _ = requested.insert(path) }
        let range = request.byteRange ?? 0...UInt64(bytes.count - 1)
        let lower = Int(range.lowerBound)
        let upper = min(Int(range.upperBound), bytes.count - 1)
        let chunk = bytes.subdata(in: lower..<(upper + 1))
        let response = HTTPResponse(
            statusCode: 206,
            headers: [
                "x-repo-commit": revision, "x-linked-size": String(bytes.count),
                "content-range": "bytes \(lower)-\(upper)/\(bytes.count)",
                "content-length": String(chunk.count),
            ], body: nil)
        try sink.admit(response)
        try sink.write(chunk)
        try sink.seal()
        return response
    }
}

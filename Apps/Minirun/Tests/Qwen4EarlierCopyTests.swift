import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import XCTest
import iOSBench

@testable import MinirunApp

/// A Qwen4 copy of the release before the pinned one
/// (``Qwen4Publication/earlierReleases``), as a phone that downloaded it
/// under 0.7 holds it after installing 0.7.2: it chats with the head it has,
/// its page offers the update, and an update stopped by a relaunch, by
/// leaving the screen or by a Cancel is picked up and ends verified at the
/// pinned commit.
///
/// 0.7.2 shipped with none of this covered. `Qwen4RenderTests.readyModel`
/// writes only a copy of the pinned source, and no App test drove an update,
/// so a structural gate narrower than the run's (bug A) and a finished
/// download brought back as a paused one (bug B) both reached the phone.
///
/// Fixture scale: the container fixture of `Qwen4AppTests`, written once per
/// release with one tile that differs, the real scan, the real verifier and
/// ledger, the trees served by commit, and a download manager that writes the
/// target commit's bytes when asked.
@MainActor
final class Qwen4EarlierCopyTests: XCTestCase {
    private var root: URL!
    private var location: URL!
    private var copy: URL!
    private var storage: EarlierCopyStorage!
    private var ledger: InMemoryVerificationLedger!
    private var store: InMemoryDownloadStateStore!
    private var earlierFiles: [String: Data] = [:]
    private var pinnedFiles: [String: Data] = [:]
    private var earlierTree: [RepoFile] = []
    private var pinnedTree: [RepoFile] = []

    private var earlier: Qwen4Publication.Release { Qwen4Publication.earlierReleases[0] }
    private var pinned: HuggingFaceRepoRef {
        HuggingFaceRepoRef(repoID: Qwen4Publication.repository, revision: Qwen4Publication.revision)
    }

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-qwen4-earlier-\(UUID().uuidString)")
        location = root.appendingPathComponent("drive", isDirectory: true)
        copy = location.appendingPathComponent("Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        let earlierFolder = root.appendingPathComponent("earlier", isDirectory: true)
        let pinnedFolder = root.appendingPathComponent("pinned", isDirectory: true)
        try Qwen4ContainerFixture.write(
            into: earlierFolder, sourceRevision: earlier.sourceRevision, gate: 2,
            formatVersion: earlier.containerFormatVersion ?? 1)
        try Qwen4ContainerFixture.write(
            into: pinnedFolder, sourceRevision: Qwen4Publication.sourceRevision, gate: 5,
            formatVersion: Qwen4Publication.containerFormatVersion)
        earlierTree = try Qwen4ContainerFixture.publishedTree(of: earlierFolder)
        pinnedTree = try Qwen4ContainerFixture.publishedTree(of: pinnedFolder)
        earlierFiles = try Self.contents(of: earlierTree, in: earlierFolder)
        pinnedFiles = try Self.contents(of: pinnedTree, in: pinnedFolder)
        // The copy, as the earlier release's download left it: the served
        // bytes themselves (the fixture's manifest is not byte-stable from
        // one write to the next).
        for (path, data) in earlierFiles {
            let url = copy.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        storage = EarlierCopyStorage()
        _ = try storage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "qwen4-earlier"))
        ledger = InMemoryVerificationLedger()
        store = InMemoryDownloadStateStore()
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: A verified earlier copy

    /// The owner's phone: a fully verified copy of `a50c7c30`. It is the
    /// copy a chat runs, its page does not say it needs an update, and a new
    /// chat starts with it.
    func testAVerifiedEarlierCopyChatsWithTheHeadItHolds() async throws {
        let installed = makeInstalled()
        let row = try await verifiedEarlierCopy(in: installed)
        XCTAssertEqual(row.model, .qwen4_35BA3B)
        XCTAssertEqual(row.verification, .fullyVerified)
        XCTAssertEqual(
            ledger.carryForwardCandidate(rootPath: row.rootPath)?.evidence?.repository,
            earlier.reference, "verified against its own commit's tree")

        let model = makeModel(installed: installed, manager: ScriptedUpdateManager(
            store: store, served: pinnedFiles))
        let runtime = try XCTUnwrap(ModelRuntimeRegistry.product.runtime(for: .qwen4_35BA3B))
        XCTAssertTrue(runtime.accepts(row))
        XCTAssertEqual(model.modelAvailability(for: .qwen4_35BA3B), .available)
        XCTAssertNotEqual(pageNotice(model), outOfDate(model))
        XCTAssertEqual(installed.runnableArtifact(for: .qwen4_35BA3B)?.rootPath, row.rootPath)
        #if os(macOS) && arch(arm64)
            model.previewQwen4Ladder(
                try Qwen4DialFixture.ladder(.forMac(memoryBytes: 34_359_738_368)))
            XCTAssertEqual(model.newChatModel, .qwen4_35BA3B)
            let id = try XCTUnwrap(model.newConversation(modelID: .qwen4_35BA3B))
            XCTAssertEqual(model.conversation(id)?.settings.model, .qwen4_35BA3B)
        #endif
    }

    /// Its page offers the update: the two files the pinned commit publishes
    /// differently, the manifest and one tile, and nothing else.
    func testTheEarlierCopyIsOfferedTheFilesThatChanged() async throws {
        let installed = makeInstalled()
        let row = try await verifiedEarlierCopy(in: installed)
        let model = makeModel(
            installed: installed, manager: ScriptedUpdateManager(store: store, served: pinnedFiles))
        await model.checkForUpdate(of: row)
        let changed = UInt64(pinnedFiles["manifest.json"]!.count) + 32
        XCTAssertEqual(model.updateState(of: row), .available(bytes: changed, files: 2))
    }

    // MARK: Saved transfers after a relaunch

    /// The record of the download that made the copy is not brought back as
    /// the model's paused download: the page showed "34.4 GB of 34.4 GB"
    /// with Resume and Cancel above a ready copy, and Resume read the whole
    /// copy again to end where it started. An update's record stays.
    func testAFinishedDownloadIsNotBroughtBackAsAPausedOne() async throws {
        let installed = makeInstalled()
        let row = try await verifiedEarlierCopy(in: installed)
        let download = DownloadPlan(
            model: .qwen4_35BA3B, repo: earlier.reference, files: earlierTree, index: nil,
            reconciliation: IndexReconciliation.between(files: earlierTree, claim: nil))
        let finished = jobState(plan: download, runState: .finished, update: nil)
        try store.save(finished)
        let planned = try await installed.updatePlan(for: row)
        let plan = try XCTUnwrap(planned)
        let update = jobState(plan: plan.downloadPlan, runState: .paused, update: plan.intent)
        try store.save(update)

        let manager = ScriptedUpdateManager(store: store, served: pinnedFiles)
        let model = makeModel(installed: installed, manager: manager)
        await model.restoreDownloads()

        XCTAssertNil(model.downloadServiceError)
        XCTAssertNil(try store.load(finished.job), "the finished download's record is retired")
        XCTAssertNotNil(try store.load(update.job), "the update's record is kept")
        XCTAssertNotEqual(model.download(.qwen4_35BA3B)?.jobID, finished.job)
        XCTAssertNotEqual(model.download(.qwen4_35BA3B)?.jobID, update.job)
        XCTAssertEqual(model.downloadJobs[update.job]?.isUpdate, true)
        XCTAssertFalse(model.download(.qwen4_35BA3B)?.state.hasStopped ?? false)
        XCTAssertEqual(model.modelAvailability(for: .qwen4_35BA3B), .available)
    }

    /// An update stopped by a relaunch after its manifest moved: the copy
    /// states neither release whole, and its page offers to continue the
    /// update rather than the model's download. Continuing resumes the same
    /// transfer, fetches what is left, and ends verified at the pinned commit
    /// with the update's record retired.
    func testAnUpdateStoppedByARelaunchIsContinuedAndEndsAtThePinnedCommit() async throws {
        let installed = makeInstalled()
        let row = try await verifiedEarlierCopy(in: installed)
        let planned = try await installed.updatePlan(for: row)
        let plan = try XCTUnwrap(planned)
        XCTAssertEqual(plan.intent.leading, ["manifest.json"])
        // The previous launch placed the manifest, then the App was stopped.
        try write("manifest.json", pinnedFiles["manifest.json"]!)
        let manifestBytes = UInt64(pinnedFiles["manifest.json"]!.count)
        let saved = jobState(
            plan: plan.downloadPlan, runState: .running, update: plan.intent,
            fetched: ["manifest.json": manifestBytes])
        try store.save(saved)

        let manager = ScriptedUpdateManager(store: store, served: pinnedFiles)
        let model = makeModel(installed: installed, manager: manager)
        await model.restoreDownloads()
        try await rescan(installed)
        let partWay = try scannedCopy(in: installed)
        XCTAssertTrue(installed.isPartWayThroughUpdate(partWay))
        XCTAssertNotEqual(pageNotice(model), outOfDate(model))
        XCTAssertNotEqual(model.download(.qwen4_35BA3B)?.jobID, saved.job)

        await model.checkForUpdate(of: partWay)
        XCTAssertEqual(
            model.updateState(of: partWay), .paused(bytes: manifestBytes, total: plan.fetchBytes))

        await model.update(installedModel: partWay)
        XCTAssertEqual(manager.resumeCount, 1)
        XCTAssertEqual(manager.startedUpdateCount, 0, "the stopped update is continued, not redone")
        XCTAssertEqual(manager.writtenPaths, ["layer00/layer00-gate.tile"])
        let updated = try scannedCopy(in: installed)
        XCTAssertEqual(model.updateState(of: updated), .current)
        XCTAssertEqual(updated.verification, .fullyVerified)
        XCTAssertEqual(
            ledger.carryForwardCandidate(rootPath: updated.rootPath)?.evidence?.repository, pinned)
        XCTAssertEqual(model.modelAvailability(for: .qwen4_35BA3B), .available)
        XCTAssertNil(try store.load(saved.job), "a finished update leaves no record to continue")
        XCTAssertNil(model.downloadJobs[saved.job])
        for (path, data) in pinnedFiles {
            XCTAssertEqual(try Data(contentsOf: copy.appendingPathComponent(path)), data, path)
        }
    }

    /// Cancel on an update, from the Downloads list, deletes nothing. The
    /// copy then states neither release whole, and its page says so in one
    /// sentence with one action that finishes the update.
    func testACancelledUpdateKeepsTheCopyAndOffersToFinishIt() async throws {
        let installed = makeInstalled()
        let row = try await verifiedEarlierCopy(in: installed)
        let planned = try await installed.updatePlan(for: row)
        let plan = try XCTUnwrap(planned)
        try write("manifest.json", pinnedFiles["manifest.json"]!)
        let saved = jobState(
            plan: plan.downloadPlan, runState: .paused, update: plan.intent,
            fetched: ["manifest.json": UInt64(pinnedFiles["manifest.json"]!.count)])
        try store.save(saved)

        let manager = ScriptedUpdateManager(store: store, served: pinnedFiles)
        let model = makeModel(installed: installed, manager: manager)
        await model.restoreDownloads()
        let controller = try XCTUnwrap(model.downloadJobs[saved.job])
        XCTAssertTrue(controller.isUpdate)
        await controller.cancel()
        XCTAssertEqual(manager.cancelsKeepingFiles, [true])
        for path in earlierFiles.keys where path != "manifest.json" {
            XCTAssertEqual(
                try Data(contentsOf: copy.appendingPathComponent(path)), earlierFiles[path], path)
        }

        try await rescan(installed)
        let partWay = try scannedCopy(in: installed)
        await model.checkForUpdate(of: partWay)
        guard case .unfinished(_, let files)? = model.updateState(of: partWay) else {
            return XCTFail("\(String(describing: model.updateState(of: partWay)))")
        }
        XCTAssertEqual(files, 2)
        XCTAssertEqual(pageNotice(model), "This model's update didn't finish.")
        XCTAssertEqual(
            ModelPagePresentation.primary(
                for: ModelPagePresentation.state(of: .qwen4_35BA3B, in: model)),
            .finishUpdate)

        await model.update(installedModel: partWay)
        XCTAssertEqual(manager.startedUpdateCount, 1)
        XCTAssertEqual(manager.resumeCount, 0, "a cancelled transfer is not resumed")
        let updated = try scannedCopy(in: installed)
        XCTAssertEqual(model.updateState(of: updated), .current)
        XCTAssertEqual(updated.verification, .fullyVerified)
        XCTAssertEqual(model.modelAvailability(for: .qwen4_35BA3B), .available)
    }

    /// Leaving the screen pauses a running update, as it pauses a download;
    /// left running, it lost its connections while the App was suspended.
    /// Coming back continues it to the end.
    func testLeavingTheScreenPausesAnUpdateAndComingBackFinishesIt() async throws {
        let installed = makeInstalled()
        let row = try await verifiedEarlierCopy(in: installed)
        let manager = ScriptedUpdateManager(store: store, served: pinnedFiles)
        manager.holdsAfterLeading = true
        let model = makeModel(installed: installed, manager: manager)
        model.transitionScene(to: .active)

        let running = Task { await model.update(installedModel: row) }
        try await until("the update runs") {
            if case .updating? = model.updateState(of: row) { return manager.isHolding }
            return false
        }
        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        await running.value
        guard case .paused? = model.updateState(of: row) else {
            return XCTFail("\(String(describing: model.updateState(of: row)))")
        }
        XCTAssertEqual(manager.pauseCount, 1)

        manager.holdsAfterLeading = false
        model.transitionScene(to: .inactive)
        model.transitionScene(to: .active)
        try await until(
            "the update finishes",
            detail: "\(String(describing: model.updateState(of: row))), "
                + "\(installed.updates), resumes \(manager.resumeCount)"
        ) {
            installed.report.locations.flatMap(\.artifacts).contains {
                $0.verification == .fullyVerified
                    && self.ledger.carryForwardCandidate(rootPath: $0.rootPath)?.evidence?
                        .repository == self.pinned
            }
        }
        XCTAssertEqual(manager.resumeCount, 1)
        XCTAssertEqual(manager.startedUpdateCount, 1)
        try await until("the copy is current") {
            (try? self.scannedCopy(in: installed)).map { model.updateState(of: $0) == .current }
                ?? false
        }
    }

    // MARK: Fixtures

    private static func contents(of tree: [RepoFile], in folder: URL) throws -> [String: Data] {
        Dictionary(
            uniqueKeysWithValues: try tree.map {
                ($0.path, try Data(contentsOf: folder.appendingPathComponent($0.path)))
            })
    }

    private func write(_ path: String, _ data: Data) throws {
        try data.write(to: copy.appendingPathComponent(path), options: .atomic)
    }

    private func snapshot() throws -> ModelCatalogSnapshot {
        let listed = try PreparedCatalogEntries.qwen4A(repository: pinned, files: pinnedTree)
        let retained = RetainedPublication(
            descriptor: try PreparedCatalogEntries.qwen4A(
                repository: earlier.reference, files: earlierTree),
            sourceRepository: Qwen4Publication.sourceRepository,
            sourceRevision: earlier.sourceRevision, isEarlierCommitOfListing: true,
            containerFormatVersion: earlier.containerFormatVersion)
        return ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: CatalogFixtures.all.map(\.descriptor) + [listed], retained: [retained])
    }

    private func makeInstalled() -> InstalledModels {
        InstalledModels(
            storage: storage, catalog: (try? snapshot()) ?? CatalogFixtures.snapshot,
            ledger: ledger,
            treeTransport: EarlierCopyTrees([
                (earlier.reference, earlierTree), (pinned, pinnedTree),
            ]))
    }

    private func makeModel(installed: InstalledModels, manager: ScriptedUpdateManager) -> AppModel {
        let snapshot = (try? snapshot()) ?? CatalogFixtures.snapshot
        let listed = snapshot.descriptor(.qwen4_35BA3B)!
        let fixture = CatalogFixtures.qwen4
        let qwen4 = CatalogEntry(
            descriptor: listed, index: fixture.index, memory: fixture.memory,
            terms: fixture.terms, architectureSubtitle: fixture.architectureSubtitle)
        let entries = CatalogFixtures.all + [qwen4]
        return AppModel(
            entries: entries, catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false, storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            assessments: VolumeAssessments(
                storage: storage, catalog: snapshot, ledger: InMemoryAssessmentLedger()),
            seedRecordedRuns: false, startDiscovery: false)
    }

    /// The notice the model page shows under its header, as the page
    /// resolves its state.
    private func pageNotice(_ model: AppModel) -> String? {
        guard let entry = model.entry(.qwen4_35BA3B) else { return nil }
        return ModelPagePresentation.notice(
            for: ModelPagePresentation.state(of: .qwen4_35BA3B, in: model),
            model: entry.descriptor.displayName)?.text
    }

    /// The page's sentence for a copy this version cannot chat with.
    private func outOfDate(_ model: AppModel) -> String {
        ModelPagePresentation.outOfDate(
            model: model.entry(.qwen4_35BA3B)?.descriptor.displayName ?? "")
    }

    private func jobState(
        plan: DownloadPlan, runState: DownloadJobSummary.JobState,
        update: DownloadUpdateIntent?, fetched: [String: UInt64] = [:]
    ) -> DownloadJobState {
        let now = Date()
        return DownloadJobState(
            job: DownloadJobID(), plan: plan, destinationPath: copy.path,
            destinationBookmark: Data(copy.path.utf8), artifactRootPath: copy.path,
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: plan.files.map { file in
                    (file.path, fetched[file.path].map { FileState.fetched(bytesOnDisk: $0) }
                        ?? (runState == .finished
                            ? .verified(bytes: file.sizeBytes, at: now) : .pending))
                }),
            runState: runState, createdAt: now.addingTimeInterval(-60), updatedAt: now,
            update: update)
    }

    private func scannedCopy(in installed: InstalledModels) throws -> DiscoveredArtifact {
        let path = copy.standardizedFileURL.path
        return try XCTUnwrap(
            installed.report.locations.flatMap(\.artifacts).first {
                URL(fileURLWithPath: $0.rootPath).standardizedFileURL.path == path
            }, "no scanned row for the copy")
    }

    private func verifiedEarlierCopy(in installed: InstalledModels) async throws
        -> DiscoveredArtifact
    {
        try await rescan(installed)
        await installed.verify(try scannedCopy(in: installed), .full)
        try await rescan(installed)
        let row = try scannedCopy(in: installed)
        XCTAssertEqual(
            row.verification, .fullyVerified,
            installed.verificationOutcome[row.rootPath] ?? "no outcome")
        return row
    }

    private func rescan(_ installed: InstalledModels) async throws {
        let before = installed.scanCount
        installed.refresh()
        try await until("the scan") { !installed.isScanning && installed.scanCount > before }
    }

    private func until(
        _ what: String, detail: @autoclosure () -> String = "",
        _ condition: @escaping () -> Bool
    ) async throws {
        for _ in 0..<1000 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("waited 10 s for \(what) \(detail())")
    }
}

/// Locations remembered by path: the copy's folder is a temporary directory,
/// which a sandboxed test host cannot bookmark.
final class EarlierCopyStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL] = [:]
    private let coding = PathCoding()

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url, coding: coding) }

    @discardableResult
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.withLock { remembered[key] = url }
        return StorageBookmark(key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        guard let url = lock.withLock({ remembered[key] }) else {
            throw StorageError.noBookmark(key)
        }
        return StorageScope(url: url, coding: coding)
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.withLock { remembered[key] }.map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 0)
        }
    }

    func forget(_ key: StorageKey) { _ = lock.withLock { remembered.removeValue(forKey: key) } }

    func knownLocations() -> [StorageKey] {
        lock.withLock { remembered.keys.sorted { $0.rawValue < $1.rawValue } }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }

    private final class PathCoding: SecurityScopedURLCoding, @unchecked Sendable {
        func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
        func resolve(_ data: Data) throws -> ResolvedBookmark {
            throw CocoaError(.fileReadCorruptFile)
        }
        func startAccessing(_ url: URL) -> Bool { true }
        func stopAccessing(_ url: URL) {}
    }
}

/// Complete trees by commit, as the Hub serves them.
struct EarlierCopyTrees: HTTPTransport {
    private let trees: [String: [RepoFile]]

    init(_ trees: [(HuggingFaceRepoRef, [RepoFile])]) {
        self.trees = Dictionary(
            uniqueKeysWithValues: trees.map { ("\($0.0.repoID)@\($0.0.revision)", $0.1) })
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        let path = request.url.path
        for (key, files) in trees {
            let parts = key.split(separator: "@", maxSplits: 1).map(String.init)
            let base = "/api/models/\(parts[0])"
            if path == "\(base)/tree/\(parts[1])" {
                let body = try JSONSerialization.data(
                    withJSONObject: files.map { file -> [String: Any] in
                        guard case .sha256(let hex) = file.digest else { return [:] }
                        return [
                            "type": "file", "path": file.path, "size": file.sizeBytes,
                            "lfs": ["oid": hex, "size": file.sizeBytes] as [String: Any],
                        ]
                    })
                return HTTPResponse(statusCode: 200, headers: [:], body: body)
            }
            if path == "\(base)/revision/\(parts[1])" {
                let body = try JSONSerialization.data(withJSONObject: [
                    "sha": parts[1], "siblings": files.map { ["rfilename": $0.path] },
                ] as [String: Any])
                return HTTPResponse(statusCode: 200, headers: [:], body: body)
            }
        }
        return HTTPResponse(statusCode: 404, headers: [:], body: nil)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }
}

/// A download manager that holds update jobs as the real one does across a
/// relaunch (a saved record comes back paused, a finished one included) and
/// moves a copy by writing the target commit's bytes: the update's leading
/// identity file first, then the rest. `holdsAfterLeading` stops a transfer
/// after its leading file until it is paused.
final class ScriptedUpdateManager: DownloadManaging, @unchecked Sendable {
    private let lock = NSLock()
    private let store: any DownloadStateStore
    private let served: [String: Data]
    private var states: [DownloadJobID: DownloadJobState] = [:]
    private var history: [DownloadJobID: [DownloadEvent]] = [:]
    private var subscribers: [DownloadJobID: [UUID: AsyncStream<DownloadEvent>.Continuation]] = [:]
    private var resumes = 0
    private var pauses = 0
    private var startedUpdates = 0
    private var cancels: [Bool] = []
    private var written: [String] = []
    private var holding = false
    private var holdsLeading = false

    init(store: any DownloadStateStore, served: [String: Data]) {
        self.store = store
        self.served = served
    }

    var holdsAfterLeading: Bool {
        get { lock.withLock { holdsLeading } }
        set { lock.withLock { holdsLeading = newValue } }
    }
    var isHolding: Bool { lock.withLock { holding } }
    var resumeCount: Int { lock.withLock { resumes } }
    var pauseCount: Int { lock.withLock { pauses } }
    var startedUpdateCount: Int { lock.withLock { startedUpdates } }
    var cancelsKeepingFiles: [Bool] { lock.withLock { cancels } }
    var writtenPaths: [String] { lock.withLock { written.sorted() } }

    private func refusal(_ path: String = "") -> DownloadError {
        .destinationNotWritable(path: path, reason: "this manager only updates")
    }

    func plan(for model: ModelDescriptor) async throws -> DownloadPlan { throw refusal() }
    func preflight(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadPreflight { throw refusal(destination.directory.path) }
    func start(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadJobID {
        destination.scope?.release()
        throw refusal(destination.directory.path)
    }

    func events(for job: DownloadJobID) -> AsyncStream<DownloadEvent> {
        AsyncStream { continuation in
            let id = UUID()
            let replay = lock.withLock { () -> [DownloadEvent] in
                subscribers[job, default: [:]][id] = continuation
                return history[job] ?? []
            }
            for event in replay { continuation.yield(event) }
            if replay.last?.isTerminal == true { continuation.finish() }
            continuation.onTermination = { [weak self] _ in
                self?.lock.withLock { _ = self?.subscribers[job]?.removeValue(forKey: id) }
            }
        }
    }

    private func emit(_ event: DownloadEvent, for job: DownloadJobID) {
        let continuations = lock.withLock { () -> [AsyncStream<DownloadEvent>.Continuation] in
            history[job, default: []].append(event)
            return Array((subscribers[job] ?? [:]).values)
        }
        for continuation in continuations {
            continuation.yield(event)
            if event.isTerminal { continuation.finish() }
        }
    }

    private func setRunState(
        _ job: DownloadJobID, _ runState: DownloadJobSummary.JobState,
        fetched path: String? = nil
    ) {
        let state = lock.withLock { () -> DownloadJobState? in
            guard let old = states[job] else { return nil }
            var files = old.fileStates
            if let path, let file = old.plan.files.first(where: { $0.path == path }) {
                files[path] = .fetched(bytesOnDisk: file.sizeBytes)
            }
            let new = DownloadJobState(
                job: old.job, plan: old.plan, destinationPath: old.destinationPath,
                destinationBookmark: old.destinationBookmark,
                artifactRootPath: old.artifactRootPath,
                artifactRootDevice: old.artifactRootDevice,
                artifactRootInode: old.artifactRootInode, options: old.options,
                fileStates: files, runState: runState, createdAt: old.createdAt,
                updatedAt: Date(), update: old.update)
            states[job] = new
            return new
        }
        if let state { try? store.save(state) }
    }

    private func progress(of job: DownloadJobID) -> DownloadProgress {
        let state = lock.withLock { states[job] }
        let total = state?.plan.totalBytes ?? 0
        let done = state?.fileStates.values.reduce(UInt64(0)) { $0 + $1.bytesOnDisk } ?? 0
        return DownloadProgress(
            job: job, planTotalBytes: total, verifiedBytes: 0, fetchedUnverifiedBytes: done,
            inFlightBytes: 0, remainingBytes: total - done,
            filesTotal: state?.plan.files.count ?? 0, filesVerified: 0, filesFailed: 0,
            networkBytes: 0, wastedBytes: 0, instantaneousBytesPerSecond: 0,
            smoothedBytesPerSecond: 0, estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 0)
    }

    func pause(_ job: DownloadJobID) async throws {
        lock.withLock { pauses += 1 }
        setRunState(job, .paused)
        emit(.paused(progress(of: job)), for: job)
    }

    func resume(_ job: DownloadJobID, scope: StorageScope?) async throws {
        scope?.release()
        lock.withLock {
            resumes += 1
            history[job] = []
        }
        setRunState(job, .running)
        Task { await self.transfer(job) }
    }

    func cancel(_ job: DownloadJobID, keepPartialFiles: Bool) async throws {
        lock.withLock { cancels.append(keepPartialFiles) }
        setRunState(job, .cancelled)
        emit(.cancelled(progress(of: job)), for: job)
    }

    func verify(_ job: DownloadJobID, depth: VerificationDepth) async throws -> VerificationReport {
        throw refusal()
    }

    func repair(_ job: DownloadJobID, from report: VerificationReport) async throws
        -> DownloadJobID
    { throw refusal() }

    func jobs() async -> [DownloadJobSummary] {
        let held = lock.withLock { states }
        return held.values.map { state in
            DownloadJobSummary(
                job: state.job, model: state.plan.model, state: state.runState ?? .paused,
                progress: progress(of: state.job))
        }
    }

    func restorePersistedJobs() async throws -> DownloadRestoreReport {
        var restored: [DownloadJobID] = []
        for saved in try store.all() {
            lock.withLock { states[saved.job] = saved }
            switch saved.runState {
            case .failed?, .cancelled?:
                break
            default:
                setRunState(saved.job, .paused)
            }
            restored.append(saved.job)
        }
        return DownloadRestoreReport(restoredJobs: restored)
    }

    func preflightUpdate(
        _ update: PublicationUpdatePlan, into destination: DownloadDestination,
        options: DownloadOptions
    ) async throws -> DownloadPreflight { throw refusal(destination.directory.path) }

    func startUpdate(
        _ update: PublicationUpdatePlan, into destination: DownloadDestination,
        options: DownloadOptions
    ) async throws -> DownloadJobID {
        destination.scope?.release()
        let now = Date()
        let state = DownloadJobState(
            job: DownloadJobID(), plan: update.downloadPlan,
            destinationPath: destination.directory.path,
            destinationBookmark: Data(destination.directory.path.utf8),
            artifactRootPath: destination.directory.path, options: options,
            fileStates: Dictionary(
                uniqueKeysWithValues: update.downloadPlan.files.map { ($0.path, .pending) }),
            runState: .running, createdAt: now, updatedAt: now, update: update.intent)
        lock.withLock {
            startedUpdates += 1
            states[state.job] = state
        }
        try store.save(state)
        Task { await self.transfer(state.job) }
        return state.job
    }

    func removeUnpublished(
        _ update: PublicationUpdatePlan, in destination: DownloadDestination
    ) async throws {
        for path in update.removing {
            try? FileManager.default.removeItem(at: destination.directory.appendingPathComponent(path))
        }
    }

    func updateJobs() async -> [DownloadUpdateJob] {
        let held = lock.withLock { states }
        return held.values.compactMap { state in
            guard let intent = state.update else { return nil }
            return DownloadUpdateJob(
                job: state.job, model: state.plan.model, repository: state.plan.repo,
                destinationPath: state.destinationPath, intent: intent,
                state: state.runState ?? .paused, progress: progress(of: state.job))
        }
    }

    /// Write what the job has not fetched: its leading files first, then,
    /// unless it holds there, the rest; then remove what the target no
    /// longer publishes and finish.
    private func transfer(_ job: DownloadJobID) async {
        guard let state = lock.withLock({ states[job] }), let intent = state.update else { return }
        let directory = URL(fileURLWithPath: state.destinationPath, isDirectory: true)
        let pending = state.plan.files.filter {
            if case .pending = state.fileStates[$0.path] ?? .pending { return true }
            return false
        }
        let leading = pending.filter { intent.leading.contains($0.path) }
        let rest = pending.filter { !intent.leading.contains($0.path) }
        for file in leading { place(file.path, in: directory, for: job) }
        emit(.progress(progress(of: job)), for: job)
        if holdsAfterLeading {
            lock.withLock { holding = true }
            return
        }
        for file in rest { place(file.path, in: directory, for: job) }
        for path in intent.removing {
            try? FileManager.default.removeItem(at: directory.appendingPathComponent(path))
        }
        setRunState(job, .finished)
        let report = VerificationReport(
            job: job, model: state.plan.model, depth: .digestPayload, checkedAt: Date(),
            ok: state.plan.files.map(\.path), missing: [], wrongSize: [], wrongDigest: [],
            unreadable: [:], extraneous: [])
        emit(
            .finished(
                DownloadSummary(
                    job: job, model: state.plan.model, repo: state.plan.repo,
                    destinationPath: state.destinationPath, bytesWritten: state.plan.totalBytes,
                    networkBytes: state.plan.totalBytes, wastedBytes: 0, wallSeconds: 1,
                    meanBytesPerSecond: 1, verification: report)),
            for: job)
    }

    private func place(_ path: String, in directory: URL, for job: DownloadJobID) {
        guard let data = served[path] else { return }
        try? data.write(to: directory.appendingPathComponent(path), options: .atomic)
        lock.withLock { written.append(path) }
        setRunState(job, .running, fetched: path)
    }
}

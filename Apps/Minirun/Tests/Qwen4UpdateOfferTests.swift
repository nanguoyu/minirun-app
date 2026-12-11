import Darwin
import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import SwiftUI
import XCTest
import iOSBench

@testable import MinirunApp

/// The owner's copy, by its history: downloaded and verified at `a50c7c30`
/// under 0.7.1, then under 0.7.2 build 2026120801 "Verify all files" once
/// and Resume on the restored finished download once, then 0.7.2 build
/// 2026120802. The real scan, verifier and ledger the App uses
/// (`UserDefaultsVerificationLedger`), trees served by commit.
@MainActor
final class Qwen4UpdateOfferTests: XCTestCase {
    private var root: URL!
    private var location: URL!
    private var copy: URL!
    private var storage: EarlierCopyStorage!
    private var defaults: UserDefaults!
    private var suite: String!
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
            .appendingPathComponent("minirun-qwen4-offer-\(UUID().uuidString)")
        location = root.appendingPathComponent("User", isDirectory: true)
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
        earlierFiles = try contents(of: earlierTree, in: earlierFolder)
        pinnedFiles = try contents(of: pinnedTree, in: pinnedFolder)
        for (path, data) in earlierFiles {
            let url = copy.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        storage = EarlierCopyStorage()
        _ = try storage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "user"))
        suite = "minirun.tests.offer.\(UUID().uuidString)"
        defaults = UserDefaults(suiteName: suite)!
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
        defaults.removePersistentDomain(forName: suite)
    }

    /// The model page, opened as the person opens it, asks for the update of
    /// the copy it shows and offers it, and the update ends verified at the
    /// pinned commit. Before the fix the page never asked: the control's
    /// check hung off a view that is empty until the check has answered, and
    /// an empty view never appears.
    func testThePageOfferedTheUpdateOfThePhonesCopyAndItEndsAtThePinnedCommit() async throws {
        let installed = try await phoneHistory()
        let row = try scannedCopy(in: installed)
        XCTAssertEqual(row.verification, .fullyVerified)
        let store = InMemoryDownloadStateStore()
        let manager = ScriptedUpdateManager(store: store, served: pinnedFiles)
        let model = makeModel(installed: installed, manager: manager, store: store)
        await model.restoreDownloads()

        let page = try host(
            NavigationStack { ModelDetailView(modelID: .qwen4_35BA3B) }
                .environment(model))
        defer { page.close() }
        try await until("the page's update check") { model.updateState(of: row) != nil }
        let changed = UInt64(pinnedFiles["manifest.json"]!.count) + 32
        XCTAssertEqual(model.updateState(of: row), .available(bytes: changed, files: 2))
        let offered = ModelPagePresentation.state(of: .qwen4_35BA3B, in: model)
        XCTAssertTrue(
            offered == .updateAvailable(bytes: changed)
                || offered == .readyUpdateAvailable(bytes: changed), "\(offered)")
        // Technical Details' Version is the commit the copy holds, and its
        // Copy Details the words of the record the copy stands on, filed by
        // an earlier launch.
        XCTAssertEqual(installed.verifiedRevision(of: row), earlier.revision)
        XCTAssertNotNil(installed.lastCheckDetails(of: row))

        await model.update(installedModel: row)
        let updated = try scannedCopy(in: installed)
        XCTAssertEqual(model.updateState(of: updated), .current)
        XCTAssertEqual(updated.verification, .fullyVerified)
        XCTAssertEqual(
            UserDefaultsVerificationLedger(defaults: defaults)
                .carryForwardCandidate(rootPath: updated.rootPath)?.evidence?.repository,
            pinned)
        XCTAssertEqual(manager.writtenPaths, ["layer00/layer00-gate.tile", "manifest.json"])
        XCTAssertEqual(installed.verifiedRevision(of: updated), pinned.revision)
    }

    /// With no answer from the Hub the page, opened as the person opens it,
    /// says so with Try Again instead of showing nothing; asking again offers
    /// the update once the Hub answers.
    func testACheckTheHubDoesNotAnswerSaysSoAndCanBeAskedAgain() async throws {
        let hub = SwitchableTrees(EarlierCopyTrees([
            (earlier.reference, earlierTree), (pinned, pinnedTree),
        ]))
        let installed = InstalledModels(
            storage: storage, catalog: try catalogue072(),
            ledger: UserDefaultsVerificationLedger(defaults: defaults), treeTransport: hub)
        try await rescan(installed)
        await installed.verify(try scannedCopy(in: installed), .full)
        try await rescan(installed)
        let row = try scannedCopy(in: installed)
        XCTAssertEqual(row.verification, .fullyVerified)

        hub.isOffline = true
        let store = InMemoryDownloadStateStore()
        let model = makeModel(
            installed: installed,
            manager: ScriptedUpdateManager(store: store, served: pinnedFiles), store: store)
        await model.restoreDownloads()
        let page = try host(
            NavigationStack { ModelDetailView(modelID: .qwen4_35BA3B) }
                .environment(model))
        defer { page.close() }
        try await until("the page's update check") { model.updateState(of: row) != nil }
        XCTAssertEqual(model.updateState(of: row), .checkFailed)
        let state = ModelPagePresentation.state(of: .qwen4_35BA3B, in: model)
        guard case .updateCheckFailed = state else { return XCTFail("\(state)") }
        let notice = ModelPagePresentation.notice(for: state, model: "Qwen4")
        XCTAssertEqual(notice?.text, "Couldn't reach Hugging Face to check for an update.")
        XCTAssertEqual(notice?.action, .tryAgain)

        // Try Again on the notice asks again, as here.
        hub.isOffline = false
        await model.checkForUpdate(of: row)
        guard case .available(_, 2)? = model.updateState(of: row) else {
            return XCTFail("\(String(describing: model.updateState(of: row)))")
        }
    }

    /// The copy's history alone, through the real scan, verifier and ledger,
    /// ends with an update to offer: nothing in the evidence withholds it.
    func testThePhonesHistoryLeavesAnUpdateToOffer() async throws {
        let installed = try await phoneHistory()
        let row = try scannedCopy(in: installed)
        XCTAssertEqual(row.verification, .fullyVerified)
        XCTAssertEqual(
            UserDefaultsVerificationLedger(defaults: defaults)
                .carryForwardCandidate(rootPath: row.rootPath)?.evidence?.repository,
            earlier.reference)
        await installed.checkForUpdate(row)
        let changed = UInt64(pinnedFiles["manifest.json"]!.count) + 32
        XCTAssertEqual(installed.updates[row.rootPath], .available(bytes: changed, files: 2))
    }

    /// 0.7.1 downloads and verifies the copy at a50c7c30; 0.7.2 build
    /// 2026120801 runs "Verify all files" once and records the restored
    /// finished download's proof again (its Resume); 0.7.2 build 2026120802
    /// launches. Returns the last launch's installed models.
    private func phoneHistory() async throws -> InstalledModels {
        let downloaded = Date(timeIntervalSince1970: 1_796_000_000)
        let v071 = makeInstalled(catalogue: try catalogue071())
        try await rescan(v071)
        v071.recordDownloadVerification(try proof(checkedAt: downloaded))
        try await settle(v071)

        let v0720 = makeInstalled(catalogue: try catalogue072())
        try await rescan(v0720)
        await v0720.verify(try scannedCopy(in: v0720), .full)
        try await rescan(v0720)
        v0720.recordDownloadVerification(try proof(checkedAt: Date().addingTimeInterval(5)))
        try await settle(v0720)

        let v0721 = makeInstalled(catalogue: try catalogue072())
        try await rescan(v0721)
        return v0721
    }

    private func makeModel(
        installed: InstalledModels, manager: ScriptedUpdateManager,
        store: InMemoryDownloadStateStore
    ) -> AppModel {
        let snapshot = (try? catalogue072()) ?? CatalogFixtures.snapshot
        let fixture = CatalogFixtures.qwen4
        let qwen4 = CatalogEntry(
            descriptor: snapshot.descriptor(.qwen4_35BA3B)!, index: fixture.index,
            memory: fixture.memory, terms: fixture.terms,
            architectureSubtitle: fixture.architectureSubtitle)
        return AppModel(
            entries: CatalogFixtures.all + [qwen4], catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false, runtimes: .product, store: .ephemeral(),
            userDefaults: defaults, persistsDefaults: false, storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            assessments: VolumeAssessments(
                storage: storage, catalog: snapshot, ledger: InMemoryAssessmentLedger()),
            seedRecordedRuns: false, startDiscovery: false)
    }

    /// `view` in a window on screen, as the App shows a page, so its
    /// appearance and tasks run.
    private func host<Content: View>(_ view: Content) throws -> HostedPage {
        #if os(macOS)
            let host = NSHostingView(rootView: view.frame(width: 760, height: 1600))
            host.frame = NSRect(x: 0, y: 0, width: 760, height: 1600)
            let window = NSWindow(
                contentRect: host.frame, styleMask: [.borderless], backing: .buffered,
                defer: false)
            window.contentView = host
            window.orderFrontRegardless()
            return HostedPage(window: window)
        #else
            let scene = try XCTUnwrap(
                UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
            let window = UIWindow(windowScene: scene)
            window.frame = CGRect(x: 0, y: 0, width: 402, height: 874)
            window.rootViewController = UIHostingController(rootView: view)
            window.makeKeyAndVisible()
            return HostedPage(window: window)
        #endif
    }

    // MARK: Fixtures

    private func contents(of tree: [RepoFile], in folder: URL) throws -> [String: Data] {
        Dictionary(
            uniqueKeysWithValues: try tree.map {
                ($0.path, try Data(contentsOf: folder.appendingPathComponent($0.path)))
            })
    }

    private func proof(checkedAt: Date) throws -> DownloadVerificationProof {
        let files = try earlierTree.map { file -> ArtifactVerifiedFile in
            var status = stat()
            XCTAssertEqual(lstat(copy.appendingPathComponent(file.path).path, &status), 0)
            return ArtifactVerifiedFile(
                path: file.path, expectedSizeBytes: file.sizeBytes, digest: file.digest,
                isPayload: file.isPayload,
                filesystem: ArtifactFilesystemIdentity(
                    device: UInt64(bitPattern: Int64(status.st_dev)), inode: UInt64(status.st_ino),
                    sizeBytes: UInt64(status.st_size),
                    modificationSeconds: Int64(status.st_mtimespec.tv_sec),
                    modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                    statusChangeSeconds: Int64(status.st_ctimespec.tv_sec),
                    statusChangeNanoseconds: Int64(status.st_ctimespec.tv_nsec)))
        }
        return DownloadVerificationProof(
            model: .qwen4_35BA3B, repository: earlier.reference, rootPath: copy.path,
            files: files, checkedAt: checkedAt)
    }

    private func catalogue071() throws -> ModelCatalogSnapshot {
        ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: CatalogFixtures.all.map(\.descriptor)
                + [try PreparedCatalogEntries.qwen4A(repository: earlier.reference, files: earlierTree)],
            retained: [])
    }

    private func catalogue072() throws -> ModelCatalogSnapshot {
        let retained = RetainedPublication(
            descriptor: try PreparedCatalogEntries.qwen4A(
                repository: earlier.reference, files: earlierTree),
            sourceRepository: Qwen4Publication.sourceRepository,
            sourceRevision: earlier.sourceRevision, isEarlierCommitOfListing: true,
            containerFormatVersion: earlier.containerFormatVersion)
        return ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: CatalogFixtures.all.map(\.descriptor)
                + [try PreparedCatalogEntries.qwen4A(repository: pinned, files: pinnedTree)],
            retained: [retained])
    }

    private func makeInstalled(catalogue: ModelCatalogSnapshot) -> InstalledModels {
        InstalledModels(
            storage: storage, catalog: catalogue,
            ledger: UserDefaultsVerificationLedger(defaults: defaults),
            treeTransport: EarlierCopyTrees([(earlier.reference, earlierTree), (pinned, pinnedTree)]))
    }

    private func scannedCopy(in installed: InstalledModels) throws -> DiscoveredArtifact {
        let path = copy.standardizedFileURL.path
        return try XCTUnwrap(
            installed.report.locations.flatMap(\.artifacts).first {
                URL(fileURLWithPath: $0.rootPath).standardizedFileURL.path == path
            }, "no scanned row for the copy")
    }

    private func rescan(_ installed: InstalledModels) async throws {
        let before = installed.scanCount
        installed.refresh()
        try await until("the scan") { !installed.isScanning && installed.scanCount > before }
    }

    /// The scan a recorded proof starts, and the evidence it spends.
    private func settle(_ installed: InstalledModels) async throws {
        try await until("the proof") { !installed.isScanning }
        try await Task.sleep(for: .milliseconds(200))
        try await until("the scan") { !installed.isScanning }
        try await rescan(installed)
    }

    private func until(_ what: String, _ condition: @escaping () -> Bool) async throws {
        for _ in 0..<1000 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("waited 10 s for \(what)")
    }
}

/// A window that shows a page for the length of a test.
@MainActor
struct HostedPage {
    #if os(macOS)
        let window: NSWindow
        func close() { window.orderOut(nil) }
    #else
        let window: UIWindow
        func close() { window.isHidden = true }
    #endif
}

/// The Hub's trees, or no network.
final class SwitchableTrees: HTTPTransport, @unchecked Sendable {
    private let base: any HTTPTransport
    private let lock = NSLock()
    private var offline = false

    init(_ base: any HTTPTransport) { self.base = base }

    var isOffline: Bool {
        get { lock.withLock { offline } }
        set { lock.withLock { offline = newValue } }
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if isOffline { throw URLError(.notConnectedToInternet) }
        return try await base.data(for: request)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw URLError(.notConnectedToInternet)
    }
}

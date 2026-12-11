import Darwin
import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import SwiftUI
import XCTest
import iOSBench

@testable import MinirunApp

/// The owner's iPhone holds a Qwen4 copy downloaded at the earlier release
/// (``Qwen4Publication/earlierReleases``) and presses Update on the model
/// page. This drives that press against the live Hub: the real page, the
/// real `DownloadManager` over `URLSessionTransport`, the real scan,
/// verifier and ledger, and the Hub's own trees and files.
///
/// The copy is the earlier commit's tree with the weights left out: every
/// payload file is a sparse file of its published size, and only the
/// metadata files the scan reads (manifest, configuration, tokenizer,
/// README, licence) are fetched for real, about 7 MB. The download proof is
/// the one 0.7.1 filed, with the digests the tree publishes. The update
/// then fetches the six files that changed, 512,538,002 bytes.
///
/// Live: it runs only with `MINIRUN_LIVE_HF=1` (`TEST_RUNNER_MINIRUN_LIVE_HF=1`
/// through `xcodebuild test`).
@MainActor
final class Qwen4LiveUpdateTests: XCTestCase {
    private static let tag = "[qwen4-live-update]"
    /// What the update between v1 `c129955a` and v2 `6426c575` fetches, as the Hub lists it.
    private static let updateBytes: UInt64 = 18_575_286_206
    private static let updatePaths: Set<String> = Set(
        [".gitattributes", "README.md", "manifest.json", "mtp00/mtp00-experts.bundle"]
            + (0..<40).map { String(format: "layer%02d/layer%02d-experts.bundle", $0, $0) })

    private var folders: [URL] = []
    private var suite: String?

    private var earlier: Qwen4Publication.Release { Qwen4Publication.earlierReleases[0] }
    private var pinned: HuggingFaceRepoRef {
        HuggingFaceRepoRef(repoID: Qwen4Publication.repository, revision: Qwen4Publication.revision)
    }

    override func tearDownWithError() throws {
        for folder in folders { try? FileManager.default.removeItem(at: folder) }
        folders = []
        if let suite { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        suite = nil
    }

    func testTheModelPageMovesAnEarlierCopyToThePinnedCommitFromTheHub() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["MINIRUN_LIVE_HF"] == "1",
            "set MINIRUN_LIVE_HF=1 to update a Qwen4 copy from the Hub")
        let fileManager = FileManager.default
        let hub = HuggingFaceTreeClient(transport: URLSessionTransport())
        let earlierTree = try await hub.files(in: earlier.reference)
        let pinnedTree = try await hub.files(in: pinned)
        XCTAssertEqual(earlierTree.count, 175)
        XCTAssertEqual(pinnedTree.count, 93)

        // Where the copy lives: the App's Documents on iOS, as on the phone
        // ("On My iPhone, Minirun"); a temporary folder on a Mac.
        #if os(iOS)
            let base = try fileManager.url(
                for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        #else
            let base = fileManager.temporaryDirectory
        #endif
        let location = base.appendingPathComponent(
            "Qwen4LiveUpdate-\(UUID().uuidString)", isDirectory: true)
        let jobs = fileManager.temporaryDirectory.appendingPathComponent(
            "Qwen4LiveUpdateJobs-\(UUID().uuidString)", isDirectory: true)
        folders = [location, jobs]
        let copy = location.appendingPathComponent(
            "Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        try fileManager.createDirectory(at: copy, withIntermediateDirectories: true)
        try fileManager.createDirectory(at: jobs, withIntermediateDirectories: true)

        // The earlier copy: metadata from the earlier commit, payload sparse.
        let metadata = earlierTree.filter { !$0.isPayload }
        let fetchedMetadataBytes = metadata.reduce(UInt64(0)) { $0 + $1.sizeBytes }
        XCTAssertLessThan(fetchedMetadataBytes, 50_000_000)
        for file in metadata {
            let fetched = try await hub.fetchSmallFile(file.path, in: earlier.reference)
            let body = try XCTUnwrap(fetched, file.path)
            XCTAssertEqual(UInt64(body.count), file.sizeBytes, file.path)
            let url = copy.appendingPathComponent(file.path)
            try fileManager.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try body.write(to: url)
            XCTAssertEqual(
                try FileDigestComputer.digest(ofFileAt: url, algorithm: file.digest.algorithm),
                file.digest, file.path)
        }
        var sparseBytes: UInt64 = 0
        for file in earlierTree where file.isPayload {
            try Self.writeSparse(copy.appendingPathComponent(file.path), size: file.sizeBytes)
            sparseBytes += file.sizeBytes
        }
        print(
            "\(Self.tag) earlier copy: \(metadata.count) files fetched (\(fetchedMetadataBytes) B), "
                + "\(earlierTree.count - metadata.count) sparse (\(sparseBytes) B logical, 0 blocks)")
        // On iOS a file in Documents is marked for document tracking
        // (UF_TRACKED) when the system first assigns it a document ID, which
        // moves its status-change time, and a record taken before that is
        // contradicted by the next scan. When that happens is not ours: on one
        // simulator it came seconds after the write, on another not within
        // two minutes and then in the middle of the run. The phone's copy had
        // long been through it when its record was written, so the copy here
        // is put through it first: a file's first bookmark assigns the ID at
        // once, and a later assignment finds it there and moves nothing.
        let settled = try await Self.settledFiles(
            earlierTree.map(\.path), in: copy, assigningDocumentIDs: true)
        print(
            "\(Self.tag) files settled: \(settled.filter(\.changed).count) changed status while "
                + "waiting, \(settled.filter(\.tracked).count) of \(settled.count) carry UF_TRACKED")

        // Storage as the App's: security-scoped bookmarks, unless this host
        // cannot mint one for the folder.
        let suite = "minirun.tests.live-update.\(UUID().uuidString)"
        self.suite = suite
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        let key = StorageKey(InstalledModels.locationKeyPrefix + "live-update")
        let scoped = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let storage: any StorageManaging
        do {
            _ = try scoped.remember(location, as: key)
            storage = scoped
            print("\(Self.tag) storage: security-scoped bookmark")
        } catch {
            let paths = EarlierCopyStorage()
            _ = try paths.remember(location, as: key)
            storage = paths
            print("\(Self.tag) storage: remembered by path; the bookmark was refused: \(error)")
        }

        // 0.7.1: the copy downloaded and verified at the earlier commit,
        // its proof filed through the real ledger.
        let ledger = UserDefaultsVerificationLedger(defaults: defaults)
        let catalogue071 = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: CatalogFixtures.all.map(\.descriptor)
                + [try PreparedCatalogEntries.qwen4A(repository: earlier.reference, files: earlierTree)],
            retained: [])
        let v071 = InstalledModels(
            storage: storage, catalog: catalogue071, ledger: ledger,
            treeTransport: URLSessionTransport())
        try await rescan(v071)
        let proof = try Self.proof(of: earlierTree, in: copy, at: earlier.reference)
        let drift = { (moment: String) in
            Self.printDrift(of: proof, in: copy, at: moment)
        }
        drift("proof taken")
        v071.recordDownloadVerification(proof)
        try await settle(v071)
        drift("0.7.1 proof filed")
        XCTAssertEqual(try scannedCopy(copy, in: v071).verification, .fullyVerified)

        // The build the phone runs now: the publication bound from the Hub at
        // the pinned commit, the earlier release retained.
        let binding = Qwen4Binding(transport: URLSessionTransport())
        let bound = try await binding.bindPublication()
        XCTAssertEqual(bound?.source.repo, pinned)
        drift("publication bound")
        let catalogue = binding.applying(
            to: ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: CatalogFixtures.all.map(\.descriptor),
                retained: []))
        let installed = InstalledModels(
            storage: storage, catalog: catalogue, ledger: ledger,
            treeTransport: URLSessionTransport())
        try await rescan(installed)
        drift("0.7.2 scanned")
        let row = try scannedCopy(copy, in: installed)
        // The phone's copy is verified at the earlier commit; from anything
        // else the update would read every kept file, which here are holes.
        guard row.verification == .fullyVerified else {
            return XCTFail("the copy is \(row.verification) at the earlier commit, not fullyVerified")
        }

        let store = FileDownloadStateStore(directory: jobs)
        let manager = DownloadManager(storage: storage, stateStore: store)
        let model = makeModel(
            installed: installed, catalogue: catalogue, storage: storage, defaults: defaults,
            manager: manager, store: store)
        await model.restoreDownloads()

        let page = try host(
            NavigationStack { ModelDetailView(modelID: .qwen4_35BA3B) }
                .environment(model))
        defer { page.close() }

        // The page's own check, against the live trees.
        try await until("the page's update check", seconds: 120) {
            model.updateState(of: row) != nil
        }
        XCTAssertEqual(
            model.updateState(of: row),
            .available(bytes: Self.updateBytes, files: Self.updatePaths.count))
        XCTAssertEqual(installed.verifiedRevision(of: row), earlier.revision)
        guard case .available(let offered, _)? = model.updateState(of: row),
            offered <= 600_000_000
        else {
            return XCTFail(
                "the update would fetch \(String(describing: model.updateState(of: row))); "
                    + "not starting it")
        }

        // What the update will not touch: every kept file stays the same
        // object, and every kept payload file stays a hole.
        let kept = pinnedTree.filter { !Self.updatePaths.contains($0.path) }
        var keptInodes: [String: UInt64] = [:]
        for file in kept {
            keptInodes[file.path] = try Self.status(of: copy.appendingPathComponent(file.path)).inode
        }

        // Update, as the button does, and watch the job the manager runs.
        let log = TransferLog()
        let watcher = Task.detached {
            await Self.watch(manager, copy: copy, into: log)
        }
        let started = Date()
        let updating = Task { @MainActor in
            await model.update(installedModel: row)
            log.markReturned()
        }
        try await until("the update", seconds: 1800) { log.hasReturned }
        let elapsed = Date().timeIntervalSince(started)
        guard log.hasReturned else {
            print(
                "\(Self.tag) still \(String(describing: model.updateState(of: row))) "
                    + "after \(Int(elapsed)) s; files started \(log.started.sorted())")
            updating.cancel()
            watcher.cancel()
            return
        }
        await watcher.value

        let updated = try scannedCopy(copy, in: installed)
        print(
            "\(Self.tag) ended \(String(describing: model.updateState(of: updated))) "
                + "in \(String(format: "%.1f", elapsed)) s; verification \(updated.verification); "
                + "verifier: \(installed.verificationOutcome[updated.rootPath] ?? "no outcome")")
        let summary = log.summary
        print(
            "\(Self.tag) transfer: \(log.started.count) file starts \(log.started.sorted()), "
                + "bytes written \(summary?.bytesWritten ?? 0), network \(summary?.networkBytes ?? 0), "
                + "wasted \(summary?.wastedBytes ?? 0), "
                + "transfer \(String(format: "%.1f", summary?.wallSeconds ?? 0)) s"
                + (log.failure.map { ", failed: \($0)" } ?? ""))

        XCTAssertEqual(model.updateState(of: updated), .current)
        XCTAssertEqual(updated.verification, .fullyVerified)
        XCTAssertEqual(installed.verifiedRevision(of: updated), pinned.revision)
        XCTAssertEqual(ledger.carryForwardCandidate(rootPath: updated.rootPath)?.evidence?.repository, pinned)

        // The Hub was asked for the six changed files and nothing else (a
        // file restarted after a dropped connection is asked for again).
        XCTAssertEqual(Set(log.started), Self.updatePaths)
        XCTAssertEqual(summary?.bytesWritten, Self.updateBytes)
        XCTAssertEqual(Set(summary?.filesVerified.map(\.path) ?? []), Self.updatePaths)

        // The six are the pinned commit's bytes.
        for file in pinnedTree where Self.updatePaths.contains(file.path) {
            let url = copy.appendingPathComponent(file.path)
            XCTAssertEqual(try Self.status(of: url).size, file.sizeBytes, file.path)
            XCTAssertEqual(
                try FileDigestComputer.digest(ofFileAt: url, algorithm: file.digest.algorithm),
                file.digest, file.path)
            if case .sha256 = file.digest {} else {
                print("\(Self.tag) \(file.path): the tree publishes a git blob digest, checked as such")
            }
        }
        // The kept files are the ones the copy had: same objects, payload
        // still unallocated, so nothing wrote them and no verifier could have
        // matched a digest by reading them.
        for file in kept {
            let status = try Self.status(of: copy.appendingPathComponent(file.path))
            XCTAssertEqual(status.inode, keptInodes[file.path], file.path)
            XCTAssertEqual(status.size, file.sizeBytes, file.path)
            if file.isPayload { XCTAssertEqual(status.blocks, 0, file.path) }
        }

        // The copy stays verified at the pinned commit once the system has
        // done with the new files, as the next launch finds it.
        let fetched = try await Self.settledFiles(Self.updatePaths.sorted(), in: copy)
        print(
            "\(Self.tag) fetched files settled: \(fetched.filter(\.changed).count) changed status "
                + "after the update, \(fetched.filter(\.tracked).count) of \(fetched.count) carry UF_TRACKED")
        try await rescan(installed)
        let relaunched = try scannedCopy(copy, in: installed)
        XCTAssertEqual(relaunched.verification, .fullyVerified)
        XCTAssertEqual(installed.verifiedRevision(of: relaunched), pinned.revision)
    }

    // MARK: The App

    private func makeModel(
        installed: InstalledModels, catalogue: ModelCatalogSnapshot,
        storage: any StorageManaging, defaults: UserDefaults, manager: DownloadManager,
        store: FileDownloadStateStore
    ) -> AppModel {
        let fixture = CatalogFixtures.qwen4
        let qwen4 = CatalogEntry(
            descriptor: catalogue.descriptor(.qwen4_35BA3B)!, index: fixture.index,
            memory: fixture.memory, terms: fixture.terms,
            architectureSubtitle: fixture.architectureSubtitle)
        return AppModel(
            entries: CatalogFixtures.all + [qwen4], catalogSnapshot: catalogue,
            catalogService: ModelCatalog(bundled: catalogue, cache: nil),
            allowsLiveCatalogRefresh: false, runtimes: .product, store: .ephemeral(),
            userDefaults: defaults, persistsDefaults: false, storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            assessments: VolumeAssessments(
                storage: storage, catalog: catalogue, ledger: InMemoryAssessmentLedger()),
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

    // MARK: The transfer, as the manager reports it

    /// Wait for the update job of `copy` to appear, then follow its events
    /// to the end. Stops looking once the update has returned without one.
    private nonisolated static func watch(
        _ manager: DownloadManager, copy: URL, into log: TransferLog
    ) async {
        let path = copy.standardizedFileURL.path
        var job: DownloadJobID?
        while job == nil, !log.hasReturned {
            job = await manager.updateJobs().first {
                URL(fileURLWithPath: $0.destinationPath).standardizedFileURL.path == path
            }?.job
            if job == nil { try? await Task.sleep(for: .milliseconds(20)) }
        }
        if job == nil {
            job = await manager.updateJobs().first {
                URL(fileURLWithPath: $0.destinationPath).standardizedFileURL.path == path
            }?.job
        }
        guard let job else { return }
        for await event in manager.events(for: job) {
            switch event {
            case .fileStarted(let path, _, _): log.start(path)
            case .finished(let summary): log.finish(summary)
            case .failed(let error, _): log.fail("\(error)")
            case .cancelled: log.fail("cancelled")
            case .paused: log.fail("paused")
            default: break
            }
        }
    }

    // MARK: The copy

    /// A file of `size` bytes that occupies no blocks.
    private static func writeSparse(_ url: URL, size: UInt64) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let descriptor = open(url.path, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { _ = close(descriptor) }
        guard ftruncate(descriptor, off_t(size)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        var status = stat()
        guard fstat(descriptor, &status) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        XCTAssertEqual(UInt64(status.st_size), size, url.lastPathComponent)
        XCTAssertEqual(status.st_blocks, 0, "\(url.lastPathComponent) is not sparse")
    }

    /// Wait until the system is done with the files of `paths` in `copy`:
    /// on iOS until every visible one carries `UF_TRACKED` (left to the
    /// system it came after anything from under a second to more than two
    /// minutes), then until none has changed its status for two seconds; at
    /// most two minutes. With `assigningDocumentIDs`, on iOS each file that
    /// does not carry it yet is bookmarked first, which assigns its document
    /// ID then and there. Returns, for each, whether its status changed while
    /// waiting and whether it now carries `UF_TRACKED`.
    private static func settledFiles(
        _ paths: [String], in copy: URL, assigningDocumentIDs: Bool = false
    ) async throws -> [(path: String, changed: Bool, tracked: Bool)] {
        func statuses() throws -> [String: (ctime: timespec, tracked: Bool)] {
            var result: [String: (ctime: timespec, tracked: Bool)] = [:]
            for path in paths {
                var status = stat()
                guard lstat(copy.appendingPathComponent(path).path, &status) == 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                result[path] = (status.st_ctimespec, status.st_flags & UInt32(UF_TRACKED) != 0)
            }
            return result
        }
        func same(_ a: timespec?, _ b: timespec?) -> Bool {
            a?.tv_sec == b?.tv_sec && a?.tv_nsec == b?.tv_nsec
        }
        #if os(iOS)
            let visible = paths.filter { !($0.split(separator: "/").last ?? "").hasPrefix(".") }
        #else
            let visible: [String] = []
        #endif
        let first = try statuses()
        #if os(iOS)
            if assigningDocumentIDs {
                for path in paths where first[path]?.tracked != true {
                    _ = try copy.appendingPathComponent(path).bookmarkData()
                }
            }
        #endif
        var last = first
        let deadline = Date().addingTimeInterval(120)
        while Date() < deadline {
            try await Task.sleep(for: .seconds(2))
            let now = try statuses()
            let quiet = paths.allSatisfy { same(now[$0]?.ctime, last[$0]?.ctime) }
            last = now
            if quiet, visible.allSatisfy({ now[$0]?.tracked == true }) { break }
        }
        return paths.map { path in
            (path, !same(first[path]?.ctime, last[path]?.ctime), last[path]?.tracked == true)
        }
    }

    /// Print how many of the proof's files no longer have the identity it
    /// recorded, and how many carry `UF_TRACKED`, at `moment`.
    private static func printDrift(
        of proof: DownloadVerificationProof, in copy: URL, at moment: String
    ) {
        var moved: [String] = []
        var tracked = 0
        for file in proof.files {
            var status = stat()
            guard lstat(copy.appendingPathComponent(file.path).path, &status) == 0 else {
                moved.append("\(file.path) (gone)")
                continue
            }
            if status.st_flags & UInt32(UF_TRACKED) != 0 { tracked += 1 }
            let stored = file.filesystem
            if UInt64(status.st_ino) != stored.inode
                || UInt64(status.st_size) != stored.sizeBytes
                || Int64(status.st_mtimespec.tv_sec) != stored.modificationSeconds
                || Int64(status.st_mtimespec.tv_nsec) != stored.modificationNanoseconds
                || Int64(status.st_ctimespec.tv_sec) != stored.statusChangeSeconds
                || Int64(status.st_ctimespec.tv_nsec) != stored.statusChangeNanoseconds
            {
                moved.append(file.path)
            }
        }
        print(
            "\(tag) at \(moment): \(moved.count) of \(proof.files.count) files moved from the "
                + "proof's identity \(moved.prefix(4)), \(tracked) carry UF_TRACKED")
    }

    private static func status(of url: URL) throws -> (size: UInt64, inode: UInt64, blocks: Int64) {
        var status = stat()
        guard lstat(url.path, &status) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return (UInt64(status.st_size), UInt64(status.st_ino), Int64(status.st_blocks))
    }

    /// The proof a finished download of `tree` into `copy` files: every
    /// file's published digest and the identity it has on disk now.
    private static func proof(
        of tree: [RepoFile], in copy: URL, at repository: HuggingFaceRepoRef
    ) throws -> DownloadVerificationProof {
        let files = try tree.map { file -> ArtifactVerifiedFile in
            var status = stat()
            guard lstat(copy.appendingPathComponent(file.path).path, &status) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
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
            model: .qwen4_35BA3B, repository: repository, rootPath: copy.path, files: files,
            checkedAt: Date())
    }

    private func scannedCopy(_ copy: URL, in installed: InstalledModels) throws
        -> DiscoveredArtifact
    {
        let path = copy.standardizedFileURL.path
        return try XCTUnwrap(
            installed.report.locations.flatMap(\.artifacts).first {
                URL(fileURLWithPath: $0.rootPath).standardizedFileURL.path == path
            }, "no scanned row for the copy")
    }

    private func rescan(_ installed: InstalledModels) async throws {
        let before = installed.scanCount
        installed.refresh()
        try await until("the scan", seconds: 60) {
            !installed.isScanning && installed.scanCount > before
        }
    }

    /// The scan a recorded proof starts, and the evidence it spends. Filing
    /// the proof reads the Hub's tree after that scan has ended, so this
    /// waits for its outcome (recorded or refused) rather than for the scan.
    private func settle(_ installed: InstalledModels) async throws {
        try await until("the proof's outcome", seconds: 120) {
            !installed.verificationOutcome.isEmpty && !installed.isScanning
        }
        try await rescan(installed)
        print("\(Self.tag) proof: \(installed.verificationOutcome.values.sorted())")
    }

    private func until(
        _ what: String, seconds: Double, _ condition: @escaping () -> Bool
    ) async throws {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        if condition() { return }
        XCTFail("waited \(Int(seconds)) s for \(what)")
    }
}

/// What the update's job reported, written from the watcher and read by the
/// test.
private final class TransferLog: @unchecked Sendable {
    private let lock = NSLock()
    private var startedPaths: [String] = []
    private var finished: DownloadSummary?
    private var failed: String?
    private var returned = false

    var started: [String] { lock.withLock { startedPaths } }
    var summary: DownloadSummary? { lock.withLock { finished } }
    var failure: String? { lock.withLock { failed } }
    var hasReturned: Bool { lock.withLock { returned } }

    func start(_ path: String) { lock.withLock { startedPaths.append(path) } }
    func finish(_ summary: DownloadSummary) { lock.withLock { finished = summary } }
    func fail(_ reason: String) { lock.withLock { failed = reason } }
    func markReturned() { lock.withLock { returned = true } }
}

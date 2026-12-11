import Darwin
import Foundation
import SecurityScopedBookmarkProbe
import StorageCore
import XCTest
import iOSBench

@testable import MinirunKit

/// A copy of one commit of a publication, moved in place to a later commit
/// (``PublicationUpdatePlan``, ``DownloadManager/startUpdate(_:into:options:)``).
///
/// Every test starts from a copy written straight to disk at the first commit,
/// as a finished download leaves it, and serves the second commit from a
/// ``FixtureOrigin``. What is asserted is what an update may and may not do:
/// fetch only what the second commit publishes differently, never take the
/// first commit's bytes for the second's, remove what is no longer published,
/// resume when interrupted, say how much room it needs, and leave a copy the
/// verifier moves to the second commit without reading what was kept.
final class PublicationUpdateTests: XCTestCase {
    private static let repoID = "fixture/K3-minirun"
    private static let first = String(repeating: "a", count: 40)
    private static let second = String(repeating: "b", count: 40)
    private static let tileBytes = 65_536

    private var location: URL!
    private var artifactURL: URL!
    private var origins: [FixtureOrigin] = []
    private var defaults: UserDefaults!
    private var defaultsSuite: String!

    override func setUpWithError() throws {
        try super.setUpWithError()
        location = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-update-\(UUID().uuidString)", isDirectory: true)
        artifactURL = location.appendingPathComponent("K3-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: artifactURL, withIntermediateDirectories: true)
        defaultsSuite = "minirun.update.\(UUID().uuidString)"
        defaults = try XCTUnwrap(UserDefaults(suiteName: defaultsSuite))
    }

    override func tearDownWithError() throws {
        origins.forEach { $0.stop() }
        origins = []
        if let location { try? FileManager.default.removeItem(at: location) }
        if let defaultsSuite { defaults?.removePersistentDomain(forName: defaultsSuite) }
        try super.tearDownWithError()
    }

    // MARK: - Fixture trees

    /// The first commit: an index, a card, four tiles and a unit manifest.
    private static func firstFiles() -> [String: Data] {
        var files: [String: Data] = [
            "index.json": Data(ArtifactDiscoveryTests.k3Index.utf8),
            "README.md": Data("# Kimi K3\n\nThe card.\n".utf8),
            "layer00/manifest.json": Data(#"{"unit":"layer00"}"#.utf8),
        ]
        for layer in 0..<4 {
            files["layer0\(layer)/w.tile"] = FixtureBytes.make(tileBytes, seed: UInt64(10 + layer))
        }
        return files
    }

    private static let newCard = Data("# Kimi K3 for Minirun\n\nThe card, rewritten.\n".utf8)

    private func install(_ files: [String: Data]) throws {
        for (path, bytes) in files {
            let url = artifactURL.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try bytes.write(to: url)
        }
    }

    private func origin(_ revision: String, _ files: [String: Data]) throws -> FixtureOrigin {
        let origin = try FixtureOrigin.start(repoID: Self.repoID, revision: revision, files: files)
        origins.append(origin)
        return origin
    }

    private func tree(of origin: FixtureOrigin) async throws -> [RepoFile] {
        try await HuggingFaceTreeClient(transport: URLSessionTransport(), endpoint: origin.baseURL)
            .files(in: origin.repo)
    }

    private func sizeOnDisk(_ path: String) -> UInt64? {
        var metadata = stat()
        guard lstat(artifactURL.appendingPathComponent(path).path, &metadata) == 0,
            metadata.st_mode & S_IFMT == S_IFREG
        else { return nil }
        return UInt64(metadata.st_size)
    }

    private func inode(_ path: String) -> UInt64? {
        var metadata = stat()
        guard lstat(artifactURL.appendingPathComponent(path).path, &metadata) == 0 else {
            return nil
        }
        return UInt64(metadata.st_ino)
    }

    private func bytes(_ path: String) -> Data? {
        try? Data(contentsOf: artifactURL.appendingPathComponent(path))
    }

    /// The plan from the first commit's tree to the second's, over the disk.
    private func plan(
        from first: FixtureOrigin, to second: FixtureOrigin
    ) async throws -> PublicationUpdatePlan {
        try PublicationUpdatePlan.between(
            model: .kimiK3, from: first.repo, installed: try await tree(of: first),
            to: second.repo, target: try await tree(of: second), sizeOnDisk: sizeOnDisk)
    }

    private func resolved(_ origin: FixtureOrigin) -> [String] {
        let prefix = "/\(Self.repoID)/resolve/\(origin.repo.revision)/"
        return origin.requests.filter { $0.hasPrefix(prefix) }.map {
            String($0.dropFirst(prefix.count))
        }
    }

    private func makeManager(
        _ origin: FixtureOrigin, stateStore: any DownloadStateStore = InMemoryDownloadStateStore(),
        storage: (any StorageManaging)? = nil
    ) -> DownloadManager {
        DownloadManager(
            transport: URLSessionTransport(), storage: storage ?? systemStorage(),
            stateStore: stateStore, catalogEndpoint: origin.baseURL)
    }

    private func systemStorage() -> StorageManager {
        guard SecurityScopedBookmarkProbe.outcome.canBookmark else {
            return scriptedStorage(ScriptedURLCoding())
        }
        return StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
    }

    private func scriptedStorage(_ coding: ScriptedURLCoding) -> StorageManager {
        StorageManager(
            store: SecurityScopedLocationStore(
                coding: coding, persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger(), coding: coding)
    }

    private func runUpdate(
        _ update: PublicationUpdatePlan, with manager: DownloadManager
    ) async throws -> DownloadSummary {
        let job = try await manager.startUpdate(
            update, into: DownloadDestination(directory: artifactURL),
            options: testOptions(concurrentFiles: 2))
        let events = await drainEvents(of: manager, job: job)
        return try XCTUnwrap(events.summary, "\(events)")
    }

    // MARK: - The plan

    func testThePlanKeepsWhatDidNotMoveAndFetchesTheRest() throws {
        func file(_ path: String, _ seed: UInt64, size: Int = 64) -> RepoFile {
            let data = FixtureBytes.make(size, seed: seed)
            return RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let from = HuggingFaceRepoRef(repoID: Self.repoID, revision: Self.first)
        let to = HuggingFaceRepoRef(repoID: Self.repoID, revision: Self.second)
        let installed = [
            file("README.md", 1, size: 10), file("a/kept.tile", 2), file("a/moved.tile", 3),
            file("a/gone.tile", 4), file("a/missing.tile", 5), file("a/short.tile", 6),
        ]
        let target = [
            file("README.md", 7, size: 12), file("a/kept.tile", 2), file("a/moved.tile", 8),
            file("a/missing.tile", 5), file("a/short.tile", 6), file("a/new.tile", 9),
        ]
        let disk: [String: UInt64] = [
            "README.md": 10, "a/kept.tile": 64, "a/moved.tile": 64, "a/gone.tile": 64,
            "a/short.tile": 30,
        ]
        let update = try PublicationUpdatePlan.between(
            model: .kimiK3, from: from, installed: installed, to: to, target: target,
            sizeOnDisk: { disk[$0] })
        XCTAssertEqual(update.kept.map(\.path), ["a/kept.tile"])
        XCTAssertEqual(
            update.fetch.map(\.path),
            ["README.md", "a/missing.tile", "a/moved.tile", "a/new.tile", "a/short.tile"])
        XCTAssertEqual(update.replacing, ["README.md", "a/moved.tile", "a/short.tile"])
        XCTAssertEqual(update.removing, ["a/gone.tile"])
        XCTAssertEqual(update.fetchBytes, 12 + 64 * 4)
        XCTAssertEqual(update.downloadPlan.repo, to)
        XCTAssertEqual(update.intent.leading, [])
        XCTAssertFalse(update.isEmpty)

        XCTAssertThrowsError(
            try PublicationUpdatePlan.between(
                model: .kimiK3, from: HuggingFaceRepoRef(repoID: "other/K3-minirun", revision: Self.first),
                installed: installed, to: to, target: target, sizeOnDisk: { disk[$0] }))
        XCTAssertThrowsError(
            try PublicationUpdatePlan.between(
                model: .kimiK3, from: from, installed: installed,
                to: HuggingFaceRepoRef(repoID: Self.repoID, revision: "main"), target: target,
                sizeOnDisk: { disk[$0] }))
    }

    // MARK: - Updating in place

    func testOnlyTheCardChangedFetchesTheCardAlone() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        next["README.md"] = Self.newCard
        let secondOrigin = try origin(Self.second, next)
        let kept = files.keys.filter { $0 != "README.md" }.map { ($0, inode($0)) }

        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertEqual(update.fetch.map(\.path), ["README.md"])
        XCTAssertEqual(update.replacing, ["README.md"])
        XCTAssertEqual(update.kept.count, files.count - 1)

        let summary = try await runUpdate(update, with: makeManager(secondOrigin))
        XCTAssertTrue(summary.verification.isComplete)
        XCTAssertEqual(Set(resolved(secondOrigin)), ["README.md"])
        XCTAssertEqual(bytes("README.md"), Self.newCard)
        for (path, before) in kept {
            XCTAssertEqual(inode(path), before, "\(path) was kept, so it was not touched")
        }
    }

    func testAChangedTileOfTheSameSizeIsReplacedAndTheIdentityFileGoesFirst() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        next["layer01/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 99)
        next["index.json"] = Data(
            ArtifactDiscoveryTests.k3Index.replacingOccurrences(
                of: "\"layers\": 94", with: "\"layers\": 94, \"revised\": true"
            ).utf8)
        next["README.md"] = Self.newCard
        let secondOrigin = try origin(Self.second, next)

        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertEqual(update.fetch.map(\.path), ["README.md", "index.json", "layer01/w.tile"])
        XCTAssertEqual(update.replacing, ["README.md", "index.json", "layer01/w.tile"])
        XCTAssertEqual(update.intent.leading, ["index.json"])
        // Same size: a size check alone would have kept the earlier tile.
        XCTAssertEqual(sizeOnDisk("layer01/w.tile"), UInt64(Self.tileBytes))

        let summary = try await runUpdate(update, with: makeManager(secondOrigin))
        XCTAssertTrue(summary.verification.isComplete)
        // The index is larger than the card, which would otherwise go first.
        XCTAssertEqual(resolved(secondOrigin).first, "index.json")
        XCTAssertEqual(Set(resolved(secondOrigin)), ["README.md", "index.json", "layer01/w.tile"])
        XCTAssertEqual(bytes("layer01/w.tile"), next["layer01/w.tile"])
        XCTAssertEqual(bytes("index.json"), next["index.json"])
        XCTAssertEqual(summary.networkBytes, update.fetchBytes)
    }

    func testAFileTheNewCommitNoLongerPublishesIsRemoved() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        next.removeValue(forKey: "layer03/w.tile")
        next["layer04/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 44)
        next["README.md"] = Self.newCard
        let secondOrigin = try origin(Self.second, next)

        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertEqual(update.removing, ["layer03/w.tile"])
        XCTAssertEqual(update.fetch.map(\.path), ["README.md", "layer04/w.tile"])

        let summary = try await runUpdate(update, with: makeManager(secondOrigin))
        XCTAssertTrue(summary.verification.isComplete)
        XCTAssertNil(sizeOnDisk("layer03/w.tile"))
        XCTAssertEqual(bytes("layer04/w.tile"), next["layer04/w.tile"])
        XCTAssertEqual(bytes("layer00/w.tile"), files["layer00/w.tile"])
    }

    func testARemovalWithNothingToFetchStaysBeneathTheCopy() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        next.removeValue(forKey: "layer02/w.tile")
        let secondOrigin = try origin(Self.second, next)
        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertTrue(update.fetch.isEmpty)
        XCTAssertEqual(update.removing, ["layer02/w.tile"])

        try await makeManager(secondOrigin).removeUnpublished(
            update, in: DownloadDestination(directory: artifactURL))
        XCTAssertNil(sizeOnDisk("layer02/w.tile"))
        XCTAssertEqual(bytes("layer01/w.tile"), files["layer01/w.tile"])
    }

    func testAnInterruptedUpdateResumesWithoutAdoptingTheEarlierFile() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        next["layer01/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 77)
        next["README.md"] = Self.newCard
        next.removeValue(forKey: "layer03/w.tile")
        let secondOrigin = try origin(Self.second, next)
        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertEqual(update.replacing, ["README.md", "layer01/w.tile"])

        // The process stopped mid-update: the card was put in place by the
        // job, half of the new tile is in its part file, and the tile on disk
        // is still the first commit's, at the new tile's size.
        try Self.newCard.write(to: artifactURL.appendingPathComponent("README.md"))
        let half = Self.tileBytes / 2
        let newTile = try XCTUnwrap(next["layer01/w.tile"])
        try newTile.prefix(half).write(
            to: artifactURL.appendingPathComponent("layer01/w.tile" + DownloadManager.partSuffix))
        let coding = ScriptedURLCoding()
        let stateStore = InMemoryDownloadStateStore()
        let physicalRoot = artifactURL.resolvingSymlinksInPath().standardizedFileURL
        var metadata = stat()
        XCTAssertEqual(lstat(physicalRoot.path, &metadata), 0)
        let saved = DownloadJobState(
            job: DownloadJobID(), plan: update.downloadPlan, destinationPath: artifactURL.path,
            destinationBookmark: try coding.bookmarkData(for: artifactURL),
            artifactRootPath: physicalRoot.path, artifactRootDevice: UInt64(metadata.st_dev),
            artifactRootInode: UInt64(metadata.st_ino),
            options: testOptions(concurrentFiles: 1),
            fileStates: [
                "README.md": .verified(bytes: UInt64(Self.newCard.count), at: Date()),
                "layer01/w.tile": .partial(bytesOnDisk: UInt64(half)),
            ],
            runState: .running, createdAt: Date(timeIntervalSince1970: 1),
            updatedAt: Date(timeIntervalSince1970: 2), update: update.intent)
        try stateStore.save(saved)

        let manager = makeManager(
            secondOrigin, stateStore: stateStore, storage: scriptedStorage(coding))
        let report = try await manager.restorePersistedJobs()
        XCTAssertEqual(report.restoredJobs, [saved.job])
        let restored = try XCTUnwrap(stateStore.load(saved.job))
        XCTAssertEqual(restored.update, update.intent)
        XCTAssertEqual(
            restored.fileStates["layer01/w.tile"], .partial(bytesOnDisk: UInt64(half)),
            "the tile on disk is the first commit's; only the part file is this job's")
        XCTAssertEqual(
            restored.fileStates["README.md"], .fetched(bytesOnDisk: UInt64(Self.newCard.count)),
            "the card this job put in place is carried, and digested again")

        try await manager.resume(saved.job, scope: nil)
        let events = await drainEvents(of: manager, job: saved.job)
        let summary = try XCTUnwrap(events.summary, "\(events)")
        XCTAssertTrue(summary.verification.isComplete)
        XCTAssertEqual(summary.networkBytes, UInt64(Self.tileBytes - half))
        XCTAssertEqual(bytes("layer01/w.tile"), newTile)
        XCTAssertNil(sizeOnDisk("layer03/w.tile"))
        XCTAssertEqual(coding.balance, 0)
    }

    func testACopyThatIsItselfIncompleteFetchesWhatItLacksAndNeverResumesAnEarlierPart()
        async throws
    {
        var files = Self.firstFiles()
        let firstOrigin = try origin(Self.first, files)
        // The first commit's download stopped: one tile never arrived, and
        // another, which the second commit changes, is a part file of the
        // first commit's bytes.
        let unfinished = try XCTUnwrap(files["layer01/w.tile"])
        files.removeValue(forKey: "layer02/w.tile")
        files.removeValue(forKey: "layer01/w.tile")
        try install(files)
        try FileManager.default.createDirectory(
            at: artifactURL.appendingPathComponent("layer01"), withIntermediateDirectories: true)
        try unfinished.prefix(Self.tileBytes / 2).write(
            to: artifactURL.appendingPathComponent("layer01/w.tile" + DownloadManager.partSuffix))
        var next = Self.firstFiles()
        next["layer01/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 55)
        let secondOrigin = try origin(Self.second, next)

        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertEqual(update.fetch.map(\.path), ["layer01/w.tile", "layer02/w.tile"])
        XCTAssertEqual(update.replacing, ["layer01/w.tile"], "its part file is the first commit's")

        let summary = try await runUpdate(update, with: makeManager(secondOrigin))
        XCTAssertTrue(summary.verification.isComplete)
        XCTAssertEqual(summary.networkBytes, update.fetchBytes, "nothing of the earlier part is kept")
        XCTAssertEqual(bytes("layer01/w.tile"), next["layer01/w.tile"])
        XCTAssertEqual(bytes("layer02/w.tile"), next["layer02/w.tile"])
    }

    func testAnUpdateThatDoesNotFitSaysHowMuchItNeeds() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        next["layer01/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 66)
        let secondOrigin = try origin(Self.second, next)
        let update = try await plan(from: firstOrigin, to: secondOrigin)
        var options = testOptions()
        options.freeSpaceHeadroomOverrideBytes = UInt64(Int64.max / 2)

        let manager = makeManager(secondOrigin)
        let check = try await manager.preflightUpdate(
            update, into: DownloadDestination(directory: artifactURL), options: options)
        XCTAssertEqual(
            check.requiredBytes, update.fetchBytes,
            "a replaced tile on disk at its size is still to be fetched")
        do {
            _ = try await manager.startUpdate(
                update, into: DownloadDestination(directory: artifactURL), options: options)
            XCTFail("an update that does not fit must be refused")
        } catch DownloadError.insufficientFreeSpace(let need, _, _, _) {
            XCTAssertEqual(need, update.fetchBytes)
        }
        XCTAssertEqual(bytes("layer01/w.tile"), files["layer01/w.tile"], "nothing was touched")
        XCTAssertEqual(resolved(secondOrigin), [])
    }

    // MARK: - Before updates existed

    /// What a copy of the earlier commit met before: a transfer of the new
    /// commit's whole tree into its folder adopts every file at its published
    /// size, the changed tile among them, fetches nothing for it, and only the
    /// closing digest of every adopted file finds that it is the wrong tile.
    func testAPlainTransferAdoptsTheEarlierTileBySizeAndOnlyItsClosingDigestCatchesIt()
        async throws
    {
        let files = Self.firstFiles()
        try install(files)
        var next = files
        next["layer01/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 88)
        let secondOrigin = try origin(Self.second, next)
        let manager = makeManager(secondOrigin)
        let plan = DownloadPlan(
            model: .kimiK3, repo: secondOrigin.repo, files: try await tree(of: secondOrigin),
            index: nil,
            reconciliation: IndexReconciliation.between(
                files: try await tree(of: secondOrigin), claim: nil))

        let job = try await manager.start(
            plan, into: DownloadDestination(directory: artifactURL), options: testOptions())
        let events = await drainEvents(of: manager, job: job)
        XCTAssertNil(events.summary)
        guard case .digestMismatch(let mismatch)? = events.failure else {
            return XCTFail("expected the earlier tile's digest to fail, got \(events)")
        }
        XCTAssertEqual(mismatch.path, "layer01/w.tile")
        XCTAssertEqual(resolved(secondOrigin), [], "nothing was fetched: every size matched")
        XCTAssertEqual(bytes("layer01/w.tile"), files["layer01/w.tile"])
    }

    // MARK: - An earlier commit of the listed repository

    func testAnEarlierCommitOfTheListedRepositoryIsRetainedByTheSourceItsCopyStates() throws {
        let repository = "nanguoyu/Fixture-minirun"
        let source = "upstream/Fixture"
        let (s1, s2) = (String(repeating: "1", count: 40), String(repeating: "2", count: 40))
        func descriptor(_ revision: String) -> ModelDescriptor {
            ModelDescriptor(
                id: .qwen4_35BA3B, displayName: "Fixture", architecture: .qwen4MoE,
                layout: .qwen4Container,
                source: .huggingFaceRepo(HuggingFaceRepoRef(repoID: repository, revision: revision)),
                payloadBytes: 1, metadataBytes: 1, payloadFileCount: 1, metadataFileCount: 1,
                largestFileBytes: 1, minimumBudgetBytes: nil, runner: .decodeRunner,
                licenseName: "Apache 2.0", licenseAcknowledgementRequired: true, notes: [])
        }
        func index(_ revision: String) -> ArtifactIndexIdentity {
            ArtifactIndexIdentity(
                shape: .singleSourceUnits,
                repositories: [ArtifactSourceRepo(repoID: source, revision: revision)],
                format: "qwen4_moe_container", relationship: "byte-preserving repack",
                declaredFileCount: 1, declaredBytes: 1, topLevelKeys: [])
        }
        let earlier = RetainedPublication(
            descriptor: descriptor(Self.first), sourceRepository: source, sourceRevision: s1,
            isEarlierCommitOfListing: true)
        let listing = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [descriptor(Self.second)],
            retained: [earlier])

        XCTAssertEqual(listing.retainedPublication(for: .qwen4_35BA3B, index: index(s1)), earlier)
        XCTAssertEqual(
            listing.publication(for: .qwen4_35BA3B, index: index(s1)), descriptor(Self.first))
        XCTAssertNil(listing.retainedPublication(for: .qwen4_35BA3B, index: index(s2)))
        XCTAssertEqual(
            listing.publication(for: .qwen4_35BA3B, index: index(s2)), descriptor(Self.second))
        // A listing still at the earlier commit is the listed one.
        let unmoved = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .cached, models: [descriptor(Self.first)],
            retained: [earlier])
        XCTAssertNil(unmoved.retainedPublication(for: .qwen4_35BA3B, index: index(s1)))
        // Another repository's retained release is untouched by the change.
        XCTAssertEqual(
            ModelCatalog.bundled.retainedPublication(
                for: .deepseekV41Flash,
                index: ArtifactIndexIdentity(
                    shape: .singleSourceUnits,
                    repositories: [
                        ArtifactSourceRepo(
                            repoID: RetainedPublications.deepseekV41FlashOriginal.sourceRepository,
                            revision: RetainedPublications.deepseekV41FlashOriginal.sourceRevision)
                    ], format: nil, relationship: "byte-preserving repack",
                    declaredFileCount: 557, declaredBytes: 517_260_264_264, topLevelKeys: [])),
            RetainedPublications.deepseekV41FlashOriginal)
    }

    /// A many-file update needs room for what exists at once: the new
    /// files, and the replaced files fetched at once beside their earlier
    /// copies, not the sum of every replaced file.
    func testAnUpdateOfManyReplacedFilesNeedsRoomForTheOnesInFlight() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        var next = files
        for layer in 0..<4 {
            next["layer0\(layer)/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: UInt64(200 + layer))
        }
        next["layer04/w.tile"] = FixtureBytes.make(Self.tileBytes * 2, seed: 300)
        let secondOrigin = try origin(Self.second, next)
        let update = try await plan(from: firstOrigin, to: secondOrigin)
        XCTAssertEqual(update.replacing.count, 4)
        XCTAssertEqual(update.fetchBytes, UInt64(Self.tileBytes * 6))
        let manager = makeManager(secondOrigin)
        for (concurrent, replacedAtOnce) in [(1, 1), (2, 2), (8, 4)] {
            let check = try await manager.preflightUpdate(
                update, into: DownloadDestination(directory: artifactURL),
                options: testOptions(concurrentFiles: concurrent))
            XCTAssertEqual(
                check.requiredBytes, UInt64(Self.tileBytes * (2 + replacedAtOnce)),
                "\(concurrent) at once")
        }
        // A replaced file that grows keeps its growth.
        var grown = next
        grown["layer00/w.tile"] = FixtureBytes.make(Self.tileBytes * 3, seed: 400)
        let thirdOrigin = try origin(String(repeating: "c", count: 40), grown)
        let growing = try await plan(from: firstOrigin, to: thirdOrigin)
        let check = try await makeManager(thirdOrigin).preflightUpdate(
            growing, into: DownloadDestination(directory: artifactURL),
            options: testOptions(concurrentFiles: 1))
        XCTAssertEqual(check.requiredBytes, UInt64(Self.tileBytes * (2 + 2 + 1)))
    }

    // MARK: - The verification moves with it

    func testAfterAnUpdateTheVerifierCarriesTheKeptFilesAndReadsOnlyTheFetchedOnes() async throws {
        let files = Self.firstFiles()
        try install(files)
        let firstOrigin = try origin(Self.first, files)
        let ledger = UserDefaultsVerificationLedger(
            defaults: defaults, prefix: "ledger.\(UUID().uuidString).")
        let firstTree = try await tree(of: firstOrigin)
        let firstReport = try await verifier(firstOrigin, tree: firstTree, ledger: ledger, log: DigestLog())
            .verify(try discover(firstTree, revision: Self.first, ledger: ledger), .full)
        XCTAssertTrue(firstReport.isComplete)

        var next = files
        next["README.md"] = Self.newCard
        next["layer01/w.tile"] = FixtureBytes.make(Self.tileBytes, seed: 31)
        next.removeValue(forKey: "layer03/w.tile")
        let secondOrigin = try origin(Self.second, next)
        let record = try XCTUnwrap(ledger.carryForwardCandidate(rootPath: artifactURL.path))
        let installed = try XCTUnwrap(record.evidence).files.map(\.repoFile)
        let secondTree = try await tree(of: secondOrigin)
        let update = try PublicationUpdatePlan.between(
            model: .kimiK3, from: firstOrigin.repo, installed: installed, to: secondOrigin.repo,
            target: secondTree, sizeOnDisk: sizeOnDisk)
        XCTAssertEqual(update.fetch.map(\.path), ["README.md", "layer01/w.tile"])
        XCTAssertEqual(update.removing, ["layer03/w.tile"])

        let summary = try await runUpdate(update, with: makeManager(secondOrigin))
        XCTAssertTrue(summary.verification.isComplete)

        let log = DigestLog()
        let artifact = try discover(secondTree, revision: Self.second, ledger: ledger)
        XCTAssertEqual(artifact.verification, .unverified, "not yet verified at the new commit")
        let report = try await verifier(secondOrigin, tree: secondTree, ledger: ledger, log: log)
            .verify(artifact, .full)
        XCTAssertTrue(report.isComplete, "\(report)")
        let carried = try XCTUnwrap(report.carryForward)
        XCTAssertEqual(carried.sourceRevision, Self.first)
        XCTAssertEqual(carried.carriedForward, update.kept.count)
        XCTAssertEqual(carried.reread, update.fetch.count)
        XCTAssertEqual(carried.removedFiles, 1)
        XCTAssertEqual(log.digested, ["README.md", "layer01/w.tile"])
        let verified = try discover(secondTree, revision: Self.second, ledger: ledger)
        XCTAssertEqual(verified.verification, .fullyVerified)
    }

    // MARK: - Verifier fixture

    private final class DigestLog: @unchecked Sendable {
        private let lock = NSLock()
        private var started: [String] = []
        var digested: [String] {
            lock.lock()
            defer { lock.unlock() }
            return started.sorted()
        }
        func note(_ path: String) {
            lock.lock()
            started.append(path)
            lock.unlock()
        }
    }

    private static func catalog(_ files: [RepoFile], revision: String) -> ModelCatalogSnapshot {
        let base = ModelCatalog.bundled.descriptor(.kimiK3)!
        let payload = files.filter(\.isPayload)
        let metadata = files.filter { !$0.isPayload }
        let descriptor = ModelDescriptor(
            id: base.id, displayName: base.displayName, architecture: base.architecture,
            layout: base.layout,
            source: .huggingFaceRepo(HuggingFaceRepoRef(repoID: repoID, revision: revision)),
            payloadBytes: payload.reduce(0) { $0 + $1.sizeBytes },
            metadataBytes: metadata.reduce(0) { $0 + $1.sizeBytes },
            payloadFileCount: payload.count, metadataFileCount: metadata.count,
            largestFileBytes: files.map(\.sizeBytes).max() ?? 0,
            minimumBudgetBytes: base.minimumBudgetBytes, runner: base.runner,
            licenseName: base.licenseName,
            licenseAcknowledgementRequired: base.licenseAcknowledgementRequired,
            notes: base.notes)
        return ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [descriptor])
    }

    private func verifier(
        _ origin: FixtureOrigin, tree: [RepoFile], ledger: any ArtifactVerificationLedger,
        log: DigestLog
    ) -> ArtifactVerifier {
        ArtifactVerifier(
            tree: HuggingFaceTreeClient(transport: URLSessionTransport(), endpoint: origin.baseURL),
            catalog: Self.catalog(tree, revision: origin.repo.revision), ledger: ledger,
            checkpoints: nil,
            hooks: ArtifactVerifierHooks(
                digestStarted: { log.note($0) },
                volumeSupportsPersistentIDs: { _ in true },
                descriptorSupportsPersistentIDs: { _, _ in true }))
    }

    private func discover(
        _ tree: [RepoFile], revision: String, ledger: any ArtifactVerificationLedger
    ) throws -> DiscoveredArtifact {
        let artifacts = ArtifactLocator(
            catalog: Self.catalog(tree, revision: revision), verificationLedger: ledger
        ).scan(location).artifacts
        XCTAssertEqual(artifacts.count, 1)
        return try XCTUnwrap(artifacts.first)
    }
}

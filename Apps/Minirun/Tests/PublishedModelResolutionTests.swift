import Foundation
import MinirunKit
import MinirunRunners
import StorageCore
import XCTest

@testable import MinirunApp

/// Find Models' rows, opened the way the App opens them: the index, then one
/// row resolved into its entry.
///
/// 0.7 (2026120502) listed Qwen4's repository under the id the generic
/// source gives a repository the bundled catalogue does not carry, resolved
/// it into an unrecognised entry, and the Qwen4 binding replaced that entry
/// with its own: the row found no entry and its page read "resolved model
/// nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun was not retained". Its tests used
/// the review fixture, which never lists anything.
///
/// The recorded test replays the Hub's answers of 2026-12-05, and of
/// 2026-12-28 for DeepSeek V4.1 Flash 1214 (`UITests/RecordedHub.json`, which
/// the tap-through UI test also serves), with no network. The live test asks the Hub itself, read-only, and only
/// with `MINIRUN_LIVE_HF=1`, like the package's `LiveHuggingFaceTests`:
///
///     MINIRUN_LIVE_HF=1 xcodebuild test -project Apps/Minirun/Minirun.xcodeproj \
///         -scheme Minirun-macOS -destination 'platform=macOS' \
///         -only-testing:MinirunTests/PublishedModelResolutionTests
@MainActor
final class PublishedModelResolutionTests: XCTestCase {

    /// The publication's tree at the pinned commit, as the Hub lists it.
    private static let qwen4Files = 93
    private static let qwen4Bytes: UInt64 = 34_388_701_800

    /// Every row the recording lists, with the counts its tree gives.
    private static let recordedRows: [String: (files: Int, bytes: UInt64)] = [
        "nanguoyu/DeepSeek-V4-Flash-0731-minirun": (630, 166_900_091_236),
        "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun": (624, 517_267_338_274),
        "nanguoyu/Kimi-K3-minirun": (471, 1_559_995_798_676),
        "nanguoyu/MiniMax-H3-minirun": (896, 63_970_064_326),
        Qwen4Publication.repository: (qwen4Files, qwen4Bytes),
    ]

    func testEveryRecordedRowOpensItsEntryAndQwen4IsTheBindingsOwn() async throws {
        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let model = Self.model(over: try RecordedHubTransport(contentsOf: recording))

        let resolved = try await Self.openEveryRow(of: model)
        XCTAssertEqual(
            Set(resolved.map { $0.descriptor.source.repo?.repoID ?? "" }),
            Set(Self.recordedRows.keys))
        for entry in resolved {
            let repository = try XCTUnwrap(entry.descriptor.source.repo).repoID
            let expected = try XCTUnwrap(Self.recordedRows[repository])
            XCTAssertEqual(entry.descriptor.totalFileCount, expected.files, repository)
            XCTAssertEqual(entry.descriptor.totalBytes, expected.bytes, repository)
        }
        try Self.assertQwen4IsTheBindingsOwn(in: model)
    }

    /// The same, against huggingface.co: the repository is public, and
    /// nothing but its id and the owner's listing is sent.
    func testEveryLiveRowOpensItsEntryAndQwen4IsTheBindingsOwn() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["MINIRUN_LIVE_HF"] == "1",
            "set MINIRUN_LIVE_HF=1 to open every Find Models row against the Hub")
        let model = Self.model(over: URLSessionTransport())
        let resolved = try await Self.openEveryRow(of: model)
        XCTAssertTrue(
            resolved.contains { $0.id == .qwen4_35BA3B }, "the live index does not list Qwen4")
        try Self.assertQwen4IsTheBindingsOwn(in: model)
    }

    /// Opening the row resolves only through the binding: a row that names
    /// the repository at another commit or under another id is refused,
    /// never built into an entry.
    func testAQwen4RowThatIsNotThePinnedPublicationIsRefused() async throws {
        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let model = Self.model(over: try RecordedHubTransport(contentsOf: recording))
        let pinned = try XCTUnwrap(Qwen4Binding.reference)
        let others = [
            PublishedModelReference(
                id: .qwen4_35BA3B, displayName: pinned.displayName,
                repository: HuggingFaceRepoRef(
                    repoID: pinned.repository.repoID,
                    revision: String(repeating: "b", count: 40))),
            PublishedModelReference(
                id: .discoveredHuggingFaceRepository(pinned.repository.repoID),
                displayName: "Qwen4 35B-A3B", repository: pinned.repository),
        ]
        for other in others {
            do {
                _ = try await model.resolvePublishedModel(other)
                XCTFail("\(other.id.rawValue) at \(other.repository.revision) was resolved")
            } catch {}
        }
        XCTAssertNil(model.entry(.discoveredHuggingFaceRepository(pinned.repository.repoID)))
    }

    /// A stale catalog cache from 0.7.5-0.8.2 containing retired 1017 (or
    /// original V4.1) must never offer that retired repository for a fresh
    /// download in `publishedReferences(from:)`, and when live 1214 arrives
    /// with a different `repoID`, `publishedReferenceNeedsResolution` must
    /// trigger resolution even when a 1017 copy is mounted.
    func testCachedRetired1017IsNeverOfferedForDownloadAndTriggers1214Resolution() throws {
        let kimi = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let retired1017 = RetainedPublications.deepseekV41Flash1017.descriptor
        let retiredOriginal = RetainedPublications.deepseekV41FlashOriginal.descriptor
        let staleCache = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .cached,
            models: [kimi, retired1017, retiredOriginal])

        let refs = AppModel.publishedReferences(from: staleCache)
        XCTAssertEqual(refs.map(\.id), [.kimiK3])
        XCTAssertFalse(
            refs.contains {
                RetainedPublications.isRetained(repositoryID: $0.repository.repoID)
            })

        let listed1214 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let live1214Ref = PublishedModelReference(
            id: .deepseekV41Flash, displayName: listed1214.displayName,
            precisionTag: listed1214.precisionTag,
            repository: try XCTUnwrap(listed1214.source.repo))
        let index1017 = ArtifactIndexIdentity.parse(
            Data(
                #"{"source_repo":"\#(RetainedPublications.deepseekV41Flash1017.sourceRepository)","source_revision":"\#(RetainedPublications.deepseekV41Flash1017.sourceRevision)","units":[]}"#
                    .utf8))
        let mounted1017 = DiscoveredArtifact(
            rootPath: "/Volumes/K3NVME/DeepSeek-V4.1-Flash-1017-minirun",
            locationPath: "/Volumes/K3NVME",
            index: index1017, model: .deepseekV41Flash,
            displayName: retired1017.displayName,
            bytesOnDisk: retired1017.totalBytes, fileCount: retired1017.totalFileCount,
            expectedFileCount: retired1017.totalFileCount, expectedBytes: retired1017.totalBytes,
            verification: .fullyVerified, verifiedAt: Date(), scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/K3NVME", displayName: "K3NVME", isMounted: true,
                    storageKey: nil, artifacts: [mounted1017], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let cacheWith1017 = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .cached, models: [kimi, retired1017])

        XCTAssertTrue(
            AppModel.publishedReferenceNeedsResolution(
                live1214Ref, snapshot: cacheWith1017, report: report),
            "live 1214 differs by repoID from cached 1017 and must resolve")
    }

    /// Launching with a stale cache containing retired 1017 immediately filters
    /// 1017 out of Available and triggers a live refresh so 1214 appears.
    func testLiveLaunchWithStaleRetired1017CacheRefreshesTo1214() async throws {
        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let transport = try RecordedHubTransport(contentsOf: recording)
        let kimi = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let staleCache = SeededCatalogCache(
            snapshot: ModelCatalogSnapshot(
                generatedAt: .distantPast, origin: .cached,
                models: [kimi, RetainedPublications.deepseekV41Flash1017.descriptor]))
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!

        let model = AppModel.live(
            userDefaults: defaults,
            catalogCache: staleCache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { StorageManager(bookmarkLedger: InMemoryBookmarkLedger()) },
            startDiscovery: false,
            hubTransport: transport)

        XCTAssertFalse(
            model.publishedModelsForPresentation.contains {
                RetainedPublications.isRetained(repositoryID: $0.repository.repoID)
            }, "retired 1017 must never appear in Available from a stale cache")

        let deadline = Date().addingTimeInterval(5)
        while !model.publishedModelsForPresentation.contains(where: {
            $0.repository.repoID.caseInsensitiveCompare("nanguoyu/DeepSeek-V4.1-Flash-1214-minirun")
                == .orderedSame
        }), Date() < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertTrue(
            model.publishedModelsForPresentation.contains {
                $0.repository.repoID.caseInsensitiveCompare(
                    "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun") == .orderedSame
            })
        XCTAssertFalse(
            model.publishedModelsForPresentation.contains {
                RetainedPublications.isRetained(repositoryID: $0.repository.repoID)
            })
    }

    /// P2-1: Upgrading from a `0.8.7` catalog cache holding DeepSeek V4 Flash at
    /// `37bfd0311d68` must evict the stale earlier commit and adopt bundled
    /// `44467e2442de` immediately, even when offline.
    func testUpgradeFrom087StaleCacheEvictsEarlierV4FlashCommitEvenOffline() throws {
        let kimi = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let staleV4 = RetainedPublications.deepseekV4FlashEarlier.descriptor
        let cache = SeededCatalogCache(
            snapshot: ModelCatalogSnapshot(
                generatedAt: .distantPast, origin: .cached,
                models: [kimi, staleV4]))
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!

        let offline = ScriptedCancellationHubTransport(
            listEntries: [], treeError: URLError(.notConnectedToInternet))
        let model = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { StorageManager(bookmarkLedger: InMemoryBookmarkLedger()) },
            startDiscovery: false,
            hubTransport: offline)

        let bundledV4 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV4Flash))
        XCTAssertEqual(
            model.snapshot.descriptor(.deepseekV4Flash)?.source.repo?.revision,
            bundledV4.source.repo?.revision,
            "stale 0.8.7 DeepSeek V4 Flash commit must be evicted in favor of bundled 44467e2442de even offline")
        XCTAssertNil(
            try cache.load()?.descriptor(.deepseekV4Flash),
            "evicted earlier-commit cache entry must be removed from persisted cache")
    }

    /// P2-1: When local divergence triggers `refreshPublishedModels()` while
    /// offline and the refresh fails, `didRequestPublishedRefreshForLocalDivergence`
    /// must NOT latch — a later discovery report once online must retry and succeed.
    func testLocalDivergenceRefreshRetriesAfterOfflineFailure() async throws {
        let bundledK3 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let repo = try XCTUnwrap(bundledK3.source.repo)
        let smallerCachedK3 = ModelDescriptor(
            id: bundledK3.id, displayName: bundledK3.displayName,
            precisionTag: bundledK3.precisionTag,
            architecture: bundledK3.architecture, layout: bundledK3.layout,
            source: bundledK3.source,
            payloadBytes: 100, metadataBytes: 10,
            payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: 100, minimumBudgetBytes: bundledK3.minimumBudgetBytes,
            runner: bundledK3.runner, licenseName: bundledK3.licenseName,
            licenseAcknowledgementRequired: bundledK3.licenseAcknowledgementRequired,
            notes: [])
        let cachedSnapshot = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .cached, models: [smallerCachedK3])

        let failLock = NSLock()
        var failListing = true
        var listAttempts = 0
        let transport = SwitchableListTransport(
            repoID: repo.repoID, revision: repo.revision,
            onList: {
                failLock.withLock {
                    listAttempts += 1
                    return failListing
                }
            })
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let divergedArtifact = DiscoveredArtifact(
            rootPath: "/Volumes/Drive/Kimi-K3-minirun",
            locationPath: "/Volumes/Drive",
            index: ArtifactIndexIdentity.parse(
                Data(
                    #"{"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3","source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569","files":372,"bytes":1559976181760}"#
                        .utf8)),
            model: .kimiK3, displayName: bundledK3.displayName,
            bytesOnDisk: 500, fileCount: 10,
            expectedFileCount: 2, expectedBytes: 110,
            verification: .unverified, verifiedAt: nil, scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Drive", displayName: "Drive", isMounted: true,
                    storageKey: nil, artifacts: [divergedArtifact], unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: cachedSnapshot,
            ledger: InMemoryVerificationLedger(),
            scanOperation: { _, _, _ in report })
        let model = AppModel(
            catalogSnapshot: cachedSnapshot,
            initialPublishedModels: AppModel.publishedReferences(from: cachedSnapshot),
            initialResolvedCatalogIDs: [.kimiK3],
            catalogService: ModelCatalog(
                live: HuggingFaceCatalogSource(transport: transport),
                bundled: ModelCatalog.bundled, cache: nil),
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .unavailable("test"),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        // First scan while offline: triggers refresh, which fails.
        installed.refresh()
        for _ in 0..<400 where failLock.withLock({ listAttempts < 1 }) || model.isRefreshingPublishedModels {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(failLock.withLock { listAttempts }, 1)
        XCTAssertNotEqual(model.publishedModelsOrigin, .live)

        // Back online: second scan retries and succeeds.
        failLock.withLock { failListing = false }
        installed.refresh()
        for _ in 0..<400 where model.publishedModelsOrigin != .live {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(failLock.withLock { listAttempts }, 2)
        XCTAssertEqual(model.publishedModelsOrigin, .live)
    }

    /// Resolving one unrelated model on a fresh install must never persist
    /// other unresolved bundled models as live-resolved cache entries or cause
    /// `resolvedEntry(for:)` to bypass the Hub for them.
    func testResolvingOneUnrelatedModelOnFreshInstallDoesNotBypassHubForOtherBundledModels()
        async throws
    {
        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let transport = try RecordedHubTransport(contentsOf: recording)
        let cache = SeededCatalogCache(snapshot: nil)
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!

        let model = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { StorageManager(bookmarkLedger: InMemoryBookmarkLedger()) },
            startDiscovery: false,
            hubTransport: transport)

        let deadline = Date().addingTimeInterval(5)
        while model.publishedModelsOrigin != .live, Date() < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(model.publishedModelsOrigin, .live)

        let kimiRow = try XCTUnwrap(
            model.publishedModelsForPresentation.first { $0.id == .kimiK3 })
        let v4Row = try XCTUnwrap(
            model.publishedModelsForPresentation.first { $0.id == .deepseekV4Flash })

        _ = try await model.resolvePublishedModel(kimiRow)

        let persisted = try XCTUnwrap(try cache.load())
        XCTAssertEqual(persisted.models.map(\.id), [.kimiK3])
        XCTAssertNil(
            persisted.descriptor(.deepseekV4Flash),
            "unresolved bundled DeepSeek V4 Flash must never be persisted into the live cache")
        XCTAssertNil(
            model.resolvedEntry(for: v4Row),
            "unresolved DeepSeek V4 Flash must not be treated as live-resolved")

        // Relaunching over that cache must still require resolving V4 Flash
        // from the Hub rather than serving a stale bundled commit, while
        // keeping unresolved bundled descriptors out of storefront presentation.
        let relaunched = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { StorageManager(bookmarkLedger: InMemoryBookmarkLedger()) },
            startDiscovery: false,
            hubTransport: transport)
        XCTAssertTrue(
            relaunched.catalogEntriesForPresentation.contains { $0.id == .kimiK3 })
        XCTAssertFalse(
            relaunched.catalogEntriesForPresentation.contains { $0.id == .deepseekV4Flash })
        XCTAssertNil(try cache.load()?.descriptor(.deepseekV4Flash))
        XCTAssertNil(relaunched.resolvedEntry(for: v4Row))
        XCTAssertEqual(
            ModelCatalogList.availableDestination(for: v4Row, in: relaunched).destination,
            .published(v4Row))
        await relaunched.refreshPublishedModels()
        let relaunchedV4Row = try XCTUnwrap(
            relaunched.publishedModelsForPresentation.first { $0.id == .deepseekV4Flash })
        XCTAssertNil(relaunched.resolvedEntry(for: relaunchedV4Row))
        let resolvedV4 = try await relaunched.resolvePublishedModel(relaunchedV4Row)
        XCTAssertEqual(
            resolvedV4.descriptor.source.repo?.revision,
            "44467e2442de88338cc2491204573902084ef4f3")
    }

    /// A1 regression: on a fresh install with a verified bundled model already
    /// on disk (`DeepSeek V4.1 Flash 1214`), resolving one unrelated row
    /// (`Kimi K3`) saves a 1-model live cache. Both in the same session and
    /// after relaunch (offline and ordinary online launch), the local bundled
    /// model must stay in `localEntriesForPresentation`, stay `.fullyVerified`,
    /// and stay runnable in chat — while unresolved `DeepSeek V4 Flash` still
    /// has `resolvedEntry(for:) == nil` and forces Hub resolution.
    func testResolvingOneUnrelatedModelPreservesVerifiedLocalBundledModelSameSessionAndAcrossRelaunch()
        async throws
    {
        let bundledV41 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let v41Repo = try XCTUnwrap(bundledV41.source.repo)
        let release = DeepSeekV41Release.release1214

        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-a1-local-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let location = root.appendingPathComponent("Drive", isDirectory: true)
        let copyDir = location.appendingPathComponent(
            "DeepSeek-V4.1-Flash-1214-minirun", isDirectory: true)

        let configData = Data(#"{"vocab_size":261,"bos_token_id":256,"eos_token_id":257}"#.utf8)
        let tokenizerData = Data(#"{"version":"1.0","model":{"vocab":{}}}"#.utf8)
        let licenseData = Data("MIT License\n".utf8)
        let unitPayload = Data([0x11, 0x22, 0x33, 0x44])
        let payloadCount = max(1, bundledV41.totalFileCount - 4)
        let indexData = try JSONSerialization.data(
            withJSONObject: [
                "source_repo": release.sourceRepository,
                "source_revision": release.sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [
                    [
                        "unit": "global00",
                        "files": payloadCount,
                        "bytes": payloadCount * unitPayload.count,
                    ]
                ],
                "total_bytes": payloadCount * unitPayload.count,
                "configuration": [
                    "file": "config.json",
                    "bytes": configData.count,
                    "sha256": FileDigestComputer.sha256(of: configData),
                    "source_repo": release.sourceRepository,
                    "source_revision": release.sourceRevision,
                ],
                "tokenizer": [
                    "file": "tokenizer.json",
                    "bytes": tokenizerData.count,
                    "sha256": FileDigestComputer.sha256(of: tokenizerData),
                    "source_repo": release.sourceRepository,
                    "source_revision": release.sourceRevision,
                    "license": "LICENSE",
                ],
            ] as [String: Any], options: [.sortedKeys])

        var files: [String: Data] = [
            "LICENSE": licenseData,
            "config.json": configData,
            "index.json": indexData,
            "tokenizer.json": tokenizerData,
        ]
        for idx in 0..<payloadCount {
            files[String(format: "global00/tile-%04d.bin", idx)] = unitPayload
        }
        try FileManager.default.createDirectory(
            at: copyDir.appendingPathComponent("global00", isDirectory: true),
            withIntermediateDirectories: true)
        for (path, data) in files {
            try data.write(to: copyDir.appendingPathComponent(path))
        }
        let v41Tree: [RepoFile] = files.keys.sorted().map { path in
            let data = files[path]!
            let isPayload = RepoFileClassification.isPayload(path: path)
            let digest: FileDigest =
                isPayload
                ? .sha256(hex: FileDigestComputer.sha256(of: data))
                : .gitBlobSHA1(hex: FileDigestComputer.gitBlobSHA1(of: data))
            return RepoFile(
                path: path, sizeBytes: UInt64(data.count), digest: digest, isPayload: isPayload)
        }

        let storage = EarlierCopyStorage()
        _ = try storage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "drive"))
        let suite = "minirun.tests.a1.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        // Pre-verify the local V4.1 1214 copy into the shared UserDefaults ledger
        // at the exact bundled repository & revision with matching fixture totals.
        let verifyDescriptor = ModelDescriptor(
            id: .deepseekV41Flash, displayName: bundledV41.displayName,
            precisionTag: bundledV41.precisionTag, architecture: bundledV41.architecture,
            layout: bundledV41.layout, source: .huggingFaceRepo(v41Repo),
            payloadBytes: UInt64(payloadCount * unitPayload.count),
            metadataBytes: UInt64(
                licenseData.count + configData.count + indexData.count + tokenizerData.count),
            payloadFileCount: payloadCount, metadataFileCount: 4,
            largestFileBytes: UInt64(unitPayload.count),
            minimumBudgetBytes: bundledV41.minimumBudgetBytes, runner: bundledV41.runner,
            licenseName: bundledV41.licenseName,
            licenseAcknowledgementRequired: bundledV41.licenseAcknowledgementRequired,
            notes: bundledV41.notes)
        let verifyTransport = V4UpgradeHubTransport(
            listEntries: [(v41Repo.repoID, v41Repo.revision)],
            trees: [(v41Repo, v41Tree)])
        let preInstalled = InstalledModels(
            storage: storage,
            catalog: ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: [verifyDescriptor]),
            ledger: UserDefaultsVerificationLedger(defaults: defaults),
            treeTransport: verifyTransport)
        let preScan = preInstalled.scanCount
        preInstalled.refresh()
        for _ in 0..<200 where preInstalled.isScanning || preInstalled.scanCount == preScan {
            try await Task.sleep(for: .milliseconds(10))
        }
        let preRow = try XCTUnwrap(preInstalled.preferredArtifact(for: .deepseekV41Flash))
        await preInstalled.verify(preRow, .full)
        XCTAssertEqual(
            preInstalled.preferredArtifact(for: .deepseekV41Flash)?.verification, .fullyVerified)

        // Launch #1: fresh install (nil cache) with verified V4.1 1214 on disk.
        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let recordedTransport = try RecordedHubTransport(contentsOf: recording)
        let cache = SeededCatalogCache(snapshot: nil)

        let launch1 = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { storage },
            startDiscovery: true,
            hubTransport: recordedTransport)
        let deadline1 = Date().addingTimeInterval(5)
        while (launch1.publishedModelsOrigin != .live
            || launch1.installed.isScanning
            || launch1.installed.preferredArtifact(for: .deepseekV41Flash) == nil),
            Date() < deadline1
        {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(launch1.publishedModelsOrigin, .live)
        XCTAssertEqual(
            launch1.installed.preferredArtifact(for: .deepseekV41Flash)?.verification,
            .fullyVerified)

        let kimiRow = try XCTUnwrap(
            launch1.publishedModelsForPresentation.first { $0.id == .kimiK3 })
        let v4Row = try XCTUnwrap(
            launch1.publishedModelsForPresentation.first { $0.id == .deepseekV4Flash })

        // User inspects ONE unrelated Available row (Kimi K3).
        _ = try await launch1.resolvePublishedModel(kimiRow)
        let afterResolveScan = launch1.installed.scanCount
        launch1.installed.refresh()
        for _ in 0..<200
        where launch1.installed.isScanning || launch1.installed.scanCount == afterResolveScan {
            try await Task.sleep(for: .milliseconds(10))
        }

        // Cache holds ONLY Kimi K3; unresolved V4 Flash still requires Hub resolution.
        XCTAssertEqual(try XCTUnwrap(try cache.load()).models.map(\.id), [.kimiK3])
        XCTAssertNil(launch1.resolvedEntry(for: v4Row))
        XCTAssertEqual(
            ModelCatalogList.availableDestination(for: v4Row, in: launch1).destination,
            .published(v4Row))

        // Same-session local V4.1 1214 MUST stay recognized, verified, listed, and runnable.
        XCTAssertNotNil(launch1.entry(.deepseekV41Flash))
        XCTAssertTrue(
            launch1.localEntriesForPresentation.contains { $0.id == .deepseekV41Flash },
            "local V4.1 must remain in On This Mac after resolving unrelated Kimi K3")
        XCTAssertEqual(
            launch1.installed.preferredArtifact(for: .deepseekV41Flash)?.verification,
            .fullyVerified)
        #if arch(arm64)
            XCTAssertEqual(launch1.modelAvailability(for: .deepseekV41Flash), .available)
        #else
            XCTAssertNotEqual(
                launch1.modelAvailability(for: .deepseekV41Flash), .missingFromCatalog)
        #endif

        // Launch #2 (OFFLINE): cache has only [kimiK3], transport fails.
        let offlineTransport = V4UpgradeHubTransport(listEntries: [], trees: [])
        offlineTransport.isOffline = true
        let offlineLaunch = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { storage },
            startDiscovery: true,
            hubTransport: offlineTransport)
        let deadline2 = Date().addingTimeInterval(5)
        while (offlineLaunch.installed.isScanning
            || offlineLaunch.installed.preferredArtifact(for: .deepseekV41Flash) == nil),
            Date() < deadline2
        {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertNotNil(offlineLaunch.entry(.deepseekV41Flash))
        XCTAssertTrue(
            offlineLaunch.localEntriesForPresentation.contains { $0.id == .deepseekV41Flash },
            "local V4.1 must remain in On This Mac after offline relaunch")
        XCTAssertEqual(
            offlineLaunch.installed.preferredArtifact(for: .deepseekV41Flash)?.verification,
            .fullyVerified)
        #if arch(arm64)
            XCTAssertEqual(offlineLaunch.modelAvailability(for: .deepseekV41Flash), .available)
        #else
            XCTAssertNotEqual(
                offlineLaunch.modelAvailability(for: .deepseekV41Flash), .missingFromCatalog)
        #endif
        XCTAssertNil(offlineLaunch.resolvedEntry(for: v4Row))
        XCTAssertTrue(
            offlineLaunch.catalogEntriesForPresentation.contains { $0.id == .kimiK3 })
        XCTAssertFalse(
            offlineLaunch.catalogEntriesForPresentation.contains { $0.id == .deepseekV4Flash })
        XCTAssertFalse(
            offlineLaunch.catalogEntriesForPresentation.contains { $0.id == .deepseekV41Flash })

        // Launch #2 (ordinary ONLINE chat launch, then opening Models):
        // Local V4.1 stays runnable; opening Models refreshes publishedModels
        // and unresolved V4 Flash still routes through Hub resolution.
        let onlineLaunch = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { storage },
            startDiscovery: true,
            hubTransport: recordedTransport)
        let deadline3 = Date().addingTimeInterval(5)
        while (onlineLaunch.installed.isScanning
            || onlineLaunch.installed.preferredArtifact(for: .deepseekV41Flash) == nil),
            Date() < deadline3
        {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(
            onlineLaunch.installed.preferredArtifact(for: .deepseekV41Flash)?.verification,
            .fullyVerified)
        #if arch(arm64)
            XCTAssertEqual(onlineLaunch.modelAvailability(for: .deepseekV41Flash), .available)
        #endif
        await onlineLaunch.refreshPublishedModelsIfNeeded()
        XCTAssertEqual(onlineLaunch.publishedModelsOrigin, .live)
        let onlineV4Row = try XCTUnwrap(
            onlineLaunch.publishedModelsForPresentation.first { $0.id == .deepseekV4Flash })
        XCTAssertNil(onlineLaunch.resolvedEntry(for: onlineV4Row))
        XCTAssertEqual(
            ModelCatalogList.availableDestination(for: onlineV4Row, in: onlineLaunch).destination,
            .published(onlineV4Row))
    }

    /// A2 regression: `URLSessionTransport` throws `HTTPTransportError.cancelled`
    /// (and `URLError(.cancelled)` can also surface) when an in-flight Swift Task
    /// is cancelled. Neither `InstalledModels.checkForUpdate` nor
    /// `AppModel.checkForUpdate(of:)` may treat request cancellation as
    /// `.checkFailed` or falsely `.current`.
    func testHTTPTransportCancelledDuringCheckForUpdateDoesNotMarkCheckFailed() async throws {
        let earlierRevision = "37bfd0311d681018c5bb74a24625c0522c1f0883"
        let targetRevision = "44467e2442de88338cc2491204573902084ef4f3"
        let repoID = "nanguoyu/DeepSeek-V4-Flash-0731-minirun"
        let earlierRef = HuggingFaceRepoRef(repoID: repoID, revision: earlierRevision)
        let targetRef = HuggingFaceRepoRef(repoID: repoID, revision: targetRevision)
        let sourceRepo = DeepSeekV4ProductArtifact.sourceRepository
        let sourceRevision = "7872f01b1d1fe23eabc4c98b48bffcef5a386062"

        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-a2-update-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let location = root.appendingPathComponent("Drive", isDirectory: true)
        let copyDir = location.appendingPathComponent(
            "DeepSeek-V4-Flash-0731-minirun", isDirectory: true)

        let payloadData = Data(repeating: 0x33, count: 1024)
        let oldIndexData = try JSONSerialization.data(
            withJSONObject: [
                "source_repo": sourceRepo,
                "source_revision": sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [["unit": "global00", "files": 1, "bytes": payloadData.count]],
                "total_bytes": payloadData.count,
            ] as [String: Any], options: [.sortedKeys])
        let files: [String: Data] = [
            "global00/payload.bin": payloadData,
            "index.json": oldIndexData,
        ]
        for (path, data) in files {
            let url = copyDir.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        let earlierTree: [RepoFile] = files.keys.sorted().map { path in
            let data = files[path]!
            let isPayload = RepoFileClassification.isPayload(path: path)
            let digest: FileDigest =
                isPayload
                ? .sha256(hex: FileDigestComputer.sha256(of: data))
                : .gitBlobSHA1(hex: FileDigestComputer.gitBlobSHA1(of: data))
            return RepoFile(
                path: path, sizeBytes: UInt64(data.count), digest: digest, isPayload: isPayload)
        }

        let storage = EarlierCopyStorage()
        _ = try storage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "drive"))
        let suite = "minirun.tests.a2.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let ledger = UserDefaultsVerificationLedger(defaults: defaults)

        let bundledV4 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV4Flash))
        let earlierDescriptor = ModelDescriptor(
            id: .deepseekV4Flash, displayName: bundledV4.displayName,
            precisionTag: bundledV4.precisionTag, architecture: bundledV4.architecture,
            layout: bundledV4.layout, source: .huggingFaceRepo(earlierRef),
            payloadBytes: UInt64(payloadData.count), metadataBytes: UInt64(oldIndexData.count),
            payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: UInt64(payloadData.count),
            minimumBudgetBytes: bundledV4.minimumBudgetBytes, runner: bundledV4.runner,
            licenseName: bundledV4.licenseName,
            licenseAcknowledgementRequired: bundledV4.licenseAcknowledgementRequired,
            notes: bundledV4.notes)
        let targetDescriptor = ModelDescriptor(
            id: .deepseekV4Flash, displayName: bundledV4.displayName,
            precisionTag: bundledV4.precisionTag, architecture: bundledV4.architecture,
            layout: bundledV4.layout, source: .huggingFaceRepo(targetRef),
            payloadBytes: UInt64(payloadData.count), metadataBytes: UInt64(oldIndexData.count),
            payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: UInt64(payloadData.count),
            minimumBudgetBytes: bundledV4.minimumBudgetBytes, runner: bundledV4.runner,
            licenseName: bundledV4.licenseName,
            licenseAcknowledgementRequired: bundledV4.licenseAcknowledgementRequired,
            notes: bundledV4.notes)

        let verifyHub = V4UpgradeHubTransport(
            listEntries: [(repoID, earlierRevision)],
            trees: [(earlierRef, earlierTree)])
        let preSnapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [earlierDescriptor])
        let preInstalled = InstalledModels(
            storage: storage, catalog: preSnapshot, ledger: ledger, treeTransport: verifyHub)
        let preScan = preInstalled.scanCount
        preInstalled.refresh()
        for _ in 0..<200 where preInstalled.isScanning || preInstalled.scanCount == preScan {
            try await Task.sleep(for: .milliseconds(10))
        }
        let preCopy = try XCTUnwrap(preInstalled.preferredArtifact(for: .deepseekV4Flash))
        await preInstalled.verify(preCopy, .full)

        // Part 1: InstalledModels.checkForUpdate receiving HTTPTransportError.cancelled
        // and URLError(.cancelled) must NOT set .checkFailed.
        for error in [HTTPTransportError.cancelled as Error, URLError(.cancelled) as Error] {
            let cancellingTransport = ScriptedCancellationHubTransport(
                listEntries: [(repoID, targetRevision)],
                treeError: error)
            let targetSnapshot = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .live, models: [targetDescriptor])
            let installed = InstalledModels(
                storage: storage, catalog: targetSnapshot, ledger: ledger,
                treeTransport: cancellingTransport)
            let scan = installed.scanCount
            installed.refresh()
            for _ in 0..<200 where installed.isScanning || installed.scanCount == scan {
                try await Task.sleep(for: .milliseconds(10))
            }
            let copy = try XCTUnwrap(installed.preferredArtifact(for: .deepseekV4Flash))
            await installed.checkForUpdate(copy)
            XCTAssertNil(
                installed.updates[copy.rootPath],
                "request cancellation (\(error)) must not set .checkFailed")
        }

        // Part 2: AppModel.checkForUpdate(of:) receiving HTTPTransportError.cancelled
        // during resolveNewerListedRevisionIfNeeded must neither set .checkFailed
        // nor falsely mark the 37bfd copy .current.
        let appCancellingTransport = ScriptedCancellationHubTransport(
            listEntries: [(repoID, targetRevision)],
            treeError: HTTPTransportError.cancelled)
        let cache087 = SeededCatalogCache(snapshot: preSnapshot)
        let appModel = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache087,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { storage },
            startDiscovery: true,
            hubTransport: appCancellingTransport)
        let deadline = Date().addingTimeInterval(5)
        while (appModel.installed.isScanning
            || appModel.installed.preferredArtifact(for: .deepseekV4Flash) == nil),
            Date() < deadline
        {
            try await Task.sleep(for: .milliseconds(20))
        }
        let appCopy = try XCTUnwrap(appModel.installed.preferredArtifact(for: .deepseekV4Flash))
        await appModel.checkForUpdate(of: appCopy)
        XCTAssertNil(
            appModel.updateState(of: appCopy),
            "HTTPTransportError.cancelled during resolveNewerListedRevisionIfNeeded must leave updateState nil")
    }

    /// A2 regression: `HTTPTransportError.cancelled` during
    /// `AppModel.resolvePublishedModel` must rethrow `CancellationError`, must
    /// not record `CatalogError.malformedResponse("cancelled")` into
    /// `publishedResolutionFailures`, and must allow a coalesced uncancelled
    /// caller to retry and succeed.
    func testHTTPTransportCancelledDuringResolvePublishedModelDoesNotPoisonCoalescedCaller()
        async throws
    {
        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let baseTransport = try RecordedHubTransport(contentsOf: recording)
        let gatedTransport = FirstTreeCancelsTransport(
            base: baseTransport, matchingPathSubstring: "DeepSeek-V4-Flash")
        let cache = SeededCatalogCache(snapshot: nil)
        let defaults = UserDefaults(suiteName: "minirun.tests.a2coalesce.\(UUID().uuidString)")!

        let model = AppModel.live(
            userDefaults: defaults,
            catalogCache: cache,
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .preview(entries: []) },
            storageFactory: { StorageManager(bookmarkLedger: InMemoryBookmarkLedger()) },
            startDiscovery: false,
            hubTransport: gatedTransport)
        let deadline = Date().addingTimeInterval(5)
        while model.publishedModelsOrigin != .live, Date() < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        let v4Row = try XCTUnwrap(
            model.publishedModelsForPresentation.first { $0.id == .deepseekV4Flash })

        // Start Caller A (will block in transport, then throw HTTPTransportError.cancelled).
        let callerA = Task { @MainActor in
            try await model.resolvePublishedModel(v4Row)
        }
        // Wait until Caller A is inside the tree transport, then start coalesced Caller B.
        let gateDeadline = Date().addingTimeInterval(5)
        while !gatedTransport.hasEnteredFirstTreeRequest, Date() < gateDeadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(gatedTransport.hasEnteredFirstTreeRequest)

        let callerB = Task { @MainActor in
            try await model.resolvePublishedModel(v4Row)
        }
        // Give Caller B a moment to enter the coalescing wait loop, then release
        // Caller A with HTTPTransportError.cancelled.
        try await Task.sleep(for: .milliseconds(40))
        gatedTransport.releaseFirstTreeWithCancellation()

        do {
            _ = try await callerA.value
            XCTFail("expected Caller A to fail with CancellationError")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("expected CancellationError for Caller A, got \(error)")
        }

        // Caller B was NOT cancelled and must NOT be poisoned by Caller A's cancellation.
        let resolvedB = try await callerB.value
        XCTAssertEqual(resolvedB.id, .deepseekV4Flash)
        XCTAssertEqual(
            resolvedB.descriptor.source.repo?.revision,
            "44467e2442de88338cc2491204573902084ef4f3")
        XCTAssertNotNil(model.resolvedEntry(for: v4Row))
    }

    /// Upgrading from a 0.8.7 persisted catalog cache that still pinned
    /// DeepSeek V4 Flash at `37bfd0311d68` while a verified `37bfd0311d68`
    /// copy sits on disk must NOT deadlock in `.readyCannotChat` / `.current`.
    /// Checking for updates resolves `44467e2442de`, offers the 4-file
    /// incremental update, carries forward unchanged payload files, and
    /// unlocks chat.
    func testUpgradingVerified37bfd0311d68CopyFrom087CacheOffersIncrementalUpdateAndUnlocksChat()
        async throws
    {
        let earlierRevision = "37bfd0311d681018c5bb74a24625c0522c1f0883"
        let targetRevision = "44467e2442de88338cc2491204573902084ef4f3"
        let repoID = "nanguoyu/DeepSeek-V4-Flash-0731-minirun"
        let sourceRepo = DeepSeekV4ProductArtifact.sourceRepository
        let sourceRevision = "7872f01b1d1fe23eabc4c98b48bffcef5a386062"
        let earlierRef = HuggingFaceRepoRef(repoID: repoID, revision: earlierRevision)
        let targetRef = HuggingFaceRepoRef(repoID: repoID, revision: targetRevision)

        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-v4-upgrade-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let location = root.appendingPathComponent("Drive", isDirectory: true)
        let copyDir = location.appendingPathComponent(
            "DeepSeek-V4-Flash-0731-minirun", isDirectory: true)

        let payloadData = Data(repeating: 0x5A, count: 4096)
        let licenseData = Data("MIT License\n".utf8)
        let oldReadmeData = Data("# Old README\n".utf8)
        let newReadmeData = Data("# Updated README with tokenizer\n".utf8)
        let configData = Data(#"{"vocab_size":261,"bos_token_id":256,"eos_token_id":257}"#.utf8)
        let tokenizerData = Data(#"{"version":"1.0","model":{"vocab":{}}}"#.utf8)

        let oldIndexData = try JSONSerialization.data(
            withJSONObject: [
                "source_repo": sourceRepo,
                "source_revision": sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [["unit": "global00", "files": 1, "bytes": payloadData.count]],
                "total_bytes": payloadData.count,
            ] as [String: Any], options: [.sortedKeys])
        let newIndexData = try JSONSerialization.data(
            withJSONObject: [
                "source_repo": sourceRepo,
                "source_revision": sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [["unit": "global00", "files": 1, "bytes": payloadData.count]],
                "total_bytes": payloadData.count,
                "configuration": [
                    "file": "config.json",
                    "bytes": configData.count,
                    "sha256": FileDigestComputer.sha256(of: configData),
                    "source_repo": sourceRepo,
                    "source_revision": sourceRevision,
                ],
                "tokenizer": [
                    "file": "tokenizer.json",
                    "bytes": tokenizerData.count,
                    "sha256": FileDigestComputer.sha256(of: tokenizerData),
                    "source_repo": sourceRepo,
                    "source_revision": sourceRevision,
                    "license": "LICENSE",
                ],
            ] as [String: Any], options: [.sortedKeys])

        let earlierFiles: [String: Data] = [
            "global00/payload.bin": payloadData,
            "LICENSE": licenseData,
            "README.md": oldReadmeData,
            "index.json": oldIndexData,
        ]
        let targetFiles: [String: Data] = [
            "global00/payload.bin": payloadData,
            "LICENSE": licenseData,
            "README.md": newReadmeData,
            "index.json": newIndexData,
            "config.json": configData,
            "tokenizer.json": tokenizerData,
        ]

        func makeTree(_ files: [String: Data]) -> [RepoFile] {
            files.keys.sorted().map { path in
                let data = files[path]!
                let isPayload = RepoFileClassification.isPayload(path: path)
                let digest: FileDigest =
                    isPayload
                    ? .sha256(hex: FileDigestComputer.sha256(of: data))
                    : .gitBlobSHA1(hex: FileDigestComputer.gitBlobSHA1(of: data))
                return RepoFile(
                    path: path, sizeBytes: UInt64(data.count), digest: digest, isPayload: isPayload)
            }
        }
        let earlierTree = makeTree(earlierFiles)
        let targetTree = makeTree(targetFiles)

        for (path, data) in earlierFiles {
            let fileURL = copyDir.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: fileURL)
        }

        let storage = EarlierCopyStorage()
        _ = try storage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "drive"))
        let suite = "minirun.tests.v4upgrade.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let ledger = UserDefaultsVerificationLedger(defaults: defaults)

        let bundledV4 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV4Flash))
        let earlierDescriptor = ModelDescriptor(
            id: .deepseekV4Flash, displayName: bundledV4.displayName,
            precisionTag: bundledV4.precisionTag, architecture: bundledV4.architecture,
            layout: bundledV4.layout, source: .huggingFaceRepo(earlierRef),
            payloadBytes: UInt64(payloadData.count),
            metadataBytes: UInt64(licenseData.count + oldReadmeData.count + oldIndexData.count),
            payloadFileCount: 1, metadataFileCount: 3,
            largestFileBytes: UInt64(payloadData.count),
            minimumBudgetBytes: bundledV4.minimumBudgetBytes, runner: bundledV4.runner,
            licenseName: bundledV4.licenseName,
            licenseAcknowledgementRequired: bundledV4.licenseAcknowledgementRequired,
            notes: bundledV4.notes)

        let hub = V4UpgradeHubTransport(
            listEntries: [(repoID, targetRevision)],
            trees: [(earlierRef, earlierTree), (targetRef, targetTree)])

        // Step 1: Under 0.8.7, the user verified the 37bfd0311d68 copy on disk.
        let snapshot087 = ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 1_786_000_000), origin: .live,
            models: ModelCatalog.bundled.models.filter { $0.id != .deepseekV4Flash }
                + [earlierDescriptor])
        let v087Installed = InstalledModels(
            storage: storage, catalog: snapshot087, ledger: ledger, treeTransport: hub)
        let beforeScan = v087Installed.scanCount
        v087Installed.refresh()
        for _ in 0..<200 where v087Installed.isScanning || v087Installed.scanCount == beforeScan {
            try await Task.sleep(for: .milliseconds(10))
        }
        let initialRow = try XCTUnwrap(v087Installed.preferredArtifact(for: .deepseekV4Flash))
        await v087Installed.verify(initialRow, .full)
        let verifiedBefore = v087Installed.scanCount
        v087Installed.refresh()
        for _ in 0..<200 where v087Installed.isScanning || v087Installed.scanCount == verifiedBefore {
            try await Task.sleep(for: .milliseconds(10))
        }
        let verified087Row = try XCTUnwrap(v087Installed.preferredArtifact(for: .deepseekV4Flash))
        XCTAssertEqual(verified087Row.verification, .fullyVerified)
        XCTAssertFalse(DeepSeekV4ProductArtifact.accepts(verified087Row.index))

        // Step 2: Persist the 0.8.7 catalog cache (still pinning 37bfd0311d68).
        let syntheticEarlier = RetainedPublication(
            descriptor: earlierDescriptor,
            sourceRepository: sourceRepo,
            sourceRevision: sourceRevision,
            isEarlierCommitOfListing: true,
            lacksChatMetadata: true)
        let cachedWithRetained = ModelCatalogSnapshot(
            generatedAt: snapshot087.generatedAt, origin: .cached,
            models: snapshot087.models,
            retained: [syntheticEarlier])
        let cache = SeededCatalogCache(snapshot: cachedWithRetained)
        let installed = InstalledModels(
            storage: storage, catalog: cachedWithRetained, ledger: ledger, treeTransport: hub)
        let scan0 = installed.scanCount
        installed.refresh()
        for _ in 0..<200 where installed.isScanning || installed.scanCount == scan0 {
            try await Task.sleep(for: .milliseconds(10))
        }
        let store = InMemoryDownloadStateStore()
        let updateManager = ScriptedUpdateManager(store: store, served: targetFiles)
        let model = AppModel(
            catalogSnapshot: cachedWithRetained,
            catalogService: ModelCatalog(
                live: HuggingFaceCatalogSource(transport: hub),
                bundled: cachedWithRetained,
                cache: cache),
            catalogCache: cache,
            allowsLiveCatalogRefresh: true,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: defaults,
            persistsDefaults: false,
            storage: storage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: updateManager, stateStore: store, restoresPersistedJobs: false,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false,
            startDiscovery: false)

        let row = try XCTUnwrap(model.installed.preferredArtifact(for: .deepseekV4Flash))
        XCTAssertEqual(row.verification, .fullyVerified)
        #if arch(arm64)
            XCTAssertEqual(model.modelAvailability(for: .deepseekV4Flash), .runtimeFilesUnavailable)
        #endif

        // Step 3: Offline checkForUpdate must surface `.checkFailed` (Try Again),
        // never falsely claim `.current` while stuck at 37bfd0311d68.
        hub.isOffline = true
        await model.checkForUpdate(of: row)
        XCTAssertEqual(model.updateState(of: row), .checkFailed)
        #if arch(arm64)
            XCTAssertEqual(
                ModelPagePresentation.state(of: .deepseekV4Flash, in: model),
                .updateCheckFailed(canChat: false))
        #endif

        // Step 4: Back online, checkForUpdate resolves 44467e2442de and offers
        // the 4-file incremental update.
        hub.isOffline = false
        await model.checkForUpdate(of: row)
        let expectedDeltaBytes = UInt64(
            configData.count + tokenizerData.count + newIndexData.count + newReadmeData.count)
        XCTAssertEqual(
            model.entry(.deepseekV4Flash)?.descriptor.source.repo?.revision, targetRevision)
        XCTAssertEqual(
            model.updateState(of: row), .available(bytes: expectedDeltaBytes, files: 4))
        #if arch(arm64)
            XCTAssertEqual(
                ModelPagePresentation.state(of: .deepseekV4Flash, in: model),
                .updateAvailable(bytes: expectedDeltaBytes))
            XCTAssertEqual(
                ModelPagePresentation.primary(
                    for: ModelPagePresentation.state(of: .deepseekV4Flash, in: model)),
                .update(bytes: expectedDeltaBytes))
        #endif

        // Step 5: Running the incremental update downloads ONLY the 4 changed
        // files, preserves payload.bin & LICENSE untouched, carries forward
        // verification, and unlocks New Chat.
        await model.update(installedModel: row)
        XCTAssertEqual(
            updateManager.writtenPaths,
            ["README.md", "config.json", "index.json", "tokenizer.json"])
        let updated = try XCTUnwrap(model.installed.preferredArtifact(for: .deepseekV4Flash))
        XCTAssertEqual(model.updateState(of: updated), .current)
        XCTAssertEqual(updated.verification, .fullyVerified)
        XCTAssertEqual(
            ledger.carryForwardCandidate(rootPath: updated.rootPath)?.evidence?.repository,
            targetRef)
        XCTAssertTrue(DeepSeekV4ProductArtifact.accepts(updated.index))
        #if arch(arm64)
            XCTAssertEqual(model.modelAvailability(for: .deepseekV4Flash), .available)
            XCTAssertEqual(ModelPagePresentation.state(of: .deepseekV4Flash, in: model), .ready)
            XCTAssertEqual(
                ModelPagePresentation.primary(for: .ready), .newChat(isEnabled: true))
        #endif
    }

    /// Against the verbatim recorded trees of `37bfd0311d68` (628 files) and
    /// `44467e2442de` (630 files), `PublicationUpdatePlan` fetches only the 4
    /// changed/added metadata files (6,378,065 B / "6.4 MB") and keeps all 577
    /// payload files (166,893,192,184 B) untouched.
    func testRealDeepSeekV4Flash37bfdTo4446PlanFetchesOnly4FilesAndKeeps577PayloadFiles()
        async throws
    {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let fixtureDir = repoRoot.appendingPathComponent(
            "Tests/MinirunKitTests/Fixtures/hf/DeepSeek-V4-Flash-0731-minirun",
            isDirectory: true)
        let treePages = try FileManager.default.contentsOfDirectory(
            at: fixtureDir, includingPropertiesForKeys: nil
        )
        .filter { $0.lastPathComponent.hasPrefix("tree-page-") }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let installedTree = try treePages.flatMap {
            try HuggingFaceTreeClient.decodePage(try Data(contentsOf: $0))
        }
        XCTAssertEqual(installedTree.count, 628)

        let recording = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("UITests/RecordedHub.json")
        let transport = try RecordedHubTransport(contentsOf: recording)
        let targetRef = HuggingFaceRepoRef(
            repoID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
            revision: "44467e2442de88338cc2491204573902084ef4f3")
        let targetTree = try await HuggingFaceTreeClient(transport: transport).files(in: targetRef)
        XCTAssertEqual(targetTree.count, 630)

        let sizesByPath = Dictionary(
            uniqueKeysWithValues: installedTree.map { ($0.path, $0.sizeBytes) })
        let earlierRef = HuggingFaceRepoRef(
            repoID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
            revision: "37bfd0311d681018c5bb74a24625c0522c1f0883")
        let plan = try PublicationUpdatePlan.between(
            model: .deepseekV4Flash,
            from: earlierRef, installed: installedTree,
            to: targetRef, target: targetTree,
            sizeOnDisk: { sizesByPath[$0] })

        XCTAssertEqual(
            plan.fetch.map(\.path),
            ["README.md", "config.json", "index.json", "tokenizer.json"])
        XCTAssertEqual(plan.fetchBytes, 6_378_065)
        XCTAssertEqual(plan.kept.count, 626)
        XCTAssertEqual(plan.kept.filter(\.isPayload).count, 577)
        XCTAssertEqual(
            plan.kept.filter(\.isPayload).reduce(UInt64(0)) { $0 + $1.sizeBytes },
            166_893_192_184)
        XCTAssertEqual(plan.removing, [])
        XCTAssertEqual(plan.intent.leading, ["index.json"])
        XCTAssertEqual(
            ModelPagePrimaryAction.update(bytes: plan.fetchBytes).title,
            "Update, 6.38 MB")
    }

    /// `publishedReferenceNeedsResolution` triggers resolution when a local
    /// copy matches a retained earlier commit of the same repository and the
    /// live listing has moved past it (such as `37bfd0311d68` -> `44467e2442de`),
    /// while still leaving an ordinary verified local copy without an earlier-
    /// commit retention untouched.
    func testPublishedReferenceNeedsResolutionDetectsRetainedEarlierCommitMove() throws {
        let earlier = RetainedPublications.deepseekV4FlashEarlier
        let cached087 = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .cached,
            models: [earlier.descriptor])
        let live4446 = PublishedModelReference(
            id: .deepseekV4Flash,
            displayName: earlier.descriptor.displayName,
            precisionTag: earlier.descriptor.precisionTag,
            repository: HuggingFaceRepoRef(
                repoID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
                revision: "44467e2442de88338cc2491204573902084ef4f3"))
        let index37bfd = ArtifactIndexIdentity.parse(
            Data(
                #"{"source_repo":"\#(earlier.sourceRepository)","source_revision":"\#(earlier.sourceRevision)","relationship":"byte-preserving repack","units":[{"unit":"global00","files":577,"bytes":166893192184}],"total_bytes":166893192184}"#
                    .utf8))
        let copy37bfd = DiscoveredArtifact(
            rootPath: "/Volumes/Drive/DeepSeek-V4-Flash-0731-minirun",
            locationPath: "/Volumes/Drive",
            index: index37bfd, model: .deepseekV4Flash,
            displayName: earlier.descriptor.displayName,
            bytesOnDisk: earlier.descriptor.totalBytes,
            fileCount: earlier.descriptor.totalFileCount,
            expectedFileCount: earlier.descriptor.totalFileCount,
            expectedBytes: earlier.descriptor.totalBytes,
            verification: .fullyVerified, verifiedAt: Date(), scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Drive", displayName: "Drive", isMounted: true,
                    storageKey: nil, artifacts: [copy37bfd], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())

        XCTAssertTrue(
            AppModel.publishedReferenceNeedsResolution(
                live4446, snapshot: cached087, report: report))
    }

    // MARK: Helpers

    /// An App over `transport` as a launch builds one: the generic
    /// catalogue and the Qwen4 binding read the same Hub.
    private static func model(over transport: any HTTPTransport) -> AppModel {
        let bundled = ProductCatalogPolicy.applying(to: ModelCatalog.bundled)
        return AppModel(
            catalogSnapshot: bundled,
            catalogService: ModelCatalog(
                live: HuggingFaceCatalogSource(transport: transport), bundled: bundled,
                cache: nil),
            runtimes: .product, store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false, downloadServices: .preview(entries: []),
            startDiscovery: false,
            qwen4: Qwen4Binding(transport: transport))
    }

    /// Load the index and open every row, as tapping each one does.
    private static func openEveryRow(of model: AppModel) async throws -> [CatalogEntry] {
        await model.refreshPublishedModels()
        XCTAssertNil(model.catalogError)
        let rows = model.publishedModelsForPresentation
        XCTAssertFalse(rows.isEmpty, "the index listed no rows")
        var resolved: [CatalogEntry] = []
        for row in rows {
            do {
                let entry = try await model.resolvePublishedModel(row)
                XCTAssertEqual(entry.id, row.id, row.repository.repoID)
                XCTAssertNotNil(model.resolvedEntry(for: row), row.repository.repoID)
                resolved.append(entry)
            } catch {
                XCTFail("\(row.displayName) (\(row.repository.repoID)) did not open: \(error)")
            }
        }
        return resolved
    }

    /// The listing's Qwen4 row is the binding's: the entry's id and name at
    /// the pinned commit, its sizes from that commit's tree, and no
    /// unrecognised entry beside it.
    private static func assertQwen4IsTheBindingsOwn(in model: AppModel) throws {
        let rows = model.publishedModelsForPresentation.filter {
            Qwen4Publication.isQwen4Repository($0.repository.repoID)
        }
        XCTAssertEqual(rows, [Qwen4Binding.reference].compactMap { $0 })
        let entry = try XCTUnwrap(model.entry(.qwen4_35BA3B))
        let repository = try XCTUnwrap(entry.descriptor.source.repo)
        XCTAssertTrue(Qwen4Publication.isPinnedPublication(repository))
        XCTAssertEqual(repository.revision, "6426c575ca44ebeb1aa7817eb5a8039575a81d88")
        XCTAssertEqual(entry.descriptor.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(entry.descriptor.precisionTag, "4-bit (oQ4e-mtp)")
        XCTAssertEqual(entry.descriptor.compactName, "Qwen4 35B-A3B (oQ4e-mtp)")
        XCTAssertEqual(entry.descriptor.architecture, .qwen4MoE)
        XCTAssertEqual(entry.descriptor.layout, .qwen4Container)
        XCTAssertEqual(entry.descriptor.totalFileCount, qwen4Files)
        XCTAssertEqual(entry.descriptor.totalBytes, qwen4Bytes)
        XCTAssertEqual(MRFormat.publishedBytes(entry.descriptor.totalBytes), "34.4 GB")
        XCTAssertEqual(
            model.entries.filter {
                $0.descriptor.source.repo.map { Qwen4Publication.isQwen4Repository($0.repoID) }
                    ?? false
            }.map(\.id),
            [.qwen4_35BA3B])
        XCTAssertTrue(ModelRuntimeRegistry.product.registeredModelIDs.contains(.qwen4_35BA3B))
    }
}

private final class SeededCatalogCache: CatalogCache, @unchecked Sendable {
    private var snapshot: ModelCatalogSnapshot?
    private let lock = NSLock()

    init(snapshot: ModelCatalogSnapshot?) { self.snapshot = snapshot }

    func load() throws -> ModelCatalogSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        return snapshot
    }

    func save(_ snapshot: ModelCatalogSnapshot) throws {
        lock.lock()
        defer { lock.unlock() }
        self.snapshot = snapshot
    }
}

/// Scripted Hub transport serving `/api/models`, `/tree/<rev>`, and
/// `/revision/<rev>` for both LFS (`.sha256`) and git-blob (`.gitBlobSHA1`)
/// files, with a switchable offline gate.
private final class V4UpgradeHubTransport: HTTPTransport, @unchecked Sendable {
    private let listEntries: [(repoID: String, revision: String)]
    private let trees: [String: [RepoFile]]
    private let lock = NSLock()
    private var offline = false

    init(
        listEntries: [(repoID: String, revision: String)],
        trees: [(HuggingFaceRepoRef, [RepoFile])]
    ) {
        self.listEntries = listEntries
        self.trees = Dictionary(
            uniqueKeysWithValues: trees.map { ("\($0.0.repoID)@\($0.0.revision)", $0.1) })
    }

    var isOffline: Bool {
        get { lock.withLock { offline } }
        set { lock.withLock { offline = newValue } }
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if isOffline { throw URLError(.notConnectedToInternet) }
        let path = request.url.path
        if path == "/api/models" {
            let body = try JSONSerialization.data(
                withJSONObject: listEntries.map { ["id": $0.repoID, "sha": $0.revision] })
            return HTTPResponse(statusCode: 200, headers: [:], body: body)
        }
        for (key, files) in trees {
            let parts = key.split(separator: "@", maxSplits: 1).map(String.init)
            let base = "/api/models/\(parts[0])"
            if path == "\(base)/tree/\(parts[1])" {
                let body = try JSONSerialization.data(
                    withJSONObject: files.map { file -> [String: Any] in
                        switch file.digest {
                        case .sha256(let hex):
                            return [
                                "type": "file", "path": file.path, "size": file.sizeBytes,
                                "lfs": ["oid": hex, "size": file.sizeBytes] as [String: Any],
                            ]
                        case .gitBlobSHA1(let hex):
                            return [
                                "type": "file", "path": file.path, "size": file.sizeBytes,
                                "oid": hex,
                            ]
                        }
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
        throw URLError(.notConnectedToInternet)
    }
}

/// Hub transport that serves `/api/models` normally and throws a scripted
/// cancellation error on any tree/revision request.
private final class ScriptedCancellationHubTransport: HTTPTransport, @unchecked Sendable {
    private let listEntries: [(repoID: String, revision: String)]
    private let treeError: Error

    init(listEntries: [(repoID: String, revision: String)], treeError: Error) {
        self.listEntries = listEntries
        self.treeError = treeError
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if request.url.path == "/api/models" {
            let body = try JSONSerialization.data(
                withJSONObject: listEntries.map { ["id": $0.repoID, "sha": $0.revision] })
            return HTTPResponse(statusCode: 200, headers: [:], body: body)
        }
        throw treeError
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw treeError
    }
}

/// Delegates to `base`, except the very first `/tree/` request pauses until
/// released and throws `HTTPTransportError.cancelled`; all subsequent requests
/// pass through normally.
private final class FirstTreeCancelsTransport: HTTPTransport, @unchecked Sendable {
    private let base: any HTTPTransport
    private let matchingPathSubstring: String
    private let lock = NSLock()
    private var seenFirstTree = false
    private var enteredFirstTree = false
    private var releaseContinuation: CheckedContinuation<Void, Never>?
    private var alreadyReleased = false

    init(base: any HTTPTransport, matchingPathSubstring: String) {
        self.base = base
        self.matchingPathSubstring = matchingPathSubstring
    }

    var hasEnteredFirstTreeRequest: Bool {
        lock.withLock { enteredFirstTree }
    }

    func releaseFirstTreeWithCancellation() {
        let cont: CheckedContinuation<Void, Never>? = lock.withLock {
            alreadyReleased = true
            let pending = releaseContinuation
            releaseContinuation = nil
            return pending
        }
        cont?.resume()
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if request.url.path.contains(matchingPathSubstring)
            && request.url.path.contains("/tree/")
        {
            let shouldIntercept: Bool = lock.withLock {
                if !seenFirstTree {
                    seenFirstTree = true
                    enteredFirstTree = true
                    return true
                }
                return false
            }
            if shouldIntercept {
                await withCheckedContinuation { continuation in
                    let resumeNow: Bool = lock.withLock {
                        if alreadyReleased { return true }
                        releaseContinuation = continuation
                        return false
                    }
                    if resumeNow { continuation.resume() }
                }
                throw HTTPTransportError.cancelled
            }
        }
        return try await base.data(for: request)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        try await base.download(request, into: sink)
    }
}

private final class SwitchableListTransport: HTTPTransport, @unchecked Sendable {
    let repoID: String
    let revision: String
    let onList: @Sendable () -> Bool

    init(repoID: String, revision: String, onList: @escaping @Sendable () -> Bool) {
        self.repoID = repoID
        self.revision = revision
        self.onList = onList
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if request.url.path == "/api/models" {
            if onList() {
                throw URLError(.notConnectedToInternet)
            }
            let body = try JSONSerialization.data(
                withJSONObject: [["id": repoID, "sha": revision]])
            return HTTPResponse(statusCode: 200, headers: [:], body: body)
        }
        throw URLError(.notConnectedToInternet)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw URLError(.notConnectedToInternet)
    }
}

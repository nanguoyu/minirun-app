import Foundation
import iOSBench
import MinirunKit
import MinirunRunners
import Observation
import StorageCore
import XCTest

@testable import MinirunApp

/// Registering a folder, and the states around it.
///
/// These exist because of a real failure: the reviewed build had **no storage
/// location bookmark in its container at all**, so the scanner had never run,
/// every model read as not installed, and no screen said why. Three things had
/// to become true, and each has a test here — the app knows when it has nowhere
/// to look, an add says out loud how it ended, and a grant that was minted once
/// is still there after a relaunch.
@MainActor
final class StorageLocationTests: XCTestCase {

    private var root: URL!

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-location-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    /// Where a K3 transfer started at `root` actually writes. The folder the
    /// operator confirms is the parent; the repository gets a folder of its own
    /// named exactly as it is published.
    private var k3ArtifactRoot: URL {
        root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
    }

    // MARK: - The empty state

    /// The one the reviewed build got wrong. With nothing registered, "not
    /// installed" is a statement about the app, and `hasLocation` is what lets
    /// a screen say so instead.
    func testWithNothingRegisteredTheAppKnowsItHasNowhereToLook() async throws {
        let installed = makeInstalled()
        XCTAssertFalse(installed.hasLocation)
        XCTAssertNil(installed.lastAddOutcome)

        let locationChanged = expectation(
            description: "the accepted folder invalidates the storage UI")
        withObservationTracking {
            _ = installed.hasLocation
        } onChange: {
            locationChanged.fulfill()
        }
        installed.addLocation(root)
        await fulfillment(of: [locationChanged], timeout: 1)
        XCTAssertTrue(installed.hasLocation)
    }

    func testAddingAFolderScansItAtOnceAndSaysWhatItFound() async throws {
        let installed = makeInstalled()
        try makeK3Artifact()

        installed.addLocation(root)
        XCTAssertEqual(installed.lastAddOutcome, .added(path: root.path))
        try await waitForScan(installed)

        // The scan the add started is the one that made the model installed.
        // Nothing here pressed a refresh button.
        XCTAssertTrue(installed.isInstalled(.kimiK3))
        let location = try XCTUnwrap(
            installed.report.locations.first { $0.rootPath == root.path })
        XCTAssertEqual(location.artifacts.count, 1)
        XCTAssertGreaterThan(try XCTUnwrap(location.artifacts.first).bytesOnDisk, 0)
    }

    /// A dismissed picker used to be indistinguishable from a broken button.
    func testACancelledPickIsRecordedRatherThanIgnored() {
        let installed = makeInstalled()
        installed.noteAddCancelled()
        XCTAssertEqual(installed.lastAddOutcome, .cancelled)
        XCTAssertTrue(installed.lastAddOutcome?.isFailure ?? false)
        XCTAssertFalse(installed.hasLocation)
    }

    func testAFailedGrantIsNamed() {
        let installed = makeInstalled()
        installed.noteAddFailed("the sandbox refused access to '/Volumes/Nope'")
        XCTAssertEqual(
            installed.lastAddOutcome, .failed("the sandbox refused access to '/Volumes/Nope'"))
        XCTAssertEqual(installed.locationError, "the sandbox refused access to '/Volumes/Nope'")
    }

    func testReviewStoragePolicyCannotInvokeTheFolderPickerAction() {
        var calls = 0

        let performed = StorageLocationActionPolicy.perform(isReviewPreview: true) {
            calls += 1
        }

        XCTAssertFalse(performed)
        XCTAssertEqual(calls, 0)
    }

    func testDownloadDestinationTransfersOnlyLiveScopeWithoutHiddenBookmark() throws {
        let storage = DestinationAuthorizationStorage()

        let destination = try DownloadDestinationAuthorization.authorize(
            root, storage: storage)

        XCTAssertEqual(storage.calls, ["scope"])
        XCTAssertTrue(storage.rememberedKeys.isEmpty)
        XCTAssertTrue(storage.forgottenKeys.isEmpty)
        XCTAssertEqual(destination.directory, root)
        XCTAssertFalse(destination.scope.isReleased)
        XCTAssertEqual(storage.scopeCoding.starts, 1)
        XCTAssertEqual(storage.scopeCoding.stops, 0)
        destination.scope.release()
        destination.scope.release()
        XCTAssertEqual(storage.scopeCoding.stops, 1)
    }

    func testDownloadDestinationSelectionReleasesReplacementButTransfersFinalScope() throws {
        let storage = DestinationAuthorizationStorage()
        let first = try DownloadDestinationAuthorization.authorize(
            root.appendingPathComponent("first", isDirectory: true), storage: storage)
        let second = try DownloadDestinationAuthorization.authorize(
            root.appendingPathComponent("second", isDirectory: true), storage: storage)
        let selection = DownloadDestinationSelection()

        selection.replace(with: first)
        selection.replace(with: second)

        XCTAssertEqual(storage.scopeCoding.starts, 2)
        XCTAssertEqual(storage.scopeCoding.stops, 1)
        let transferred = try XCTUnwrap(selection.take())
        selection.cancel()
        XCTAssertEqual(storage.scopeCoding.stops, 1)
        XCTAssertEqual(transferred.directory.lastPathComponent, "second")

        transferred.scope.release()
        XCTAssertEqual(storage.scopeCoding.stops, 2)
    }

    func testDownloadDestinationSelectionClosesGrantWhenSheetLeaves() throws {
        let storage = DestinationAuthorizationStorage()
        let destination = try DownloadDestinationAuthorization.authorize(
            root, storage: storage)
        let selection = DownloadDestinationSelection()

        selection.replace(with: destination)
        selection.cancel()
        selection.cancel()

        XCTAssertNil(selection.destination)
        XCTAssertEqual(storage.scopeCoding.starts, 1)
        XCTAssertEqual(storage.scopeCoding.stops, 1)
    }

    func testDownloadDestinationReleasesScopeExactlyOnceWhenPlanningFailsBeforeStart() async
        throws
    {
        let storage = DestinationAuthorizationStorage()
        let destination = try DownloadDestinationAuthorization.authorize(root, storage: storage)
        let controller = DownloadController(
            entry: CatalogFixtures.kimiK3, manager: MockDownloadManager(entries: []))

        await controller.start(
            destination: destination.directory, scope: destination.scope,
            options: DownloadOptions())

        XCTAssertTrue(destination.scope.isReleased)
        XCTAssertEqual(storage.scopeCoding.starts, 1)
        XCTAssertEqual(storage.scopeCoding.stops, 1)
        XCTAssertTrue(storage.rememberedKeys.isEmpty)
        XCTAssertTrue(storage.forgottenKeys.isEmpty)
        XCTAssertNil(controller.plan)
    }

    func testDownloadCapacityPassesUnsignedExtremesToCheckedStorageDecision() {
        let storage = DestinationCapacityStorage()
        let volume = VolumeDescriptor(
            mountPath: root.path, name: "Test", filesystemType: "APFS",
            space: FreeSpace(
                optimisticBytes: Int64.max, dependableBytes: Int64.max,
                totalBytes: Int64.max, volumeName: "Test", isReadOnly: false,
                isRemovable: true),
            isInternal: false, isEjectable: true, writeRefusal: nil)

        let verdict = DownloadDestinationCapacity.verdict(
            for: volume, requiredBytes: .max, headroomBytes: .max, storage: storage)

        XCTAssertFalse(verdict.isFit)
        XCTAssertEqual(storage.capacityRequests.count, 1)
        XCTAssertEqual(storage.capacityRequests.first?.bytes, UInt64.max)
        XCTAssertEqual(storage.capacityRequests.first?.headroom, UInt64.max)
    }

    func testPersistentDownloadServicesUseApplicationSupportJobDirectoryAndRealManager() throws {
        let storage = InMemoryLocationStorage()
        let services = try AppDownloadServices.persistent(
            storage: storage, applicationSupportRoot: root)

        XCTAssertTrue(services.manager is DownloadManager)
        let store = try XCTUnwrap(services.stateStore as? FileDownloadStateStore)
        XCTAssertEqual(
            store.directory,
            root.appendingPathComponent("DownloadJobs", isDirectory: true))
        XCTAssertTrue(services.restoresPersistedJobs)
        XCTAssertNil(services.setupError)
    }

    func testOverflowedProgressIsNeitherBalancedNorShownAsComplete() {
        let progress = ProgressSnapshot(
            totalBytes: UInt64.max, verifiedBytes: UInt64.max,
            fetchedUnverifiedBytes: UInt64.max, inFlightBytes: UInt64.max,
            filesTotal: 3, filesDone: 0, currentFilePath: nil,
            currentFileBytes: 0, currentFileOffset: 0, bytesPerSecond: 0,
            estimatedTimeRemaining: nil, networkBytes: 0, wastedBytes: 0)

        XCTAssertFalse(progress.accountsForEveryByte)
        XCTAssertEqual(progress.fraction, 0)
    }

    func testFormalDownloadDetailsNeverSynthesizeAPreviewPlan() {
        let directory = root.appendingPathComponent("Conversations", isDirectory: true)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot.labelled(.live),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            seedRecordedRuns: false,
            startDiscovery: false)

        XCTAssertNil(model.download(.kimiK3)?.plan)
        XCTAssertNil(model.downloadPlanForPresentation(.kimiK3))
    }

    func testConversationStorageFailureUsesEphemeralStoreAndNamesDataLoss() {
        struct TestFailure: Error {}
        let result = ConversationPersistence.open { throw TestFailure() }

        XCTAssertFalse(result.store.isPersistent)
        XCTAssertNotNil(result.error)
        XCTAssertTrue(result.error?.contains("stay in memory") ?? false)
        XCTAssertTrue(result.store.directory.path.contains("MinirunVisualReview-"))
        XCTAssertFalse(result.store.directory.path.contains("MinirunConversations"))
        try? result.store.save(
            Conversation(
                settings: ConversationSettings(
                    model: .kimiK3,
                    memoryBudgetBytes: CatalogFixtures.k3OnRecordMinimumBudget)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: result.store.directory.path))
    }

    func testLiveFactoryMakesConversationPersistenceFailureVisibleWithoutTempFallback() {
        struct TestFailure: Error {}
        let candidate = root.appendingPathComponent("PretendApplicationSupport", isDirectory: true)
        let defaults = UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!
        let model = AppModel.live(
            userDefaults: defaults,
            conversationFactory: { throw TestFailure() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: { InMemoryLocationStorage() },
            startDiscovery: false)

        XCTAssertFalse(model.conversationStore.isPersistent)
        XCTAssertTrue(model.conversationStorageError?.contains("stay in memory") ?? false)
        XCTAssertEqual(model.conversationStorageNotice?.text, "Chats can't be saved right now.")
        XCTAssertFalse(model.conversationStore.directory.path.hasPrefix(candidate.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: candidate.path))
    }

    func testFormalLaunchRevokesTheObsoleteGlobalDownloadGrant() throws {
        let storage = InMemoryLocationStorage()
        let legacy = AppStorageMigrations.legacyGlobalDownloadDestination
        let registered = StorageKey(InstalledModels.locationKeyPrefix + "kept")
        try storage.remember(root.appendingPathComponent("Legacy"), as: legacy)
        try storage.remember(root.appendingPathComponent("Artifact"), as: registered)
        let empty = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [])

        _ = AppModel.live(
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            catalogService: ModelCatalog(
                live: SavedTransferCatalogSource(snapshot: empty),
                bundled: empty, cache: nil),
            conversationFactory: { .ephemeral() },
            downloadServicesFactory: { _ in .unavailable("test download service") },
            storageFactory: { storage },
            startDiscovery: false)

        XCTAssertNil(storage.bookmark(legacy))
        XCTAssertNotNil(storage.bookmark(registered))
        XCTAssertEqual(storage.knownLocations(), [registered])
    }

    func testStartReleasesScopeWhenAConformerRejectsBeforeTakingOwnership() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let manager = AppDownloadManagerSpy(plan: plan)
        manager.startError = DownloadError.transport(status: 503, path: "index.json", attempt: 1)
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)
        let storage = DestinationAuthorizationStorage()
        let destination = try DownloadDestinationAuthorization.authorize(root, storage: storage)

        await controller.start(
            destination: destination.directory, scope: destination.scope,
            options: DownloadOptions())

        XCTAssertTrue(destination.scope.isReleased)
        XCTAssertEqual(storage.scopeCoding.starts, 1)
        XCTAssertEqual(storage.scopeCoding.stops, 1)
        XCTAssertTrue(storage.rememberedKeys.isEmpty)
        XCTAssertTrue(storage.forgottenKeys.isEmpty)
        XCTAssertNotNil(controller.operationError)
    }

    func testStartFailureAfterManagerReleasesOwnedScopeStillStopsExactlyOnce() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let manager = AppDownloadManagerSpy(plan: plan)
        manager.startError = .destinationNotWritable(path: root.path, reason: "preflight refused")
        manager.releaseScopeBeforeStartError = true
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)
        let storage = DestinationAuthorizationStorage()
        let destination = try DownloadDestinationAuthorization.authorize(root, storage: storage)

        await controller.start(
            destination: destination.directory, scope: destination.scope,
            options: DownloadOptions())

        XCTAssertTrue(destination.scope.isReleased)
        XCTAssertEqual(storage.scopeCoding.starts, 1)
        XCTAssertEqual(storage.scopeCoding.stops, 1)
        XCTAssertTrue(storage.rememberedKeys.isEmpty)
        XCTAssertTrue(storage.forgottenKeys.isEmpty)
        XCTAssertNotNil(controller.operationError)
    }

    func testRestoreCoalescesConcurrentCallersAndNeverAutoResumes() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(plan: plan, destination: root, bookmark: Data("one".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let gate = RestoreGate()
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)],
            restoreGate: gate)
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        let first = Task { await model.restoreDownloads() }
        await gate.waitUntilEntered()
        let second = Task { await model.restoreDownloads() }
        await Task.yield()

        XCTAssertTrue(model.isRecoveringDownloads)
        XCTAssertNotNil(model.downloadStartRefusal)
        XCTAssertEqual(manager.restoreCount, 1)
        XCTAssertEqual(manager.resumeCount, 0)

        await gate.release()
        await first.value
        await second.value

        XCTAssertFalse(model.isRecoveringDownloads)
        XCTAssertEqual(manager.restoreCount, 1)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testRestoredTransferRemainsGloballyVisibleWhileCatalogMetadataIsUnavailable()
        async throws
    {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("pending-catalog".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)])
        let empty = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [])
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(bundled: empty, cache: nil),
            allowsLiveCatalogRefresh: false,
            store: ConversationStore(
                directory: root.appendingPathComponent(
                    "PendingCatalogConversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: InMemoryLocationStorage(),
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store,
                restoresPersistedJobs: true, setupError: nil),
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()

        XCTAssertEqual(model.savedTransfersForPresentation.count, 1)
        let transfer = try XCTUnwrap(model.savedTransfersForPresentation.first)
        XCTAssertEqual(transfer.job, state.job)
        XCTAssertEqual(transfer.model, state.plan.model)
        XCTAssertEqual(transfer.destinationPath, state.destinationPath)
        XCTAssertEqual(transfer.state, "Paused")
        XCTAssertEqual(transfer.reason, "Loading…")
        let globalTransfer = try XCTUnwrap(model.transfersForPresentation.first)
        XCTAssertEqual(globalTransfer.job, state.job)
        XCTAssertEqual(globalTransfer.state.compactTransferStatus, "Paused")
        XCTAssertFalse(globalTransfer.hasCatalogEntry)
        XCTAssertTrue(model.downloadJobs(for: state.plan.model).isEmpty)
        XCTAssertFalse(model.canRetryDownloadRecovery)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    /// The released Downloads page listed every saved job, listed model or
    /// not. With that page gone, a job whose model the catalog does not list
    /// is a row under "On This …", and Remove Download… deletes its files.
    func testAnUnlistedModelsDownloadIsOnThisDeviceAndCanBeRemoved() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("unlisted".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)])
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(bundled: empty, cache: nil),
            allowsLiveCatalogRefresh: false,
            store: ConversationStore(
                directory: root.appendingPathComponent("UnlistedConversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: InMemoryLocationStorage(),
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store,
                restoresPersistedJobs: true, setupError: nil),
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()

        XCTAssertNil(model.entry(state.plan.model), "the catalog lists the model")
        let rows = ModelCatalogPresentation.unlistedDownloads(model, query: "")
        XCTAssertEqual(rows.map(\.job), [state.job], "On This lists no row for the download")
        XCTAssertEqual(rows.first?.state, "Paused")
        XCTAssertEqual(
            ModelCatalogPresentation.unlistedDownloads(model, query: "kimi").map(\.job),
            [state.job])
        let target = DownloadRemovalTarget.job(state.job)
        XCTAssertTrue(model.canRemoveDownload(target), "Remove Download… cannot act")

        let removed = await model.removeDownload(target)

        XCTAssertTrue(removed)
        XCTAssertEqual(manager.removedJobs, [state.job])
        XCTAssertTrue(model.unlistedDownloads.isEmpty)
        XCTAssertNil(try store.load(state.job))
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testCataloglessTerminalTransfersKeepTheirPersistedState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        for terminal: DownloadJobSummary.JobState in [.failed, .cancelled] {
            let state = makeDownloadJobState(
                plan: plan, destination: root,
                bookmark: Data("terminal-\(terminal.rawValue)".utf8),
                runState: terminal)
            let store = InMemoryDownloadStateStore()
            try store.save(state)
            let manager = AppDownloadManagerSpy(
                plan: plan,
                restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
                summaries: [makeDownloadSummary(state: state, reportedState: terminal)])
            let empty = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .bundled, models: [])
            let model = AppModel(
                catalogSnapshot: empty,
                catalogService: ModelCatalog(bundled: empty, cache: nil),
                allowsLiveCatalogRefresh: false,
                store: ConversationStore(
                    directory: root.appendingPathComponent(
                        "Terminal-\(terminal.rawValue)-\(UUID().uuidString)",
                        isDirectory: true)),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                storage: InMemoryLocationStorage(),
                downloadServices: AppDownloadServices(
                    manager: manager, stateStore: store,
                    restoresPersistedJobs: true, setupError: nil),
                seedRecordedRuns: false, startDiscovery: false)

            await model.restoreDownloads()

            XCTAssertEqual(
                model.savedTransfersForPresentation.first?.state,
                terminal == .failed ? "Download failed" : "Paused")
            XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
            XCTAssertEqual(manager.resumeCount, 0)
        }
    }

    func testTerminalTransfersStayTerminalWhenCatalogArrivesAndEventsReplay() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let empty = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [])
        let live = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [try XCTUnwrap(CatalogFixtures.snapshot.descriptor(.kimiK3))])

        for terminal: DownloadJobSummary.JobState in [.failed, .cancelled] {
            let state = makeDownloadJobState(
                plan: plan,
                destination: root.appendingPathComponent("attached-\(terminal.rawValue)"),
                bookmark: Data("attached-\(terminal.rawValue)".utf8),
                runState: terminal)
            let store = InMemoryDownloadStateStore()
            try store.save(state)
            let progress = makeDownloadProgress(job: state.job, plan: plan)
            let event: DownloadEvent =
                terminal == .failed
                ? .failed(
                    .interrupted(
                        path: state.destinationPath, atByte: 0,
                        underlying: "restored persisted job was already failed"),
                    progress)
                : .cancelled(progress)
            let manager = AppDownloadManagerSpy(
                plan: plan,
                restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
                summaries: [makeDownloadSummary(state: state, reportedState: terminal)],
                events: [state.job: [event]])
            let model = AppModel(
                catalogSnapshot: empty,
                catalogService: ModelCatalog(
                    live: SavedTransferCatalogSource(snapshot: live),
                    bundled: empty, cache: nil),
                store: ConversationStore(
                    directory: root.appendingPathComponent(
                        "TerminalAttach-\(terminal.rawValue)-\(UUID().uuidString)",
                        isDirectory: true)),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                storage: InMemoryLocationStorage(),
                downloadServices: AppDownloadServices(
                    manager: manager, stateStore: store,
                    restoresPersistedJobs: true, setupError: nil),
                seedRecordedRuns: false, startDiscovery: false)

            await model.restoreDownloads()
            await model.refreshCatalog()
            try await Task.sleep(for: .milliseconds(20))

            let controller = try XCTUnwrap(model.downloadJobs(for: .kimiK3).first)
            if terminal == .failed {
                guard case .failed = controller.state else {
                    XCTFail("failed durable state became \(controller.state.phrase)")
                    continue
                }
            } else {
                guard case .cancelled = controller.state else {
                    XCTFail("cancelled durable state became \(controller.state.phrase)")
                    continue
                }
            }
            XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
            XCTAssertEqual(manager.resumeCount, 0)
        }
    }

    func testContradictoryTerminalReplayCannotOverwriteDurableTerminalTruth() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        for terminal: DownloadJobSummary.JobState in [.failed, .cancelled] {
            let state = makeDownloadJobState(
                plan: plan,
                destination: root.appendingPathComponent(
                    "terminal-replay-\(terminal.rawValue)"),
                bookmark: Data(terminal.rawValue.utf8), runState: terminal)
            let progress = makeDownloadProgress(job: state.job, plan: plan)
            let injectedEvent: DownloadEvent =
                terminal == .failed ? .cancelled(progress) : .failed(.cancelled, progress)
            let store = InMemoryDownloadStateStore()
            try store.save(state)
            let manager = AppDownloadManagerSpy(
                plan: plan,
                restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
                summaries: [makeDownloadSummary(state: state, reportedState: terminal)],
                events: [state.job: [injectedEvent]])
            let model = makeDownloadAppModel(
                manager: manager, stateStore: store, storage: InMemoryLocationStorage())

            await model.restoreDownloads()
            try await Task.sleep(for: .milliseconds(20))

            let controller = try XCTUnwrap(model.downloadJobs(for: .kimiK3).first)
            if terminal == .failed {
                guard case .failed = controller.state else {
                    XCTFail("failed durable state accepted a contradictory replay")
                    continue
                }
            } else {
                guard case .cancelled = controller.state else {
                    XCTFail("cancelled durable state accepted a contradictory replay")
                    continue
                }
            }
            XCTAssertEqual(controller.updatedAt, state.updatedAt)
            XCTAssertEqual(manager.resumeCount, 0)
        }
    }

    func testRestoreRejectsMalformedProgressBeforeConstructingAController() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let invalidProgresses: [(String, (DownloadJobID) -> DownloadProgress)] = [
            (
                "negative files",
                { job in
                    DownloadProgress(
                        job: job, planTotalBytes: plan.totalBytes,
                        verifiedBytes: 0, fetchedUnverifiedBytes: 0, inFlightBytes: 0,
                        remainingBytes: plan.totalBytes,
                        filesTotal: plan.files.count, filesVerified: -1, filesFailed: 0,
                        networkBytes: 0, wastedBytes: 0,
                        instantaneousBytesPerSecond: 0, smoothedBytesPerSecond: 0,
                        estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 0)
                }
            ),
            (
                "unbalanced bytes",
                { job in
                    DownloadProgress(
                        job: job, planTotalBytes: plan.totalBytes,
                        verifiedBytes: 1, fetchedUnverifiedBytes: 0, inFlightBytes: 0,
                        remainingBytes: plan.totalBytes,
                        filesTotal: plan.files.count, filesVerified: 0, filesFailed: 0,
                        networkBytes: 0, wastedBytes: 0,
                        instantaneousBytesPerSecond: 0, smoothedBytesPerSecond: 0,
                        estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 0)
                }
            ),
        ]

        for (label, makeProgress) in invalidProgresses {
            let state = makeDownloadJobState(
                plan: plan,
                destination: root.appendingPathComponent("invalid-progress-\(label)"),
                bookmark: Data(label.utf8))
            let store = InMemoryDownloadStateStore()
            try store.save(state)
            let manager = AppDownloadManagerSpy(
                plan: plan,
                restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
                summaries: [
                    makeDownloadSummary(
                        state: state, progress: makeProgress(state.job))
                ])
            let model = makeDownloadAppModel(
                manager: manager, stateStore: store, storage: InMemoryLocationStorage())

            await model.restoreDownloads()

            XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty, label)
            XCTAssertTrue(model.canRetryDownloadRecovery, label)
            XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [state.job], label)
        }
    }

    func testCatalogRefreshAtomicallyAttachesPendingTransferWithoutDuplicationOrResume()
        async throws
    {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("attach-after-catalog".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)])
        let empty = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [])
        let live = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [try XCTUnwrap(CatalogFixtures.snapshot.descriptor(.kimiK3))])
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(
                live: SavedTransferCatalogSource(snapshot: live), bundled: empty, cache: nil),
            store: ConversationStore(
                directory: root.appendingPathComponent(
                    "AttachCatalogConversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: InMemoryLocationStorage(),
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store,
                restoresPersistedJobs: true, setupError: nil),
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        XCTAssertEqual(model.savedTransfersForPresentation.count, 1)

        await model.refreshCatalog()
        await model.refreshCatalog()

        XCTAssertEqual(model.downloadJobs(for: .kimiK3).compactMap(\.jobID), [state.job])
        XCTAssertTrue(model.savedTransfersForPresentation.isEmpty)
        XCTAssertEqual(model.transfersForPresentation.map(\.job), [state.job])
        XCTAssertTrue(try XCTUnwrap(model.transfersForPresentation.first).hasCatalogEntry)
        XCTAssertEqual(manager.restoreCount, 1)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testAttachedTransferRemainsVisibleWhenALaterCatalogRemovesItsModel() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("catalog-removal".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)])
        let present = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [try XCTUnwrap(CatalogFixtures.snapshot.descriptor(.kimiK3))])
        let removed = ModelCatalogSnapshot(generatedAt: Date(), origin: .live, models: [])
        let source = SequencedSavedTransferCatalogSource(snapshots: [removed])
        let model = AppModel(
            catalogSnapshot: present,
            catalogService: ModelCatalog(live: source, bundled: removed, cache: nil),
            store: ConversationStore(
                directory: root.appendingPathComponent(
                    "RemovedCatalogConversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: InMemoryLocationStorage(),
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store,
                restoresPersistedJobs: true, setupError: nil),
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        XCTAssertTrue(model.savedTransfersForPresentation.isEmpty)

        await model.refreshCatalog()

        XCTAssertEqual(model.savedTransfersForPresentation.map(\.job), [state.job])
        XCTAssertEqual(model.downloadJobs(for: .kimiK3).compactMap(\.jobID), [state.job])
        XCTAssertEqual(manager.restoreCount, 1)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testFailedRestoreCanBeRetriedAndOnlySuccessCompletesRecovery() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let manager = AppDownloadManagerSpy(plan: plan, restoreFailuresRemaining: 1)
        let model = makeDownloadAppModel(
            manager: manager, stateStore: InMemoryDownloadStateStore(),
            storage: InMemoryLocationStorage())

        await model.restoreDownloads()
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertNotNil(model.downloadServiceError)
        XCTAssertEqual(manager.restoreCount, 1)

        await model.restoreDownloads()
        XCTAssertFalse(model.canRetryDownloadRecovery)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertEqual(manager.restoreCount, 2)
    }

    func testOneBrokenSavedJobDoesNotDisableNewTransfersForOtherModels() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("broken-k3".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(
                failures: [
                    DownloadRestoreFailure(
                        job: state.job, destinationPath: state.destinationPath,
                        reason: "the saved bookmark no longer resolves")
                ]))
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertNotNil(model.downloadServiceError)
        XCTAssertNil(model.downloadSetupError)
        XCTAssertNil(model.downloadStartRefusal(for: .deepseekV4Flash))
        // An unresumable saved download still surfaces its recovery notice
        // and Try Again, but must not trap Download in a disabled dead-end.
        XCTAssertNil(model.downloadStartRefusal(for: .kimiK3))
        XCTAssertEqual(
            model.downloadStartNotice(for: .kimiK3)?.text,
            DownloadWords.restoreFailed)
        XCTAssertTrue(model.canRetryDownloadRecovery)
    }

    func testStartingFreshDownloadRetiresUnresumableSavedJob() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let broken = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("missing-drive"),
            bookmark: Data("broken-k3".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(broken)
        let freshJob = DownloadJobID()
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(
                failures: [
                    DownloadRestoreFailure(
                        job: broken.job, destinationPath: broken.destinationPath,
                        reason: "the saved bookmark no longer resolves")
                ]),
            startJobID: freshJob)
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [broken.job])
        XCTAssertNil(model.downloadStartRefusal(for: .kimiK3))
        XCTAssertEqual(
            model.downloadStartNotice(for: .kimiK3)?.text,
            DownloadWords.restoreFailed)

        // Preparing a draft without starting (e.g., cancelling the destination
        // sheet) leaves the recovery issue and durable record intact.
        let controller = try XCTUnwrap(model.prepareDownload(for: .kimiK3))
        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [broken.job])
        XCTAssertEqual(try store.all().map(\.job), [broken.job])

        // Starting a fresh download retires the unresumable record from both
        // memory and durable storage, and clears downloadServiceError when no
        // recovery issues remain.
        let freshDestination = root.appendingPathComponent("fresh-k3", isDirectory: true)
        try FileManager.default.createDirectory(
            at: freshDestination, withIntermediateDirectories: true)
        let started = await controller.start(
            destination: freshDestination, scope: nil, options: DownloadOptions())
        XCTAssertTrue(started)
        XCTAssertEqual(model.download(.kimiK3)?.jobID, freshJob)
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertTrue(try store.all().isEmpty)
        XCTAssertNotEqual(
            model.downloadStartNotice(for: .kimiK3)?.text, DownloadWords.restoreFailed)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertFalse(model.canRetryDownloadRecovery)
    }

    func testStartingFreshDownloadOnlyRetiresMatchingModelsRecoveryIssues() async throws {
        let k3Plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let v4Plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.deepseekV4Flash))
        let brokenK3 = makeDownloadJobState(
            plan: k3Plan, destination: root.appendingPathComponent("missing-k3"),
            bookmark: Data("broken-k3".utf8))
        let brokenV4 = makeDownloadJobState(
            plan: v4Plan, destination: root.appendingPathComponent("missing-v4"),
            bookmark: Data("broken-v4".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(brokenK3)
        try store.save(brokenV4)
        let freshJob = DownloadJobID()
        let manager = AppDownloadManagerSpy(
            plan: k3Plan,
            restoreReport: DownloadRestoreReport(
                failures: [
                    DownloadRestoreFailure(
                        job: brokenK3.job, destinationPath: brokenK3.destinationPath,
                        reason: "bookmark unavailable"),
                    DownloadRestoreFailure(
                        job: brokenV4.job, destinationPath: brokenV4.destinationPath,
                        reason: "bookmark unavailable"),
                ]),
            startJobID: freshJob)
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()
        XCTAssertEqual(Set(model.downloadRecoveryIssues.map(\.job)), [brokenK3.job, brokenV4.job])

        let controller = try XCTUnwrap(model.prepareDownload(for: .kimiK3))
        let freshDestination = root.appendingPathComponent("fresh-k3-only", isDirectory: true)
        try FileManager.default.createDirectory(
            at: freshDestination, withIntermediateDirectories: true)
        let started = await controller.start(
            destination: freshDestination, scope: nil, options: DownloadOptions())
        XCTAssertTrue(started)

        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [brokenV4.job])
        XCTAssertEqual(try store.all().map(\.job), [brokenV4.job])
        XCTAssertNotNil(model.downloadServiceError)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertEqual(
            model.downloadStartNotice(for: .deepseekV4Flash)?.text,
            DownloadWords.restoreFailed)
    }

    func testPendingSuccessDoesNotHideTheRetryForAnotherFailedRestore() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let restored = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("restored"),
            bookmark: Data("restored".utf8))
        let failed = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("failed"),
            bookmark: Data("failed".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(restored)
        try store.save(failed)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(
                restoredJobs: [restored.job],
                failures: [
                    DownloadRestoreFailure(
                        job: failed.job, destinationPath: failed.destinationPath,
                        reason: "bookmark unavailable")
                ]),
            summaries: [makeDownloadSummary(state: restored)])
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let model = AppModel(
            catalogSnapshot: empty,
            catalogService: ModelCatalog(bundled: empty, cache: nil),
            allowsLiveCatalogRefresh: false,
            store: ConversationStore(
                directory: root.appendingPathComponent("PartialRestore", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: InMemoryLocationStorage(),
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store,
                restoresPersistedJobs: true, setupError: nil),
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()

        XCTAssertEqual(model.savedTransfersForPresentation.map(\.job), [restored.job])
        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [failed.job])
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testRestoreRejectsDuplicateDurableJobIDsWithoutCallingManager() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let first = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("A"),
            bookmark: Data("A".utf8))
        let second = DownloadJobState(
            job: first.job, plan: first.plan,
            destinationPath: root.appendingPathComponent("B").path,
            destinationBookmark: Data("B".utf8),
            artifactRootPath: root.appendingPathComponent("B").path,
            artifactRootDevice: 1, artifactRootInode: 2,
            options: DownloadOptions(), fileStates: [:], runState: .paused,
            createdAt: first.createdAt, updatedAt: first.updatedAt)
        let store = DuplicateDownloadStateStore(states: [first, second])
        let manager = AppDownloadManagerSpy(plan: plan)
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertEqual(manager.restoreCount, 0)
        XCTAssertEqual(model.downloadRecoveryIssues.count, 1)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertNotNil(model.downloadServiceError)
    }

    func testRestoreRejectsManagerReportThatSilentlyOmitsASavedJob() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("omitted".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(plan: plan)
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [state.job])
        XCTAssertTrue(
            model.downloadRecoveryIssues.first?.reason.contains("omitted this saved job") ?? false)
        XCTAssertTrue(model.downloadServiceError?.contains("every durable job") ?? false)
    }

    func testRestoreRejectsAJobReportedAsBothRestoredAndFailed() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("contradictory".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(
                restoredJobs: [state.job],
                failures: [
                    DownloadRestoreFailure(
                        job: state.job, destinationPath: state.destinationPath,
                        reason: "injected contradictory report")
                ]),
            summaries: [makeDownloadSummary(state: state)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [state.job])
        XCTAssertTrue(
            model.downloadRecoveryIssues.first?.reason.contains("both restored and failed")
                ?? false)
    }

    func testRestoreRejectsRestoredJobWithoutAUniqueSummary() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("no-summary".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(state)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]))
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertTrue(
            model.downloadRecoveryIssues.first?.reason.contains("without a summary") ?? false)
    }

    func testRestoreRejectsRestoredJobMissingFromPostRestoreState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("no-post-state".utf8))
        let store = ChangingDownloadStateStore(before: [state], after: [])
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertTrue(
            model.downloadRecoveryIssues.first?.reason.contains("post-restore durable state")
                ?? false)
    }

    func testRestoreRejectsAnExtraDurableJobCreatedBehindTheReport() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let original = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("original"),
            bookmark: Data("original".utf8))
        let injected = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("injected"),
            bookmark: Data("injected".utf8))
        let store = ChangingDownloadStateStore(before: [original], after: [original, injected])
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [original.job]),
            summaries: [makeDownloadSummary(state: original)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [injected.job])
        XCTAssertTrue(
            model.downloadRecoveryIssues.first?.reason.contains("did not exist before") ?? false)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testRestoreRejectsSummaryStateThatDisagreesWithDurableState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let failed = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("failed-summary-mismatch"),
            bookmark: Data("failed-summary-mismatch".utf8), runState: .failed)
        let store = InMemoryDownloadStateStore()
        try store.save(failed)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [failed.job]),
            summaries: [makeDownloadSummary(state: failed, reportedState: .paused)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertEqual(model.downloadRecoveryIssues.map(\.job), [failed.job])
        XCTAssertTrue(
            model.downloadRecoveryIssues.first?.reason.contains("durable state says failed")
                ?? false)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testRestoreRejectsMutatedDestinationAndPhysicalRootAuthority() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let original = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("original-authority"),
            bookmark: Data("original-authority".utf8))
        let changed = DownloadJobState(
            job: original.job, plan: original.plan,
            destinationPath: root.appendingPathComponent("substituted-destination").path,
            destinationBookmark: original.destinationBookmark,
            artifactRootPath: root.appendingPathComponent("substituted-root").path,
            artifactRootDevice: 900, artifactRootInode: 901,
            options: original.options, fileStates: original.fileStates,
            runState: .paused, createdAt: original.createdAt, updatedAt: Date())
        let store = ChangingDownloadStateStore(before: [original], after: [changed])
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [original.job]),
            summaries: [makeDownloadSummary(state: changed)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        let reason = try XCTUnwrap(model.downloadRecoveryIssues.first?.reason)
        XCTAssertTrue(reason.contains("destination path"))
        XCTAssertTrue(reason.contains("physical artifact identity"))
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testRestoreFailureCannotMutateTheDurableJobItClaimsWasNotRestored() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let original = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("failed-original"),
            bookmark: Data("failed-original".utf8))
        let changed = DownloadJobState(
            job: original.job, plan: original.plan,
            destinationPath: original.destinationPath,
            destinationBookmark: Data("substituted-bookmark".utf8),
            artifactRootPath: original.artifactRootPath,
            artifactRootDevice: original.artifactRootDevice,
            artifactRootInode: original.artifactRootInode,
            options: original.options, fileStates: [:], runState: .failed,
            createdAt: original.createdAt, updatedAt: Date())
        let store = ChangingDownloadStateStore(before: [original], after: [changed])
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(
                failures: [
                    DownloadRestoreFailure(
                        job: original.job, destinationPath: original.destinationPath,
                        reason: "injected restore failure")
                ]))
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        let reason = try XCTUnwrap(model.downloadRecoveryIssues.first?.reason)
        XCTAssertTrue(reason.contains("changed durable state"), reason)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testPostRestoreStoreReadFailureDoesNotReuseAStaleSnapshotAndCanRetry() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let state = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("post-restore".utf8))
        let store = SequencedDownloadStateStore(states: [state], failingAllCalls: [2])
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
            summaries: [makeDownloadSummary(state: state)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()

        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertTrue(model.canRetryDownloadRecovery)
        XCTAssertTrue(model.downloadServiceError?.contains("read back") ?? false)
        XCTAssertEqual(manager.restoreCount, 1)

        await model.restoreDownloads()

        XCTAssertEqual(model.downloadJobs(for: .kimiK3).compactMap(\.jobID), [state.job])
        XCTAssertFalse(model.canRetryDownloadRecovery)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertEqual(manager.restoreCount, 2)
        XCTAssertEqual(manager.resumeCount, 0)
    }

    func testMultipleRestoredJobsStayPausedUntilExplicitResumeUsesTheirOwnBookmarks()
        async throws
    {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let firstDestination = root.appendingPathComponent("Drive-A", isDirectory: true)
        let secondDestination = root.appendingPathComponent("Drive-B", isDirectory: true)
        try FileManager.default.createDirectory(
            at: firstDestination, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: secondDestination, withIntermediateDirectories: true)
        let firstBookmark = Data("bookmark-A".utf8)
        let secondBookmark = Data("bookmark-B".utf8)
        let first = makeDownloadJobState(
            plan: plan, destination: firstDestination, bookmark: firstBookmark,
            updatedAt: Date(timeIntervalSince1970: 1))
        let second = makeDownloadJobState(
            plan: plan, destination: secondDestination, bookmark: secondBookmark,
            updatedAt: Date(timeIntervalSince1970: 2))
        let store = InMemoryDownloadStateStore()
        try store.save(first)
        try store.save(second)
        let firstFinished = makeFinishedEvent(state: first)
        let secondFinished = makeFinishedEvent(state: second)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [first.job, second.job]),
            summaries: [makeDownloadSummary(state: first), makeDownloadSummary(state: second)],
            events: [first.job: [firstFinished], second.job: [secondFinished]])
        let storage = JobBookmarkStorage(
            bookmarks: [firstBookmark: firstDestination, secondBookmark: secondDestination])
        let model = makeDownloadAppModel(manager: manager, stateStore: store, storage: storage)

        await model.restoreDownloads()

        XCTAssertEqual(
            Set(model.downloadJobs(for: .kimiK3).compactMap(\.jobID)), [first.job, second.job])
        XCTAssertTrue(
            model.downloadJobs(for: .kimiK3).allSatisfy {
                if case .paused = $0.state { return true }
                return false
            })
        XCTAssertTrue(storage.resolvedBookmarkData.isEmpty)
        XCTAssertTrue(storage.registeredPaths.isEmpty)
        XCTAssertEqual(manager.verifyCount, 0)
        XCTAssertEqual(manager.resumeCount, 0)

        for controller in model.downloadJobs(for: .kimiK3) {
            await controller.resume()
        }
        try await waitUntil {
            model.downloadJobs(for: .kimiK3).allSatisfy { $0.state.isReady }
                && storage.resolvedBookmarkData.count >= 2
        }

        XCTAssertEqual(Set(model.downloadJobs(for: .kimiK3).compactMap(\.jobID)), [first.job, second.job])
        XCTAssertEqual(Set(storage.resolvedBookmarkData), [firstBookmark, secondBookmark])
        XCTAssertEqual(
            Set(storage.registeredPaths),
            Set([firstDestination.standardizedFileURL.path, secondDestination.standardizedFileURL.path]))
        XCTAssertEqual(manager.verifyCount, 0)
        XCTAssertEqual(manager.resumeCount, 2)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertNil(model.artifactRegistrationError)
    }

    func testRestoreNeverPresentsContradictoryRunningOrVerifyingSummaryAsActive() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        for reportedState in [
            DownloadJobSummary.JobState.running, .verifying,
        ] {
            let state = makeDownloadJobState(
                plan: plan,
                destination: root.appendingPathComponent(reportedState.rawValue),
                bookmark: Data(reportedState.rawValue.utf8),
                runState: reportedState)
            let store = InMemoryDownloadStateStore()
            try store.save(state)
            let manager = AppDownloadManagerSpy(
                plan: plan,
                restoreReport: DownloadRestoreReport(restoredJobs: [state.job]),
                summaries: [makeDownloadSummary(state: state, reportedState: reportedState)],
                events: [
                    state.job: [
                        .progress(makeDownloadProgress(job: state.job, plan: state.plan))
                    ]
                ])
            let model = makeDownloadAppModel(
                manager: manager, stateStore: store, storage: InMemoryLocationStorage())

            await model.restoreDownloads()

            XCTAssertTrue(model.downloadJobs(for: state.plan.model).isEmpty)
            XCTAssertTrue(model.canRetryDownloadRecovery)
            XCTAssertTrue(
                model.downloadRecoveryIssues.contains {
                    $0.job == state.job && $0.reason.contains("zero-network restore")
                })
            XCTAssertEqual(manager.resumeCount, 0)
        }
    }

    func testCapacityUnknownFailureIsNotMisreportedAsNetworkInterruption() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let progress = makeDownloadProgress(job: job, plan: plan)
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [
                job: [
                    .failed(
                        .spaceUnknown(path: root.path, reason: "capacity metadata unavailable"),
                        progress)
                ]
            ])
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())
        try await waitUntil {
            if case .failed = controller.state { return true }
            return false
        }

        XCTAssertTrue(controller.state.diagnostic.contains("free space"))
        XCTAssertFalse(controller.state.diagnostic.localizedCaseInsensitiveContains("network"))
        XCTAssertEqual(controller.state.phrase, "Download failed")
    }

    func testCancellingManualVerificationRestoresThePreviousReadyState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let state = makeDownloadJobState(
            plan: plan, destination: k3ArtifactRoot, bookmark: Data("verify-cancel".utf8))
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [job: [makeFinishedEvent(state: state, job: job)]],
            verificationDelay: .seconds(60))
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())
        try await waitUntil { controller.state.isReady }
        let readyState = controller.state

        controller.verify()
        try await waitUntil { manager.verifyCount == 1 }
        guard case .verifying = controller.state else {
            return XCTFail("manual verification did not enter verifying")
        }

        controller.cancelVerification()
        try await waitUntil { controller.state == readyState }

        XCTAssertNil(controller.operationError)
        XCTAssertEqual(controller.state, readyState)
    }

    func testCancellingManualVerificationRestoresThePreviousPausedState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let restored = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("paused-verify-cancel".utf8))
        let manager = AppDownloadManagerSpy(
            plan: plan, verificationDelay: .seconds(60))
        let controller = DownloadController(
            entry: CatalogFixtures.kimiK3, manager: manager,
            restoredState: restored, summary: makeDownloadSummary(state: restored))
        let pausedState = controller.state

        controller.verify()
        try await waitUntil { manager.verifyCount == 1 }
        controller.cancelVerification()
        try await waitUntil { controller.state == pausedState }

        XCTAssertNil(controller.operationError)
        XCTAssertEqual(controller.state, pausedState)
    }

    func testCancellingManualVerificationRestoresThePreviousIncompleteState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let incomplete = VerificationReport(
            job: job, model: plan.model, depth: .digestPayload, checkedAt: Date(),
            ok: Array(plan.files.dropFirst()).map(\.path), missing: [plan.files[0].path],
            wrongSize: [], wrongDigest: [], unreadable: [:], extraneous: [],
            bytesToRefetch: plan.files[0].sizeBytes)
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [job: [.verificationFinished(incomplete)]],
            verificationDelay: .seconds(60))
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())
        try await waitUntil {
            if case .incomplete = controller.state { return true }
            return false
        }
        let incompleteState = controller.state

        controller.verify()
        try await waitUntil { manager.verifyCount == 1 }
        controller.cancelVerification()
        try await waitUntil { controller.state == incompleteState }

        XCTAssertNil(controller.operationError)
        XCTAssertEqual(controller.state, incompleteState)
    }

    func testManagerCancelledErrorAlsoRestoresThePreviousReadyState() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let state = makeDownloadJobState(
            plan: plan, destination: k3ArtifactRoot, bookmark: Data("manager-cancelled".utf8))
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [job: [makeFinishedEvent(state: state, job: job)]],
            verificationError: .cancelled)
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())
        try await waitUntil { controller.state.isReady }
        let readyState = controller.state

        controller.verify()
        try await waitUntil { manager.verifyCount == 1 && controller.state == readyState }

        XCTAssertNil(controller.operationError)
        XCTAssertEqual(controller.state, readyState)
    }

    func testCancellationRaceDoesNotHideANewerIncompleteVerificationReport() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let state = makeDownloadJobState(
            plan: plan, destination: k3ArtifactRoot, bookmark: Data("verify-race".utf8))
        let incomplete = VerificationReport(
            job: job, model: plan.model, depth: .digestPayload, checkedAt: Date(),
            ok: Array(plan.files.dropFirst()).map(\.path), missing: [plan.files[0].path],
            wrongSize: [], wrongDigest: [], unreadable: [:], extraneous: [],
            bytesToRefetch: plan.files[0].sizeBytes)
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [job: [makeFinishedEvent(state: state, job: job)]],
            verificationGate: IgnoringCancellationVerificationGate(),
            verificationReport: incomplete)
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())
        try await waitUntil { controller.state.isReady }
        controller.verify()
        try await waitUntil { manager.verifyCount == 1 }
        controller.cancelVerification()
        await manager.releaseVerification()
        try await waitUntil {
            if case .incomplete = controller.state { return true }
            return false
        }

        guard case .incomplete(let files, _) = controller.state else {
            return XCTFail("the newer verification report was not applied")
        }
        XCTAssertEqual(files, 1)
    }

    func testManualVerificationRejectsEmptyCoverageAndAnotherJobWithoutGettingStuck()
        async throws
    {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let invalidReports: [(String, (DownloadJobID) -> VerificationReport)] = [
            (
                "empty coverage",
                { job in
                    VerificationReport(
                        job: job, model: plan.model, depth: .digestPayload,
                        checkedAt: Date(), ok: [], missing: [], wrongSize: [],
                        wrongDigest: [], unreadable: [:], extraneous: [])
                }
            ),
            (
                "another job",
                { _ in
                    VerificationReport(
                        job: DownloadJobID(), model: plan.model, depth: .digestPayload,
                        checkedAt: Date(), ok: plan.files.map(\.path), missing: [],
                        wrongSize: [], wrongDigest: [], unreadable: [:], extraneous: [])
                }
            ),
        ]

        for (label, makeInvalidReport) in invalidReports {
            let job = DownloadJobID()
            let state = makeDownloadJobState(
                plan: plan, destination: k3ArtifactRoot,
                bookmark: Data("invalid-report-\(label)".utf8))
            let manager = AppDownloadManagerSpy(
                plan: plan, startJobID: job,
                events: [job: [makeFinishedEvent(state: state, job: job)]],
                verificationReport: makeInvalidReport(job))
            let controller = DownloadController(
                entry: CatalogFixtures.kimiK3, manager: manager)
            var verifiedCallbacks = 0
            controller.onArtifactVerified = { _, _, _ in verifiedCallbacks += 1 }

            await controller.start(destination: root, scope: nil, options: DownloadOptions())
            try await waitUntil { controller.state.isReady }
            XCTAssertEqual(verifiedCallbacks, 1, label)

            controller.verify()
            try await waitUntil {
                if case .failed = controller.state { return true }
                return false
            }

            XCTAssertEqual(verifiedCallbacks, 1, label)
            XCTAssertNotNil(controller.operationError, label)
            if case .verifying = controller.state {
                XCTFail("invalid report left verification stuck: \(label)")
            }
        }
    }

    func testSizeOnlyTerminalReportsCannotMakeAnArtifactReady() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        for terminalKind in ["verification event", "finished summary"] {
            let job = DownloadJobID()
            let state = makeDownloadJobState(
                plan: plan, destination: k3ArtifactRoot,
                bookmark: Data("size-only-\(terminalKind)".utf8))
            let report = VerificationReport(
                job: job, model: plan.model, depth: .sizeOnly, checkedAt: Date(),
                ok: plan.files.map(\.path), missing: [], wrongSize: [], wrongDigest: [],
                unreadable: [:], extraneous: [])
            let event: DownloadEvent
            if terminalKind == "verification event" {
                event = .verificationFinished(report)
            } else {
                event = .finished(
                    DownloadSummary(
                        job: job, model: plan.model, repo: plan.repo,
                        destinationPath: state.destinationPath,
                        bytesWritten: plan.totalBytes, networkBytes: plan.totalBytes,
                        wastedBytes: 0, wallSeconds: 1, meanBytesPerSecond: 1,
                        verification: report))
            }
            let manager = AppDownloadManagerSpy(
                plan: plan, startJobID: job, events: [job: [event]])
            let controller = DownloadController(
                entry: CatalogFixtures.kimiK3, manager: manager)
            var verifiedCallbacks = 0
            controller.onArtifactVerified = { _, _, _ in verifiedCallbacks += 1 }

            await controller.start(destination: root, scope: nil, options: DownloadOptions())
            try await waitUntil {
                if case .failed = controller.state { return true }
                return false
            }

            XCTAssertEqual(verifiedCallbacks, 0, terminalKind)
            XCTAssertFalse(controller.state.isReady, terminalKind)
            XCTAssertTrue(controller.operationError?.contains("depth") == true, terminalKind)
        }
    }

    func testNamedReadInterruptionKeepsItsCauseInsteadOfInventingNetworkFailure() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let progress = makeDownloadProgress(job: job, plan: plan)
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [
                job: [
                    .failed(
                        .interrupted(
                            path: "weights.bin", atByte: 42,
                            underlying: "the removable drive stopped responding"),
                        progress)
                ]
            ])
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())
        try await waitUntil {
            if case .interrupted = controller.state { return true }
            return false
        }

        XCTAssertTrue(
            controller.state.diagnostic.contains("removable drive stopped responding"))
        XCTAssertFalse(controller.state.diagnostic.localizedCaseInsensitiveContains("network"))
        let notice = try XCTUnwrap(
            controller.state.notice(model: "Kimi K3", drive: nil, device: "Mac"))
        XCTAssertEqual(notice.text, "The download stopped.")
        XCTAssertEqual(
            notice.details?.contains("removable drive stopped responding"), true)
    }

    /// Every interruption keeps the files fetched, so every one offers
    /// Resume, and none of them explains the bookkeeping.
    func testEveryInterruptionOffersResume() {
        for reason: InterruptionReason in [
            .volumeDisappeared("K3NVME"), .network, .thermal, .transfer("reset"),
            .spaceExhausted(deficit: 2_000_000_000),
        ] {
            let notice = reason.notice(drive: "K3NVME", device: "iPhone")
            XCTAssertEqual(notice.action, .resume)
            XCTAssertFalse(notice.text.localizedCaseInsensitiveContains("kept"))
        }
    }

    // MARK: - Forgetting a stopped transfer

    /// The defect: a first attempt at V4.1 Flash was cancelled and its files
    /// were deleted by hand, and its record sat in *Transfers* beside the live
    /// job for the life of the install with no way to remove it.
    func testForgettingACancelledTransferDropsItsRecordAndLeavesTheFilesAlone() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let kept = root.appendingPathComponent("forget-keeps-files", isDirectory: true)
        try FileManager.default.createDirectory(at: kept, withIntermediateDirectories: true)
        let file = kept.appendingPathComponent("layer00.bin")
        try Data(repeating: 0x5A, count: 4096).write(to: file)
        let cancelled = makeDownloadJobState(
            plan: plan, destination: kept, bookmark: Data("cancelled".utf8),
            runState: .cancelled)
        let store = InMemoryDownloadStateStore()
        try store.save(cancelled)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [cancelled.job]),
            summaries: [makeDownloadSummary(state: cancelled, reportedState: .cancelled)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()
        XCTAssertEqual(model.downloadJobs(for: .kimiK3).map(\.jobID), [cancelled.job])
        XCTAssertTrue(model.canForgetDownloadJob(cancelled.job))

        let warning = model.forgetDownloadJob(cancelled.job)

        XCTAssertNil(warning)
        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertNil(model.downloadController(for: cancelled.job))
        XCTAssertTrue(model.transfersForPresentation.isEmpty)
        XCTAssertTrue(try store.all().isEmpty)
        XCTAssertNil(model.download(.kimiK3)?.jobID)
        // The whole promise of the button: the drive is untouched.
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
        XCTAssertEqual(
            try Data(contentsOf: file).count, 4096,
            "forgetting a record must not read, move or truncate what it left")
    }

    /// A record that is still moving is bookkeeping the app is using. Dropping
    /// it would strand the transfer it describes, so it is refused by name.
    func testForgettingARunningTransferIsRefusedAndChangesNothing() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let job = DownloadJobID()
        let store = InMemoryDownloadStateStore()
        let manager = AppDownloadManagerSpy(
            plan: plan, startJobID: job,
            events: [job: [.progress(makeDownloadProgress(job: job, plan: plan))]])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()
        let controller = try XCTUnwrap(model.prepareDownload(for: .kimiK3))
        let started = await controller.start(
            destination: root, scope: nil, options: DownloadOptions())
        XCTAssertTrue(started)
        try await waitUntil { model.downloadController(for: job)?.state.isBusy == true }
        XCTAssertFalse(model.canForgetDownloadJob(job))

        let refusal = try XCTUnwrap(model.forgetDownloadJob(job))

        XCTAssertEqual(refusal, "Cancel the download first.")
        XCTAssertEqual(model.downloadJobs(for: .kimiK3).map(\.jobID), [job])
        XCTAssertNotNil(model.downloadController(for: job))
        XCTAssertEqual(model.download(.kimiK3)?.jobID, job)
    }

    /// A paused, verifying, ready or incomplete record is not stopped either.
    /// The restored paused job is the one an operator is most likely to try.
    func testForgettingAPausedTransferIsRefusedAndKeepsItsDurableRecord() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let paused = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("paused".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(paused)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [paused.job]),
            summaries: [makeDownloadSummary(state: paused)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()
        XCTAssertFalse(model.canForgetDownloadJob(paused.job))

        let refusal = try XCTUnwrap(model.forgetDownloadJob(paused.job))

        XCTAssertEqual(refusal, "Cancel the download first.")
        XCTAssertEqual(model.downloadJobs(for: .kimiK3).map(\.jobID), [paused.job])
        XCTAssertEqual(try store.all().map(\.job), [paused.job])
    }

    /// Forgetting the record the screen is showing hands the screen the newest
    /// of the ones that are left, rather than an empty card or a dangling id.
    func testForgettingTheSelectedTransferMovesToTheNewestRemainingOne() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let now = Date()
        let newest = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("newest"),
            bookmark: Data("newest".utf8), updatedAt: now, runState: .cancelled)
        let middle = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("middle"),
            bookmark: Data("middle".utf8), updatedAt: now.addingTimeInterval(-3600),
            runState: .cancelled)
        let oldest = makeDownloadJobState(
            plan: plan, destination: root.appendingPathComponent("oldest"),
            bookmark: Data("oldest".utf8), updatedAt: now.addingTimeInterval(-7200),
            runState: .cancelled)
        let store = InMemoryDownloadStateStore()
        for state in [newest, middle, oldest] { try store.save(state) }
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(
                restoredJobs: [newest.job, middle.job, oldest.job]),
            summaries: [newest, middle, oldest].map {
                makeDownloadSummary(state: $0, reportedState: .cancelled)
            })
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())

        await model.restoreDownloads()
        model.selectDownloadJob(oldest.job)
        XCTAssertEqual(model.download(.kimiK3)?.jobID, oldest.job)

        XCTAssertNil(model.forgetDownloadJob(oldest.job))

        XCTAssertEqual(model.download(.kimiK3)?.jobID, newest.job)
        XCTAssertEqual(
            model.downloadJobs(for: .kimiK3).map(\.jobID), [newest.job, middle.job])
        XCTAssertEqual(Set(try store.all().map(\.job)), [newest.job, middle.job])

        XCTAssertNil(model.forgetDownloadJob(newest.job))

        XCTAssertEqual(model.download(.kimiK3)?.jobID, middle.job)
        XCTAssertEqual(model.downloadJobs(for: .kimiK3).map(\.jobID), [middle.job])
    }

    /// Remove Download asks once, naming the model, the size and the drive.
    func testTheRemovalConfirmationNamesTheSizeAndTheDriveOnce() {
        XCTAssertEqual(RemoveDownloadConfirmation.title(model: "Qwen4 35B-A3B"), "Remove Qwen4 35B-A3B?")
        XCTAssertEqual(
            RemoveDownloadConfirmation.message(bytes: 32_500_000_000, drive: "K3NVME"),
            "This deletes 32.5 GB from K3NVME. It can't be undone.")
        XCTAssertEqual(
            RemoveDownloadConfirmation.message(bytes: nil, drive: "On My iPhone"),
            "This deletes the download from On My iPhone. It can't be undone.")
        XCTAssertEqual(RemoveDownloadConfirmation.actionTitle, "Remove")
        XCTAssertEqual(RemoveDownloadConfirmation.menuTitle, "Remove Download…")
    }

    // MARK: - The folder a model is written into

    /// The defect: the confirmed folder *was* the artifact folder, so picking
    /// the volume `/Volumes/K3NVME` put `index.json`, `LICENSE` and `layer00/`
    /// into the drive's root beside the operator's own directories, and he
    /// deleted them by hand.
    func testAConfirmedFolderIsTheParentAndTheRepositoryGetsAFolderOfItsOwn() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let manager = AppDownloadManagerSpy(plan: plan, startJobID: DownloadJobID())
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        let started = await controller.start(
            destination: root, scope: nil, options: DownloadOptions())

        XCTAssertTrue(started)
        XCTAssertEqual(controller.destinationPath, k3ArtifactRoot.path)
        XCTAssertEqual(manager.startedDestinations, [k3ArtifactRoot.path])
        var isDirectory: ObjCBool = false
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: k3ArtifactRoot.path, isDirectory: &isDirectory))
        XCTAssertTrue(isDirectory.boolValue)
        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: root.path),
            ["Kimi-K3-minirun"])
    }

    func testTheCreatedArtifactFolderIsOwnerWritableAndWorldReadable() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let manager = AppDownloadManagerSpy(plan: plan, startJobID: DownloadJobID())
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        await controller.start(destination: root, scope: nil, options: DownloadOptions())

        let attributes = try FileManager.default.attributesOfItem(atPath: k3ArtifactRoot.path)
        XCTAssertEqual(attributes[.posixPermissions] as? NSNumber, NSNumber(value: 0o755))
    }

    /// *Continue with kept files* hands back the job's own recorded
    /// destination, which already is the artifact folder.
    func testContinuingIntoTheArtifactFolderItselfDoesNotNestASecondOne() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        try FileManager.default.createDirectory(
            at: k3ArtifactRoot, withIntermediateDirectories: true)
        let manager = AppDownloadManagerSpy(plan: plan, startJobID: DownloadJobID())
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        let started = await controller.start(
            destination: k3ArtifactRoot, scope: nil, options: DownloadOptions())

        XCTAssertTrue(started)
        XCTAssertEqual(controller.destinationPath, k3ArtifactRoot.path)
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: k3ArtifactRoot.appendingPathComponent("Kimi-K3-minirun").path))
    }

    func testAFolderHoldingSomethingElseIsRefusedAndNothingIsWrittenBesideIt() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        try FileManager.default.createDirectory(
            at: k3ArtifactRoot, withIntermediateDirectories: true)
        try Data("not a model".utf8).write(
            to: k3ArtifactRoot.appendingPathComponent("tax-return-2025.pdf"))
        let manager = AppDownloadManagerSpy(plan: plan, startJobID: DownloadJobID())
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        let started = await controller.start(
            destination: root, scope: nil, options: DownloadOptions())

        XCTAssertFalse(started)
        XCTAssertEqual(
            controller.operationError,
            k3ArtifactRoot.path + " already exists and holds something else")
        XCTAssertTrue(manager.startedDestinations.isEmpty)
        XCTAssertEqual(
            try FileManager.default.contentsOfDirectory(atPath: k3ArtifactRoot.path),
            ["tax-return-2025.pdf"])
    }

    func testAnArtifactFolderThisTransferAlreadyOwnsIsReused() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        try FileManager.default.createDirectory(
            at: k3ArtifactRoot, withIntermediateDirectories: true)
        try Data(#"{"source_repo":"moonshotai/Kimi-K3","files":372,"bytes":1}"#.utf8)
            .write(to: k3ArtifactRoot.appendingPathComponent("index.json"))
        let manager = AppDownloadManagerSpy(plan: plan, startJobID: DownloadJobID())
        let controller = DownloadController(entry: CatalogFixtures.kimiK3, manager: manager)

        let started = await controller.start(
            destination: root, scope: nil, options: DownloadOptions())

        XCTAssertTrue(started)
        XCTAssertEqual(manager.startedDestinations, [k3ArtifactRoot.path])
        XCTAssertNil(controller.operationError)
    }

    /// The sentence the sheet shows before Continue, for the exact case the
    /// operator hit.
    func testThePickerPreviewNamesTheFolderTheBytesWillGoIn() throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.deepseekV41Flash))
        let volume = URL(fileURLWithPath: "/Volumes/K3NVME", isDirectory: true)

        let layout = try XCTUnwrap(ArtifactFolderPolicy.resolve(picked: volume, plan: plan))

        XCTAssertEqual(
            layout.previewSentence,
            "Will be saved to /Volumes/K3NVME/DeepSeek-V4.1-Flash-1214-minirun")
        XCTAssertEqual(
            layout.chooserMessage,
            "Choose where to keep this model. Minirun creates a folder named "
                + "DeepSeek-V4.1-Flash-1214-minirun inside it.")
    }

    func testTheDestinationSheetShowsThePreviewAndTakesCapacityAgainstTheParent() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/DestinationPicker.swift"),
            encoding: .utf8)

        // The place is named, never shown as a path; capacity is taken against
        // the granted folder (never stepping above a directly-registered
        // artifact root), and a folder holding something else refuses.
        XCTAssertFalse(source.contains("previewSentence"))
        XCTAssertTrue(source.contains("spaceTarget(for: directory, layout:"))
        XCTAssertTrue(source.contains("layout?.state.allowsWriting"))
        XCTAssertTrue(source.contains("layout?.state.refusal"))
        XCTAssertFalse(source.contains("directly into the folder you confirm"))
    }

    func testVolumeShortcutCannotStartFromARawVolumesPath() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/DestinationPicker.swift"),
            encoding: .utf8)

        XCTAssertFalse(source.contains("appendingPathComponent(\"minirun\")"))
        XCTAssertFalse(source.contains("scope: nil"))
        XCTAssertFalse(source.contains(".downloadDestination"))
        XCTAssertFalse(source.contains("remembered:"))
        XCTAssertTrue(source.contains("switch FolderChooser.run("))
    }

    func testStorageSeparatesFolderAuthorityFromMountedDriveInventory() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let addSource = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/AddStorageLocation.swift"),
            encoding: .utf8)
        let storageSource = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/StorageSettingsView.swift"),
            encoding: .utf8)

        XCTAssertFalse(addSource.contains("Menu(\"Mounted drives\")"))
        XCTAssertTrue(storageSource.contains("MRSection(title: StorageCopy.folders)"))
        XCTAssertEqual(StorageCopy.folders, "Folders")
        XCTAssertFalse(storageSource.contains("Mounted drives"))
        XCTAssertFalse(storageSource.contains("Minirun can read only the folders"))
        XCTAssertTrue(storageSource.contains("model.refreshVolumes()"))
        XCTAssertTrue(storageSource.contains("model.installed.refresh()"))
        #if os(iOS)
            XCTAssertTrue(storageSource.contains(".refreshable"))
        #endif
        // Nothing spins at rest: a scan is a line of text, and the speed
        // test's bar is determinate.
        XCTAssertFalse(storageSource.contains("ProgressView()"))
        XCTAssertTrue(storageSource.contains("ProgressView(value:"))
    }

    func testAddingTheSameFolderTwiceSaysSoInsteadOfDoingNothing() async throws {
        let installed = makeInstalled()
        installed.addLocation(root)
        try await waitForScan(installed)
        installed.addLocation(root)
        XCTAssertEqual(installed.lastAddOutcome, .alreadyRegistered(path: root.path))
        XCTAssertEqual(installed.locationKeys.count, 1)
    }

    func testLocationAddRollsBackABookmarkThatCannotImmediatelyResolve() {
        let storage = ReauthorizingLocationStorage(failEveryResolve: true)
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger())

        installed.addLocation(root)

        XCTAssertFalse(installed.hasLocation)
        XCTAssertTrue(installed.lastAddOutcome?.isFailure ?? false)
        XCTAssertEqual(storage.forgetCount, 1)
        XCTAssertTrue(storage.pickerScope?.isReleased ?? false)
    }

    func testFreshPickerGrantReplacesBrokenBookmarkAtTheSamePath() {
        let storage = ReauthorizingLocationStorage(existingBrokenURL: root)
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger())

        installed.addLocation(root)

        XCTAssertEqual(installed.lastAddOutcome, .added(path: root.path))
        XCTAssertEqual(installed.locationKeys.count, 1)
        XCTAssertEqual(storage.forgetCount, 1)
        XCTAssertEqual(storage.rememberCount, 1)
    }

    /// Missing capacity is not zero capacity: a drive that did not answer says
    /// nothing, a full one says Full.
    func testCapacityCopyDistinguishesUnknownFromZeroAndUsesReadableUnits() {
        XCTAssertNil(StorageCapacityPresentation.available(nil))
        XCTAssertEqual(StorageCapacityPresentation.available(0), "Full")
        XCTAssertEqual(StorageCapacityPresentation.available(6_440_000_000), "6.44 GB available")
        XCTAssertEqual(StorageCapacityPresentation.available(512_000_000_000), "512 GB available")
        XCTAssertEqual(
            StorageCapacityPresentation.spokenAvailable(6_440_000_000),
            "\(MRFormat.spokenSize(6_440_000_000)) available")
        XCTAssertEqual(
            StorageVolumePresentation.systemImage(isInternal: true, isSelected: false),
            "internaldrive")
        XCTAssertEqual(
            StorageVolumePresentation.systemImage(isInternal: false, isSelected: false),
            "externaldrive")
        XCTAssertEqual(
            StorageVolumePresentation.systemImage(isInternal: false, isSelected: true),
            "externaldrive.fill")
    }

    func testProductByteCopyNeverTurnsMissingMetadataIntoZeroBytes() {
        XCTAssertEqual(MRFormat.publishedBytes(0), "not published")
        XCTAssertEqual(MRFormat.measuredBytes(nil), "not measured")
        XCTAssertEqual(MRFormat.measuredBytes(0), "not measured")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(0)), "0 MB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(999_999)), "<1 MB")
        XCTAssertEqual(MRFormat.bytesDecimal(UInt64(1_000_000)), "1.00 MB")
    }

    func testGeneralAndAboutCopyDoNotLeakImplementationDetails() {
        // About states the version and build in one line, the two figures the
        // bundle carries, and links its pages without printing their hosts.
        XCTAssertEqual(
            AboutPresentation.version(short: "0.7.1", build: "2026120603"),
            "Version 0.7.1 (2026120603)")
        XCTAssertEqual(AboutPresentation.websiteTitle, "Website")
        XCTAssertEqual(AboutPresentation.websiteURL.scheme, "https")
        XCTAssertEqual(AboutPresentation.websiteURL.host, "minirun.dev")
        XCTAssertEqual(AboutPresentation.privacyURL.path, "/privacy")
        XCTAssertEqual(AboutPresentation.termsURL.path, "/terms")
        XCTAssertEqual(GeneralSettingsCopy.newChats, "New chats")
        XCTAssertEqual(GeneralSettingsCopy.defaultModel, "Default model")
        XCTAssertFalse(ModelRunAvailability.runtimeUnavailable.productReason.contains("tokenizer"))
        XCTAssertFalse(ModelRunAvailability.runtimeUnavailable.productReason.contains("registry"))
        XCTAssertNil(ModelRunAvailability.available.productDetail)
        XCTAssertEqual(
            ModelRunAvailability.runtimeUnavailable.productDetail,
            ModelRunAvailability.runtimeUnavailable.productReason)
    }

    func testVolumeAssessmentsFollowTheCurrentOpenEndedCatalog() async throws {
        let storage = InMemoryLocationStorage()
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        let assessments = VolumeAssessments(
            storage: storage, catalog: empty, ledger: InMemoryAssessmentLedger())
        XCTAssertTrue(assessments.catalogModelIDs.isEmpty)

        let base = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let futureID = ModelID.discoveredHuggingFaceRepository("example/Future-minirun")
        let future = ModelDescriptor(
            id: futureID, displayName: "Future Model",
            architecture: base.architecture, layout: base.layout,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "example/Future-minirun",
                    revision: String(repeating: "a", count: 40))),
            payloadBytes: 1_000_000, metadataBytes: 1_000,
            payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: 1_000_000, minimumBudgetBytes: nil,
            runner: .none, licenseName: "test",
            licenseAcknowledgementRequired: false, notes: [])
        let live = ModelCatalogSnapshot(generatedAt: Date(), origin: .live, models: [future])
        assessments.updateCatalog(live)
        XCTAssertEqual(assessments.catalogModelIDs, [futureID])

        let key = StorageKey(InstalledModels.locationKeyPrefix + "assessment")
        try storage.remember(root, as: key)
        await assessments.assess(key: key, scan: nil, workloads: [:])

        let report = try XCTUnwrap(assessments.report(forLocationPath: root.path))
        XCTAssertEqual(report.verdicts.map(\.fit.model), [futureID])
        XCTAssertFalse(report.verdicts.contains { $0.fit.model == .kimiK3 })
    }

    func testProductMemorySurfacesDoNotEmbedArchivedExperimentNarrative() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let files = [
            "Sources/DesignSystem/Components/MemoryNotice.swift",
            "Sources/Screens/MemoryDialView.swift",
        ]
        let productSource = try files.map {
            try String(contentsOf: appRoot.appendingPathComponent($0), encoding: .utf8)
        }.joined(separator: "\n")
        let archivedFragments = [
            "11.31", "83.09", "71.78", "18.2", "arms C", "arms D", "0.230", "1.000",
            "Show the arithmetic", "Memory details",
        ]

        for fragment in archivedFragments {
            XCTAssertFalse(
                productSource.localizedCaseInsensitiveContains(fragment),
                "product memory surfaces must not expose archived experiment text: \(fragment)")
        }
    }

    func testModelDetailDoesNotRenderBundledEngineeringNotes() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/ModelDetailView.swift"),
            encoding: .utf8)

        XCTAssertFalse(source.contains("notes(entry)"))
        XCTAssertFalse(source.contains("descriptor.notes"))
        XCTAssertFalse(source.contains("Panel(title: \"Notes\")"))
    }

    func testACopysStateKeepsCompletenessAndCheckingSeparate() {
        let incomplete = discoveredArtifact(
            files: 3, expectedFiles: 5, verification: .fullyVerified)
        XCTAssertEqual(ModelCopyState.state(of: incomplete), .incomplete)

        let unverified = discoveredArtifact(
            files: 5, expectedFiles: 5, verification: .unverified)
        XCTAssertEqual(ModelCopyState.state(of: unverified), .needsCheck)
        XCTAssertEqual(ModelCopyState.needsCheck.word, "Needs a file check")
        XCTAssertNil(ModelCopyState.ready.word)
    }

    // MARK: - It has to survive a relaunch

    /// A relaunch, as far as the storage layer is concerned, is a fresh
    /// `StorageManager` over the same defaults. The bookmark is minted for a
    /// directory inside this process's own container, which is what a sandboxed
    /// test may bookmark without a user having picked it; the user-picked case
    /// is the same call and is covered on the device record.
    func testAGrantedLocationIsStillThereAfterARelaunch() throws {
        let suiteName = "minirun.tests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let container = try containerDirectory()
        defer { try? FileManager.default.removeItem(at: container) }

        let key = StorageKey(InstalledModels.locationKeyPrefix + "relaunch")
        let before = makeStorage(defaults)
        let bookmark = try before.remember(container, as: key)
        XCTAssertEqual(bookmark.recordedPath, container.path)

        // Nothing is carried over but the defaults — the same thing a relaunch
        // carries over.
        let after = makeStorage(defaults)
        XCTAssertEqual(after.knownLocations(), [key])
        XCTAssertEqual(after.bookmark(key)?.recordedPath, container.path)

        let scope = try after.resolve(key)
        defer { scope.release() }
        XCTAssertEqual(scope.url.resolvingSymlinksInPath(), container.resolvingSymlinksInPath())

        // And an `InstalledModels` built over it — which is what the app does on
        // launch — sees the location without anybody adding it again.
        let installed = InstalledModels(
            storage: after, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger())
        XCTAssertTrue(installed.hasLocation)
        XCTAssertEqual(installed.locationKeys, [key])

        after.forget(key)
    }

    // MARK: - What a stopped download left on the drive

    /// The defect, in one test: a cancelled job kept telling the person that
    /// files remained after every one of them had been deleted. The figure
    /// comes from a look at the drive, and a drive with nothing on it means
    /// there is no download to show at all.
    func testAStoppedDownloadCountsTheFilesThatAreThereAndThenIsGoneWhenTheyAre()
        async throws
    {
        let plan = makeSmallPlan()
        let destination = root.appendingPathComponent("transfer", isDirectory: true)
        try writePlanFile(plan.files[0], bytes: 512, in: destination)
        try writePartFile(plan.files[1], bytes: 40, in: destination)
        let controller = makeStoppedController(plan: plan, destination: destination, state: .cancelled)

        await controller.reconcileKeptFiles()

        let kept = try XCTUnwrap(controller.keptFiles)
        XCTAssertEqual(kept.completeFileCount, 1)
        XCTAssertEqual(kept.partialBytes, 40)
        let remains = TransferRemains.resolve(kept, destinationPath: destination.path)
        XCTAssertEqual(remains, .kept(completeFiles: 1, partialFiles: 1, bytes: 552))
        let phase = try XCTUnwrap(
            DownloadPhase.resolve(controller.state, remains: remains, driveName: "K3NVME"))
        XCTAssertEqual(phase, .paused(bytes: 552, total: plan.totalBytes))
        XCTAssertEqual(DownloadWords.action(phase), .resume(isEnabled: true))

        try FileManager.default.removeItem(at: destination)
        await controller.reconcileKeptFiles()

        let after = TransferRemains.resolve(controller.keptFiles, destinationPath: destination.path)
        XCTAssertEqual(after, .nothingKept)
        XCTAssertNil(DownloadPhase.resolve(controller.state, remains: after, driveName: nil))
        XCTAssertEqual(DownloadWords.action(nil), .download)
    }

    /// A download on a drive that went away says which drive, and Resume
    /// waits for it to come back.
    func testADownloadOnAnUnpluggedDriveWaitsForTheDrive() async throws {
        let plan = makeSmallPlan()
        let destination = URL(
            fileURLWithPath: "/Volumes/minirun-absent-\(UUID().uuidString)/artifact",
            isDirectory: true)
        let controller = makeStoppedController(
            plan: plan, destination: destination, state: .cancelled)

        await controller.reconcileKeptFiles()

        let remains = TransferRemains.resolve(controller.keptFiles, destinationPath: destination.path)
        guard case .driveNotConnected = remains else {
            return XCTFail("expected a disconnected drive, got \(remains)")
        }
        let snapshot = ProgressSnapshot.empty(totalBytes: plan.totalBytes, filesTotal: 2)
        let phase = try XCTUnwrap(
            DownloadPhase.resolve(
                .interrupted(snapshot, reason: .volumeDisappeared("K3NVME")), remains: remains,
                driveName: "K3NVME"))
        XCTAssertEqual(DownloadWords.action(phase), .resume(isEnabled: false))
        XCTAssertEqual(
            DownloadWords.notice(phase)?.text,
            "K3NVME was disconnected. Reconnect it to continue.")
        XCTAssertEqual(DownloadWords.rowLine(phase).text, "K3NVME not connected")
        XCTAssertTrue(DownloadWords.rowLine(phase).needsPerson)

        let back = try XCTUnwrap(
            DownloadPhase.resolve(
                .interrupted(snapshot, reason: .volumeDisappeared("K3NVME")),
                remains: .kept(completeFiles: 1, partialFiles: 0, bytes: 512),
                driveName: "K3NVME"))
        XCTAssertEqual(DownloadWords.action(back), .resume(isEnabled: true))
    }

    /// A folder the app cannot open is fixed by choosing it again.
    func testAnUnreadableDownloadFolderAsksForTheFolder() throws {
        let snapshot = ProgressSnapshot.empty(totalBytes: 1000, filesTotal: 2)
        let phase = try XCTUnwrap(
            DownloadPhase.resolve(
                .interrupted(snapshot, reason: .transfer("EACCES")),
                remains: .unreadable(reason: "the destination directory is not readable"),
                driveName: nil))
        XCTAssertEqual(DownloadWords.action(phase), .chooseFolder)
        XCTAssertEqual(DownloadWords.action(phase)?.title, "Choose Folder…")
        XCTAssertEqual(DownloadWords.notice(phase)?.text, "Minirun can't open the download folder.")
    }

    /// A job that has not stopped has no business showing kept-file counts:
    /// its bytes are moving, and the page shows the live progress instead.
    func testARunningTransferKeepsNoReconciliation() async throws {
        let plan = makeSmallPlan()
        let destination = root.appendingPathComponent("running", isDirectory: true)
        try writePlanFile(plan.files[0], bytes: 512, in: destination)
        let controller = makeStoppedController(
            plan: plan, destination: destination, state: .paused)

        await controller.reconcileKeptFiles()

        XCTAssertNil(controller.keptFiles)
        XCTAssertEqual(
            TransferRemains.resolve(nil, destinationPath: destination.path), .checking)
        XCTAssertFalse(TransferRemains.checking.allowsResume)
    }

    /// Every state on the row and the page, with its words and its one action,
    /// as the brief's tables give them.
    func testEachDownloadStateHasItsWordsAndItsOneAction() {
        let total: UInt64 = 517_000_000_000
        let cases: [(DownloadPhase, String, String?, DownloadAction?)] = [
            (.starting, "Starting…", nil, .cancel),
            (
                .downloading(bytes: 47_600_000_000, total: total, secondsLeft: 4 * 3600),
                "Downloading, about 4 hours left", nil, .pause
            ),
            (.downloading(bytes: 1_000_000_000, total: total, secondsLeft: nil), "Downloading", nil, .pause),
            (
                .paused(bytes: 32_500_000_000, total: 64_000_000_000),
                "Paused, 32.50 GB of 64.0 GB", nil, .resume(isEnabled: true)
            ),
            (
                .interrupted(bytes: 1, total: total, cause: .noInternet),
                "No internet connection", "No internet connection.", .resume(isEnabled: true)
            ),
            (
                .interrupted(bytes: 1, total: total, cause: .driveFull(drive: "K3NVME", short: 6_200_000_000)),
                "K3NVME is full", "K3NVME is full. Free up 6.20 GB to continue.",
                .resume(isEnabled: true)
            ),
            (
                .interrupted(bytes: 1, total: total, cause: .tooHot), "This iPhone is too hot",
                "This iPhone is too hot. Let it cool, then resume.", .resume(isEnabled: true)
            ),
            (
                .interrupted(bytes: 1, total: total, cause: .other), "Download stopped",
                "The download stopped.", .resume(isEnabled: true)
            ),
            (.checking(checked: 12, total: 624, fraction: 0.02), "Checking files…", nil, .stopChecking),
            (
                .needsDownloadAgain(files: 3), "3 files need downloading again",
                "3 files didn't download correctly.", .downloadAgain
            ),
            (.failed(bytes: nil, total: 0), "Download failed", "Download failed.", .tryAgain),
            (.removing, "Removing…", nil, nil),
        ]
        for (phase, row, notice, action) in cases {
            XCTAssertEqual(DownloadWords.rowLine(phase, device: "iPhone").text, row, "\(phase)")
            XCTAssertEqual(DownloadWords.notice(phase, device: "iPhone")?.text, notice, "\(phase)")
            XCTAssertEqual(DownloadWords.action(phase), action, "\(phase)")
        }
        XCTAssertEqual(
            [DownloadAction.download, .cancel, .pause, .resume(isEnabled: true), .stopChecking,
             .downloadAgain, .tryAgain, .chooseFolder].map(\.title),
            ["Download", "Cancel", "Pause", "Resume", "Stop Checking", "Download Again",
             "Try Again", "Choose Folder…"])
        XCTAssertEqual(
            DownloadWords.figure(.downloading(bytes: 47_600_000_000, total: total, secondsLeft: nil))
                .map { [$0.value, $0.detail] },
            ["47.60 GB", "of 517 GB"])
        XCTAssertEqual(
            DownloadWords.caption(.downloading(bytes: 1, total: total, secondsLeft: 4 * 3600)),
            "About 4 hours left")
        XCTAssertEqual(
            DownloadWords.caption(.checking(checked: 12, total: 624, fraction: 0.02)),
            "Checking files, 12 of 624")
        XCTAssertEqual(
            DownloadWords.spokenRowLine(.downloading(bytes: 9, total: 100, secondsLeft: nil)),
            "Downloading, 9 percent")
        for (phase, _, _, _) in cases {
            for text in [DownloadWords.rowLine(phase).text, DownloadWords.notice(phase)?.text ?? ""] {
                XCTAssertFalse(text.contains("\u{2014}"), text)
                XCTAssertFalse(text.localizedCaseInsensitiveContains("verif"), text)
                XCTAssertFalse(text.localizedCaseInsensitiveContains("transfer"), text)
            }
        }
    }

    /// Each screen's running figure, the download on the model page and on
    /// its row, and the update on the model page, has two decimals in its
    /// unit, the whole three significant digits (owner, 2026-12-11): 10 MB
    /// more is a new figure above 10 GB.
    func testEachRunningFigureMovesInStepsOfTenMegabytes() {
        let total: UInt64 = 18_600_000_000
        let download = DownloadWords.figure(
            .downloading(bytes: 12_434_000_000, total: total, secondsLeft: nil))
        XCTAssertEqual(download?.value, "12.43 GB")
        XCTAssertEqual(download?.detail, "of 18.6 GB")
        XCTAssertEqual(download?.spoken, "12.43 gigabytes of 18.6 gigabytes")
        XCTAssertNotEqual(
            DownloadWords.figure(.downloading(bytes: 12_444_000_000, total: total, secondsLeft: nil))?
                .value, download?.value)
        XCTAssertEqual(
            DownloadWords.figure(.paused(bytes: 12_434_000_000, total: total))?.value, "12.43 GB")
        XCTAssertEqual(
            DownloadWords.rowLine(.paused(bytes: 12_434_000_000, total: total)).text,
            "Paused, 12.43 GB of 18.6 GB")
        let update = DownloadWords.runningFigure(12_434_000_000, of: total)
        XCTAssertEqual(update.value, "12.43 GB")
        XCTAssertEqual(update.detail, "of 18.6 GB")
        XCTAssertEqual(update.spoken, "12.43 gigabytes of 18.6 gigabytes")
    }

    /// The bar under a stopped download is drawn from bytes that were counted,
    /// or not at all.
    func testTheStoppedBarIsDrawnOnlyFromCountedBytes() {
        XCTAssertEqual(DownloadPhase.paused(bytes: 250, total: 1000).fraction, 0.25)
        XCTAssertNil(DownloadPhase.paused(bytes: nil, total: 1000).fraction)
        XCTAssertNil(DownloadWords.figure(.paused(bytes: nil, total: 1000)))
    }

    /// The model page shows the download in its own block, with Show Files
    /// and Remove Download in the More menu, and without the old record list.
    func testTheModelPageCarriesTheDownloadAndNoTransferRecords() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: appRoot.appendingPathComponent("Sources/Screens/ModelDetailView.swift"),
            encoding: .utf8)

        XCTAssertTrue(source.contains("ModelDownloadBlock(modelID: modelID)"))
        XCTAssertTrue(source.contains("DownloadFilesView(modelID: modelID)"))
        XCTAssertTrue(source.contains("DownloadMenuItems("))
        XCTAssertTrue(source.contains(".removeDownloadConfirmation("))
        XCTAssertFalse(source.contains("Transfer details"))
        XCTAssertFalse(source.contains("Earlier transfers"))
        XCTAssertFalse(source.contains("Forget"))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: appRoot.appendingPathComponent("Sources/Screens/DownloadsView.swift").path))
    }

    // MARK: - A stopped download of an earlier release

    private func v41Plan(_ descriptor: ModelDescriptor) throws -> DownloadPlan {
        let files = [
            RepoFile(
                path: "layers00/layers00-w1.bin", sizeBytes: 512,
                digest: .sha256(hex: String(repeating: "a", count: 64)), isPayload: true),
            RepoFile(
                path: "layers00/layers00-w2.bin", sizeBytes: 2048,
                digest: .sha256(hex: String(repeating: "b", count: 64)), isPayload: true),
        ]
        return DownloadPlan(
            model: descriptor.id, repo: try XCTUnwrap(descriptor.source.repo), files: files,
            index: nil, reconciliation: IndexReconciliation.between(files: files, claim: nil))
    }

    /// A V4.1 download that stopped as `state` in `<drive>/<repository name>`
    /// with one of its two files kept, restored in an App whose catalogue lists
    /// 1214. The manager plans 1214 whenever it is asked to plan.
    private func stoppedV41Download(
        of descriptor: ModelDescriptor, as state: DownloadJobSummary.JobState,
        in name: String? = nil
    ) async throws -> (model: AppModel, manager: AppDownloadManagerSpy, plan: DownloadPlan, folder: URL) {
        let listed = try XCTUnwrap(
            CatalogFixtures.snapshot.descriptor(.deepseekV41Flash))
        let plan = try v41Plan(descriptor)
        let drive = root.appendingPathComponent("drive-\(UUID().uuidString)", isDirectory: true)
        let folder = drive.appendingPathComponent(
            try name ?? XCTUnwrap(ArtifactFolderPolicy.subfolderName(for: plan.repo)),
            isDirectory: true)
        try writePlanFile(plan.files[0], bytes: 512, in: folder)
        let saved = makeDownloadJobState(
            plan: plan, destination: folder, bookmark: Data("saved".utf8), runState: state)
        let store = InMemoryDownloadStateStore()
        try store.save(saved)
        let manager = AppDownloadManagerSpy(
            plan: try v41Plan(listed),
            restoreReport: DownloadRestoreReport(restoredJobs: [saved.job]),
            summaries: [makeDownloadSummary(state: saved, reportedState: state)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())
        model.installed.addLocation(drive)
        try await waitUntil {
            !model.installed.isScanning
                && !RegisteredDestinationCandidate.mounted(installed: model.installed).isEmpty
        }
        await model.restoreDownloads()
        XCTAssertEqual(model.download(.deepseekV41Flash)?.jobID, saved.job)
        XCTAssertEqual(model.download(.deepseekV41Flash)?.state.hasStopped, true)
        return (model, manager, plan, folder)
    }

    private func assertAStopped1017DownloadGoesOn(
        _ state: DownloadJobSummary.JobState, action: DownloadAction
    ) async throws {
        let earlier = RetainedPublications.deepseekV41Flash1017
        let (model, manager, plan, folder) = try await stoppedV41Download(
            of: earlier.descriptor, as: state)
        XCTAssertEqual(DownloadWords.action(model.downloadPhase(of: .deepseekV41Flash)), action)
        let stopped = try XCTUnwrap(model.download(.deepseekV41Flash)?.jobID)
        XCTAssertEqual(
            model.downloadRemovalName(.job(stopped)), earlier.descriptor.displayName,
            "Remove Download names the release it deletes")

        let resumed = await DownloadResumption.resume(.deepseekV41Flash, in: model)

        XCTAssertTrue(resumed)
        XCTAssertEqual(manager.startedPlans.map(\.repo), [plan.repo], "its own plan goes on")
        XCTAssertEqual(manager.startedPlans.first?.files.map(\.path), plan.files.map(\.path))
        XCTAssertEqual(
            manager.startedDestinations.map { URL(fileURLWithPath: $0).standardizedFileURL.path },
            [folder.standardizedFileURL.path], "in its own folder")
        XCTAssertTrue(manager.plannedModels.isEmpty, "1214 is not planned")
        XCTAssertEqual(model.download(.deepseekV41Flash)?.plan?.repo, plan.repo)
        XCTAssertNotEqual(model.download(.deepseekV41Flash)?.jobID, stopped)
        XCTAssertEqual(model.downloadJobs(for: .deepseekV41Flash).count, 1)
    }

    func testResumingACancelled1017DownloadGoesOnInItsOwnFolder() async throws {
        try await assertAStopped1017DownloadGoesOn(.cancelled, action: .resume(isEnabled: true))
    }

    func testTryingAFailed1017DownloadAgainGoesOnInItsOwnFolder() async throws {
        try await assertAStopped1017DownloadGoesOn(.failed, action: .tryAgain)
    }

    /// A copy completed where it was found can be deeper than a new download
    /// goes, under another name. Its download resumes there too.
    func testResumingACancelled1017DownloadInAFolderOfAnotherNameStaysThere() async throws {
        let (model, manager, plan, folder) = try await stoppedV41Download(
            of: RetainedPublications.deepseekV41Flash1017.descriptor, as: .cancelled,
            in: "Models/V4.1 autumn")

        let resumed = await DownloadResumption.resume(.deepseekV41Flash, in: model)

        XCTAssertTrue(resumed)
        XCTAssertEqual(manager.startedPlans.map(\.repo), [plan.repo])
        XCTAssertEqual(
            manager.startedDestinations.map { URL(fileURLWithPath: $0).standardizedFileURL.path },
            [folder.standardizedFileURL.path])
    }

    /// When the start is refused the 1017 download is still there to resume,
    /// and once it is gone the model's next download is the listed release.
    func testAContinued1017PlanIsNeverTheModelsNextDownload() async throws {
        let (model, manager, plan, _) = try await stoppedV41Download(
            of: RetainedPublications.deepseekV41Flash1017.descriptor, as: .cancelled)
        manager.startError = .destinationNotWritable(path: root.path, reason: "EACCES")
        let stopped = try XCTUnwrap(model.download(.deepseekV41Flash)?.jobID)

        let resumed = await DownloadResumption.resume(.deepseekV41Flash, in: model)

        XCTAssertFalse(resumed)
        XCTAssertEqual(model.download(.deepseekV41Flash)?.jobID, stopped)
        XCTAssertEqual(model.prepareDownload(for: .deepseekV41Flash)?.plan?.repo, plan.repo)

        model.forgetDownloadJob(stopped)
        let next = try XCTUnwrap(model.prepareDownload(for: .deepseekV41Flash))
        XCTAssertNil(next.plan)
        await next.resolvePlan()
        XCTAssertEqual(
            next.plan?.repo,
            CatalogFixtures.snapshot.descriptor(.deepseekV41Flash)?.source.repo)
    }

    /// A stopped download of the listed release is planned again, as before.
    func testResumingACancelledDownloadOfTheListedReleasePlansItAgain() async throws {
        let listed = try XCTUnwrap(CatalogFixtures.snapshot.descriptor(.deepseekV41Flash))
        let (model, manager, plan, folder) = try await stoppedV41Download(
            of: listed, as: .cancelled)
        let stopped = try XCTUnwrap(model.download(.deepseekV41Flash)?.jobID)
        XCTAssertNil(model.downloadRemovalName(.job(stopped)))

        let resumed = await DownloadResumption.resume(.deepseekV41Flash, in: model)

        XCTAssertTrue(resumed)
        XCTAssertEqual(manager.plannedModels.map(\.source.repo), [plan.repo])
        XCTAssertEqual(
            manager.startedDestinations.map { URL(fileURLWithPath: $0).standardizedFileURL.path },
            [folder.standardizedFileURL.path])
    }

    /// A stopped download of the listed release inside a custom-named or nested
    /// folder preserves its plan for `downloadPlanForPresentation` (Show Files /
    /// Copy Report) and computes remaining bytes in `DestinationProbe`, while
    /// `completingCopy: false` returns nil even when a stopped download exists.
    func testStoppedCustomNamedListedDownloadPreservesPlanAndRespectsCompletingCopyFalse()
        async throws
    {
        let listed = try XCTUnwrap(CatalogFixtures.snapshot.descriptor(.deepseekV41Flash))
        let (model, _, plan, folder) = try await stoppedV41Download(
            of: listed, as: .cancelled, in: "Models/v41-custom")

        // Write one of the planned files so kept bytes > 0 and remaining < total.
        try writePlanFile(plan.files[0], bytes: Int(plan.files[0].sizeBytes), in: folder)
        let kept = KeptFiles.measuring(plan, in: folder).bytes
        XCTAssertGreaterThan(kept, 0)
        XCTAssertLessThan(kept, plan.totalBytes)

        let continuation = try XCTUnwrap(
            model.downloadContinuation(for: .deepseekV41Flash, completingCopy: true))
        XCTAssertEqual(continuation.plan, plan)
        XCTAssertEqual(
            continuation.folder.standardizedFileURL.path, folder.standardizedFileURL.path)

        // Presentation plan stays non-nil for Show Files / Copy Report, and
        // DestinationProbe prices only remaining bytes.
        XCTAssertEqual(model.downloadPlanForPresentation(.deepseekV41Flash), plan)
        let probe = DestinationProbe(model: model, modelID: .deepseekV41Flash)
        XCTAssertEqual(probe.remainingBytes(at: folder), plan.totalBytes - kept)

        // Explicit listed-release download (`completingCopy: false`) must never
        // be redirected to the stopped download.
        XCTAssertNil(model.downloadContinuation(for: .deepseekV41Flash, completingCopy: false))

        // Same for a stopped earlier-release (1017) download.
        let (model1017, _, _, _) = try await stoppedV41Download(
            of: RetainedPublications.deepseekV41Flash1017.descriptor, as: .cancelled)
        XCTAssertNotNil(model1017.downloadContinuation(for: .deepseekV41Flash, completingCopy: true))
        XCTAssertNil(model1017.downloadContinuation(for: .deepseekV41Flash, completingCopy: false))
    }

    // MARK: - An incomplete copy with no download record

    /// A V4.1 copy in `<drive>/<name>` that holds its index and the first of its
    /// two payload files, as the scan finds it after a reinstall. The manager
    /// can plan its publication and the listed one.
    private func incompleteV41Copy(
        of descriptor: ModelDescriptor, sourceRepository: String, sourceRevision: String,
        in name: String
    ) async throws -> (
        model: AppModel, manager: AppDownloadManagerSpy, storage: InMemoryLocationStorage,
        plan: DownloadPlan, folder: URL, drive: URL
    ) {
        let index = Data(
            #"{"source_repo":"\#(sourceRepository)","source_revision":"\#(sourceRevision)","total_bytes":2560,"units":[]}"#
                .utf8)
        let payload = try v41Plan(descriptor)
        let files =
            [
                RepoFile(
                    path: "index.json", sizeBytes: UInt64(index.count),
                    digest: .sha256(hex: FileDigestComputer.sha256(of: index)), isPayload: false)
            ] + payload.files
        let plan = DownloadPlan(
            model: descriptor.id, repo: payload.repo, files: files, index: nil,
            reconciliation: IndexReconciliation.between(files: files, claim: nil))
        let drive = root.appendingPathComponent("drive-\(UUID().uuidString)", isDirectory: true)
        let folder = drive.appendingPathComponent(name, isDirectory: true)
        try writePlanFile(plan.files[1], bytes: 512, in: folder)
        try index.write(to: folder.appendingPathComponent("index.json"))

        let listed = try XCTUnwrap(CatalogFixtures.snapshot.descriptor(.deepseekV41Flash))
        let manager = AppDownloadManagerSpy(plan: try v41Plan(listed))
        manager.plansByRepository[plan.repo.repoID] = plan
        let storage = InMemoryLocationStorage()
        let model = makeDownloadAppModel(
            manager: manager, stateStore: InMemoryDownloadStateStore(), storage: storage)
        // A second place with room, which must not be offered for missing files.
        let other = root.appendingPathComponent("other", isDirectory: true)
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        model.installed.addLocation(other)
        model.installed.addLocation(drive)
        try await waitUntil {
            !model.installed.isScanning
                && RegisteredDestinationCandidate.mounted(installed: model.installed).count == 2
                && model.installed.isInstalled(.deepseekV41Flash)
        }
        await model.restoreDownloads()
        XCTAssertNil(model.download(.deepseekV41Flash)?.jobID)
        XCTAssertEqual(
            ModelPagePresentation.primary(
                for: ModelPagePresentation.state(of: .deepseekV41Flash, in: model)),
            .downloadMissing)
        return (model, manager, storage, plan, folder, drive)
    }

    /// Download Missing Files on an earlier release's copy: that release, in
    /// the copy's own folder, and only what is not there.
    private func assertMissingFilesComeFrom(
        _ earlier: RetainedPublication, in name: String
    ) async throws {
        let id = ModelID.deepseekV41Flash
        let (model, manager, storage, plan, folder, drive) = try await incompleteV41Copy(
            of: earlier.descriptor, sourceRepository: earlier.sourceRepository,
            sourceRevision: earlier.sourceRevision, in: name)
        let probe = DestinationProbe(model: model, modelID: id)
        let onDisk = UInt64(512) + plan.files[0].sizeBytes

        // The sheet, before the release's file list is here and after.
        XCTAssertEqual(probe.displayName, earlier.descriptor.displayName)
        XCTAssertFalse(probe.choosesPlace)
        XCTAssertEqual(
            probe.candidates.map { $0.url.standardizedFileURL.path },
            [drive.standardizedFileURL.path], "only the place the copy is in")
        let place = try XCTUnwrap(probe.candidates.first)
        XCTAssertEqual(
            probe.remainingBytes(at: probe.layout(for: place.url)?.directory),
            earlier.descriptor.totalBytes - onDisk)
        await model.planMissingFiles(of: id)
        let layout = try XCTUnwrap(probe.layout(for: place.url))
        XCTAssertEqual(layout.directory.path, folder.standardizedFileURL.path)
        XCTAssertEqual(layout.state, .reusable)
        XCTAssertEqual(probe.publishedBytes, plan.totalBytes)
        XCTAssertEqual(probe.remainingBytes(at: layout.directory), 2048)
        let left = "\(MRFormat.size(UInt64(2048))) left to download, 4-bit"
        XCTAssertEqual(probe.sizeLine(selected: nil), left, "said before a place is selected")
        XCTAssertEqual(probe.sizeLine(selected: place.url), left)
        XCTAssertEqual(probe.verdict(at: place.url)?.canTakeDownload, true)
        XCTAssertEqual(storage.bytesAskedFor, 2048, "the space check asks for what is missing")

        // Download.
        let destination = try DownloadDestinationAuthorization.authorize(
            registered: place.key, storage: model.storage)
        let download = try XCTUnwrap(model.prepareDownload(for: id))
        let started = await download.start(
            destination: destination.directory, scope: destination.scope,
            options: DownloadOptions())
        XCTAssertTrue(started, download.operationError ?? "")
        XCTAssertEqual(manager.startedPlans.map(\.repo), [plan.repo])
        XCTAssertEqual(
            manager.startedDestinations.map { URL(fileURLWithPath: $0).standardizedFileURL.path },
            [folder.standardizedFileURL.path])
        XCTAssertEqual(
            KeptFiles.measuring(plan, in: folder).completeBytes, onDisk, "nothing kept was touched")
        XCTAssertEqual(
            manager.plannedModels.compactMap(\.source.repo?.repoID), [plan.repo.repoID],
            "the listed release is never planned")
    }

    func testMissingFilesOfA1017CopyComeFrom1017() async throws {
        try await assertMissingFilesComeFrom(
            RetainedPublications.deepseekV41Flash1017, in: "DeepSeek-V4.1-Flash-1017-minirun")
    }

    /// The original, in a folder a person moved and renamed.
    func testMissingFilesOfAnOriginalCopyComeFromTheOriginal() async throws {
        try await assertMissingFilesComeFrom(
            RetainedPublications.deepseekV41FlashOriginal, in: "Models/V4.1 original")
    }

    /// A 1017 copy on a drive that takes no writes: the sheet offers the listed
    /// release, which goes to another place, and the copy stays as it is.
    func testACopyWhosePlaceTakesNoFilesLeavesTheListedReleaseToDownload() async throws {
        let id = ModelID.deepseekV41Flash
        let listed = try XCTUnwrap(CatalogFixtures.snapshot.descriptor(id))
        let earlier = RetainedPublications.deepseekV41Flash1017
        let (model, manager, storage, plan, folder, drive) = try await incompleteV41Copy(
            of: earlier.descriptor, sourceRepository: earlier.sourceRepository,
            sourceRevision: earlier.sourceRevision, in: "DeepSeek-V4.1-Flash-1017-minirun")
        await model.planMissingFiles(of: id)
        let kept = KeptFiles.measuring(plan, in: folder).completeBytes
        var probe = DestinationProbe(model: model, modelID: id)
        XCTAssertNil(probe.listedAlternative, "the copy's place has room")

        storage.readOnlyPath = drive.standardizedFileURL.path
        XCTAssertEqual(probe.candidates.map { probe.verdict(at: $0.url) }, [.readOnly])
        XCTAssertEqual(probe.listedAlternative?.displayName, listed.displayName)

        probe.completesCopy = false
        XCTAssertNil(probe.listedAlternative)
        XCTAssertTrue(probe.choosesPlace)
        XCTAssertEqual(probe.displayName, listed.displayName)
        XCTAssertEqual(probe.sizeLine(selected: nil), "\(MRFormat.size(listed.totalBytes)), 4-bit")
        let open = probe.candidates.filter { probe.verdict(at: $0.url)?.canTakeDownload == true }
        XCTAssertEqual(probe.candidates.count, 2)
        XCTAssertEqual(open.map(\.url.lastPathComponent), ["other"])

        let place = try XCTUnwrap(open.first)
        let layout = try XCTUnwrap(probe.layout(for: place.url))
        let destination = try DownloadDestinationAuthorization.authorize(
            registered: place.key, storage: model.storage)
        let download = try XCTUnwrap(model.prepareDownload(for: id, completingCopy: false))
        let started = await download.start(
            destination: destination.directory, scope: destination.scope,
            options: DownloadOptions())
        XCTAssertTrue(started, download.operationError ?? "")
        XCTAssertEqual(manager.startedPlans.map(\.repo), [listed.source.repo])
        XCTAssertEqual(
            manager.startedDestinations.map { URL(fileURLWithPath: $0).standardizedFileURL.path },
            [layout.directory.standardizedFileURL.path])
        XCTAssertEqual(KeptFiles.measuring(plan, in: folder).completeBytes, kept)
    }

    /// Once the copy is gone, the plan that would have completed it is not used:
    /// not for a copy that left since the scan, and not for the model's next
    /// download, which is the listed release.
    func testAPlanForMissingFilesIsNeverTheModelsNextDownload() async throws {
        let id = ModelID.deepseekV41Flash
        let earlier = RetainedPublications.deepseekV41Flash1017
        let (model, manager, _, _, folder, drive) = try await incompleteV41Copy(
            of: earlier.descriptor, sourceRepository: earlier.sourceRepository,
            sourceRevision: earlier.sourceRevision, in: "DeepSeek-V4.1-Flash-1017-minirun")
        await model.planMissingFiles(of: id)
        let download = try XCTUnwrap(model.prepareDownload(for: id))
        try FileManager.default.removeItem(at: folder)

        let started = await download.start(
            destination: drive, scope: nil, options: DownloadOptions())
        XCTAssertFalse(started)
        XCTAssertTrue(manager.startedPlans.isEmpty, "1017 is not fetched again from zero")
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))

        model.installed.refresh()
        try await waitUntil {
            !model.installed.isScanning && !model.installed.isInstalled(id)
        }
        XCTAssertNil(model.downloadContinuation(for: id))
        let next = try XCTUnwrap(model.prepareDownload(for: id))
        await next.resolvePlan()
        XCTAssertEqual(
            next.plan?.repo, CatalogFixtures.snapshot.descriptor(id)?.source.repo)
        XCTAssertTrue(DestinationProbe(model: model, modelID: id).choosesPlace)
    }

    /// An incomplete copy of the listed release is completed as before.
    func testMissingFilesOfAListedCopyArePlannedFromTheListing() async throws {
        let id = ModelID.deepseekV41Flash
        let listed = try XCTUnwrap(CatalogFixtures.snapshot.descriptor(id))
        let release = DeepSeekV41Release.release1214
        let (model, _, _, _, folder, drive) = try await incompleteV41Copy(
            of: listed, sourceRepository: release.sourceRepository,
            sourceRevision: release.sourceRevision, in: "DeepSeek-V4.1-Flash-1214-minirun")
        let probe = DestinationProbe(model: model, modelID: id)

        XCTAssertNil(model.downloadContinuation(for: id))
        XCTAssertEqual(probe.candidates.count, 2)
        XCTAssertTrue(probe.choosesPlace)
        XCTAssertEqual(probe.displayName, listed.displayName)
        XCTAssertEqual(
            probe.layout(for: drive)?.directory.path, folder.standardizedFileURL.path)
        XCTAssertNil(try XCTUnwrap(model.prepareDownload(for: id)).plan)
    }

    /// A custom-named or Finder-deduplicated incomplete copy of the listed
    /// release inside a registered parent drive resumes directly in its own
    /// folder, prices only missing bytes, never shows "Download <same> Instead",
    /// and never creates a sibling `<RepoSlug>-minirun` folder.
    func testMissingFilesOfACustomNamedListedCopyInsideParentDriveResumesInPlace() async throws {
        let id = ModelID.deepseekV41Flash
        let listed = try XCTUnwrap(CatalogFixtures.snapshot.descriptor(id))
        let release = DeepSeekV41Release.release1214
        for customName in ["v41-custom", "DeepSeek-V4.1-Flash-1214-minirun 2"] {
            let (model, manager, storage, plan, folder, drive) = try await incompleteV41Copy(
                of: listed, sourceRepository: release.sourceRepository,
                sourceRevision: release.sourceRevision, in: customName)
            let onDisk = UInt64(512) + plan.files[0].sizeBytes

            let continuation = try XCTUnwrap(model.downloadContinuation(for: id), customName)
            XCTAssertEqual(continuation.publication.source.repo, listed.source.repo, customName)
            XCTAssertEqual(
                continuation.folder.standardizedFileURL.path,
                folder.standardizedFileURL.path, customName)

            let probe = DestinationProbe(model: model, modelID: id)
            XCTAssertEqual(
                probe.candidates.map { $0.url.standardizedFileURL.path },
                [drive.standardizedFileURL.path], customName)
            let place = try XCTUnwrap(probe.candidates.first)
            await model.planMissingFiles(of: id)

            let layout = try XCTUnwrap(probe.layout(for: place.url), customName)
            XCTAssertEqual(
                layout.directory.standardizedFileURL.path,
                folder.standardizedFileURL.path, customName)
            XCTAssertEqual(layout.state, .reusable, customName)
            XCTAssertEqual(probe.remainingBytes(at: layout.directory), 2048, customName)
            XCTAssertEqual(probe.verdict(at: place.url)?.canTakeDownload, true, customName)
            XCTAssertEqual(storage.bytesAskedFor, 2048, customName)

            // Even if the copy's place is read-only, never offer misleading
            // "Download <same release> Instead".
            storage.readOnlyPath = drive.standardizedFileURL.path
            XCTAssertEqual(probe.verdict(at: place.url), .readOnly, customName)
            XCTAssertNil(probe.listedAlternative, customName)
            storage.readOnlyPath = nil

            let destination = try DownloadDestinationAuthorization.authorize(
                registered: place.key, storage: model.storage)
            let download = try XCTUnwrap(model.prepareDownload(for: id))
            let started = await download.start(
                destination: destination.directory, scope: destination.scope,
                options: DownloadOptions())
            XCTAssertTrue(started, download.operationError ?? customName)
            XCTAssertEqual(
                manager.startedDestinations.map {
                    URL(fileURLWithPath: $0).standardizedFileURL.path
                },
                [folder.standardizedFileURL.path], customName)
            XCTAssertEqual(
                KeptFiles.measuring(plan, in: folder).completeBytes, onDisk, customName)
            XCTAssertFalse(
                FileManager.default.fileExists(
                    atPath: drive.appendingPathComponent("DeepSeek-V4.1-Flash-1214-minirun").path),
                "must not create a sibling canonical folder for \(customName)")
        }
    }

    // MARK: - Remove Download

    /// A paused download's files go through its own job, and the record goes
    /// with them: the model is simply not downloaded.
    func testRemoveDownloadOfAPausedDownloadDeletesThroughItsJob() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let paused = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("paused".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(paused)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [paused.job]),
            summaries: [makeDownloadSummary(state: paused)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())
        await model.restoreDownloads()

        let target = try XCTUnwrap(model.downloadRemovalTarget(for: .kimiK3))
        XCTAssertEqual(target, .job(paused.job))
        XCTAssertTrue(model.canRemoveDownload(target))

        let removed = await model.removeDownload(target)

        XCTAssertTrue(removed)
        XCTAssertEqual(manager.removedJobs, [paused.job])
        XCTAssertTrue(model.downloadJobs(for: .kimiK3).isEmpty)
        XCTAssertNil(model.download(.kimiK3)?.jobID)
        XCTAssertNil(model.downloadPhase(of: .kimiK3))
        XCTAssertNil(model.downloadRemovalTarget(for: .kimiK3))
        XCTAssertFalse(model.isRemovingDownload(of: .kimiK3))
    }

    /// When the files cannot be removed, nothing about the download changes:
    /// it is still there, and still offers Remove Download.
    func testAFailedRemovalKeepsTheDownload() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let paused = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("paused".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(paused)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [paused.job]),
            summaries: [makeDownloadSummary(state: paused)])
        manager.removeError = .destinationNotWritable(path: root.path, reason: "EACCES")
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())
        await model.restoreDownloads()

        let removed = await model.removeDownload(.job(paused.job))

        XCTAssertFalse(removed)
        XCTAssertEqual(model.downloadJobs(for: .kimiK3).map(\.jobID), [paused.job])
        XCTAssertEqual(model.downloadRemovalTarget(for: .kimiK3), .job(paused.job))
        XCTAssertNotNil(model.download(.kimiK3)?.operationError)
    }

    /// While the files are being checked, Remove Download cannot act.
    func testRemoveDownloadIsUnavailableWhileTheFilesAreChecked() async throws {
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let paused = makeDownloadJobState(
            plan: plan, destination: root, bookmark: Data("paused".utf8))
        let store = InMemoryDownloadStateStore()
        try store.save(paused)
        let manager = AppDownloadManagerSpy(
            plan: plan,
            restoreReport: DownloadRestoreReport(restoredJobs: [paused.job]),
            summaries: [makeDownloadSummary(state: paused)])
        let model = makeDownloadAppModel(
            manager: manager, stateStore: store, storage: InMemoryLocationStorage())
        await model.restoreDownloads()
        let controller = try XCTUnwrap(model.download(.kimiK3))
        controller.markStateForPreview(
            .verifying(.fileDigests, ProgressSnapshot.empty(totalBytes: plan.totalBytes, filesTotal: 1)))

        XCTAssertNil(model.downloadRemovalTarget(for: .kimiK3))
        XCTAssertFalse(model.canRemoveDownload(.job(paused.job)))
        let removed = await model.removeDownload(.job(paused.job))
        XCTAssertFalse(removed)
        XCTAssertTrue(manager.removedJobs.isEmpty)
    }

    // MARK: - Helpers

    private func makeSmallPlan() -> DownloadPlan {
        let files = [
            RepoFile(
                path: "layer00/layer00-w1.bin", sizeBytes: 512,
                digest: .sha256(hex: String(repeating: "a", count: 64)), isPayload: true),
            RepoFile(
                path: "layer00/layer00-w2.bin", sizeBytes: 2048,
                digest: .sha256(hex: String(repeating: "b", count: 64)), isPayload: true),
        ]
        return DownloadPlan(
            model: .kimiK3,
            repo: HuggingFaceRepoRef(
                repoID: "nanguoyu/Kimi-K3-minirun",
                revision: "159987d3ac437e0aceaff0763d43ddeb549b1842"),
            files: files, index: nil,
            reconciliation: IndexReconciliation.between(files: files, claim: nil))
    }

    private func writePlanFile(_ file: RepoFile, bytes: Int, in directory: URL) throws {
        try write(file.path, bytes: bytes, in: directory)
    }

    private func writePartFile(_ file: RepoFile, bytes: Int, in directory: URL) throws {
        try write(file.path + DownloadManager.partSuffix, bytes: bytes, in: directory)
    }

    private func write(_ relativePath: String, bytes: Int, in directory: URL) throws {
        let url = directory.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 0x5A, count: bytes).write(to: url)
    }

    /// A controller restored from a saved job, which is how a cancelled or
    /// interrupted transfer comes back after a relaunch — plan and destination
    /// present, nothing running.
    private func makeStoppedController(
        plan: DownloadPlan, destination: URL, state: DownloadJobSummary.JobState
    ) -> DownloadController {
        let saved = makeDownloadJobState(
            plan: plan, destination: destination, bookmark: Data("saved".utf8),
            runState: state)
        return DownloadController(
            entry: CatalogFixtures.kimiK3,
            manager: AppDownloadManagerSpy(plan: plan),
            restoredState: saved,
            summary: makeDownloadSummary(state: saved, reportedState: state))
    }

    private func makeDownloadJobState(
        plan: DownloadPlan, destination: URL, bookmark: Data,
        updatedAt: Date = Date(),
        runState: DownloadJobSummary.JobState = .paused
    ) -> DownloadJobState {
        let createdAt = updatedAt.addingTimeInterval(-1)
        return DownloadJobState(
            job: DownloadJobID(), plan: plan, destinationPath: destination.path,
            destinationBookmark: bookmark, artifactRootPath: destination.path,
            artifactRootDevice: 1, artifactRootInode: 2,
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: plan.files.map { ($0.path, FileState.pending) }),
            runState: runState, createdAt: createdAt, updatedAt: updatedAt)
    }

    private func makeDownloadSummary(
        state: DownloadJobState,
        reportedState: DownloadJobSummary.JobState = .paused,
        progress: DownloadProgress? = nil
    ) -> DownloadJobSummary {
        DownloadJobSummary(
            job: state.job, model: state.plan.model, state: reportedState,
            progress: progress ?? makeDownloadProgress(job: state.job, plan: state.plan))
    }

    private func makeDownloadProgress(job: DownloadJobID, plan: DownloadPlan) -> DownloadProgress {
        DownloadProgress(
            job: job, planTotalBytes: plan.totalBytes,
            verifiedBytes: 0, fetchedUnverifiedBytes: 0, inFlightBytes: 0,
            remainingBytes: plan.totalBytes,
            filesTotal: plan.files.count, filesVerified: 0, filesFailed: 0,
            networkBytes: 0, wastedBytes: 0,
            instantaneousBytesPerSecond: 0, smoothedBytesPerSecond: 0,
            estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 0)
    }

    private func makeFinishedEvent(
        state: DownloadJobState, job: DownloadJobID? = nil
    ) -> DownloadEvent {
        let job = job ?? state.job
        let report = VerificationReport(
            job: job, model: state.plan.model, depth: .digestPayload,
            checkedAt: Date(), ok: state.plan.files.map(\.path), missing: [],
            wrongSize: [], wrongDigest: [], unreadable: [:], extraneous: [])
        return .finished(
            DownloadSummary(
                job: job, model: state.plan.model, repo: state.plan.repo,
                destinationPath: state.destinationPath,
                bytesWritten: state.plan.totalBytes, networkBytes: state.plan.totalBytes,
                wastedBytes: 0, wallSeconds: 1, meanBytesPerSecond: 1,
                verification: report))
    }

    private func makeDownloadAppModel(
        manager: any DownloadManaging, stateStore: any DownloadStateStore,
        storage: any StorageManaging
    ) -> AppModel {
        let snapshot = CatalogFixtures.snapshot.labelled(.live)
        let installed = InstalledModels(
            storage: storage, catalog: snapshot, ledger: InMemoryVerificationLedger())
        return AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: snapshot,
            store: ConversationStore(
                directory: root.appendingPathComponent(
                    "Conversations-\(UUID().uuidString)", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: stateStore,
                restoresPersistedJobs: true, setupError: nil),
            installed: installed, seedRecordedRuns: false, startDiscovery: false)
    }

    private func waitUntil(
        _ condition: @MainActor () -> Bool,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        for _ in 0..<200 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("condition did not become true", file: file, line: line)
    }

    private func makeInstalled() -> InstalledModels {
        InstalledModels(
            storage: InMemoryLocationStorage(), catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger())
    }

    private func discoveredArtifact(
        files: Int, expectedFiles: Int, verification: ArtifactVerification
    ) -> DiscoveredArtifact {
        DiscoveredArtifact(
            rootPath: "/Volumes/Test/model", locationPath: "/Volumes/Test",
            index: .unreadable, model: .kimiK3, displayName: "Kimi K3",
            bytesOnDisk: 1_000_000_000, fileCount: files,
            expectedFileCount: expectedFiles, expectedBytes: 1_000_000_000,
            verification: verification, verifiedAt: nil, scannedAt: Date())
    }

    private func makeStorage(_ defaults: UserDefaults) -> StorageManager {
        StorageManager(
            store: SecurityScopedLocationStore(
                persistence: UserDefaultsBookmarkPersistence(
                    defaults: defaults, prefix: "minirun.tests.location.")),
            bookmarkLedger: UserDefaultsBookmarkLedger(
                defaults: defaults, prefix: "minirun.tests.ledger."))
    }

    /// A directory inside the app container. `Application Support` is where the
    /// app already writes, so a bookmark for something under it is a bookmark
    /// the sandbox will mint.
    private func containerDirectory() throws -> URL {
        let base = try FileManager.default.url(
            for: .applicationSupportDirectory, in: .userDomainMask,
            appropriateFor: nil, create: true)
        let directory = base.appendingPathComponent(
            "MinirunLocationTest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func makeK3Artifact() throws {
        let index = """
            {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
             "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
             "files":372,"bytes":1559976181760}
            """
        let directory = root.appendingPathComponent("k3-artifact")
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("global"), withIntermediateDirectories: true)
        try Data(index.utf8).write(to: directory.appendingPathComponent("index.json"))
        try Data(repeating: 0x41, count: 4096)
            .write(to: directory.appendingPathComponent("global/embed_tokens.bin"))
    }

    private func waitForScan(_ installed: InstalledModels) async throws {
        for _ in 0..<200 {
            if !installed.isScanning && installed.scanCount > 0 { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("the scan did not finish")
    }
}

/// A `StorageManaging` that remembers paths and mints nothing.
///
/// The bookmarking itself is covered by the relaunch test above and by
/// `MinirunKitTests`; what the rest of this file is about is what the app
/// concludes from a location existing.
private final class InMemoryLocationStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL] = [:]

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    /// What the last space check asked for.
    private(set) var bytesAskedFor: UInt64?
    /// A drive that takes no writes, by its path.
    var readOnlyPath: String?
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        lock.withLock { bytesAskedFor = bytes }
        if let readOnlyPath, url.standardizedFileURL.path.hasPrefix(readOnlyPath) {
            return .refused(.destinationIsReadOnlyVolume(path: readOnlyPath))
        }
        return .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url) }

    @discardableResult
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.lock()
        remembered[key] = url
        lock.unlock()
        return StorageBookmark(key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        lock.lock()
        let url = remembered[key]
        lock.unlock()
        guard let url else { throw StorageError.noBookmark(key) }
        return StorageScope(url: url)
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.lock()
        let url = remembered[key]
        lock.unlock()
        return url.map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 0)
        }
    }

    func forget(_ key: StorageKey) {
        lock.lock()
        remembered.removeValue(forKey: key)
        lock.unlock()
    }

    func knownLocations() -> [StorageKey] {
        lock.lock()
        defer { lock.unlock() }
        return remembered.keys.sorted { $0.rawValue < $1.rawValue }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

private final class DestinationAuthorizationStorage: StorageManaging, @unchecked Sendable {
    private(set) var calls: [String] = []
    private(set) var rememberedKeys: [StorageKey] = []
    private(set) var forgottenKeys: [StorageKey] = []
    let scopeCoding = DestinationScopeCoding()

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope {
        calls.append("scope")
        return StorageScope(url: url, coding: scopeCoding)
    }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        calls.append("remember")
        rememberedKeys.append(key)
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.path, byteCount: 1)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope { throw StorageError.noBookmark(key) }
    func bookmark(_ key: StorageKey) -> StorageBookmark? { nil }
    func forget(_ key: StorageKey) {
        calls.append("forget")
        forgottenKeys.append(key)
    }
    func knownLocations() -> [StorageKey] { [] }
    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

private final class DestinationScopeCoding: SecurityScopedURLCoding, @unchecked Sendable {
    private let lock = NSLock()
    private var startCount = 0
    private var stopCount = 0

    var starts: Int { withLock { startCount } }
    var stops: Int { withLock { stopCount } }

    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
    func resolve(_ data: Data) throws -> ResolvedBookmark {
        throw CocoaError(.fileReadCorruptFile)
    }
    func startAccessing(_ url: URL) -> Bool {
        withLock { startCount += 1 }
        return true
    }
    func stopAccessing(_ url: URL) {
        withLock { stopCount += 1 }
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

private final class DestinationCapacityStorage: StorageManaging, @unchecked Sendable {
    struct Request: Equatable {
        let bytes: UInt64
        let headroom: UInt64
    }

    private(set) var capacityRequests: [Request] = []

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        capacityRequests.append(Request(bytes: bytes, headroom: headroomBytes))
        let (_, overflowed) = bytes.addingReportingOverflow(headroomBytes)
        if overflowed {
            return .refused(
                .insufficientFreeSpace(
                    needBytes: bytes, headroomBytes: headroomBytes,
                    availableBytes: Int64.max, volume: "Test"))
        }
        return .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url) }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        StorageBookmark(key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope { throw StorageError.noBookmark(key) }
    func bookmark(_ key: StorageKey) -> StorageBookmark? { nil }
    func forget(_ key: StorageKey) {}
    func knownLocations() -> [StorageKey] { [] }
    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

private final class ReauthorizingLocationStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL] = [:]
    private var broken = Set<StorageKey>()
    private let failEveryResolve: Bool
    private(set) var forgetCount = 0
    private(set) var rememberCount = 0
    private(set) var pickerScope: StorageScope?

    init(existingBrokenURL: URL? = nil, failEveryResolve: Bool = false) {
        self.failEveryResolve = failEveryResolve
        if let existingBrokenURL {
            let key = StorageKey(InstalledModels.locationKeyPrefix + "broken")
            remembered[key] = existingBrokenURL
            broken.insert(key)
        }
    }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope {
        let scope = StorageScope(url: url)
        pickerScope = scope
        return scope
    }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.lock()
        rememberCount += 1
        remembered[key] = url
        lock.unlock()
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.path, byteCount: 1)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope {
        lock.lock()
        let url = remembered[key]
        let fails = failEveryResolve || broken.contains(key)
        lock.unlock()
        guard let url else { throw StorageError.noBookmark(key) }
        if fails {
            throw StorageError.bookmarkUnresolvable(key, reason: "test bookmark is broken")
        }
        return StorageScope(url: url)
    }
    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.lock()
        let url = remembered[key]
        lock.unlock()
        return url.map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 1)
        }
    }
    func forget(_ key: StorageKey) {
        lock.lock()
        forgetCount += 1
        remembered[key] = nil
        broken.remove(key)
        lock.unlock()
    }
    func knownLocations() -> [StorageKey] {
        lock.lock()
        defer { lock.unlock() }
        return remembered.keys.sorted { $0.rawValue < $1.rawValue }
    }
    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

private actor RestoreGate {
    private var entered = false
    private var released = false
    private var entryWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func enterAndWait() async {
        entered = true
        let waiters = entryWaiters
        entryWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
        guard !released else { return }
        await withCheckedContinuation { releaseWaiters.append($0) }
    }

    func waitUntilEntered() async {
        guard !entered else { return }
        await withCheckedContinuation { entryWaiters.append($0) }
    }

    func release() {
        released = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

private struct SavedTransferCatalogSource: ModelCatalogSource {
    let snapshot: ModelCatalogSnapshot
    func fetch() async throws -> ModelCatalogSnapshot { snapshot }
}

private actor SequencedSavedTransferCatalogSource: ModelCatalogSource {
    private var snapshots: [ModelCatalogSnapshot]

    init(snapshots: [ModelCatalogSnapshot]) { self.snapshots = snapshots }

    func fetch() async throws -> ModelCatalogSnapshot {
        guard !snapshots.isEmpty else {
            throw CatalogError.malformedResponse("the test catalog sequence is empty")
        }
        return snapshots.removeFirst()
    }
}

private actor IgnoringCancellationVerificationGate {
    private var released = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        guard !released else { return }
        await withCheckedContinuation { waiters.append($0) }
    }

    func release() {
        released = true
        let pending = waiters
        waiters.removeAll()
        for waiter in pending { waiter.resume() }
    }
}

private final class AppDownloadManagerSpy: DownloadManaging, @unchecked Sendable {
    private let lock = NSLock()
    private let resolvedPlan: DownloadPlan
    private let restoreReport: DownloadRestoreReport
    private let summaries: [DownloadJobSummary]
    private let restoreGate: RestoreGate?
    private let startJobID: DownloadJobID?
    private let eventsByJob: [DownloadJobID: [DownloadEvent]]
    private let verificationDelay: Duration?
    private let verificationError: DownloadError?
    private let verificationGate: IgnoringCancellationVerificationGate?
    private let verificationReport: VerificationReport?
    private var remainingRestoreFailures: Int
    private var restores = 0
    private var resumes = 0
    private var verifications = 0

    var startError: DownloadError?
    var removeError: DownloadError?
    /// The plan of each repository this manager is asked to plan, where a test
    /// needs more than the one plan.
    var plansByRepository: [String: DownloadPlan] = [:]
    private var removed: [DownloadJobID] = []
    var removedJobs: [DownloadJobID] { withLock { removed } }
    var releaseScopeBeforeStartError = false
    private var startedDestinationPaths: [String] = []
    private var plansStarted: [DownloadPlan] = []
    private var modelsPlanned: [ModelDescriptor] = []

    /// The plans this manager was told to start, and the descriptors it was
    /// asked to plan, in order.
    var startedPlans: [DownloadPlan] { withLock { plansStarted } }
    var plannedModels: [ModelDescriptor] { withLock { modelsPlanned } }

    /// Every directory this manager was actually handed, in order. A refusal
    /// that happens before the handoff leaves this empty, which is the whole
    /// point of asserting on it.
    var startedDestinations: [String] { withLock { startedDestinationPaths } }

    init(
        plan: DownloadPlan,
        restoreReport: DownloadRestoreReport = DownloadRestoreReport(),
        summaries: [DownloadJobSummary] = [],
        restoreGate: RestoreGate? = nil,
        restoreFailuresRemaining: Int = 0,
        startJobID: DownloadJobID? = nil,
        events: [DownloadJobID: [DownloadEvent]] = [:],
        verificationDelay: Duration? = nil,
        verificationError: DownloadError? = nil,
        verificationGate: IgnoringCancellationVerificationGate? = nil,
        verificationReport: VerificationReport? = nil
    ) {
        resolvedPlan = plan
        self.restoreReport = restoreReport
        self.summaries = summaries
        self.restoreGate = restoreGate
        remainingRestoreFailures = restoreFailuresRemaining
        self.startJobID = startJobID
        eventsByJob = events
        self.verificationDelay = verificationDelay
        self.verificationError = verificationError
        self.verificationGate = verificationGate
        self.verificationReport = verificationReport
    }

    var restoreCount: Int { withLock { restores } }
    var resumeCount: Int { withLock { resumes } }
    var verifyCount: Int { withLock { verifications } }

    func releaseVerification() async { await verificationGate?.release() }

    func plan(for model: ModelDescriptor) async throws -> DownloadPlan {
        withLock { modelsPlanned.append(model) }
        return model.source.repo.flatMap { plansByRepository[$0.repoID] } ?? resolvedPlan
    }

    func preflight(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadPreflight {
        DownloadPreflight(
            destination: destination.directory.path,
            storage: StorageInfoSnapshot(StorageInfo.describing(path: destination.directory.path)),
            requiredBytes: plan.totalBytes, alreadyPresentBytes: 0,
            headroomBytes: options.freeSpaceHeadroomBytes(
                for: FreeSpace(StorageInfo.describing(path: destination.directory.path))),
            dependableFreeBytes: nil,
            fits: true, refusals: [], estimatedDuration: nil)
    }

    func start(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadJobID {
        withLock {
            startedDestinationPaths.append(destination.directory.path)
            plansStarted.append(plan)
        }
        if let startError {
            if releaseScopeBeforeStartError { destination.scope?.release() }
            throw startError
        }
        destination.scope?.release()
        return startJobID ?? DownloadJobID()
    }

    func events(for job: DownloadJobID) -> AsyncStream<DownloadEvent> {
        let events = eventsByJob[job] ?? []
        return AsyncStream { continuation in
            for event in events { continuation.yield(event) }
            continuation.finish()
        }
    }

    func pause(_ job: DownloadJobID) async throws {}

    func resume(_ job: DownloadJobID, scope: StorageScope?) async throws {
        withLock { resumes += 1 }
    }

    func cancel(_ job: DownloadJobID, keepPartialFiles: Bool) async throws {}

    func verify(_ job: DownloadJobID, depth: VerificationDepth) async throws
        -> VerificationReport
    {
        withLock { verifications += 1 }
        if let verificationDelay { try await Task.sleep(for: verificationDelay) }
        if let verificationGate { await verificationGate.wait() }
        if let verificationError { throw verificationError }
        if let verificationReport { return verificationReport }
        return VerificationReport(
            job: job, model: resolvedPlan.model, depth: depth, checkedAt: Date(),
            ok: resolvedPlan.files.map(\.path), missing: [], wrongSize: [], wrongDigest: [],
            unreadable: [:], extraneous: [])
    }

    func repair(_ job: DownloadJobID, from report: VerificationReport) async throws
        -> DownloadJobID
    { job }

    func jobs() async -> [DownloadJobSummary] { summaries }

    func removeFiles(of job: DownloadJobID) async throws -> DownloadRemovalReceipt {
        if let removeError { throw removeError }
        withLock { removed.append(job) }
        return DownloadRemovalReceipt(
            job: job, removedFileCount: 1, removedBytes: 4096, removedDirectory: true)
    }

    func restorePersistedJobs() async throws -> DownloadRestoreReport {
        withLock { restores += 1 }
        if let restoreGate { await restoreGate.enterAndWait() }
        let shouldFail = withLock { () -> Bool in
            guard remainingRestoreFailures > 0 else { return false }
            remainingRestoreFailures -= 1
            return true
        }
        if shouldFail {
            throw DownloadError.statePersistenceFailed(
                job: DownloadJobID(), reason: "injected restore failure")
        }
        return restoreReport
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

private final class DuplicateDownloadStateStore: DownloadStateStore, @unchecked Sendable {
    private let lock = NSLock()
    private var states: [DownloadJobState]

    init(states: [DownloadJobState]) { self.states = states }

    func save(_ state: DownloadJobState) throws {
        withLock { states.append(state) }
    }

    func load(_ job: DownloadJobID) throws -> DownloadJobState? {
        withLock { states.first { $0.job == job } }
    }

    func all() throws -> [DownloadJobState] { withLock { states } }

    func remove(_ job: DownloadJobID) throws {
        withLock { states.removeAll { $0.job == job } }
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

private struct SequencedStoreFailure: Error {}

private final class SequencedDownloadStateStore: DownloadStateStore, @unchecked Sendable {
    private let lock = NSLock()
    private var states: [DownloadJobState]
    private let failingAllCalls: Set<Int>
    private var allCalls = 0

    init(states: [DownloadJobState], failingAllCalls: Set<Int>) {
        self.states = states
        self.failingAllCalls = failingAllCalls
    }

    func save(_ state: DownloadJobState) throws {
        withLock {
            states.removeAll { $0.job == state.job }
            states.append(state)
        }
    }

    func load(_ job: DownloadJobID) throws -> DownloadJobState? {
        withLock { states.first { $0.job == job } }
    }

    func all() throws -> [DownloadJobState] {
        let result = withLock { () -> (Int, [DownloadJobState]) in
            allCalls += 1
            return (allCalls, states)
        }
        if failingAllCalls.contains(result.0) { throw SequencedStoreFailure() }
        return result.1
    }

    func remove(_ job: DownloadJobID) throws {
        withLock { states.removeAll { $0.job == job } }
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

private final class ChangingDownloadStateStore: DownloadStateStore, @unchecked Sendable {
    private let lock = NSLock()
    private let before: [DownloadJobState]
    private var after: [DownloadJobState]
    private var allCalls = 0

    init(before: [DownloadJobState], after: [DownloadJobState]) {
        self.before = before
        self.after = after
    }

    func save(_ state: DownloadJobState) throws {
        withLock {
            after.removeAll { $0.job == state.job }
            after.append(state)
        }
    }

    func load(_ job: DownloadJobID) throws -> DownloadJobState? {
        withLock { after.first { $0.job == job } }
    }

    func all() throws -> [DownloadJobState] {
        withLock {
            allCalls += 1
            return allCalls == 1 ? before : after
        }
    }

    func remove(_ job: DownloadJobID) throws {
        withLock { after.removeAll { $0.job == job } }
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

private final class JobBookmarkStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private let rawBookmarks: [Data: URL]
    private var remembered: [StorageKey: URL] = [:]
    private var rawResolutions: [Data] = []

    init(bookmarks: [Data: URL]) { rawBookmarks = bookmarks }

    var resolvedBookmarkData: [Data] { withLock { rawResolutions } }
    var registeredPaths: [String] { withLock { remembered.values.map(\.path) } }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url) }

    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        withLock { remembered[key] = url.standardizedFileURL }
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.standardizedFileURL.path,
            byteCount: 1)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        guard let url = withLock({ remembered[key] }) else {
            throw StorageError.noBookmark(key)
        }
        return StorageScope(url: url)
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        withLock { remembered[key] }.map {
            StorageBookmark(
                key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 1)
        }
    }

    func forget(_ key: StorageKey) { withLock { remembered[key] = nil } }

    func knownLocations() -> [StorageKey] {
        withLock { remembered.keys.sorted { $0.rawValue < $1.rawValue } }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.standardizedFileURL.path.utf8) }

    func resolveBookmarkData(_ data: Data) throws -> ResolvedStorageBookmark {
        guard let url = rawBookmarks[data] else {
            throw StorageError.bookmarkDataUnresolvable(reason: "unknown test bookmark")
        }
        withLock { rawResolutions.append(data) }
        return ResolvedStorageBookmark(
            scope: StorageScope(url: url), bookmarkData: data, wasStale: false)
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

/// Auto-selecting already-added Storage folders inside DestinationPicker:
/// mounted folders are authorized directly from their persisted bookmarks
/// so "Start download" is enabled immediately without reopening the folder
/// chooser, and only one live StorageScope is ever held at a time.
@MainActor
final class DestinationAutoSelectionTests: XCTestCase {
    func testRegisteredMountedFolderAutoSelectsAndEnablesStartWithoutFolderPanel() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-dest-autoselect-\(UUID().uuidString)", isDirectory: true)
        let unmountedRoot = tempRoot.appendingPathComponent("ARCHIVE", isDirectory: true)
        let nvmeRoot = tempRoot.appendingPathComponent("K3NVME", isDirectory: true)
        try FileManager.default.createDirectory(at: nvmeRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let archiveKey = StorageKey("artifact-location.archive")
        let nvmeKey = StorageKey("artifact-location.k3nvme")
        let coding = DestinationScopeCoding()
        let storage = AutoSelectTestStorage(
            remembered: [archiveKey: unmountedRoot, nvmeKey: nvmeRoot],
            spaces: [
                nvmeRoot.standardizedFileURL.path: FreeSpace(
                    optimisticBytes: 1_400_000_000_000,
                    dependableBytes: 1_400_000_000_000,
                    totalBytes: 2_000_000_000_000,
                    volumeName: "K3NVME",
                    isReadOnly: false, isRemovable: true, isInternal: false)
            ],
            coding: coding)

        let entry = CatalogFixtures.qwen4
        let repo = try XCTUnwrap(entry.descriptor.source.repo)
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [entry.descriptor])
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: unmountedRoot.path, displayName: "ARCHIVE",
                    isMounted: false, storageKey: archiveKey,
                    artifacts: [], unreadable: [:], scannedAt: Date()),
                LocationScan(
                    rootPath: nvmeRoot.path, displayName: "K3NVME",
                    isMounted: true, storageKey: nvmeKey,
                    artifacts: [], unreadable: [:], scannedAt: Date()),
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })

        let candidates = RegisteredDestinationCandidate.mounted(installed: installed)
        XCTAssertEqual(candidates.map(\.key), [nvmeKey])

        let selection = DownloadDestinationSelection()
        let options = DownloadOptions()
        let picked = try DestinationCandidateSelection.autoSelect(
            into: selection,
            installed: installed,
            preferredDirectory: nil,
            storage: storage
        ) { candidate in
            guard let layout = ArtifactFolderPolicy.resolve(
                picked: candidate.url,
                repository: repo,
                model: entry.id),
                layout.state.allowsWriting
            else { return false }
            let space = storage.freeSpace(at: layout.parent)
            let headroom = options.freeSpaceHeadroomBytes(for: space)
            return storage.canHold(
                bytes: entry.descriptor.totalBytes, at: layout.parent, headroomBytes: headroom
            ).isFit
        }

        XCTAssertEqual(picked?.key, nvmeKey)
        let active = try XCTUnwrap(selection.destination)
        XCTAssertEqual(active.directory.standardizedFileURL.path, nvmeRoot.standardizedFileURL.path)
        XCTAssertEqual(storage.rememberCallCount, 0)
        XCTAssertEqual(coding.starts, 1)
        XCTAssertEqual(coding.stops, 0)
        XCTAssertFalse(active.scope.isReleased)

        let layout = try XCTUnwrap(ArtifactFolderPolicy.resolve(
            picked: active.directory,
            repository: repo,
            model: entry.id))
        let space = storage.freeSpace(at: layout.parent)
        let verdict = storage.canHold(
            bytes: entry.descriptor.totalBytes,
            at: layout.parent,
            headroomBytes: options.freeSpaceHeadroomBytes(for: space))
        XCTAssertTrue(
            DestinationCandidateSelection.canStartDownload(
                destination: active,
                layout: layout,
                options: options,
                verdict: verdict))

        // Switching or dismissing must keep only one live StorageScope at a time.
        let taken = try XCTUnwrap(selection.take())
        XCTAssertNil(selection.destination)
        XCTAssertFalse(taken.scope.isReleased)
        taken.scope.release()
        XCTAssertTrue(taken.scope.isReleased)
        XCTAssertEqual(coding.stops, 1)
    }

    /// The sheet opens with a place selected only when that place can take
    /// the download: the stopped download's own when it still fits, else the
    /// first that fits, else none, so Download stays disabled.
    func testCandidateSelectionSelectsOnlyAPlaceThatFits() {
        let full = RegisteredDestinationCandidate(
            key: StorageKey("loc.full"), path: "/Volumes/Small", displayName: "Small")
        let roomy = RegisteredDestinationCandidate(
            key: StorageKey("loc.roomy"), path: "/Volumes/Big", displayName: "Big")

        let fitting = DestinationCandidateSelection.initialCandidate(
            from: [full, roomy],
            preferredDirectory: nil,
            fits: { $0.key == roomy.key })
        XCTAssertEqual(fitting?.key, roomy.key)

        let preferredStoppedJob = DestinationCandidateSelection.initialCandidate(
            from: [full, roomy],
            preferredDirectory: URL(fileURLWithPath: "/Volumes/Small/Qwen4-35B-A3B-minirun"),
            fits: { $0.key == roomy.key })
        XCTAssertEqual(preferredStoppedJob?.key, roomy.key)

        let preferredFits = DestinationCandidateSelection.initialCandidate(
            from: [full, roomy],
            preferredDirectory: URL(fileURLWithPath: "/Volumes/Small/Qwen4-35B-A3B-minirun"),
            fits: { _ in true })
        XCTAssertEqual(preferredFits?.key, full.key)

        let noneFit = DestinationCandidateSelection.initialCandidate(
            from: [full, roomy],
            preferredDirectory: nil,
            fits: { _ in false })
        XCTAssertNil(noneFit)
    }

    func testSwitchingCandidateReleasesPreviousScopeImmediately() throws {
        let firstKey = StorageKey("loc.1")
        let secondKey = StorageKey("loc.2")
        let coding = DestinationScopeCoding()
        let storage = AutoSelectTestStorage(
            remembered: [
                firstKey: URL(fileURLWithPath: "/tmp/first", isDirectory: true),
                secondKey: URL(fileURLWithPath: "/tmp/second", isDirectory: true),
            ],
            spaces: [:],
            coding: coding)

        let selection = DownloadDestinationSelection()
        let first = try DownloadDestinationAuthorization.authorize(registered: firstKey, storage: storage)
        selection.replace(with: first)
        XCTAssertFalse(first.scope.isReleased)

        let second = try DownloadDestinationAuthorization.authorize(registered: secondKey, storage: storage)
        selection.replace(with: second)
        XCTAssertTrue(first.scope.isReleased)
        XCTAssertFalse(second.scope.isReleased)
        XCTAssertEqual(coding.starts, 2)
        XCTAssertEqual(coding.stops, 1)

        selection.cancel()
        XCTAssertTrue(second.scope.isReleased)
        XCTAssertEqual(coding.stops, 2)
    }

    /// A registered location whose root is itself an artifact root (for
    /// example an artifact folder registered when a first download finished
    /// inside an unregistered parent) must not be offered as a general "Save
    /// to" destination for another model, while `place(of:)` still resolves it
    /// for actions targeting that copy itself.
    func testMountedCandidatesExcludeRegisteredArtifactRoots() throws {
        let parentKey = StorageKey("artifact-location.parent")
        let artifactKey = StorageKey("artifact-location.artifact")
        let parentRoot = URL(fileURLWithPath: "/tmp/minirun-parent", isDirectory: true)
        let artifactRoot = URL(
            fileURLWithPath: "/tmp/minirun-docs/Qwen4-35B-A3B-oQ4e-mtp-minirun",
            isDirectory: true)
        let coding = DestinationScopeCoding()
        let storage = AutoSelectTestStorage(
            remembered: [parentKey: parentRoot, artifactKey: artifactRoot],
            spaces: [:],
            coding: coding)
        let copy = DiscoveredArtifact(
            rootPath: artifactRoot.path,
            locationPath: artifactRoot.path,
            index: .unreadable,
            model: .qwen4_35BA3B,
            displayName: "Qwen4 35B-A3B",
            bytesOnDisk: 1_024,
            fileCount: 1,
            expectedFileCount: 1,
            expectedBytes: 1_024,
            verification: .fullyVerified,
            verifiedAt: Date(),
            scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: parentRoot.path, displayName: "Models", isMounted: true,
                    storageKey: parentKey, artifacts: [], unreadable: [:], scannedAt: Date()),
                LocationScan(
                    rootPath: artifactRoot.path, displayName: "Qwen4-35B-A3B-oQ4e-mtp-minirun",
                    isMounted: true, storageKey: artifactKey, artifacts: [copy], unreadable: [:],
                    scannedAt: Date()),
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })

        let candidates = RegisteredDestinationCandidate.mounted(installed: installed)
        XCTAssertEqual(
            candidates.map(\.key), [parentKey],
            "an artifact-root location must not be offered as a download parent")

        let allCandidates = RegisteredDestinationCandidate.mounted(
            installed: installed, includingArtifactRoots: true)
        XCTAssertEqual(Set(allCandidates.map(\.key)), Set([parentKey, artifactKey]))

        let conversationsDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-place-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: conversationsDir) }
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
            catalogSnapshot: ModelCatalog.bundled,
            store: ConversationStore(directory: conversationsDir),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)
        XCTAssertEqual(
            model.place(of: copy)?.key, artifactKey,
            "Download Again and Download Missing Files must still find a copy's own artifact-root location")

        let selection = DownloadDestinationSelection()
        let autoPicked = try DestinationCandidateSelection.autoSelect(
            into: selection,
            installed: installed,
            preferredDirectory: artifactRoot,
            storage: storage,
            fits: { _ in true })
        XCTAssertEqual(autoPicked?.key, parentKey)
        selection.cancel()

        let missingSelection = DownloadDestinationSelection()
        let missingPicked = try DestinationCandidateSelection.autoSelect(
            into: missingSelection,
            installed: installed,
            preferredDirectory: artifactRoot,
            storage: storage,
            includingArtifactRoots: true,
            fits: { $0.key == artifactKey })
        XCTAssertEqual(missingPicked?.key, artifactKey)
        missingSelection.cancel()
    }

    /// An incomplete copy of a currently listed release (no `DownloadContinuation`)
    /// whose registered location is its own artifact root is still offered and
    /// auto-selected when opening DestinationPicker for that same model, while
    /// excluded when opening DestinationPicker for any other model.
    func testListedReleaseIncompleteCopyAtArtifactRootIsOfferedForSameModelOnly() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-listed-root-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let artifactRoot = scratch.appendingPathComponent(
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: artifactRoot, withIntermediateDirectories: true)
        let manifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "format_version": 3,
            "source": [
                "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "revision": String(repeating: "2", count: 40),
            ],
            "files": ["layer00/layer00-experts.expb": ["bytes": 65_536]],
            "metadata_files": [
                "config.json": ["bytes": 2_048, "sha256": String(repeating: "a", count: 64)],
                "tiktoken.model": ["bytes": 4_096, "sha256": String(repeating: "b", count: 64)],
            ],
        ]
        try JSONSerialization.data(withJSONObject: manifest)
            .write(to: artifactRoot.appendingPathComponent("manifest.json"))

        let artifactKey = StorageKey("artifact-location.qwen3bit")
        let coding = DestinationScopeCoding()
        let roomy = FreeSpace(
            optimisticBytes: 1_000_000_000_000, dependableBytes: 1_000_000_000_000,
            totalBytes: 1_000_000_000_000, volumeName: "iPad", isReadOnly: false,
            isRemovable: false, isInternal: true)
        let storage = AutoSelectTestStorage(
            remembered: [artifactKey: artifactRoot],
            spaces: [
                scratch.standardizedFileURL.path: roomy,
                artifactRoot.standardizedFileURL.path: roomy,
            ],
            coding: coding)
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_GSQRCO))
        let incompleteCopy = DiscoveredArtifact(
            rootPath: artifactRoot.path,
            locationPath: artifactRoot.path,
            index: try XCTUnwrap(
                ArtifactIndexIdentity.containerManifest(
                    try JSONSerialization.data(withJSONObject: manifest))),
            model: .qwen4_35BA3B_GSQRCO,
            displayName: descriptor.displayName,
            bytesOnDisk: 1_024,
            fileCount: 1,
            expectedFileCount: descriptor.totalFileCount,
            expectedBytes: descriptor.totalBytes,
            verification: .unverified,
            verifiedAt: nil,
            scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: artifactRoot.path,
                    displayName: artifactRoot.lastPathComponent,
                    isMounted: true, storageKey: artifactKey,
                    artifacts: [incompleteCopy], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        let conversationsDir = scratch.appendingPathComponent("Conversations", isDirectory: true)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
            catalogSnapshot: ModelCatalog.bundled,
            store: ConversationStore(directory: conversationsDir),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        let sameProbe = DestinationProbe(model: model, modelID: .qwen4_35BA3B_GSQRCO)
        XCTAssertNil(sameProbe.continuation, "listed release has no earlier-release continuation")
        XCTAssertTrue(sameProbe.choosesPlace)
        XCTAssertEqual(sameProbe.candidates.map(\.key), [artifactKey])
        XCTAssertEqual(sameProbe.verdict(at: artifactRoot), .fits)

        let sameSelection = DownloadDestinationSelection()
        let pickedSame = try DestinationCandidateSelection.autoSelect(
            into: sameSelection,
            installed: installed,
            preferredDirectory: artifactRoot,
            storage: storage,
            candidates: sameProbe.candidates,
            fits: { sameProbe.verdict(at: $0.url)?.canTakeDownload == true })
        XCTAssertEqual(pickedSame?.key, artifactKey)
        sameSelection.cancel()

        let otherProbe = DestinationProbe(model: model, modelID: .deepseekV41Flash_GSQRCO)
        XCTAssertTrue(
            otherProbe.candidates.isEmpty,
            "an artifact-root location of Qwen4 3-bit must not be offered when downloading V4.1 2-bit")
    }

    /// A directly-registered custom-named or Finder-deduplicated incomplete
    /// copy of a listed release resolves in place as `.reusable`, keeps
    /// `spaceTarget` strictly inside the granted folder, never shows a
    /// misleading "Download <same> Instead" switch, and auto-selects cleanly.
    func testDirectlyRegisteredCustomNamedIncompleteArtifactRootResumesInPlace() async throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-custom-root-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }

        for folderName in ["qwen4-3bit", "Qwen4-35B-A3B-oQ3e-mtp-minirun 2"] {
            let artifactRoot = scratch.appendingPathComponent(folderName, isDirectory: true)
            try FileManager.default.createDirectory(
                at: artifactRoot, withIntermediateDirectories: true)
            let manifest: [String: Any] = [
                "format": "qwen4_moe_container",
                "format_version": 2,
                "source": [
                    "repo": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
                    "revision": String(repeating: "b", count: 40),
                ],
                "files": ["layer00/layer00-experts.expb": ["bytes": 65_536]],
                "metadata_files": [
                    "config.json": [
                        "bytes": 2_048,
                        "sha256": String(repeating: "c", count: 64),
                    ],
                    "tiktoken.model": [
                        "bytes": 4_096,
                        "sha256": String(repeating: "d", count: 64),
                    ],
                ],
            ]
            try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
                .write(to: artifactRoot.appendingPathComponent("manifest.json"))

            let artifactKey = StorageKey("artifact-location.custom-\(UUID().uuidString)")
            let coding = DestinationScopeCoding()
            let roomy = FreeSpace(
                optimisticBytes: 1_000_000_000_000, dependableBytes: 1_000_000_000_000,
                totalBytes: 1_000_000_000_000, volumeName: "iPad", isReadOnly: false,
                isRemovable: false, isInternal: true)
            let storage = AutoSelectTestStorage(
                remembered: [artifactKey: artifactRoot],
                spaces: [
                    artifactRoot.standardizedFileURL.path: roomy,
                ],
                coding: coding)
            let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_oQ3e))
            let incompleteCopy = DiscoveredArtifact(
                rootPath: artifactRoot.path,
                locationPath: artifactRoot.path,
                index: try XCTUnwrap(
                    ArtifactIndexIdentity.containerManifest(
                        try JSONSerialization.data(withJSONObject: manifest))),
                model: .qwen4_35BA3B_oQ3e,
                displayName: descriptor.displayName,
                bytesOnDisk: 1_024,
                fileCount: 1,
                expectedFileCount: descriptor.totalFileCount,
                expectedBytes: descriptor.totalBytes,
                verification: .unverified,
                verifiedAt: nil,
                scannedAt: Date())
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: artifactRoot.path,
                        displayName: artifactRoot.lastPathComponent,
                        isMounted: true, storageKey: artifactKey,
                        artifacts: [incompleteCopy], unreadable: [:], scannedAt: Date())
                ],
                scannedAt: Date())
            let installed = InstalledModels(
                storage: storage, catalog: ModelCatalog.bundled,
                ledger: InMemoryVerificationLedger(),
                initialReport: report,
                scanOperation: { _, _, _ in report })
            let conversationsDir = scratch.appendingPathComponent(
                "Conversations-\(UUID().uuidString)", isDirectory: true)
            let model = AppModel(
                entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
                catalogSnapshot: ModelCatalog.bundled,
                store: ConversationStore(directory: conversationsDir),
                userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
                storage: storage,
                downloadServices: AppDownloadServices(
                    manager: MockDownloadManager(), stateStore: nil,
                    restoresPersistedJobs: false, setupError: nil),
                installed: installed,
                seedRecordedRuns: false, startDiscovery: false)

            let probe = DestinationProbe(model: model, modelID: .qwen4_35BA3B_oQ3e)
            let continuation = try XCTUnwrap(probe.continuation, folderName)
            XCTAssertEqual(
                continuation.folder.standardizedFileURL.path,
                artifactRoot.standardizedFileURL.path, folderName)
            XCTAssertEqual(probe.candidates.map(\.key), [artifactKey], folderName)

            let layout = try XCTUnwrap(probe.layout(for: artifactRoot), folderName)
            XCTAssertEqual(
                layout.directory.standardizedFileURL.path,
                artifactRoot.standardizedFileURL.path, folderName)
            XCTAssertEqual(layout.state, .reusable, folderName)
            XCTAssertEqual(
                probe.spaceTarget(for: artifactRoot, layout: layout).standardizedFileURL.path,
                artifactRoot.standardizedFileURL.path,
                "spaceTarget must stay inside directly-registered custom artifact root")
            XCTAssertEqual(probe.verdict(at: artifactRoot), .fits, folderName)
            XCTAssertNil(probe.listedAlternative, folderName)

            let selection = DownloadDestinationSelection()
            let picked = try DestinationCandidateSelection.autoSelect(
                into: selection,
                installed: installed,
                preferredDirectory: artifactRoot,
                storage: storage,
                candidates: probe.candidates,
                fits: { probe.verdict(at: $0.url)?.canTakeDownload == true })
            XCTAssertEqual(picked?.key, artifactKey, folderName)
            selection.cancel()
        }
    }

    /// Downloading Model 1 into a newly picked non-artifact parent folder
    /// registers that parent folder on completion (no duplicate copies/scans),
    /// and opening DestinationPicker for Model 2 offers that parent folder in
    /// Save to and resolves Model 2 as a sibling rather than nesting.
    func testFreshNonArtifactParentFolderIsRegisteredOnCompletionAndOfferedForSecondModel()
        async throws
    {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-parent-reg-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let parent = scratch.appendingPathComponent("Minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)

        let revision = String(repeating: "a", count: 40)
        let repo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun", revision: revision)
        let manifestData = try JSONSerialization.data(
            withJSONObject: [
                "format": "qwen4_moe_container",
                "format_version": 3,
                "source": [
                    "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                    "revision": String(repeating: "b", count: 40),
                ],
                "files": ["layer00/layer00-experts.expb": ["bytes": 16]],
                "metadata_files": [
                    "config.json": ["bytes": 2, "sha256": String(repeating: "c", count: 64)],
                    "tiktoken.model": ["bytes": 2, "sha256": String(repeating: "d", count: 64)],
                ],
            ] as [String: Any],
            options: [.sortedKeys])
        let payloadData = Data(repeating: 0x33, count: 16)
        let files: [String: Data] = [
            "manifest.json": manifestData,
            "layer00/layer00-experts.expb": payloadData,
        ]
        let transport = ParentRegistrationHubTransport(revision: revision, files: files)
        let baseQwen = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_GSQRCO))
        let qwenDescriptor = ModelDescriptor(
            id: baseQwen.id, displayName: baseQwen.displayName, architecture: baseQwen.architecture,
            layout: baseQwen.layout, source: .huggingFaceRepo(repo),
            payloadBytes: UInt64(payloadData.count), metadataBytes: UInt64(manifestData.count),
            payloadFileCount: 1, metadataFileCount: 1,
            largestFileBytes: UInt64(payloadData.count),
            minimumBudgetBytes: baseQwen.minimumBudgetBytes, runner: baseQwen.runner,
            licenseName: baseQwen.licenseName,
            licenseAcknowledgementRequired: baseQwen.licenseAcknowledgementRequired,
            notes: baseQwen.notes)
        let v41Descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash_GSQRCO))
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [qwenDescriptor, v41Descriptor])

        let storage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let stateStore = InMemoryDownloadStateStore()
        let manager = DownloadManager(
            transport: transport, storage: storage, stateStore: stateStore,
            catalogEndpoint: URL(string: "https://parent-registration.invalid")!)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: snapshot),
            catalogSnapshot: snapshot,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: stateStore,
                restoresPersistedJobs: true, setupError: nil),
            installed: InstalledModels(
                storage: storage, catalog: snapshot, ledger: InMemoryVerificationLedger(),
                treeTransport: transport),
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        XCTAssertTrue(model.installed.locationKeys.isEmpty)
        let controller = try XCTUnwrap(model.prepareDownload(for: .qwen4_35BA3B_GSQRCO))
        var options = DownloadOptions()
        options.chunkBytes = 1 << 20
        options.freeSpaceHeadroomOverrideBytes = 1 << 20
        let destination = try DownloadDestinationAuthorization.authorize(parent, storage: storage)
        let started = await controller.start(
            destination: destination.directory, scope: destination.scope, options: options)
        XCTAssertTrue(started, controller.operationError ?? "")

        let deadline = Date().addingTimeInterval(20)
        while Date() < deadline {
            if controller.state.isReady,
                !model.installed.isScanning,
                model.installed.isInstalled(.qwen4_35BA3B_GSQRCO)
            {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertTrue(controller.state.isReady, "\(controller.state)")
        XCTAssertNil(model.artifactRegistrationError)
        XCTAssertEqual(model.installed.locationKeys.count, 1)
        let registeredKey = try XCTUnwrap(model.installed.locationKeys.first)
        XCTAssertEqual(
            URL(
                fileURLWithPath: try XCTUnwrap(model.installed.recordedPath(of: registeredKey)),
                isDirectory: true
            ).standardizedFileURL.path,
            parent.standardizedFileURL.path,
            "the non-artifact parent folder should be registered rather than only the child artifact")
        XCTAssertEqual(model.installed.installations(of: .qwen4_35BA3B_GSQRCO).count, 1)

        let secondProbe = DestinationProbe(model: model, modelID: .deepseekV41Flash_GSQRCO)
        XCTAssertEqual(
            secondProbe.candidates.map { $0.url.standardizedFileURL.path },
            [parent.standardizedFileURL.path])
        let secondLayout = try XCTUnwrap(secondProbe.layout(for: parent))
        XCTAssertEqual(
            secondLayout.directory.standardizedFileURL.path,
            parent.appendingPathComponent(
                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun", isDirectory: true
            ).standardizedFileURL.path)
        XCTAssertEqual(secondLayout.state, .absent)
        XCTAssertTrue(secondLayout.state.allowsWriting)
    }

    /// Probing a directly-registered artifact-root folder must check capacity
    /// on the artifact root itself rather than stepping up to its ungranted
    /// parent directory.
    func testDestinationProbeDoesNotStepAboveArtifactRootForSpaceCheck() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-artifact-space-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let artifactRoot = scratch.appendingPathComponent(
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: artifactRoot, withIntermediateDirectories: true)

        let artifactKey = StorageKey("artifact-location.qwen3bit-direct")
        let coding = DestinationScopeCoding()
        let roomy = FreeSpace(
            optimisticBytes: 1_000_000_000_000, dependableBytes: 1_000_000_000_000,
            totalBytes: 1_000_000_000_000, volumeName: "User", isReadOnly: false,
            isRemovable: false, isInternal: true)
        let unknown = FreeSpace(
            optimisticBytes: nil, dependableBytes: nil, totalBytes: nil,
            volumeName: nil, isReadOnly: false, isRemovable: false, isInternal: nil)
        // Parent `scratch` is NOT granted (returns unknown space); only
        // `artifactRoot` itself has a grant and reports free space.
        let storage = AutoSelectTestStorage(
            remembered: [artifactKey: artifactRoot],
            spaces: [
                scratch.standardizedFileURL.path: unknown,
                artifactRoot.standardizedFileURL.path: roomy,
            ],
            coding: coding)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: artifactRoot.path, displayName: artifactRoot.lastPathComponent,
                    isMounted: true, storageKey: artifactKey, artifacts: [], unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
            catalogSnapshot: ModelCatalog.bundled,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        let probe = DestinationProbe(model: model, modelID: .qwen4_35BA3B_GSQRCO)
        XCTAssertEqual(probe.space(at: artifactRoot)?.downloadBytes, 1_000_000_000_000)
        XCTAssertEqual(probe.verdict(at: artifactRoot), .fits)
    }

    /// Probing a registered candidate must resolve and briefly hold its
    /// security scope (releasing it immediately afterwards) so sandboxed
    /// folders report their real space and folder state instead of failing
    /// unscoped with EPERM/.occupied. Caching the probe avoids re-opening the
    /// scope on subsequent renders.
    func testDestinationProbeOpensAndReleasesSecurityScopeForRegisteredCandidate() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-scoped-probe-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let userDir = scratch.appendingPathComponent("User", isDirectory: true)
        try FileManager.default.createDirectory(at: userDir, withIntermediateDirectories: true)

        let key = StorageKey("artifact-location.user-scoped")
        let coding = DestinationScopeCoding()
        let roomy = FreeSpace(
            optimisticBytes: 800_000_000_000, dependableBytes: 800_000_000_000,
            totalBytes: 1_000_000_000_000, volumeName: "User", isReadOnly: false,
            isRemovable: false, isInternal: true)
        let storage = ScopeRequiringTestStorage(
            remembered: [key: userDir],
            spaces: [userDir.standardizedFileURL.path: roomy],
            coding: coding)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: userDir.path, displayName: "User", isMounted: true,
                    storageKey: key, artifacts: [], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
            catalogSnapshot: ModelCatalog.bundled,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        let probe = DestinationProbe(model: model, modelID: .qwen4_35BA3B_GSQRCO)
        let candidate = try XCTUnwrap(probe.candidates.first)

        // Unscoped probing of the raw URL fails because the scope is closed.
        XCTAssertEqual(probe.verdict(at: candidate.url), .unknownSpace)
        XCTAssertEqual(storage.resolveCount, 0)

        // Scoped candidate probing resolves the bookmark, sees the live scope,
        // reports `.fits`, and releases the scope before returning.
        let result = probe.probe(candidate)
        XCTAssertEqual(result.space?.downloadBytes, 800_000_000_000)
        XCTAssertEqual(result.verdict, .fits)
        XCTAssertTrue(result.canTakeDownload)
        XCTAssertEqual(storage.resolveCount, 1)
        XCTAssertEqual(coding.starts, 1)
        XCTAssertEqual(coding.stops, 1)
        XCTAssertFalse(storage.hasActiveScope, "scope must be released immediately after probe")

        // Using a cached snapshot serves repeated reads without re-resolving.
        let cachedProbe = DestinationProbe(
            model: model, modelID: .qwen4_35BA3B_GSQRCO,
            candidateProbes: [candidate.key: result])
        XCTAssertEqual(cachedProbe.cachedOrProbed(candidate), result)
        XCTAssertEqual(cachedProbe.cachedOrProbed(candidate), result)
        XCTAssertEqual(storage.resolveCount, 1)

        // A candidate whose bookmark cannot be resolved reports `.unusable`.
        storage.forget(key)
        let unreadable = probe.probe(candidate)
        XCTAssertNil(unreadable.space)
        XCTAssertEqual(unreadable.verdict, .unusable)
        XCTAssertFalse(unreadable.canTakeDownload)
    }

    /// `probe(directory:)` refreshes the verdict and free space for an already-
    /// authorized directory (without calling `storage.resolve`) so cached
    /// candidate rows stay synchronized after `selectRegisteredLocation` or
    /// `acceptPickedFolder`.
    func testDestinationProbeDirectoryUpdatesCachedRowWithoutReResolving() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-dir-probe-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let userDir = scratch.appendingPathComponent("User", isDirectory: true)
        try FileManager.default.createDirectory(at: userDir, withIntermediateDirectories: true)

        let key = StorageKey("artifact-location.user-sync")
        let coding = DestinationScopeCoding()
        let roomy = FreeSpace(
            optimisticBytes: 800_000_000_000, dependableBytes: 800_000_000_000,
            totalBytes: 1_000_000_000_000, volumeName: "User", isReadOnly: false,
            isRemovable: false, isInternal: true)
        let storage = ScopeRequiringTestStorage(
            remembered: [key: userDir],
            spaces: [userDir.standardizedFileURL.path: roomy],
            coding: coding)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: userDir.path, displayName: "User", isMounted: true,
                    storageKey: key, artifacts: [], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
            catalogSnapshot: ModelCatalog.bundled,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        let probe = DestinationProbe(model: model, modelID: .qwen4_35BA3B_GSQRCO)
        let candidate = try XCTUnwrap(probe.candidates.first)
        let destination = try DownloadDestinationAuthorization.authorize(
            userDir, storage: storage)
        defer { destination.scope.release() }

        // Authorizing the picked directory opens the scope directly; probing
        // it refreshes the cached result without calling `storage.resolve`.
        let refreshed = probe.probe(directory: destination.directory)
        XCTAssertEqual(refreshed.space?.downloadBytes, 800_000_000_000)
        XCTAssertEqual(refreshed.verdict, .fits)
        XCTAssertEqual(storage.resolveCount, 0)

        let staleCache: [StorageKey: DestinationCandidateProbe] = [
            key: DestinationCandidateProbe(space: nil, verdict: .unusable, remainingBytes: nil)
        ]
        var syncedCache = staleCache
        syncedCache[key] = refreshed
        let syncedProbe = DestinationProbe(
            model: model, modelID: .qwen4_35BA3B_GSQRCO, candidateProbes: syncedCache)
        XCTAssertEqual(syncedProbe.cachedOrProbed(candidate)?.verdict, .fits)
        XCTAssertEqual(syncedProbe.cachedOrProbed(candidate)?.space?.downloadBytes, 800_000_000_000)

        // And when an existing file occupies the model's subfolder, re-probing
        // the authorized directory immediately flips the cached row to `.occupied`.
        let subfolder = userDir.appendingPathComponent(
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: subfolder, withIntermediateDirectories: true)
        try Data("stranger".utf8).write(to: subfolder.appendingPathComponent("notes.txt"))

        let occupied = probe.probe(directory: destination.directory)
        XCTAssertEqual(occupied.verdict, .occupied)
        XCTAssertFalse(occupied.canTakeDownload)
        XCTAssertEqual(storage.resolveCount, 0)
    }
}

private final class ScopeRequiringTestStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL]
    private let spaces: [String: FreeSpace]
    private let coding: DestinationScopeCoding
    private(set) var resolveCount = 0

    init(
        remembered: [StorageKey: URL],
        spaces: [String: FreeSpace],
        coding: DestinationScopeCoding
    ) {
        self.remembered = remembered
        self.spaces = spaces
        self.coding = coding
    }

    var hasActiveScope: Bool { coding.starts > coding.stops }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }

    func freeSpace(at url: URL) -> FreeSpace {
        guard hasActiveScope else {
            return FreeSpace(
                optimisticBytes: nil, dependableBytes: nil, totalBytes: nil,
                volumeName: nil, isReadOnly: false, isRemovable: false, isInternal: nil)
        }
        return spaces[url.standardizedFileURL.path] ?? FreeSpace(describe(url))
    }

    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        StorageManager.verdict(
            bytes: bytes, headroomBytes: headroomBytes, space: freeSpace(at: url), path: url.path)
    }

    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url, coding: coding) }

    @discardableResult
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.lock()
        remembered[key] = url.standardizedFileURL
        lock.unlock()
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.standardizedFileURL.path, byteCount: 1)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        let url: URL? = lock.withLock {
            resolveCount += 1
            return remembered[key]
        }
        guard let url else { throw StorageError.noBookmark(key) }
        return StorageScope(url: url, coding: coding)
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.withLock({ remembered[key] }).map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 1)
        }
    }

    func forget(_ key: StorageKey) {
        lock.withLock { _ = remembered.removeValue(forKey: key) }
    }

    func knownLocations() -> [StorageKey] {
        lock.withLock { remembered.keys.sorted { $0.rawValue < $1.rawValue } }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.standardizedFileURL.path.utf8) }
}

private final class ParentRegistrationHubTransport: HTTPTransport, @unchecked Sendable {
    private let revision: String
    private let files: [String: Data]

    init(revision: String, files: [String: Data]) {
        self.revision = revision
        self.files = files
    }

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

private final class AutoSelectTestStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL]
    private let spaces: [String: FreeSpace]
    private let coding: DestinationScopeCoding
    private(set) var rememberCallCount = 0

    init(
        remembered: [StorageKey: URL],
        spaces: [String: FreeSpace],
        coding: DestinationScopeCoding
    ) {
        self.remembered = remembered
        self.spaces = spaces
        self.coding = coding
    }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }

    func freeSpace(at url: URL) -> FreeSpace {
        let path = url.standardizedFileURL.path
        return spaces[path] ?? FreeSpace(describe(url))
    }

    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        StorageManager.verdict(
            bytes: bytes, headroomBytes: headroomBytes, space: freeSpace(at: url), path: url.path)
    }

    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url, coding: coding) }

    @discardableResult
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.lock()
        rememberCallCount += 1
        remembered[key] = url.standardizedFileURL
        lock.unlock()
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.standardizedFileURL.path, byteCount: 1)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        guard let url = lock.withLock({ remembered[key] }) else {
            throw StorageError.noBookmark(key)
        }
        return StorageScope(url: url, coding: coding)
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.withLock({ remembered[key] }).map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 1)
        }
    }

    func forget(_ key: StorageKey) {
        lock.withLock { _ = remembered.removeValue(forKey: key) }
    }

    func knownLocations() -> [StorageKey] {
        lock.withLock { remembered.keys.sorted { $0.rawValue < $1.rawValue } }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.standardizedFileURL.path.utf8) }
}

/// P1-1: Destination probing and candidate selection refuse drives without
/// persistent file identifiers (exFAT / FAT32) with an APFS notice.
extension StorageLocationTests {
    func testDestinationProbeRefusesNonPersistentIDDriveAsRequiresAPFS() throws {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-exfat-probe-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let driveDir = scratch.appendingPathComponent("EXFAT", isDirectory: true)
        try FileManager.default.createDirectory(at: driveDir, withIntermediateDirectories: true)

        let key = StorageKey("artifact-location.exfat")
        let coding = DestinationScopeCoding()
        let roomy = FreeSpace(
            optimisticBytes: 2_000_000_000_000, dependableBytes: 2_000_000_000_000,
            totalBytes: 2_000_000_000_000, volumeName: "EXFAT", isReadOnly: false,
            isRemovable: true, isInternal: false)
        let storage = NonPersistentDestinationTestStorage(
            remembered: [key: driveDir],
            spaces: [driveDir.standardizedFileURL.path: roomy],
            coding: coding)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: driveDir.path, displayName: "EXFAT", isMounted: true,
                    storageKey: key, artifacts: [], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            scanOperation: { _, _, _ in report })
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: ModelCatalog.bundled),
            catalogSnapshot: ModelCatalog.bundled,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        let probe = DestinationProbe(model: model, modelID: .deepseekV41Flash)
        let candidate = try XCTUnwrap(probe.candidates.first)
        let result = probe.probe(candidate)
        XCTAssertEqual(result.verdict, .requiresAPFS)
        XCTAssertFalse(result.canTakeDownload)
        XCTAssertEqual(result.verdict?.line, "This drive needs APFS format to store models.")

        let spaceVerdict = probe.spaceVerdict(at: driveDir)
        guard case .refused(.persistentFileIDsUnavailable)? = spaceVerdict else {
            return XCTFail("expected persistentFileIDsUnavailable, got \(String(describing: spaceVerdict))")
        }
        let destination = AuthorizedDownloadDestination(
            directory: driveDir, scope: try storage.scope(for: driveDir))
        defer { destination.scope.release() }
        XCTAssertFalse(
            DestinationCandidateSelection.canStartDownload(
                destination: destination,
                layout: probe.layout(for: driveDir),
                options: DownloadSettings.options(),
                verdict: spaceVerdict!))
        XCTAssertEqual(
            DestinationRefusal(startError: .persistentFileIDsUnavailable(path: driveDir.path))
                .notice.text,
            "This drive needs APFS format to store models.")
    }
}

private final class NonPersistentDestinationTestStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL]
    private let spaces: [String: FreeSpace]
    private let coding: any SecurityScopedURLCoding

    init(
        remembered: [StorageKey: URL],
        spaces: [String: FreeSpace],
        coding: any SecurityScopedURLCoding
    ) {
        self.remembered = remembered
        self.spaces = spaces
        self.coding = coding
    }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace {
        spaces[url.standardizedFileURL.path] ?? FreeSpace(describe(url))
    }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        StorageManager.verdict(
            bytes: bytes, headroomBytes: headroomBytes, space: freeSpace(at: url), path: url.path)
    }
    func scope(for url: URL) throws -> StorageScope { StorageScope(url: url, coding: coding) }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.withLock { remembered[key] = url.standardizedFileURL }
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.standardizedFileURL.path, byteCount: 1)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope {
        guard let url = lock.withLock({ remembered[key] }) else {
            throw StorageError.noBookmark(key)
        }
        return StorageScope(url: url, coding: coding)
    }
    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.withLock({ remembered[key] }).map {
            StorageBookmark(key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 1)
        }
    }
    func forget(_ key: StorageKey) { lock.withLock { _ = remembered.removeValue(forKey: key) } }
    func knownLocations() -> [StorageKey] {
        lock.withLock { remembered.keys.sorted { $0.rawValue < $1.rawValue } }
    }
    func bookmarkData(for url: URL) throws -> Data { Data(url.standardizedFileURL.path.utf8) }
    func supportsPersistentFileIDs(at url: URL) -> Bool? { false }
}

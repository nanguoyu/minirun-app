import Foundation
import MinirunKit
import StorageCore
import XCTest

@testable import MinirunApp

/// A download and the App leaving the screen on an iPhone or iPad whose system
/// continues it: the person's Download or Resume asks the system to keep the
/// transfer and its check of files running, leaving neither pauses nor stops
/// them, and the system's expiration, the person's cancel in its indicator or
/// its refusal bring back the pause on leaving, which keeps every fetched file
/// and resumes on return.
@MainActor
final class DownloadBackgroundTests: XCTestCase {

    private var roots: [URL] = []

    override func tearDown() async throws {
        for root in roots { try? FileManager.default.removeItem(at: root) }
        roots = []
        try await super.tearDown()
    }

    // MARK: - Condition 1: the system continues the download

    func testADownloadTheSystemContinuesKeepsRunningAfterTheAppLeaves() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        XCTAssertEqual(continuation.begun.count, 1, "Download asks the system once")
        XCTAssertEqual(
            continuation.begun.first?.title, "Downloading \(model.displayName(of: .kimiK3))")
        try await until("the transfer runs") { Self.isActive(download.state) }

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        let atLeaving = Self.bytes(download.state)
        try await until("bytes growing with the App off screen") {
            Self.isActive(download.state) && Self.bytes(download.state) > atLeaving
        }
        try await Task.sleep(for: .milliseconds(1_200))
        XCTAssertTrue(Self.isActive(download.state), "leaving paused it: \(download.state)")
        XCTAssertTrue(continuation.isRunning)

        // The system's indicator counts fetching bytes against the fetching total.
        let reported = try XCTUnwrap(continuation.updates.last)
        let planBytes = try XCTUnwrap(download.plan?.totalBytes)
        XCTAssertEqual(reported.totalBytes, Int64(planBytes))
        XCTAssertGreaterThan(reported.completedBytes, 0)
        XCTAssertEqual(reported.phase, .fetching)

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .active)
        await download.cancel()
        try await until("the continuation ends with the download") { !continuation.isRunning }
        XCTAssertEqual(continuation.endings, [true], "a person's cancel is not a failure")
    }

    func testThePersonsResumeAsksTheSystemAgain() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        try await until("the transfer runs") { Self.isActive(download.state) }
        await download.pause()
        try await until("the person's pause") { Self.isPaused(download.state) }
        try await until("the continuation lets go of a paused download") {
            !continuation.isRunning
        }

        await download.resume()
        XCTAssertEqual(continuation.begun.count, 2, "Resume asks the system again")
        XCTAssertTrue(continuation.isRunning)
        try await until("the transfer runs again") { Self.isActive(download.state) }
        model.transitionScene(to: .background)
        try await Task.sleep(for: .milliseconds(600))
        XCTAssertTrue(Self.isActive(download.state), "\(download.state)")
        model.transitionScene(to: .active)
        await download.cancel()
    }

    /// Download Again restarts the transfer with a file starting while the
    /// state still reads incomplete. The continuation holds it through the
    /// seconds before the first progress, and leaving does not pause it.
    func testDownloadAgainStaysHeldUntilItsTransferRuns() async throws {
        let manager = ScriptedTransferManager()
        let model = Self.model(manager: manager)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        let job = try XCTUnwrap(download.jobID)
        manager.send(.progress(manager.progress(of: job, fraction: 1)), to: job)
        try await until("the transfer runs") { Self.isActive(download.state) }
        manager.finishIncomplete(job)
        try await until("the check finds a file missing") {
            if case .incomplete = download.state { return true }
            return false
        }
        try await until("the continuation lets go") { !continuation.isRunning }
        XCTAssertEqual(continuation.endings, [false])

        await download.repair()
        XCTAssertEqual(continuation.begun.count, 2, "Download Again asks the system")
        let path = try XCTUnwrap(download.plan?.files.first?.path)
        try await until("the first file starts again") {
            download.fileActivity[path] == .downloading
        }
        // Two refreshes pass before the transfer reports its first progress.
        try await Task.sleep(for: .milliseconds(2_500))
        XCTAssertTrue(continuation.isRunning, "the continuation let go of Download Again")
        XCTAssertEqual(continuation.endings, [false])

        manager.send(.progress(manager.progress(of: job, fraction: 0.99)), to: job)
        try await until("the transfer runs again") { Self.isActive(download.state) }
        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertTrue(Self.isActive(download.state), "leaving paused it: \(download.state)")
        model.transitionScene(to: .active)
        await download.cancel()
    }

    func testSeveralDownloadsShareOneContinuation() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let first = try await start(.kimiK3, in: model)
        let second = try await start(.deepseekV4Flash, in: model)
        XCTAssertEqual(continuation.begun.count, 1, "one continuation holds both")
        try await until("both transfers run") {
            Self.isActive(first.state) && Self.isActive(second.state)
        }
        XCTAssertEqual(continuation.updates.last?.title, "Downloading 2 models")

        model.transitionScene(to: .background)
        try await Task.sleep(for: .milliseconds(600))
        XCTAssertTrue(Self.isActive(first.state), "\(first.state)")
        XCTAssertTrue(Self.isActive(second.state), "\(second.state)")

        // One stops: the other is still held, and the system still holds it.
        model.transitionScene(to: .active)
        await first.cancel()
        try await Task.sleep(for: .milliseconds(1_200))
        XCTAssertTrue(continuation.isRunning)
        await second.cancel()
        try await until("the continuation ends with the last download") {
            !continuation.isRunning
        }
        XCTAssertEqual(continuation.endings.count, 1)
    }

    func testAContinuedDownloadsCheckOfItsFilesGoesOnAfterTheAppLeaves() async throws {
        let manager = ScriptedTransferManager()
        let model = Self.model(manager: manager)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        let job = try XCTUnwrap(download.jobID)
        XCTAssertEqual(continuation.begun.count, 1)
        manager.send(.progress(manager.progress(of: job, fraction: 1)), to: job)
        try await until("the transfer runs") { Self.isActive(download.state) }
        let total = try XCTUnwrap(download.plan?.totalBytes)
        manager.send(
            .verificationStarted(depth: .digestPayload, filesTotal: 2, bytesTotal: total), to: job)
        try await until("the closing check") { Self.isVerifying(download.state) }

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        manager.send(
            .verificationProgress(
                filesChecked: 1, filesTotal: 2, bytesChecked: total / 2, bytesTotal: total),
            to: job)
        try await until("the check counted in the system's indicator") {
            continuation.updates.last?.phase == .checking
                && continuation.updates.last?.completedBytes == Int64(total / 2)
                && continuation.updates.last?.totalBytes == Int64(total)
        }
        XCTAssertTrue(Self.isVerifying(download.state), "\(download.state)")
        XCTAssertEqual(continuation.updates.last?.subtitle, "Checking files…")
        XCTAssertEqual(continuation.updates.last?.wholePercent, 50)
        XCTAssertEqual(continuation.updates.last?.scaledCompletedUnitCount, 5_000)

        manager.finish(job)
        try await until("the download is ready") { download.state.isReady }
        try await until("the continuation ends") { !continuation.isRunning }
        XCTAssertEqual(continuation.endings, [true])
        model.transitionScene(to: .active)
    }

    func testLeavingDoesNotStopAContinuedCheckOfFiles() async throws {
        let manager = ScriptedTransferManager()
        let model = Self.model(manager: manager)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        let job = try XCTUnwrap(download.jobID)
        manager.send(.progress(manager.progress(of: job, fraction: 1)), to: job)
        try await until("the transfer runs") { Self.isActive(download.state) }
        download.verify()
        try await until("the check waits on the files") { manager.isChecking }

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertFalse(manager.checkWasCancelled, "leaving stopped the check")
        XCTAssertTrue(Self.isVerifying(download.state), "\(download.state)")

        manager.passCheck()
        try await until("the download is ready") { download.state.isReady }
        try await until("the continuation ends") { !continuation.isRunning }
        XCTAssertEqual(continuation.endings, [true])
        model.transitionScene(to: .active)
    }

    /// P1-4: After a download reaches `.ready`, the background continuation and
    /// `hasActiveProcessWork` must remain active until `pendingDownloadEvidence`
    /// finishes recording into the verification ledger.
    func testDownloadContinuationStaysAliveWhilePendingDownloadEvidenceWritesToLedger()
        async throws
    {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("DownloadEvidenceCont-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        roots.append(scratch)
        let copyDir = scratch.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: copyDir, withIntermediateDirectories: true)
        try Data(
            """
            {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
             "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
             "files":1,"bytes":4}
            """.utf8
        ).write(to: copyDir.appendingPathComponent("index.json"))

        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let manager = ScriptedTransferManager()
        let evidenceLock = NSLock()
        var evidenceContinuation: CheckedContinuation<Void, Never>?
        var evidenceStarted = false
        let installed = InstalledModels(
            storage: storage, catalog: CatalogFixtures.snapshot,
            ledger: InMemoryVerificationLedger(),
            downloadEvidenceOperation: { proof, _, _ in
                await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                    evidenceLock.withLock {
                        evidenceStarted = true
                        evidenceContinuation = c
                    }
                }
                return ArtifactVerificationRecord(
                    rootPath: proof.rootPath, state: .fullyVerified, checkedAt: Date(),
                    detail: "recorded", evidence: nil)
            })
        installed.addLocation(scratch)
        try await until("initial scan") { !installed.isScanning && installed.scanCount > 0 }

        let model = AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: nil, restoresPersistedJobs: false,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        let job = try XCTUnwrap(download.jobID)
        manager.send(.progress(manager.progress(of: job, fraction: 1)), to: job)
        try await until("transfer active") { Self.isActive(download.state) }

        // Queue download verification proof before the download flips `.ready`,
        // mirroring `registerDownloadedArtifact` firing inside `.finished`.
        let repo = try XCTUnwrap(CatalogFixtures.kimiK3.descriptor.source.repo)
        installed.recordDownloadVerification(
            DownloadVerificationProof(
                model: .kimiK3, repository: repo, rootPath: copyDir.path,
                files: [], checkedAt: Date()))
        try await until("ledger write in flight") {
            evidenceLock.withLock { evidenceStarted }
        }
        manager.finish(job)
        try await until("download is ready") { download.state.isReady }

        // Even after a continuation refresh interval, the continuation and
        // process activity MUST stay alive while the ledger write is running.
        try await Task.sleep(for: .milliseconds(1_200))
        XCTAssertTrue(installed.hasPendingDownloadEvidence)
        XCTAssertTrue(model.hasActiveProcessWork)
        XCTAssertTrue(
            continuation.isRunning,
            "downloadContinuation must not end while pendingDownloadEvidence is writing")

        // Once the ledger write completes, the continuation ends cleanly.
        evidenceLock.withLock { evidenceContinuation }?.resume()
        try await until("evidence settled") { !installed.hasPendingDownloadEvidence }
        try await until("continuation ends") { !continuation.isRunning }
        XCTAssertEqual(continuation.endings, [true])
    }

    /// P1-4 edge case: if recording download evidence hits a transient offline
    /// error, the proof stays queued for retry on the next refresh, while the
    /// background continuation ends cleanly instead of hanging open indefinitely.
    func testDownloadContinuationEndsCleanlyWhenEvidenceWriteDefersOnTransientError()
        async throws
    {
        let scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("DownloadEvidenceOffline-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        roots.append(scratch)
        let copyDir = scratch.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: copyDir, withIntermediateDirectories: true)
        try Data(
            """
            {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
             "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
             "files":1,"bytes":4}
            """.utf8
        ).write(to: copyDir.appendingPathComponent("index.json"))

        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        let manager = ScriptedTransferManager()
        let attemptLock = NSLock()
        var attempts = 0
        let installed = InstalledModels(
            storage: storage, catalog: CatalogFixtures.snapshot,
            ledger: InMemoryVerificationLedger(),
            downloadEvidenceOperation: { _, _, _ in
                attemptLock.withLock { attempts += 1 }
                throw URLError(.notConnectedToInternet)
            })
        installed.addLocation(scratch)
        try await until("initial scan") { !installed.isScanning && installed.scanCount > 0 }

        let model = AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(
                directory: scratch.appendingPathComponent("Conversations", isDirectory: true)),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: nil, restoresPersistedJobs: false,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        let job = try XCTUnwrap(download.jobID)
        manager.send(.progress(manager.progress(of: job, fraction: 1)), to: job)
        try await until("transfer active") { Self.isActive(download.state) }

        let repo = try XCTUnwrap(CatalogFixtures.kimiK3.descriptor.source.repo)
        installed.recordDownloadVerification(
            DownloadVerificationProof(
                model: .kimiK3, repository: repo, rootPath: copyDir.path,
                files: [], checkedAt: Date()))
        manager.finish(job)
        try await until("download is ready") { download.state.isReady }
        try await until("transient attempt ran") { attemptLock.withLock { attempts >= 1 } }
        try await until("continuation ends after transient deferral") { !continuation.isRunning }
        XCTAssertTrue(
            installed.hasPendingDownloadEvidence,
            "proof must remain queued for retry on next refresh")
        XCTAssertFalse(installed.hasActiveDownloadEvidenceWork)
    }

    // MARK: - Condition 2: expiration, the person's cancel, a refusal

    /// The framework reports the person's cancel in its indicator through the
    /// same expiration handler as its own time running out, so this one path
    /// is both.
    func testExpirationWithTheAppAwayPausesKeepingProgressAndReturnResumes() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        try await until("the transfer runs") { Self.isActive(download.state) }
        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertTrue(Self.isActive(download.state), "\(download.state)")
        let beforeExpiry = Self.bytes(download.state)
        XCTAssertGreaterThan(beforeExpiry, 0)

        continuation.expire()
        try await until("the pause the expiration makes") { Self.isPaused(download.state) }
        XCTAssertFalse(continuation.isRunning)
        let kept = Self.bytes(download.state)
        XCTAssertGreaterThanOrEqual(kept, beforeExpiry, "the pause lost fetched bytes")

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .active)
        try await until("the transfer going on") { Self.isActive(download.state) }
        XCTAssertGreaterThanOrEqual(Self.bytes(download.state), kept)
        XCTAssertEqual(
            continuation.begun.count, 1, "the App's own resume on return asks the system nothing")
        await download.cancel()
    }

    func testExpirationWithTheAppOnScreenLeavesTheDownloadRunning() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let continuation = RecordingDownloadContinuation(accepts: true)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        XCTAssertTrue(continuation.isRunning)
        try await until("the transfer runs") { Self.isActive(download.state) }
        continuation.expire()
        XCTAssertFalse(continuation.isRunning)
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertTrue(Self.isActive(download.state), "\(download.state)")

        // Without the system's continuation, leaving pauses it as before.
        model.transitionScene(to: .background)
        try await until("the pause for leaving the screen") { Self.isPaused(download.state) }
        model.transitionScene(to: .active)
        try await until("the transfer going on") { Self.isActive(download.state) }
        await download.cancel()
    }

    func testARefusalLeavesThePauseOnLeavingInPlace() async throws {
        let model = AppModel.freshForTests(installedModel: nil)
        let continuation = RecordingDownloadContinuation(accepts: false)
        model.downloadContinuation = continuation
        model.transitionScene(to: .active)

        let download = try await start(.kimiK3, in: model)
        XCTAssertEqual(continuation.begun.count, 1, "Download asked the system")
        XCTAssertFalse(continuation.isRunning)
        try await until("the transfer runs") { Self.isActive(download.state) }

        model.transitionScene(to: .inactive)
        model.transitionScene(to: .background)
        try await until("the pause for leaving the screen") { Self.isPaused(download.state) }
        let kept = Self.bytes(download.state)
        model.transitionScene(to: .inactive)
        model.transitionScene(to: .active)
        try await until("the transfer going on") { Self.isActive(download.state) }
        XCTAssertGreaterThanOrEqual(Self.bytes(download.state), kept)
        XCTAssertTrue(continuation.endings.isEmpty)
        await download.cancel()
    }

    // MARK: - What the indicator counts

    func testTheIndicatorCountsActivePhaseBytesAndScalesForSystemProgress() {
        let gigabyte: UInt64 = 1_000_000_000
        var fetching = ProgressSnapshot.empty(totalBytes: 30 * gigabyte, filesTotal: 4)
        fetching.verifiedBytes = 24_630_000_000
        let singleFetching = DownloadContinuationProgress([
            .init(name: "Qwen4 35B-A3B", state: .active(fetching), planBytes: 30 * gigabyte)
        ])
        XCTAssertEqual(singleFetching.phase, .fetching)
        XCTAssertEqual(singleFetching.totalBytes, Int64(30 * gigabyte))
        XCTAssertEqual(singleFetching.completedBytes, 24_630_000_000)
        XCTAssertEqual(singleFetching.wholePercent, 82)
        XCTAssertEqual(singleFetching.scaledCompletedUnitCount, 8_210)
        let singleFigure = DownloadWords.runningFigure(24_630_000_000, of: 30 * gigabyte)
        XCTAssertEqual(singleFetching.subtitle, singleFigure.value + " " + singleFigure.detail)

        var mixedFetching = ProgressSnapshot.empty(totalBytes: 100 * gigabyte, filesTotal: 4)
        mixedFetching.verifiedBytes = 40 * gigabyte
        let checking = ProgressSnapshot.empty(totalBytes: 100 * gigabyte, filesTotal: 4)

        let mixed = DownloadContinuationProgress([
            .init(name: "A", state: .active(mixedFetching), planBytes: 100 * gigabyte),
            .init(
                name: "B",
                state: .verifying(
                    .checking(
                        filesChecked: 1, filesTotal: 4, bytesChecked: 30 * gigabyte,
                        bytesTotal: 100 * gigabyte), checking),
                planBytes: 100 * gigabyte),
            .init(
                name: "C", state: .ready(measuredBytes: 100 * gigabyte, fileCount: 4),
                planBytes: 100 * gigabyte),
        ])
        XCTAssertEqual(mixed.totalBytes, Int64(100 * gigabyte))
        XCTAssertEqual(mixed.completedBytes, Int64(40 * gigabyte))
        XCTAssertEqual(mixed.wholePercent, 40)
        XCTAssertEqual(mixed.scaledCompletedUnitCount, 4_000)
        XCTAssertEqual(mixed.title, "Downloading 3 models")
        XCTAssertEqual(mixed.phase, .fetching)
        let figure = DownloadWords.runningFigure(40 * gigabyte, of: 100 * gigabyte)
        XCTAssertEqual(mixed.subtitle, figure.value + " " + figure.detail)

        let checkingStart = DownloadContinuationProgress([
            .init(name: "B", state: .verifying(.fileDigests, checking), planBytes: nil)
        ])
        XCTAssertEqual(checkingStart.title, "Downloading B")
        XCTAssertEqual(checkingStart.phase, .checking)
        XCTAssertEqual(checkingStart.subtitle, "Checking files…")
        XCTAssertEqual(checkingStart.totalBytes, Int64(100 * gigabyte))
        XCTAssertEqual(checkingStart.completedBytes, 0)
        XCTAssertEqual(checkingStart.scaledCompletedUnitCount, 0)

        let checkingMid = DownloadContinuationProgress([
            .init(
                name: "B",
                state: .verifying(
                    .checking(
                        filesChecked: 2, filesTotal: 4, bytesChecked: 65 * gigabyte,
                        bytesTotal: 100 * gigabyte), checking),
                planBytes: nil)
        ])
        XCTAssertEqual(checkingMid.phase, .checking)
        XCTAssertEqual(checkingMid.totalBytes, Int64(100 * gigabyte))
        XCTAssertEqual(checkingMid.completedBytes, Int64(65 * gigabyte))
        XCTAssertEqual(checkingMid.wholePercent, 65)
        XCTAssertEqual(checkingMid.scaledCompletedUnitCount, 6_500)

        let done = DownloadContinuationProgress([
            .init(
                name: "C", state: .ready(measuredBytes: 1_560 * gigabyte, fileCount: 470),
                planBytes: 1_560 * gigabyte)
        ])
        XCTAssertEqual(done.phase, .done)
        XCTAssertEqual(done.subtitle, "Ready")
        XCTAssertEqual(done.totalBytes, Int64(1_560 * gigabyte))
        XCTAssertEqual(done.completedBytes, Int64(1_560 * gigabyte))
        XCTAssertEqual(done.wholePercent, 100)
        XCTAssertEqual(
            done.scaledCompletedUnitCount, DownloadContinuationProgress.progressUnitScale)

        // A download the manager accepted and has not reported yet counts
        // its plan, nothing done.
        let accepted = DownloadContinuationProgress([
            .init(name: "A", state: .awaitingDestination, planBytes: 100 * gigabyte)
        ])
        XCTAssertEqual(accepted.totalBytes, Int64(100 * gigabyte))
        XCTAssertEqual(accepted.completedBytes, 0)
        XCTAssertEqual(accepted.scaledCompletedUnitCount, 0)
    }

    func testTheContinuationHoldsWhatMovesOrWasJustAccepted() {
        let snapshot = ProgressSnapshot.empty(totalBytes: 10, filesTotal: 1)
        XCTAssertTrue(DownloadBackgroundPolicy.holds(.active(snapshot), awaitingTransfer: false))
        XCTAssertTrue(
            DownloadBackgroundPolicy.holds(
                .verifying(.fileDigests, snapshot), awaitingTransfer: false))
        XCTAssertTrue(DownloadBackgroundPolicy.holds(.paused(snapshot), awaitingTransfer: true))
        XCTAssertFalse(DownloadBackgroundPolicy.holds(.paused(snapshot), awaitingTransfer: false))
        XCTAssertFalse(
            DownloadBackgroundPolicy.holds(
                .ready(measuredBytes: 10, fileCount: 1), awaitingTransfer: false))
        XCTAssertTrue(
            DownloadBackgroundPolicy.pausesDownloadsOnLeavingForeground(
                continuationIsRunning: false))
        XCTAssertFalse(
            DownloadBackgroundPolicy.pausesDownloadsOnLeavingForeground(
                continuationIsRunning: true))
    }

    // MARK: - Project

    func testTheDownloadIdentifierIsPermitted() throws {
        let projectRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
        let project = try String(
            contentsOf: projectRoot.appendingPathComponent("project.yml"), encoding: .utf8)
        let plist = try String(
            contentsOf: projectRoot.appendingPathComponent("Info-iOS.plist"), encoding: .utf8)
        XCTAssertTrue(project.contains("- wang.wangdongdong.minirun.download.*"))
        XCTAssertTrue(plist.contains("<string>wang.wangdongdong.minirun.download.*</string>"))
        #if os(iOS)
            XCTAssertEqual(
                ContinuedProcessingDownloadWork.permittedIdentifier,
                "wang.wangdongdong.minirun.download.*")
            XCTAssertTrue(
                ContinuedProcessingDownloadWork.identifierPrefix.hasPrefix(
                    try XCTUnwrap(Bundle.main.bundleIdentifier)))
        #endif
    }

    // MARK: - Helpers

    private func start(_ id: ModelID, in model: AppModel) async throws -> DownloadController {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(
            "DownloadBackgroundTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        roots.append(root)
        let download = try XCTUnwrap(model.prepareDownload(for: id))
        let accepted = await download.start(
            destination: root, scope: nil, options: DownloadOptions())
        XCTAssertTrue(accepted, download.operationError ?? "")
        return download
    }

    private func until(
        _ what: String, _ condition: @escaping () -> Bool
    ) async throws {
        try await DownloadForegroundTests.until(what, condition)
    }

    private static func model(manager: any DownloadManaging) -> AppModel {
        let storage = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())
        return AppModel(
            entries: CatalogFixtures.all, catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(
                directory: URL(fileURLWithPath: NSTemporaryDirectory())
                    .appendingPathComponent("MinirunTests-\(UUID().uuidString)", isDirectory: true)
            ),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: nil, restoresPersistedJobs: false,
                setupError: nil),
            installed: InstalledModels(
                storage: storage, catalog: CatalogFixtures.snapshot,
                ledger: InMemoryVerificationLedger()),
            seedRecordedRuns: false, startDiscovery: false)
    }

    static func isActive(_ state: DownloadState) -> Bool { DownloadForegroundTests.isActive(state) }
    static func isPaused(_ state: DownloadState) -> Bool { DownloadForegroundTests.isPaused(state) }
    static func isVerifying(_ state: DownloadState) -> Bool {
        if case .verifying = state { return true }
        return false
    }
    static func bytes(_ state: DownloadState) -> UInt64 { state.progress?.bytesOnDisk ?? 0 }
}

/// Stands in for the system's continued-processing scheduler. `expire()` is
/// what the framework's expiration handler does: its time is up, or the
/// person cancelled from its indicator.
@MainActor
private final class RecordingDownloadContinuation: DownloadBackgroundContinuation {
    let accepts: Bool
    private(set) var isRunning = false
    private(set) var begun: [DownloadContinuationProgress] = []
    private(set) var updates: [DownloadContinuationProgress] = []
    private(set) var endings: [Bool] = []
    private var onExpiration: (@MainActor () -> Void)?

    init(accepts: Bool) { self.accepts = accepts }

    @discardableResult
    func begin(
        _ progress: DownloadContinuationProgress,
        onExpiration: @escaping @MainActor () -> Void
    ) -> Bool {
        begun.append(progress)
        guard accepts else { return false }
        self.onExpiration = onExpiration
        isRunning = true
        return true
    }

    func update(_ progress: DownloadContinuationProgress) { updates.append(progress) }

    func end(success: Bool) {
        guard isRunning else { return }
        endings.append(success)
        onExpiration = nil
        isRunning = false
    }

    func expire() {
        guard isRunning else { return }
        let handler = onExpiration
        onExpiration = nil
        handler?()
        isRunning = false
    }
}

/// A manager whose events the test sends: a transfer that moves only when
/// told, a closing check that reports file by file, and a requested check that
/// waits until the test passes it, or stops when its task is cancelled.
private final class ScriptedTransferManager: DownloadManaging, @unchecked Sendable {
    private let lock = NSLock()
    private let planner = MockDownloadManager()
    private var plans: [DownloadJobID: DownloadPlan] = [:]
    private var destinations: [DownloadJobID: String] = [:]
    private var history: [DownloadJobID: [DownloadEvent]] = [:]
    private var subscribers: [DownloadJobID: AsyncStream<DownloadEvent>.Continuation] = [:]
    private var latest: [DownloadJobID: DownloadProgress] = [:]
    private var gate: CheckedContinuation<Void, Error>?
    private var checking = false
    private var cancelledCheck = false

    var isChecking: Bool { lock.withLock { checking } }
    var checkWasCancelled: Bool { lock.withLock { cancelledCheck } }

    func plan(for model: ModelDescriptor) async throws -> DownloadPlan {
        try await planner.plan(for: model)
    }

    func preflight(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadPreflight {
        try await planner.preflight(plan, into: destination, options: options)
    }

    func start(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadJobID {
        destination.scope?.release()
        let id = DownloadJobID()
        lock.withLock {
            plans[id] = plan
            destinations[id] = destination.directory.path
        }
        send(.planned(plan), to: id)
        return id
    }

    func events(for job: DownloadJobID) -> AsyncStream<DownloadEvent> {
        let (stream, continuation) = AsyncStream<DownloadEvent>.makeStream()
        let replay = lock.withLock { () -> [DownloadEvent] in
            subscribers[job]?.finish()
            subscribers[job] = continuation
            return history[job] ?? []
        }
        for event in replay { continuation.yield(event) }
        return stream
    }

    func send(_ event: DownloadEvent, to job: DownloadJobID) {
        let subscriber = lock.withLock { () -> AsyncStream<DownloadEvent>.Continuation? in
            history[job, default: []].append(event)
            switch event {
            case .progress(let progress), .paused(let progress), .resumed(let progress):
                latest[job] = progress
            default: break
            }
            return subscribers[job]
        }
        subscriber?.yield(event)
    }

    func progress(of job: DownloadJobID, fraction: Double) -> DownloadProgress {
        let total = lock.withLock { plans[job]?.totalBytes ?? 0 }
        let done = UInt64(Double(total) * fraction)
        let files = lock.withLock { plans[job]?.files.count ?? 0 }
        return DownloadProgress(
            job: job, planTotalBytes: total, verifiedBytes: done, fetchedUnverifiedBytes: 0,
            inFlightBytes: 0, remainingBytes: total - done, filesTotal: files,
            filesVerified: fraction >= 1 ? files : 0, filesFailed: 0, networkBytes: done,
            wastedBytes: 0, instantaneousBytesPerSecond: 0, smoothedBytesPerSecond: 0,
            estimatedTimeRemaining: nil, startedAt: Date(), elapsed: 1)
    }

    /// The closing check passed and the job finished.
    func finish(_ job: DownloadJobID) {
        guard let plan = lock.withLock({ plans[job] }),
            let destination = lock.withLock({ destinations[job] })
        else { return }
        send(
            .finished(
                DownloadSummary(
                    job: job, model: plan.model, repo: plan.repo,
                    destinationPath: destination, bytesWritten: plan.totalBytes,
                    networkBytes: plan.totalBytes, wastedBytes: 0, wallSeconds: 1,
                    meanBytesPerSecond: 1, verification: Self.report(job, plan))),
            to: job)
    }

    func passCheck() {
        let gate = lock.withLock { () -> CheckedContinuation<Void, Error>? in
            defer { self.gate = nil }
            return self.gate
        }
        gate?.resume()
    }

    func pause(_ job: DownloadJobID) async throws {
        let progress = lock.withLock { latest[job] } ?? self.progress(of: job, fraction: 0)
        send(.paused(progress), to: job)
    }

    func resume(_ job: DownloadJobID, scope: StorageScope?) async throws {
        scope?.release()
        let progress = lock.withLock { latest[job] } ?? self.progress(of: job, fraction: 0)
        send(.resumed(progress), to: job)
    }

    func cancel(_ job: DownloadJobID, keepPartialFiles: Bool) async throws {
        let progress = lock.withLock { latest[job] } ?? self.progress(of: job, fraction: 0)
        send(.cancelled(progress), to: job)
    }

    func verify(_ job: DownloadJobID, depth: VerificationDepth) async throws
        -> VerificationReport
    {
        guard let plan = lock.withLock({ plans[job] }) else {
            throw DownloadError.unknownJob(job)
        }
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<Void, Error>) in
                let cancelled = lock.withLock { () -> Bool in
                    if cancelledCheck { return true }
                    gate = continuation
                    checking = true
                    return false
                }
                if cancelled { continuation.resume(throwing: CancellationError()) }
            }
        } onCancel: {
            let gate = lock.withLock { () -> CheckedContinuation<Void, Error>? in
                cancelledCheck = true
                defer { self.gate = nil }
                return self.gate
            }
            gate?.resume(throwing: CancellationError())
        }
        return Self.report(job, plan)
    }

    /// As the real manager does it: a new lifecycle for the same job, whose
    /// first event is the first file starting again, no `.resumed` or
    /// `.planned` before it.
    func repair(_ job: DownloadJobID, from report: VerificationReport) async throws
        -> DownloadJobID
    {
        guard lock.withLock({ plans[job] }) != nil else { throw DownloadError.unknownJob(job) }
        lock.withLock { history[job] = [] }
        let path = report.pathsToRefetch.first ?? ""
        send(.fileStarted(path: path, bytes: 0, resumedAtByte: 0), to: job)
        return job
    }

    /// The closing check found the first planned file missing.
    func finishIncomplete(_ job: DownloadJobID) {
        guard let plan = lock.withLock({ plans[job] }), let missing = plan.files.first else {
            return
        }
        send(
            .verificationFinished(
                VerificationReport(
                    job: job, model: plan.model, depth: .digestPayload, checkedAt: Date(),
                    ok: plan.files.dropFirst().map(\.path), missing: [missing.path],
                    wrongSize: [], wrongDigest: [], unreadable: [:], extraneous: [],
                    bytesToRefetch: missing.sizeBytes)),
            to: job)
    }

    func jobs() async -> [DownloadJobSummary] { [] }

    func restorePersistedJobs() async throws -> DownloadRestoreReport {
        DownloadRestoreReport()
    }

    private static func report(_ job: DownloadJobID, _ plan: DownloadPlan) -> VerificationReport {
        VerificationReport(
            job: job, model: plan.model, depth: .digestPayload, checkedAt: Date(),
            ok: plan.files.map(\.path), missing: [], wrongSize: [], wrongDigest: [],
            unreadable: [:], extraneous: [])
    }
}

import Foundation
import XCTest
import iOSBench

@testable import MinirunKit

/// A scriptable stand-in for the four Foundation calls that behave differently
/// on iOS than on macOS. Mirrors the one `iOSBenchTests` already uses; it is
/// duplicated rather than shared because test targets do not export their
/// helpers, and the alternative — making it public production code — would put
/// a test double in the shipping module.
final class ScriptedURLCoding: SecurityScopedURLCoding, @unchecked Sendable {
    private let lock = NSLock()
    var staleURLs: Set<URL> = []
    var refusedURLs: Set<URL> = []
    var bookmarkFailureURLs: Set<URL> = []
    private(set) var startCount = 0
    private(set) var stopCount = 0

    func bookmarkData(for url: URL) throws -> Data {
        if bookmarkFailureURLs.contains(url) {
            throw CocoaError(.fileWriteNoPermission)
        }
        return Data(url.path.utf8)
    }

    func resolve(_ data: Data) throws -> ResolvedBookmark {
        let url = URL(fileURLWithPath: String(decoding: data, as: UTF8.self))
        return ResolvedBookmark(url: url, isStale: staleURLs.contains(url))
    }

    func startAccessing(_ url: URL) -> Bool {
        lock.lock()
        startCount += 1
        lock.unlock()
        return !refusedURLs.contains(url)
    }

    func stopAccessing(_ url: URL) {
        lock.lock()
        stopCount += 1
        lock.unlock()
    }

    var balance: Int {
        lock.lock()
        defer { lock.unlock() }
        return startCount - stopCount
    }
}

final class StorageManagerTests: XCTestCase {

    private func makeManager(
        _ coding: ScriptedURLCoding = ScriptedURLCoding()
    ) -> (StorageManager, ScriptedURLCoding, InMemoryBookmarkLedger) {
        let ledger = InMemoryBookmarkLedger()
        let store = SecurityScopedLocationStore(
            coding: coding, persistence: InMemoryBookmarkPersistence())
        return (
            StorageManager(store: store, bookmarkLedger: ledger, coding: coding), coding, ledger
        )
    }

    // MARK: - Scope lifecycle

    func testAScopeStartsOnceAndStopsExactlyOnce() {
        let (manager, coding, _) = makeManager()
        let url = URL(fileURLWithPath: "/Volumes/NVMe/artifact")
        let scope = try! manager.scope(for: url)
        XCTAssertTrue(scope.isScoped)
        XCTAssertEqual(coding.startCount, 1)
        XCTAssertEqual(coding.stopCount, 0)

        scope.release()
        XCTAssertTrue(scope.isReleased)
        XCTAssertEqual(coding.stopCount, 1)

        // Idempotent: a second release must not decrement somebody else's grant.
        scope.release()
        scope.release()
        XCTAssertEqual(coding.stopCount, 1)
        XCTAssertEqual(coding.balance, 0)
    }

    func testAURLThatNeedsNoScopeIsNotAnErrorAndIsNeverStopped() {
        let coding = ScriptedURLCoding()
        let inContainer = URL(fileURLWithPath: "/tmp/app-container")
        coding.refusedURLs = [inContainer]
        let (manager, _, _) = makeManager(coding)

        let scope = try! manager.scope(for: inContainer)
        XCTAssertFalse(scope.isScoped)
        scope.release()
        XCTAssertEqual(
            coding.stopCount, 0,
            "stop must never be paired with a start that returned false")
    }

    func testWithAccessDoesNotNestASecondGrant() {
        let (manager, coding, _) = makeManager()
        let scope = try! manager.scope(for: URL(fileURLWithPath: "/Volumes/NVMe/artifact"))
        let path = scope.withAccess { $0.lastPathComponent }
        XCTAssertEqual(path, "artifact")
        XCTAssertEqual(coding.startCount, 1)
        scope.release()
    }

    // MARK: - Bookmarks and the ledger

    func testRememberThenResolveRecordsWhereItLanded() throws {
        let (manager, _, ledger) = makeManager()
        let url = URL(fileURLWithPath: "/Volumes/NVMe/artifact")

        let bookmark = try manager.remember(url, as: .artifactRoot)
        XCTAssertEqual(bookmark.key, .artifactRoot)
        XCTAssertEqual(bookmark.recordedPath, url.path)
        XCTAssertEqual(bookmark.resolveCount, 0)
        XCTAssertNil(bookmark.lastResolvedPath)
        XCTAssertEqual(manager.knownLocations(), [.artifactRoot])

        let scope = try manager.resolve(.artifactRoot)
        XCTAssertEqual(scope.url, url)
        scope.release()

        let after = try XCTUnwrap(ledger.bookmark(.artifactRoot))
        XCTAssertEqual(after.resolveCount, 1)
        XCTAssertEqual(after.lastResolvedPath, url.path)
        XCTAssertNotNil(after.lastResolvedAt)
        XCTAssertFalse(after.pathMoved)
    }

    /// M10 found the iOS mount UUID stable across a replug and a reboot, so a
    /// resolved path that differs from the recorded one is news. `pathMoved`
    /// is what surfaces it; here it is exercised directly, because the double
    /// resolves a bookmark back to the path it was made from and cannot move
    /// a mount on its own.
    func testTheLedgerReportsAResolvedPathThatDiffersFromTheRecordedOne() {
        let bookmark = StorageBookmark(
            key: .artifactRoot, createdAt: Date(), recordedPath: "/Volumes/NVMe/artifact",
            byteCount: 12, lastResolvedPath: "/Volumes/NVMe-1/artifact", lastResolvedAt: Date(),
            resolveCount: 1, staleRewriteCount: 0)
        XCTAssertTrue(bookmark.pathMoved)

        let steady = StorageBookmark(
            key: .artifactRoot, createdAt: Date(), recordedPath: "/Volumes/NVMe/artifact",
            byteCount: 12, lastResolvedPath: "/Volumes/NVMe/artifact", lastResolvedAt: Date(),
            resolveCount: 3, staleRewriteCount: 0)
        XCTAssertFalse(steady.pathMoved)
    }

    /// A stale bookmark is rewritten *below* this layer — `SecurityScopedLocationStore`
    /// resolves it, re-bookmarks it inside an access bracket, and reports it
    /// fresh — so the scope this manager hands out is not marked stale and the
    /// grant count still balances. Asserting that here keeps the two layers
    /// from quietly disagreeing about who does the rewrite.
    func testAStaleBookmarkIsRewrittenBeforeTheScopeIsHandedOut() throws {
        let coding = ScriptedURLCoding()
        let url = URL(fileURLWithPath: "/Volumes/NVMe/artifact")
        coding.staleURLs = [url]
        let (manager, _, ledger) = makeManager(coding)
        let destination = StorageKey("test-download-destination")
        try manager.remember(url, as: destination)

        let scope = try manager.resolve(destination)
        XCTAssertFalse(scope.isStaleBookmark)
        scope.release()
        XCTAssertEqual(ledger.bookmark(destination)?.staleRewriteCount, 0)
        XCTAssertEqual(coding.balance, 0, "the rewrite's own bracket must balance too")
    }

    func testRawJobBookmarkResolutionHoldsOneBalancedGrant() throws {
        let (manager, coding, _) = makeManager()
        let url = URL(fileURLWithPath: "/Volumes/NVMe/download")
        let bookmark = try coding.bookmarkData(for: url)

        let resolved = try manager.resolveBookmarkData(bookmark)
        XCTAssertEqual(resolved.scope.url, url)
        XCTAssertEqual(resolved.bookmarkData, bookmark)
        XCTAssertFalse(resolved.wasStale)
        XCTAssertEqual(coding.balance, 1)

        resolved.scope.release()
        XCTAssertEqual(coding.balance, 0)
    }

    func testRawStaleJobBookmarkIsRefreshedInsideTheHeldGrant() throws {
        let coding = ScriptedURLCoding()
        let url = URL(fileURLWithPath: "/Volumes/NVMe/download")
        coding.staleURLs = [url]
        let (manager, _, _) = makeManager(coding)
        let bookmark = Data(url.path.utf8)

        let resolved = try manager.resolveBookmarkData(bookmark)
        XCTAssertEqual(resolved.scope.url, url)
        XCTAssertEqual(resolved.bookmarkData, Data(url.path.utf8))
        XCTAssertTrue(resolved.wasStale)
        XCTAssertEqual(coding.balance, 1)

        resolved.scope.release()
        XCTAssertEqual(coding.balance, 0)
    }

    func testRawBookmarkRefreshFailureReleasesTheGrant() {
        let coding = ScriptedURLCoding()
        let url = URL(fileURLWithPath: "/Volumes/NVMe/download")
        coding.staleURLs = [url]
        coding.bookmarkFailureURLs = [url]
        let (manager, _, _) = makeManager(coding)

        XCTAssertThrowsError(try manager.resolveBookmarkData(Data(url.path.utf8))) { error in
            guard case .bookmarkRefreshFailed(let path, _) = error as? StorageError else {
                return XCTFail("expected bookmarkRefreshFailed, got \(error)")
            }
            XCTAssertEqual(path, url.path)
        }
        XCTAssertEqual(coding.balance, 0)
    }

    func testRawBookmarkThatCannotAcquireItsGrantIsRefusedWithoutAStop() {
        let coding = ScriptedURLCoding()
        let url = URL(fileURLWithPath: "/Volumes/Gone/download")
        coding.refusedURLs = [url]
        let (manager, _, _) = makeManager(coding)

        XCTAssertThrowsError(try manager.resolveBookmarkData(Data(url.path.utf8))) { error in
            XCTAssertEqual(error as? StorageError, .accessRefused(path: url.path))
        }
        XCTAssertEqual(coding.stopCount, 0)
    }

    func testResolvingWithoutABookmarkNamesTheKey() {
        let (manager, _, _) = makeManager()
        XCTAssertThrowsError(try manager.resolve(.artifactRoot)) { error in
            XCTAssertEqual(error as? StorageError, .noBookmark(.artifactRoot))
        }
    }

    func testARefusedGrantOnABookmarkedLocationIsAnError() throws {
        let coding = ScriptedURLCoding()
        let url = URL(fileURLWithPath: "/Volumes/Gone/artifact")
        let (manager, _, _) = makeManager(coding)
        try manager.remember(url, as: .artifactRoot)
        coding.refusedURLs = [url]

        XCTAssertThrowsError(try manager.resolve(.artifactRoot)) { error in
            XCTAssertEqual(error as? StorageError, .accessRefused(path: url.path))
        }
        // No grant was issued, so none is stopped. Pairing a `stop` with a
        // `start` that returned false would decrement somebody else's grant.
        XCTAssertEqual(coding.stopCount, 0)
    }

    /// "On My iPhone, Minirun" is the App's own `Documents` folder. A bookmark
    /// of a folder there resolves to a URL with no security scope, and
    /// `startAccessingSecurityScopedResource()` answers false: no grant is
    /// needed, so neither the registered location nor a download job's saved
    /// destination may be refused for it. A folder outside the container (one
    /// whose name only starts like it) still is.
    func testABookmarkInsideTheAppsOwnContainerNeedsNoGrant() throws {
        let coding = ScriptedURLCoding()
        let container = URL(
            fileURLWithPath: "/private/var/mobile/Containers/Data/Application/0A1B", isDirectory: true)
        let folder = container.appendingPathComponent(
            "Documents/Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        let neighbour = URL(
            fileURLWithPath: "/private/var/mobile/Containers/Data/Application/0A1B2/Documents",
            isDirectory: true)
        coding.refusedURLs = [
            URL(fileURLWithPath: folder.path), URL(fileURLWithPath: neighbour.path),
        ]
        let manager = StorageManager(
            store: SecurityScopedLocationStore(
                coding: coding, persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger(), coding: coding, ownContainer: container)

        try manager.remember(folder, as: .artifactRoot)
        let location = try manager.resolve(.artifactRoot)
        XCTAssertFalse(location.isScoped)
        XCTAssertEqual(location.url.path, folder.path)
        location.release()

        let job = try manager.resolveBookmarkData(try manager.bookmarkData(for: folder))
        XCTAssertFalse(job.scope.isScoped)
        job.scope.release()
        // No grant was issued, so none is stopped.
        XCTAssertEqual(coding.stopCount, 0)

        XCTAssertThrowsError(
            try manager.resolveBookmarkData(try manager.bookmarkData(for: neighbour))
        ) { error in
            XCTAssertEqual(error as? StorageError, .accessRefused(path: neighbour.path))
        }
        // A Mac app outside the sandbox names no container: nothing changes.
        let unsandboxed = StorageManager(
            store: SecurityScopedLocationStore(
                coding: coding, persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger(), coding: coding, ownContainer: nil)
        XCTAssertThrowsError(
            try unsandboxed.resolveBookmarkData(try unsandboxed.bookmarkData(for: folder)))
    }

    /// A folder picked in Files under "On My iPhone" lives in the Files app's
    /// own group container, beside the App's container rather than inside it.
    /// It is an ordinary security-scoped grant: a job's bookmark of it holds
    /// one balanced grant on resume, a stale one is refreshed inside that
    /// grant, and a refused grant is refused, never waved through as if it
    /// were the App's own folder.
    func testAFolderInTheFilesAppsLocalStorageIsAScopedGrant() throws {
        let coding = ScriptedURLCoding()
        let container = URL(
            fileURLWithPath: "/private/var/mobile/Containers/Data/Application/0A1B",
            isDirectory: true)
        let folder = URL(
            fileURLWithPath: "/private/var/mobile/Containers/Shared/AppGroup/"
                + "2B1C4D7E-0000-4000-8000-000000000000/File Provider Storage/Models/"
                + "Qwen4-35B-A3B-oQ4e-mtp-minirun",
            isDirectory: true)
        let manager = StorageManager(
            store: SecurityScopedLocationStore(
                coding: coding, persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger(), coding: coding, ownContainer: container)
        XCTAssertFalse(manager.needsNoGrant(folder))

        // The first start and a resume after a pause both resolve the job's
        // own bookmark.
        let bookmark = try manager.bookmarkData(for: folder)
        for _ in 0..<2 {
            let job = try manager.resolveBookmarkData(bookmark)
            XCTAssertTrue(job.scope.isScoped)
            XCTAssertEqual(job.scope.url.path, folder.path)
            XCTAssertEqual(coding.balance, 1)
            job.scope.release()
            XCTAssertEqual(coding.balance, 0)
        }

        coding.staleURLs = [URL(fileURLWithPath: folder.path)]
        let refreshed = try manager.resolveBookmarkData(bookmark)
        XCTAssertTrue(refreshed.wasStale)
        XCTAssertTrue(refreshed.scope.isScoped)
        refreshed.scope.release()
        XCTAssertEqual(coding.balance, 0)

        coding.staleURLs = []
        coding.refusedURLs = [URL(fileURLWithPath: folder.path)]
        XCTAssertThrowsError(try manager.resolveBookmarkData(bookmark)) { error in
            XCTAssertEqual(error as? StorageError, .accessRefused(path: folder.path))
        }
    }

    func testForgetClearsBothTheBookmarkAndTheLedger() throws {
        let (manager, _, ledger) = makeManager()
        try manager.remember(URL(fileURLWithPath: "/tmp/x"), as: .artifactRoot)
        manager.forget(.artifactRoot)
        XCTAssertNil(ledger.bookmark(.artifactRoot))
        XCTAssertEqual(manager.knownLocations(), [])
        XCTAssertThrowsError(try manager.resolve(.artifactRoot))
    }

    func testEverySecurityScopedErrorMapsToExactlyOneStorageError() {
        XCTAssertEqual(
            StorageError(.noStoredBookmark(key: "k"), key: .artifactRoot),
            .noBookmark(.artifactRoot))
        XCTAssertEqual(
            StorageError(.resolutionFailed(key: "k", reason: "gone"), key: .artifactRoot),
            .bookmarkUnresolvable(.artifactRoot, reason: "gone"))
        XCTAssertEqual(
            StorageError(.accessRefused(path: "/p"), key: .artifactRoot),
            .accessRefused(path: "/p"))
        XCTAssertEqual(
            StorageError(.bookmarkCreationFailed(path: "/p", reason: "why"), key: .artifactRoot),
            .bookmarkCreationFailed(path: "/p", reason: "why"))
    }

    // MARK: - Space

    func testCanHoldRefusesRatherThanRounding() {
        let (manager, _, _) = makeManager()
        let temporary = URL(fileURLWithPath: NSTemporaryDirectory())

        let space = manager.freeSpace(at: temporary)
        XCTAssertNotNil(space.dependableBytes)
        if let dependable = space.dependableBytes, let optimistic = space.optimisticBytes {
            XCTAssertGreaterThanOrEqual(
                optimistic, dependable,
                "purgeable-inclusive free space cannot be smaller than the dependable figure")
        }

        switch manager.canHold(bytes: 1024, at: temporary, headroomBytes: 1024) {
        case .fits(let spare):
            XCTAssertGreaterThanOrEqual(spare, 0)
        case .refused(let error):
            XCTFail("a kilobyte should fit in the temporary directory: \(error)")
        case .unknown(let reason):
            XCTFail("the temporary directory should be probeable: \(reason)")
        }

        // Refused, and the refusal quotes the arithmetic rather than a verdict.
        switch manager.canHold(
            bytes: UInt64(Int64.max / 4), at: temporary, headroomBytes: UInt64(Int64.max / 4))
        {
        case .refused(.insufficientFreeSpace(let need, let headroom, let available, _)):
            XCTAssertEqual(need, UInt64(Int64.max / 4))
            XCTAssertEqual(headroom, UInt64(Int64.max / 4))
            XCTAssertLessThan(available, Int64.max / 4)
        default:
            XCTFail("half of Int64.max cannot fit anywhere")
        }
    }

    // MARK: - The download capacity rule

    private func space(
        importantUsage: Int64?, available: Int64?, volume: String = "User",
        removable: Bool = false
    ) -> FreeSpace {
        FreeSpace(
            optimisticBytes: importantUsage, dependableBytes: available, totalBytes: nil,
            volumeName: volume, isReadOnly: false, isRemovable: removable)
    }

    /// The owner's iPhone: Settings showed about 50 GB free, plain available
    /// capacity said 32,727,040,000 B, and Qwen4 35B-A3B needs 34,390,043,665 B
    /// plus 8 GiB. Planned against the important-usage figure it fits.
    func testImportantUsageIsUsedWhenPresentAndLarger() {
        let phone = space(importantUsage: 50_100_000_000, available: 32_727_040_000)
        XCTAssertEqual(phone.downloadBytes, 50_100_000_000)
        let verdict = StorageManager.verdict(
            bytes: 34_390_043_665, headroomBytes: 8 << 30, space: phone, path: "/p")
        XCTAssertEqual(verdict, .fits(spareBytes: 50_100_000_000 - 34_390_043_665 - (8 << 30)))
    }

    /// The system's answer for this use is taken as given, even when it is
    /// below the plain figure: no `max` of the two.
    func testImportantUsageIsUsedWhenPresentAndSmaller() {
        let reserved = space(importantUsage: 20_000_000_000, available: 25_000_000_000)
        XCTAssertEqual(reserved.downloadBytes, 20_000_000_000)
        guard
            case .refused(.insufficientFreeSpace(_, _, let available, let volume)) =
                StorageManager.verdict(
                    bytes: 15_000_000_000, headroomBytes: 8 << 30, space: reserved,
                    path: "/p")
        else { return XCTFail("20 GB cannot hold 15 GB plus 8 GiB") }
        XCTAssertEqual(available, 20_000_000_000)
        XCTAssertEqual(volume, "User")
    }

    func testAbsentImportantUsageFallsBackToAvailableCapacity() {
        let provider = space(importantUsage: nil, available: 60_000_000_000)
        XCTAssertEqual(provider.downloadBytes, 60_000_000_000)
        XCTAssertEqual(
            StorageManager.verdict(
                bytes: 40_000_000_000, headroomBytes: 8 << 30, space: provider, path: "/p"),
            .fits(spareBytes: 60_000_000_000 - 40_000_000_000 - (8 << 30)))
    }

    func testZeroImportantUsageFallsBackToAvailableCapacity() {
        let provider = space(importantUsage: 0, available: 60_000_000_000)
        XCTAssertEqual(provider.downloadBytes, 60_000_000_000)
        XCTAssertTrue(
            StorageManager.verdict(
                bytes: 40_000_000_000, headroomBytes: 8 << 30, space: provider, path: "/p"
            ).isFit)
    }

    /// An exFAT drive on a dock reports no important-usage figure; its plain
    /// free space decides, and a shortfall is still refused with its numbers.
    func testExternalVolumeWithoutImportantUsageUsesAvailableCapacity() {
        let drive = space(
            importantUsage: nil, available: 30_000_000_000, volume: "K3NVME", removable: true)
        XCTAssertEqual(drive.downloadBytes, 30_000_000_000)
        XCTAssertEqual(
            StorageManager.verdict(
                bytes: 34_390_043_665, headroomBytes: 8 << 30, space: drive, path: "/p"),
            .refused(
                .insufficientFreeSpace(
                    needBytes: 34_390_043_665, headroomBytes: 8 << 30,
                    availableBytes: 30_000_000_000, volume: "K3NVME")))
    }

    func testNeitherFigureIsUnknownNotEmpty() {
        let silent = space(importantUsage: nil, available: nil)
        XCTAssertNil(silent.downloadBytes)
        guard
            case .unknown = StorageManager.verdict(
                bytes: 1, headroomBytes: 0, space: silent, path: "/p")
        else { return XCTFail("a volume that reports nothing is not known to fit") }
        // Zero for the key and nothing else: still unknown, never zero.
        XCTAssertNil(space(importantUsage: 0, available: nil).downloadBytes)
    }

    // MARK: - The headroom rule

    /// The volume flags the devices actually reported: an iPhone's data volume
    /// (`User`), a USB drive reached through Files on the iPhone, and an
    /// external drive on a Mac.
    private func phoneStorage(free: Int64) -> FreeSpace {
        FreeSpace(
            optimisticBytes: free, dependableBytes: free, totalBytes: nil, volumeName: "User",
            isReadOnly: false, isRemovable: false, isInternal: true)
    }

    private func driveOnPhone(free: Int64) -> FreeSpace {
        FreeSpace(
            optimisticBytes: nil, dependableBytes: free, totalBytes: nil, volumeName: "K3NVME",
            isReadOnly: false, isRemovable: true, isInternal: nil)
    }

    private func driveOnMac(free: Int64) -> FreeSpace {
        FreeSpace(
            optimisticBytes: nil, dependableBytes: free, totalBytes: nil, volumeName: "K3NVME",
            isReadOnly: false, isRemovable: false, isInternal: false)
    }

    func testTheDevicesOwnStorageIsToldApartFromADrive() {
        XCTAssertTrue(phoneStorage(free: 1).isOnDeviceStorage)
        XCTAssertFalse(driveOnPhone(free: 1).isOnDeviceStorage)
        XCTAssertFalse(driveOnMac(free: 1).isOnDeviceStorage)
        // A volume that reports neither flag is taken as the device's own.
        XCTAssertTrue(space(importantUsage: nil, available: 1).isOnDeviceStorage)
    }

    func testTheHeadroomIsTwoGBOnAnIPhonesOwnStorageAndEightGiBElsewhere() {
        XCTAssertEqual(FreeSpaceHeadroom.deviceStorageBytes, 2_000_000_000)
        XCTAssertEqual(FreeSpaceHeadroom.standardBytes, 8_589_934_592)
        XCTAssertEqual(
            FreeSpaceHeadroom.bytes(for: phoneStorage(free: 1), platform: .iOS), 2_000_000_000)
        XCTAssertEqual(
            FreeSpaceHeadroom.bytes(for: driveOnPhone(free: 1), platform: .iOS), 8_589_934_592)
        XCTAssertEqual(
            FreeSpaceHeadroom.bytes(for: driveOnMac(free: 1), platform: .iOS), 8_589_934_592)
        XCTAssertEqual(
            FreeSpaceHeadroom.bytes(for: phoneStorage(free: 1), platform: .macOS), 8_589_934_592)
        XCTAssertEqual(
            FreeSpaceHeadroom.bytes(for: driveOnMac(free: 1), platform: .macOS), 8_589_934_592)
    }

    /// The owner's iPhone 16 Pro and Qwen4 35B-A3B: 34,390,043,665 B plus 2 GB
    /// is 36,390,043,665 B. It fits at 50 GB and at 37 GB and is refused at
    /// 36 GB, with the figures the refusal shows.
    func testTheOwnersPhoneCaseUnderTheTwoGBHeadroom() {
        let need: UInt64 = 34_390_043_665
        func verdict(_ free: Int64) -> SpaceVerdict {
            let space = phoneStorage(free: free)
            return StorageManager.verdict(
                bytes: need,
                headroomBytes: DownloadOptions().freeSpaceHeadroomBytes(for: space, platform: .iOS),
                space: space, path: "/p")
        }
        XCTAssertEqual(verdict(50_000_000_000), .fits(spareBytes: 13_609_956_335))
        XCTAssertEqual(verdict(37_000_000_000), .fits(spareBytes: 609_956_335))
        XCTAssertEqual(verdict(36_390_043_665), .fits(spareBytes: 0))
        XCTAssertEqual(
            verdict(36_000_000_000),
            .refused(
                .insufficientFreeSpace(
                    needBytes: need, headroomBytes: 2_000_000_000,
                    availableBytes: 36_000_000_000, volume: "User")))
    }

    /// A Mac keeps 8 GiB, as before: the same download needs 42,979,978,257 B.
    func testAMacKeepsEightGiB() {
        let need: UInt64 = 34_390_043_665
        let options = DownloadOptions()
        for space in [phoneStorage(free: 50_000_000_000), driveOnMac(free: 50_000_000_000)] {
            XCTAssertEqual(
                StorageManager.verdict(
                    bytes: need,
                    headroomBytes: options.freeSpaceHeadroomBytes(for: space, platform: .macOS),
                    space: space, path: "/p"),
                .fits(spareBytes: 7_020_021_743))
        }
        let tight = phoneStorage(free: 37_000_000_000)
        XCTAssertEqual(
            StorageManager.verdict(
                bytes: need,
                headroomBytes: options.freeSpaceHeadroomBytes(for: tight, platform: .macOS),
                space: tight, path: "/p"),
            .refused(
                .insufficientFreeSpace(
                    needBytes: need, headroomBytes: 8_589_934_592,
                    availableBytes: 37_000_000_000, volume: "User")))
    }

    /// A drive on an iPhone keeps what it keeps on a Mac: 37 GB free there is
    /// not enough for the download a phone's own 37 GB takes.
    func testADriveOnAnIPhoneKeepsEightGiB() {
        let drive = driveOnPhone(free: 37_000_000_000)
        XCTAssertEqual(
            StorageManager.verdict(
                bytes: 34_390_043_665,
                headroomBytes: DownloadOptions().freeSpaceHeadroomBytes(for: drive, platform: .iOS),
                space: drive, path: "/p"),
            .refused(
                .insufficientFreeSpace(
                    needBytes: 34_390_043_665, headroomBytes: 8_589_934_592,
                    availableBytes: 37_000_000_000, volume: "K3NVME")))
        XCTAssertTrue(
            StorageManager.verdict(
                bytes: 34_390_043_665,
                headroomBytes: DownloadOptions().freeSpaceHeadroomBytes(for: drive, platform: .iOS),
                space: driveOnPhone(free: 43_000_000_000), path: "/p"
            ).isFit)
    }

    func testAStatedHeadroomIsUsedAsGiven() {
        var options = DownloadOptions()
        XCTAssertNil(options.freeSpaceHeadroomOverrideBytes)
        options.freeSpaceHeadroomOverrideBytes = 1 << 20
        XCTAssertEqual(
            options.freeSpaceHeadroomBytes(for: phoneStorage(free: 1), platform: .iOS), 1 << 20)
        XCTAssertEqual(
            options.freeSpaceHeadroomBytes(for: driveOnMac(free: 1), platform: .macOS), 1 << 20)
    }

    /// Free-space records written before `isInternal` existed still decode.
    func testAFreeSpaceRecordWithoutTheInternalFlagDecodes() throws {
        let json = """
            {"dependableBytes":32727040000,"isReadOnly":false,"isRemovable":false,
             "optimisticBytes":50100000000,"volumeName":"User"}
            """
        let decoded = try MinirunKitJSON.decoder().decode(FreeSpace.self, from: Data(json.utf8))
        XCTAssertNil(decoded.isInternal)
        XCTAssertTrue(decoded.isOnDeviceStorage)
        XCTAssertEqual(decoded.downloadBytes, 50_100_000_000)
    }

    /// `canHold` over a real directory decides on the same figure the rule
    /// names for that directory.
    func testCanHoldDecidesOnTheRuleForARealDirectory() {
        let (manager, _, _) = makeManager()
        let temporary = URL(fileURLWithPath: NSTemporaryDirectory())
        let space = manager.freeSpace(at: temporary)
        guard let usable = space.downloadBytes else {
            return XCTFail("the temporary directory should report its free space")
        }
        // The disk is live, so the two reads may differ by what landed between
        // them; a gigabyte is far below the gap the rule exists for.
        guard case .fits(let spare) = manager.canHold(bytes: 0, at: temporary, headroomBytes: 0)
        else { return XCTFail("nothing fits on a probeable volume") }
        XCTAssertLessThan(abs(spare - usable), 1_000_000_000)
    }

    func testCanHoldRefusesUnsignedValuesThatCannotBeRepresentedAsCapacity() {
        let (manager, _, _) = makeManager()
        let temporary = URL(fileURLWithPath: NSTemporaryDirectory())

        for (bytes, headroom) in [
            (UInt64.max, UInt64(0)),
            (UInt64(0), UInt64.max),
            (UInt64.max, UInt64.max),
        ] {
            guard case .refused(
                .insufficientFreeSpace(
                    needBytes: let reportedBytes,
                    headroomBytes: let reportedHeadroom,
                    availableBytes: let available,
                    volume: _)
            ) = manager.canHold(bytes: bytes, at: temporary, headroomBytes: headroom) else {
                return XCTFail("an unrepresentable request must be refused")
            }
            XCTAssertEqual(reportedBytes, bytes)
            XCTAssertEqual(reportedHeadroom, headroom)
            XCTAssertGreaterThanOrEqual(available, 0)
        }
    }

    /// Product policy follows the filesystem rather than a volume name. This
    /// regression is environment-gated because CI does not carry the owner's
    /// external drive; when it is mounted writable, neither enumeration nor
    /// the capacity gate may manufacture a read-only refusal for it.
    func testWritableK3NVMEIsNotRefusedByName() throws {
        let root = URL(fileURLWithPath: "/Volumes/K3NVME", isDirectory: true)
        guard FileManager.default.fileExists(atPath: root.path) else {
            throw XCTSkip("K3NVME is not mounted")
        }
        let (manager, _, _) = makeManager()
        guard manager.describe(root).volumeIsReadOnly == false else {
            throw XCTSkip("K3NVME is currently mounted read-only")
        }
        let volume = try XCTUnwrap(manager.volumes().first { $0.mountPath == root.path })
        XCTAssertNil(volume.writeRefusal)
        if case .refused(.destinationIsReadOnlyVolume(let path)) = manager.canHold(
            bytes: 1, at: root, headroomBytes: 0)
        {
            XCTFail("a writable volume was misreported as read-only at \(path)")
        }
    }

    func testVolumesAreEnumeratedAndCarryTheirRefusals() throws {
        let (manager, _, _) = makeManager()
        let volumes = try manager.volumes()
        XCTAssertFalse(volumes.isEmpty, "this machine has at least a root volume")
        XCTAssertTrue(volumes.contains { $0.mountPath == "/" })
        for volume in volumes {
            if volume.space.isReadOnly {
                XCTAssertNotNil(
                    volume.writeRefusal,
                    "\(volume.mountPath) is read-only and must carry a refusal")
            } else {
                XCTAssertNil(
                    volume.writeRefusal,
                    "\(volume.mountPath) is writable and must not be refused by identity")
            }
        }
    }

    func testDescribeReusesStorageCoreRatherThanRederiving() {
        let (manager, _, _) = makeManager()
        let info = manager.describe(URL(fileURLWithPath: NSTemporaryDirectory()))
        XCTAssertTrue(info.pathExists)
        XCTAssertTrue(info.pathIsDirectory)
        XCTAssertEqual(FreeSpace(info).dependableBytes, info.volumeAvailableBytes)
        XCTAssertEqual(
            FreeSpace(info).optimisticBytes, info.volumeAvailableBytesForImportantUsage)
    }

    func testBookmarkLedgerPersistsThroughUserDefaults() {
        let suite = "minirun.kit.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let ledger = UserDefaultsBookmarkLedger(defaults: defaults, prefix: "test.")
        let bookmark = StorageBookmark(
            key: .artifactRoot, createdAt: Date(), recordedPath: "/p", byteCount: 12)
        ledger.record(bookmark)
        let read = ledger.bookmark(.artifactRoot)
        XCTAssertEqual(read?.key, .artifactRoot)
        XCTAssertEqual(read?.recordedPath, "/p")
        XCTAssertEqual(read?.byteCount, 12)
        XCTAssertEqual(read?.resolveCount, 0)
        // ISO 8601 keeps whole seconds, so the timestamp is compared at the
        // resolution it is stored at rather than to the nanosecond.
        XCTAssertEqual(
            read.map { Int($0.createdAt.timeIntervalSince1970) },
            Int(bookmark.createdAt.timeIntervalSince1970))
        XCTAssertEqual(ledger.keys(), [.artifactRoot])
        ledger.forget(.artifactRoot)
        XCTAssertNil(ledger.bookmark(.artifactRoot))
        XCTAssertEqual(ledger.keys(), [])
    }
}

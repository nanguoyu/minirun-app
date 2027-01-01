import Foundation
import iOSBench
import MinirunKit
import MinirunRunners
import StorageCore
import XCTest

@testable import MinirunApp

/// A `StorageManaging` over plain directories.
///
/// The real one mints security-scoped bookmarks, which a sandboxed test host
/// cannot do for a temporary directory without a user having picked it. What is
/// under test here is not bookmarking — `MinirunKitTests` covers that — but what
/// the app concludes from a scan, so the locations are simply remembered by
/// path.
private final class FixtureStorage: StorageManaging, @unchecked Sendable {
    private let lock = NSLock()
    private var remembered: [StorageKey: URL] = [:]
    private var lastResolved: [StorageKey: URL] = [:]
    private let scopeCoding = VerificationScopeCoding()
    private var resolvedScopes: [StorageScope] = []

    func setLastResolved(_ url: URL, for key: StorageKey) {
        lock.lock()
        lastResolved[key] = url
        lock.unlock()
    }

    var lastResolvedScope: StorageScope? {
        lock.lock()
        defer { lock.unlock() }
        return resolvedScopes.last
    }

    var resolvedScopesSnapshot: [StorageScope] {
        lock.lock()
        defer { lock.unlock() }
        return resolvedScopes
    }

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { StorageInfo.describing(path: url.path) }
    func freeSpace(at url: URL) -> FreeSpace { FreeSpace(describe(url)) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        .fits(spareBytes: 0)
    }
    func scope(for url: URL) throws -> StorageScope {
        StorageScope(url: url, coding: scopeCoding)
    }

    @discardableResult
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        lock.lock()
        remembered[key] = url
        lock.unlock()
        return StorageBookmark(
            key: key, createdAt: Date(), recordedPath: url.path, byteCount: 0)
    }

    func resolve(_ key: StorageKey) throws -> StorageScope {
        lock.lock()
        let url = lastResolved[key] ?? remembered[key]
        lock.unlock()
        guard let url else { throw StorageError.noBookmark(key) }
        let scope = StorageScope(url: url, coding: scopeCoding)
        lock.lock()
        resolvedScopes.append(scope)
        lock.unlock()
        return scope
    }

    func bookmark(_ key: StorageKey) -> StorageBookmark? {
        lock.lock()
        let url = remembered[key]
        let moved = lastResolved[key]
        lock.unlock()
        return url.map {
            StorageBookmark(
                key: key, createdAt: Date(), recordedPath: $0.path, byteCount: 0,
                lastResolvedPath: moved?.path)
        }
    }

    func forget(_ key: StorageKey) {
        lock.lock()
        remembered.removeValue(forKey: key)
        lastResolved.removeValue(forKey: key)
        lock.unlock()
    }

    func knownLocations() -> [StorageKey] {
        lock.lock()
        defer { lock.unlock() }
        return remembered.keys.sorted { $0.rawValue < $1.rawValue }
    }

    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
}

private final class VerificationScopeCoding: SecurityScopedURLCoding, @unchecked Sendable {
    func bookmarkData(for url: URL) throws -> Data { Data(url.path.utf8) }
    func resolve(_ data: Data) throws -> ResolvedBookmark {
        throw CocoaError(.fileReadCorruptFile)
    }
    func startAccessing(_ url: URL) -> Bool { true }
    func stopAccessing(_ url: URL) {}
}

private struct RootedVerificationTreeTransport: HTTPTransport {
    let treeBody: Data
    let paths: [String]

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        if request.url.path.contains("/revision/") {
            let revision = request.url.path.split(separator: "/").last.map(String.init) ?? ""
            let siblings = paths.map { ["rfilename": $0] }
            let body = try JSONSerialization.data(withJSONObject: [
                "sha": revision, "siblings": siblings,
            ])
            return HTTPResponse(statusCode: 200, headers: [:], body: body)
        }
        return HTTPResponse(statusCode: 200, headers: [:], body: treeBody)
    }

    func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
        -> HTTPResponse
    {
        throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
    }
}

/// Installed-ness comes from a directory. These are the app-side consequences:
/// the pill, the counter and the two filters all have to change when the disk
/// does, and none of them may consult the download history to decide.
@MainActor
final class InstalledModelsTests: XCTestCase {

    private var root: URL!
    private var storage: FixtureStorage!
    private var installed: InstalledModels!

    /// K3's real index, trimmed to the fields identity needs.
    private let k3Index = """
        {"format":"quantized_tile_container","source_repo":"moonshotai/Kimi-K3",
         "source_revision":"9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
         "files":372,"bytes":1559976181760}
        """

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-installed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        storage = FixtureStorage()
        installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger())
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func makeK3Artifact(payloadBytes: Int = 4096) throws {
        let directory = root.appendingPathComponent("k3-artifact")
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("global"), withIntermediateDirectories: true)
        try Data(k3Index.utf8).write(to: directory.appendingPathComponent("index.json"))
        try Data(repeating: 0x41, count: payloadBytes)
            .write(to: directory.appendingPathComponent("global/embed_tokens.bin"))
    }

    /// Waits for a condition the app reaches through a detached task. Generous,
    /// because the machine may be running another suite at the same time, and
    /// named, because a hang that reports as a wrong value is a wasted hour.
    private func waitUntilTrue(
        _ message: String, timeout: TimeInterval = 10,
        _ condition: @MainActor () -> Bool,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail(message, file: file, line: line)
    }

    /// Waits for the detached scan. The scan runs off the main actor on purpose
    /// — walking a real volume is half a second of `stat` calls — so the test
    /// has to wait for it rather than read a value that is not there yet.
    private func scan() async throws {
        installed.refresh()
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            if !installed.isScanning && installed.scanCount > 0 { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("the scan did not finish")
    }

    func testAddingALocationIsWhatMakesAModelInstalled() async throws {
        try makeK3Artifact()
        try await scan()
        XCTAssertFalse(
            installed.isInstalled(.kimiK3),
            "with no location registered, nothing on any disk is visible")

        installed.addLocation(root)
        try await scan()
        XCTAssertTrue(installed.isInstalled(.kimiK3))
        XCTAssertTrue(installed.isRunnableHere(.kimiK3), "the fixture directory is mounted")
        XCTAssertEqual(installed.installedCount, 1)
        XCTAssertFalse(installed.isInstalled(.deepseekV4Flash))
    }

    /// The bug the owner saw after a 517 GB download finished: the same copy
    /// listed twice under *Copies on this device*, both rows *624 files, not
    /// verified*, and one press of *Verify all files* starting two passes over
    /// the same drive.
    ///
    /// The transfer had registered the folder it wrote into as a second
    /// location, inside the drive that was already registered. A destination
    /// inside a registered location is not a new location.
    func testAFinishedTransferDoesNotRegisterAFolderInsideARegisteredLocation() async throws {
        try makeK3Artifact()
        installed.addLocation(root)
        try await scan()
        XCTAssertEqual(installed.locationKeys.count, 1)

        let destination = root.appendingPathComponent("k3-artifact")
        installed.registerDownloadDestination(destination)
        try await scan()

        XCTAssertEqual(installed.locationKeys.count, 1, "the drive already covers this folder")
        XCTAssertEqual(installed.lastAddOutcome, .alreadyRegistered(path: root.path))
        XCTAssertEqual(installed.installations(of: .kimiK3).count, 1)
        XCTAssertEqual(installed.coveringLocationPath(of: destination), root.path)
    }

    /// A folder nothing covers is still a location worth remembering.
    func testATransferOntoAnUnregisteredDriveStillAddsALocation() async throws {
        try makeK3Artifact()
        let destination = root.appendingPathComponent("k3-artifact")
        XCTAssertNil(installed.coveringLocationPath(of: destination))

        installed.registerDownloadDestination(destination)
        try await scan()

        XCTAssertEqual(installed.locationKeys.count, 1)
        XCTAssertEqual(installed.lastAddOutcome, .added(path: destination.path))
        XCTAssertEqual(installed.installations(of: .kimiK3).count, 1)
    }

    /// A registered location whose root itself is an artifact root only covers
    /// that exact root, never a strictly deeper child path — because
    /// `ArtifactLocator` stops at depth 0 on an artifact root and would never
    /// discover a child nested underneath it.
    func testArtifactRootLocationDoesNotCoverDeeperChildDestination() async throws {
        try makeK3Artifact()
        let outer = root.appendingPathComponent("k3-artifact", isDirectory: true)
        installed.registerDownloadDestination(outer)
        try await scan()
        XCTAssertEqual(installed.locationKeys.count, 1)
        XCTAssertEqual(installed.coveringLocationPath(of: outer), outer.path)

        let child = outer.appendingPathComponent(
            "DeepSeek-V4.1-Flash-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: child, withIntermediateDirectories: true)
        try Data(
            #"{"source_repo":"deepseek-ai/DeepSeek-V4.1-Flash","source_revision":"1111111111111111111111111111111111111111","units":[],"total_bytes":1}"#
                .utf8
        ).write(to: child.appendingPathComponent("index.json"))

        XCTAssertNil(
            installed.coveringLocationPath(of: child),
            "an artifact-root location must not claim to cover a deeper child")

        installed.registerDownloadDestination(child)
        try await scan()

        XCTAssertEqual(installed.locationKeys.count, 2)
        XCTAssertEqual(installed.lastAddOutcome, .added(path: child.path))
        XCTAssertTrue(installed.isInstalled(.kimiK3))
        XCTAssertTrue(installed.isInstalled(.deepseekV41Flash))
    }

    /// The exact iPad 0.8.0 manifest-rooted case: a `manifest.json`-rooted
    /// Qwen4 4-bit folder registered as a location must not cover a nested
    /// Qwen4 3-bit child directory.
    func testManifestRootedArtifactLocationDoesNotCoverNestedChildDestination() async throws {
        let outer = root.appendingPathComponent(
            "Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: outer, withIntermediateDirectories: true)
        let qwen4BitManifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "format_version": 2,
            "source": [
                "repo": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
                "revision": String(repeating: "1", count: 40),
            ],
            "files": ["layer00/layer00-experts.expb": ["bytes": 65_536]],
            "metadata_files": [
                "config.json": ["bytes": 2_048, "sha256": String(repeating: "a", count: 64)],
                "tiktoken.model": ["bytes": 4_096, "sha256": String(repeating: "b", count: 64)],
            ],
        ]
        try JSONSerialization.data(withJSONObject: qwen4BitManifest)
            .write(to: outer.appendingPathComponent("manifest.json"))

        installed.registerDownloadDestination(outer)
        try await scan()
        XCTAssertEqual(installed.locationKeys.count, 1)
        XCTAssertEqual(installed.coveringLocationPath(of: outer), outer.path)

        let child = outer.appendingPathComponent(
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: child, withIntermediateDirectories: true)
        let qwen3BitManifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "format_version": 3,
            "source": [
                "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "revision": String(repeating: "2", count: 40),
            ],
            "files": ["layer00/layer00-experts.expb": ["bytes": 65_536]],
            "metadata_files": [
                "config.json": ["bytes": 2_048, "sha256": String(repeating: "c", count: 64)],
                "tiktoken.model": ["bytes": 4_096, "sha256": String(repeating: "d", count: 64)],
            ],
        ]
        try JSONSerialization.data(withJSONObject: qwen3BitManifest)
            .write(to: child.appendingPathComponent("manifest.json"))

        XCTAssertNil(installed.coveringLocationPath(of: child))

        installed.registerDownloadDestination(child)
        try await scan()

        XCTAssertEqual(installed.locationKeys.count, 2)
        XCTAssertEqual(installed.lastAddOutcome, .added(path: child.path))
        XCTAssertTrue(installed.isInstalled(.qwen4_35BA3B_GSQRCO))
    }

    /// And where two nested locations are already registered — the shape an
    /// operator can reach by hand, and the shape older builds left behind — the
    /// page still sees one copy, through the location that covers it.
    func testTwoNestedRegisteredLocationsStillShowOneCopy() async throws {
        try makeK3Artifact()
        installed.addLocation(root)
        installed.addLocation(root.appendingPathComponent("k3-artifact"))
        try await scan()

        XCTAssertEqual(installed.locationKeys.count, 2, "both grants are real and are kept")
        let copies = installed.installations(of: .kimiK3)
        XCTAssertEqual(copies.count, 1)
        XCTAssertEqual(copies.first?.locationPath, root.path)
        XCTAssertEqual(installed.installedCount, 1)
        XCTAssertNotNil(installed.preferredArtifact(for: .kimiK3))
    }

    /// Registering a non-artifact parent folder (such as `.../User`) while a
    /// strictly-nested child artifact-root bookmark (`.../User/Qwen4-...`) is
    /// already registered must retire the now-redundant child bookmark so
    /// Storage holds one covering location rather than two overlapping grants.
    func testRegisteringParentFolderRetiresCoveredChildArtifactRootBookmark() async throws {
        let userFolder = root.appendingPathComponent("User", isDirectory: true)
        let qwenRoot = userFolder.appendingPathComponent(
            "Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        let siblingFolder = root.appendingPathComponent("Other", isDirectory: true)
        let siblingArtifact = siblingFolder.appendingPathComponent(
            "Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        let nonArtifactChild = userFolder.appendingPathComponent("Notes", isDirectory: true)
        try FileManager.default.createDirectory(at: qwenRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: siblingArtifact, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: nonArtifactChild, withIntermediateDirectories: true)
        let qwenManifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "format_version": 2,
            "source": [
                "repo": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
                "revision": String(repeating: "1", count: 40),
            ],
            "files": ["layer00/layer00-experts.expb": ["bytes": 65_536]],
            "metadata_files": [
                "config.json": ["bytes": 2_048, "sha256": String(repeating: "a", count: 64)],
                "tiktoken.model": ["bytes": 4_096, "sha256": String(repeating: "b", count: 64)],
            ],
        ]
        let manifestData = try JSONSerialization.data(withJSONObject: qwenManifest)
        try manifestData.write(to: qwenRoot.appendingPathComponent("manifest.json"))
        try manifestData.write(to: siblingArtifact.appendingPathComponent("manifest.json"))

        installed.registerDownloadDestination(qwenRoot)
        installed.addLocation(siblingArtifact)
        installed.addLocation(nonArtifactChild)
        try await scan()
        XCTAssertEqual(installed.locationKeys.count, 3)

        installed.registerDownloadDestination(userFolder)
        try await scan()

        let remainingPaths = Set(
            installed.locationKeys.compactMap { installed.recordedPath(of: $0) }
                .map { URL(fileURLWithPath: $0, isDirectory: true).standardizedFileURL.path })
        XCTAssertFalse(
            remainingPaths.contains(qwenRoot.standardizedFileURL.path),
            "covered child artifact-root bookmark must be retired when parent is registered")
        XCTAssertTrue(remainingPaths.contains(userFolder.standardizedFileURL.path))
        XCTAssertTrue(
            remainingPaths.contains(siblingArtifact.standardizedFileURL.path),
            "artifact root outside the newly registered parent must stay")
        XCTAssertTrue(
            remainingPaths.contains(nonArtifactChild.standardizedFileURL.path),
            "non-artifact child folder bookmark must not be retired")
        XCTAssertEqual(installed.locationKeys.count, 3)
    }

    /// Child artifact-root bookmarks that `ArtifactLocator.scan(parentURL)`
    /// cannot reach — deeper than `maximumDepth` (depth 3), inside a hidden
    /// directory (`.models/...`), or nested beneath another artifact root —
    /// must NOT be retired when registering `parentURL`.
    func testRegisteringParentFolderKeepsUnreachableDepth3AndHiddenChildBookmarks() async throws {
        let userFolder = root.appendingPathComponent("User", isDirectory: true)
        let depth3Root = userFolder
            .appendingPathComponent("Archive", isDirectory: true)
            .appendingPathComponent("Nested", isDirectory: true)
            .appendingPathComponent("Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        let hiddenRoot = userFolder
            .appendingPathComponent(".models", isDirectory: true)
            .appendingPathComponent("Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        let outerArtifact = userFolder.appendingPathComponent("OuterArtifact", isDirectory: true)
        let nestedInsideArtifact = outerArtifact.appendingPathComponent(
            "InnerArtifact", isDirectory: true)
        for dir in [depth3Root, hiddenRoot, outerArtifact, nestedInsideArtifact] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try Data(k3Index.utf8).write(to: dir.appendingPathComponent("index.json"))
        }

        installed.addLocation(depth3Root)
        installed.addLocation(hiddenRoot)
        installed.addLocation(nestedInsideArtifact)
        try await scan()
        XCTAssertEqual(installed.locationKeys.count, 3)

        installed.addLocation(userFolder)
        try await scan()

        let remainingPaths = Set(
            installed.locationKeys.compactMap { installed.recordedPath(of: $0) }
                .map { URL(fileURLWithPath: $0, isDirectory: true).standardizedFileURL.path })
        XCTAssertTrue(
            remainingPaths.contains(depth3Root.standardizedFileURL.path),
            "depth-3 artifact root cannot be scanned from parent and must be kept")
        XCTAssertTrue(
            remainingPaths.contains(hiddenRoot.standardizedFileURL.path),
            "hidden-directory artifact root cannot be scanned from parent and must be kept")
        XCTAssertTrue(
            remainingPaths.contains(nestedInsideArtifact.standardizedFileURL.path),
            "artifact nested under a depth-1 artifact root cannot be scanned from parent and must be kept")
        XCTAssertTrue(remainingPaths.contains(userFolder.standardizedFileURL.path))
        XCTAssertEqual(installed.locationKeys.count, 4)
    }

    /// A bookmark whose `recordedPath` was originally under `.../User/Qwen4`
    /// but whose current `lastResolvedPath` moved elsewhere (`.../Archive/Qwen4`
    /// or `.../User/Qwen4-kept`) must NOT be retired when registering `.../User`
    /// or forgotten when deleting a new `.../User/Qwen4`.
    func testMovedBookmarkUsesLastResolvedPathInsteadOfStaleRecordedPath() async throws {
        let userFolder = root.appendingPathComponent("User", isDirectory: true)
        let originalPath = userFolder.appendingPathComponent("Qwen4", isDirectory: true)
        let movedOutside = root.appendingPathComponent("Archive/Qwen4", isDirectory: true)
        try FileManager.default.createDirectory(at: originalPath, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: movedOutside, withIntermediateDirectories: true)
        try Data(k3Index.utf8).write(to: originalPath.appendingPathComponent("index.json"))
        try Data(k3Index.utf8).write(to: movedOutside.appendingPathComponent("index.json"))

        installed.addLocation(originalPath)
        let movedKey = try XCTUnwrap(installed.locationKeys.first)
        // Simulate the bookmarked directory having been moved outside `User`:
        // `recordedPath` is still `.../User/Qwen4`, while `lastResolvedPath` is
        // `.../Archive/Qwen4`.
        storage.setLastResolved(movedOutside, for: movedKey)
        try await scan()

        installed.addLocation(userFolder)
        try await scan()
        XCTAssertTrue(
            installed.locationKeys.contains(movedKey),
            "bookmark moved outside parent must not be retired based on stale recordedPath")

        // Now delete the new `.../User/Qwen4` via `userFolder`: the bookmark
        // pointing at `.../Archive/Qwen4` must NOT be forgotten.
        let artifactInUser = try XCTUnwrap(
            installed.installations(of: .kimiK3).first {
                URL(fileURLWithPath: $0.rootPath, isDirectory: true).standardizedFileURL.path
                    == originalPath.standardizedFileURL.path
            })
        _ = try await installed.remove(artifactInUser)
        try await scan()

        XCTAssertFalse(FileManager.default.fileExists(atPath: originalPath.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: movedOutside.path))
        XCTAssertTrue(
            installed.locationKeys.contains(movedKey),
            "bookmark moved to Archive/Qwen4 must not be forgotten when deleting User/Qwen4")
    }

    /// The hand-off, from the app's side: a finished transfer's proof turns the
    /// copy fully verified, and no verification pass runs to do it (ADR 0019).
    func testAFinishedTransferFlipsTheCopyToVerifiedWithoutAVerifierPass() async throws {
        let ledger = PermissiveVerificationLedger()
        installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled, ledger: ledger,
            verificationOperation: { _, _, _, _, _ in
                XCTFail("the copy must not be re-read to record what the transfer proved")
                throw CocoaError(.fileReadUnknown)
            },
            downloadEvidenceOperation: { proof, _, authority in
                XCTAssertEqual(
                    authority.rootURL.standardized.path,
                    URL(fileURLWithPath: proof.rootPath).standardized.path)
                let record = ArtifactVerificationRecord(
                    rootPath: proof.rootPath, state: .fullyVerified,
                    checkedAt: proof.checkedAt,
                    detail: "every published file matched the digests kimi-k3 publishes.")
                ledger.record(record)
                return record
            })
        try makeK3Artifact()
        installed.addLocation(root)
        try await scan()
        let before = try XCTUnwrap(installed.installations(of: .kimiK3).first)
        XCTAssertEqual(before.verification, .unverified)

        let checkedAt = Date(timeIntervalSince1970: 1_786_000_000)
        installed.recordDownloadVerification(
            DownloadVerificationProof(
                model: .kimiK3,
                repository: HuggingFaceRepoRef(
                    repoID: "nanguoyu/Kimi-K3-minirun", revision: String(repeating: "a", count: 40)),
                rootPath: before.rootPath, files: [], checkedAt: checkedAt))
        try await waitUntilTrue("the hand-off never reached the row") {
            self.installed.installations(of: .kimiK3).first?.verification == .fullyVerified
        }
        // And it survives the rescan the hand-off itself triggers: the state on
        // the row is what the ledger says, not a value held in front of it.
        try await waitUntilTrue("the follow-up scan never settled") {
            !self.installed.isScanning
        }

        let after = try XCTUnwrap(installed.installations(of: .kimiK3).first)
        XCTAssertEqual(after.verification, .fullyVerified)
        XCTAssertEqual(after.verifiedAt, checkedAt)
        XCTAssertNil(installed.verificationInFlight)
    }

    /// A refused hand-off writes nothing and says why on the row. The copy is
    /// exactly as the scan found it, and still offers the full pass.
    func testARefusedHandOffLeavesTheCopyUnverifiedAndNamesTheReason() async throws {
        struct Refusal: Error, CustomStringConvertible {
            var description: String { "the transfer never digested 'index.json'" }
        }
        installed = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            downloadEvidenceOperation: { _, _, _ in throw Refusal() })
        try makeK3Artifact()
        installed.addLocation(root)
        try await scan()
        let row = try XCTUnwrap(installed.installations(of: .kimiK3).first)

        installed.recordDownloadVerification(
            DownloadVerificationProof(
                model: .kimiK3,
                repository: HuggingFaceRepoRef(
                    repoID: "nanguoyu/Kimi-K3-minirun", revision: String(repeating: "a", count: 40)),
                rootPath: row.rootPath, files: [], checkedAt: Date()))
        try await waitUntilTrue("the refusal never reached the row") {
            self.installed.verificationOutcome[row.rootPath] != nil
        }

        XCTAssertEqual(
            installed.verificationOutcome[row.rootPath],
            "The transfer's own check could not be recorded: "
                + "the transfer never digested 'index.json'")
        XCTAssertEqual(
            installed.installations(of: .kimiK3).first?.verification, .unverified)
    }

    func testRemovingTheLocationTakesTheModelWithIt() async throws {
        try makeK3Artifact()
        installed.addLocation(root)
        try await scan()
        XCTAssertTrue(installed.isInstalled(.kimiK3))

        let key = try XCTUnwrap(installed.locationKeys.first)
        installed.removeLocation(key)
        try await scan()
        XCTAssertFalse(
            installed.isInstalled(.kimiK3),
            "the bytes are still on disk; the app was simply told to stop looking there")
    }

    /// The pill's numbers are measured, not the catalog's. A partial artifact
    /// must not borrow the catalog's 1.56 TB and read as complete.
    func testTheReportedSizeIsTheSizeOnDiskAndTheShortfallIsNamed() async throws {
        try makeK3Artifact(payloadBytes: 4096)
        installed.addLocation(root)
        try await scan()

        let artifact = try XCTUnwrap(installed.preferredArtifact(for: .kimiK3))
        let expected = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        XCTAssertEqual(artifact.bytesOnDisk, UInt64(4096 + k3Index.utf8.count))
        XCTAssertNotEqual(artifact.bytesOnDisk, expected.totalBytes)
        XCTAssertEqual(artifact.missingFileCount, expected.totalFileCount - 2)
        XCTAssertEqual(artifact.isComplete, false)
        XCTAssertEqual(artifact.verification, .unverified)
    }

    func testAnArtifactWhoseIndexNamesNothingKnownIsListedAsUnidentified() async throws {
        let directory = root.appendingPathComponent("something-else")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"schema":"v9"}"#.utf8).write(to: directory.appendingPathComponent("index.json"))

        installed.addLocation(root)
        try await scan()
        XCTAssertEqual(installed.installedCount, 0)
        let unidentified = installed.report.unidentifiedArtifacts
        XCTAssertEqual(unidentified.count, 1)
        XCTAssertEqual(unidentified.first?.displayName, "something-else")
        XCTAssertEqual(unidentified.first?.index.topLevelKeys, ["schema"])
    }

    /// Catalog rows and artifact identity must change together. An index that is
    /// unknown to the bundled snapshot becomes identified after the App applies
    /// a refreshed snapshot; no relaunch and no second catalog owner is involved.
    func testUpdatingTheCatalogRescansDiscoveryAgainstThatSameSnapshot() async throws {
        let id = ModelID("future-model")
        let repoID = "nanguoyu/Future-Model-minirun"
        let directory = root.appendingPathComponent("future-artifact")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(
            """
            {"source_repo":"\(repoID)","source_revision":"\(String(repeating: "a", count: 40))",
             "files":0,"bytes":0}
            """.utf8
        ).write(to: directory.appendingPathComponent("index.json"))
        installed.addLocation(root)
        try await scan()
        XCTAssertFalse(installed.isInstalled(id))
        XCTAssertEqual(installed.report.unidentifiedArtifacts.count, 1)

        let descriptor = ModelDescriptor(
            id: id,
            displayName: "Future Model",
            architecture: .deepseekV4FlashMoE,
            layout: .v4FlashUnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(repoID: repoID, revision: String(repeating: "a", count: 40))),
            payloadBytes: 0,
            metadataBytes: 0,
            payloadFileCount: 0,
            metadataFileCount: 1,
            largestFileBytes: 0,
            minimumBudgetBytes: nil,
            runner: .none,
            licenseName: "test",
            licenseAcknowledgementRequired: false,
            notes: [])
        let baseline = installed.scanCount
        installed.updateCatalog(
            ModelCatalogSnapshot(
                generatedAt: Date(),
                origin: .live,
                models: ModelCatalog.bundled.models + [descriptor]))
        for _ in 0..<200 {
            if !installed.isScanning && installed.scanCount > baseline { break }
            try await Task.sleep(for: .milliseconds(10))
        }

        XCTAssertGreaterThan(installed.scanCount, baseline)
        XCTAssertTrue(installed.isInstalled(id))
        XCTAssertTrue(installed.report.unidentifiedArtifacts.isEmpty)
    }

    func testARefreshRequestedDuringAScanAlwaysRunsOneFollowUpPass() async throws {
        let firstDate = Date(timeIntervalSince1970: 1)
        let secondDate = Date(timeIntervalSince1970: 2)
        let gate = InstalledModelScanGate(
            first: DiscoveryReport(locations: [], scannedAt: firstDate),
            second: DiscoveryReport(locations: [], scannedAt: secondDate))
        let coalescing = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            scanOperation: { _, _, _ in await gate.scan() })

        coalescing.refresh()
        await gate.waitUntilFirstScanStarted()
        coalescing.refresh()
        await gate.releaseFirstScan()

        for _ in 0..<200 {
            if coalescing.scanCount == 2 { break }
            try await Task.sleep(for: .milliseconds(10))
        }

        XCTAssertEqual(coalescing.scanCount, 2)
        XCTAssertEqual(coalescing.report.scannedAt, secondDate)
        let callCount = await gate.callCount
        XCTAssertEqual(callCount, 2)
    }

    // MARK: - What the catalog screen shows

    func testTheCatalogStaysWholeAndTheLeadingStateFollowsTheDisk() async throws {
        try makeK3Artifact()
        installed.addLocation(root)
        try await scan()

        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunTest-\(UUID().uuidString)", isDirectory: true)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: installed,
            startDiscovery: false)
        defer { try? FileManager.default.removeItem(at: directory) }

        // Remote discovery remains whole, while the primary Models page is a
        // local inventory containing only the artifact the scan found.
        XCTAssertTrue(model.entries.contains { $0.id == .kimiK3 })
        XCTAssertEqual(model.localEntriesForPresentation.map(\.id), [.kimiK3])

        // Even a conflicting preview-download state must not overwrite what the
        // scan measured. This fixture has only two of K3's expected files, so
        // the leading symbol is incomplete rather than the mock's ready seal.
        model.download(.kimiK3)?.markReadyForPreview()
        let downloadState = model.state(of: .kimiK3)
        XCTAssertTrue(downloadState.isReady)
        let copy = ModelCopyState.resolve(
            installed.describedCopy(of: .kimiK3),
            places: ModelCatalogPresentation.places(installed.report))
        XCTAssertEqual(copy, .incomplete)
        XCTAssertEqual(ModelPagePresentation.state(of: .kimiK3, in: model), .incomplete)
        XCTAssertEqual(model.modelAvailability(for: .kimiK3), .incompleteArtifact)
        XCTAssertNil(
            model.newConversation(),
            "a mock ready state must not create a chat over a scan-known incomplete artifact")
    }

    /// Runner availability belongs in the row/detail, not in a filter that makes
    /// an installed model disappear from the catalog.
    func testTheSingleCatalogKeepsAnInstalledModelWithNoRunnerVisible() async throws {
        let directory = root.appendingPathComponent("h3-artifact")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(
            #"{"sources":{"dit":{"repo":"pipenetwork/MiniMax-H3-MLX-8bit"}},"total_bytes":1,"units":[]}"#
                .utf8
        ).write(to: directory.appendingPathComponent("index.json"))

        installed.addLocation(root)
        try await scan()
        XCTAssertTrue(installed.isInstalled(.minimaxH3))

        let store = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunTest-\(UUID().uuidString)", isDirectory: true)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(directory: store),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: CatalogFixtures.all),
            installed: installed,
            startDiscovery: false)
        defer { try? FileManager.default.removeItem(at: store) }

        XCTAssertTrue(model.entries.contains { $0.id == .minimaxH3 })
        XCTAssertEqual(model.localEntriesForPresentation.map(\.id), [.minimaxH3])
        XCTAssertNil(model.capabilities(for: .minimaxH3), "this build still ships no H3 runner")
        XCTAssertEqual(
            ModelCopyState.resolve(
                installed.describedCopy(of: .minimaxH3),
                places: ModelCatalogPresentation.places(installed.report)),
            .incomplete)
    }

    /// Models may manage a published H3 container, but the chat picker contains
    /// only fully verified artifacts with a runtime in this build.
    func testModelPickerChoicesContainOnlyVerifiedRunnableChatModels() throws {
        let allModels = ModelCatalog.bundled
        let snapshot = ProductCatalogPolicy.applying(to: allModels)
        let k3 = try scannedArtifact(
            try XCTUnwrap(allModels.descriptor(.kimiK3)),
            root: "/Volumes/Test/k3",
            verification: .fullyVerified)
        let h3 = try scannedArtifact(
            try XCTUnwrap(allModels.descriptor(.minimaxH3)),
            root: "/Volumes/Test/h3",
            verification: .fullyVerified)
        let unverifiedV4 = try scannedArtifact(
            try XCTUnwrap(allModels.descriptor(.deepseekV4Flash)),
            root: "/Volumes/Test/v4",
            verification: .spotChecked)
        let unknown = DiscoveredArtifact(
            rootPath: "/Volumes/Test/mystery",
            locationPath: "/Volumes/Test",
            index: .unreadable,
            model: nil,
            displayName: "mystery",
            bytesOnDisk: 12,
            fileCount: 1,
            expectedFileCount: nil,
            expectedBytes: nil,
            verification: .unverified,
            verifiedAt: nil,
            scannedAt: Date())
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Test",
                    displayName: "Test",
                    isMounted: true,
                    storageKey: nil,
                    artifacts: [k3, h3, unverifiedV4, unknown],
                    unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let scanned = InstalledModels(
            storage: storage,
            catalog: snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report)
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunPickerTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = AppModel(
            catalogSnapshot: snapshot,
            runtimes: .preview(entries: AppCatalogAdapter.entries(from: snapshot)),
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: AppCatalogAdapter.entries(from: snapshot)),
            installed: scanned,
            seedRecordedRuns: false,
            startDiscovery: false)

        let choices = model.modelPickerChoices(current: .kimiK3)
        let k3Choice = try XCTUnwrap(choices.first { $0.modelID == .kimiK3 })
        XCTAssertTrue(k3Choice.isSelectable)
        XCTAssertEqual(k3Choice.availability, .available)

        XCTAssertFalse(choices.contains { $0.modelID == .minimaxH3 })
        XCTAssertFalse(choices.contains { $0.modelID == .deepseekV4Flash })
        XCTAssertFalse(choices.contains { $0.modelID == nil })

        // A persisted choice that is no longer scanned stays in the document,
        // but it cannot leak into a menu promised to contain verified models.
        let retired = ModelID("retired-model")
        model.defaults.model = retired
        XCTAssertFalse(
            model.modelPickerChoices(current: retired).contains {
                $0.modelID == retired
            })
        XCTAssertEqual(model.defaults.model, retired)
    }

    /// Presence and byte-count completeness are not a correctness gate. Until
    /// the scan ledger says fully verified, the model remains visible but may
    /// not become a request or a new conversation.
    func testACompleteButUnverifiedArtifactIsVisibleAndCannotRun() throws {
        let snapshot = ModelCatalog.bundled
        let artifact = try scannedArtifact(
            try XCTUnwrap(snapshot.descriptor(.kimiK3)),
            root: "/Volumes/Test/k3-unverified",
            verification: .spotChecked)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Test",
                    displayName: "Test",
                    isMounted: true,
                    storageKey: nil,
                    artifacts: [artifact],
                    unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let scanned = InstalledModels(
            storage: storage,
            catalog: snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report)
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("MinirunUnverifiedPickerTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = AppModel(
            catalogSnapshot: snapshot,
            store: ConversationStore(directory: directory),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            downloadServices: .preview(entries: AppCatalogAdapter.entries(from: snapshot)),
            installed: scanned,
            seedRecordedRuns: false,
            startDiscovery: false)

        XCTAssertTrue(model.installed.isInstalled(.kimiK3))
        XCTAssertNil(model.installed.runnableArtifact(for: .kimiK3))
        XCTAssertEqual(model.modelAvailability(for: .kimiK3), .unverifiedArtifact)
        XCTAssertNil(model.newConversation())
        XCTAssertFalse(
            model.modelPickerChoices(current: .kimiK3).contains {
                $0.modelID == .kimiK3
            })
    }

    func testFullVerificationConfirmationNamesTheReadAndItsCost() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let artifact = try scannedArtifact(
            descriptor, root: "/Volumes/Test/k3-full-verification")

        XCTAssertEqual(FullVerificationConfirmation.bytes(for: artifact), descriptor.totalBytes)
        XCTAssertEqual(
            FullVerificationConfirmation.message(for: artifact),
            "This reads \(MRFormat.size(descriptor.totalBytes)).")
        XCTAssertEqual(FullVerificationConfirmation.title(model: "Kimi K3"), "Check Kimi K3's files?")
        XCTAssertEqual(FullVerificationConfirmation.actionTitle, "Check Files")
    }

    /// The confirmation names the model, the measured size and the drive,
    /// once, and that it can't be undone. Never a path.
    func testRemovalConfirmationNamesModelSizeDriveAndPermanence() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let artifact = try scannedArtifact(
            descriptor, root: "/Volumes/Test/k3-removal",
            location: "/Volumes/Test")

        let title = RemoveDownloadConfirmation.title(model: descriptor.displayName)
        let message = RemoveDownloadConfirmation.message(
            bytes: artifact.bytesOnDisk, drive: "Test")

        XCTAssertEqual(title, "Remove \(descriptor.displayName)?")
        XCTAssertTrue(message.contains(MRFormat.size(artifact.bytesOnDisk)))
        XCTAssertTrue(message.contains("from Test"))
        XCTAssertTrue(message.hasSuffix("It can't be undone."))
        XCTAssertFalse(message.contains(artifact.rootPath))
    }

    func testLocalCopyRemovalReplaysStorageAuthorityAndForgetsVerificationEvidence()
        async throws
    {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let registered = root.appendingPathComponent("removal-location", isDirectory: true)
        let artifactURL = registered.appendingPathComponent("published/k3", isDirectory: true)
        try FileManager.default.createDirectory(
            at: artifactURL, withIntermediateDirectories: true)
        try Data("fixture".utf8).write(to: artifactURL.appendingPathComponent("payload.bin"))
        let artifact = try scannedArtifact(
            descriptor, root: artifactURL.path, location: registered.path)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "removal")
        _ = try storage.remember(registered, as: key)
        let ledger = RecordingVerificationLedger()
        let probe = RemovalArtifactProbe()
        let fixtureStorage = try XCTUnwrap(storage)
        let scoped = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled, ledger: ledger,
            initialReport: DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: registered.path, displayName: "Removal",
                        isMounted: true, storageKey: key, artifacts: [artifact],
                        unreadable: [:], scannedAt: Date())
                ], scannedAt: Date()),
            removalOperation: { authority in
                await probe.record(
                    rootURL: authority.rootURL, scope: fixtureStorage.lastResolvedScope)
                return ArtifactRemovalReceipt(
                    rootPath: authority.rootURL.path, removedEntryCount: 1,
                    removedRegularFileBytes: 7)
            },
            scanOperation: { _, _, _ in .empty })

        let receipt = try await scoped.remove(artifact)

        XCTAssertEqual(receipt.rootPath, artifactURL.standardizedFileURL.path)
        let observedRoot = await probe.rootURL
        let scopeWasActive = await probe.scopeWasActive
        XCTAssertEqual(observedRoot, artifactURL.standardizedFileURL)
        XCTAssertTrue(scopeWasActive)
        XCTAssertTrue(storage.lastResolvedScope?.isReleased == true)
        XCTAssertEqual(ledger.forgottenPaths, [artifactURL.standardizedFileURL.path])
        XCTAssertNil(scoped.removalInFlight)
        XCTAssertTrue(
            scoped.removalOutcome[artifact.rootPath]?.contains(MRFormat.measuredBytes(7))
                == true)
    }

    func testAppRemovalDeletesTheExactDirectoryAndMatchingDurableJobRecord() async throws {
        try makeK3Artifact(payloadBytes: 64)
        installed.addLocation(root)
        try await scan()
        let artifact = try XCTUnwrap(installed.preferredArtifact(for: .kimiK3))
        let plan = try XCTUnwrap(PlanBuilder.plan(for: CatalogFixtures.kimiK3))
        let stateStore = InMemoryDownloadStateStore()
        let job = DownloadJobID()
        try stateStore.save(
            DownloadJobState(
                job: job, plan: plan, destinationPath: artifact.rootPath,
                destinationBookmark: Data("bookmark".utf8),
                artifactRootPath: artifact.rootPath,
                artifactRootDevice: nil, artifactRootInode: nil,
                options: DownloadOptions(), fileStates: [:], runState: .finished,
                createdAt: Date(), updatedAt: Date()))
        let conversations = root.appendingPathComponent(
            "RemovalConversations", isDirectory: true)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(directory: conversations),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(entries: CatalogFixtures.all),
                stateStore: stateStore, restoresPersistedJobs: false, setupError: nil),
            installed: installed, startDiscovery: false)

        let removed = await model.removeLocalCopy(artifact)

        XCTAssertTrue(removed)
        XCTAssertFalse(FileManager.default.fileExists(atPath: artifact.rootPath))
        XCTAssertNil(try stateStore.load(job))
        XCTAssertTrue(
            model.localCopyRemovalMessage(for: artifact)?.hasPrefix("removed ") == true)
        XCTAssertNil(
            model.localCopyRemovalNotice(for: artifact),
            "the row leaving the list is the whole confirmation")
    }

    func testRemovingDirectlyRegisteredArtifactRootDeletesContentsAndForgetsBookmark()
        async throws
    {
        let artifactDir = root.appendingPathComponent("DirectK3Artifact", isDirectory: true)
        let nestedDir = artifactDir.appendingPathComponent("layer00", isDirectory: true)
        try FileManager.default.createDirectory(at: nestedDir, withIntermediateDirectories: true)
        let indexData = Data(k3Index.utf8)
        let payloadData = Data(repeating: 0x5A, count: 128)
        try indexData.write(to: artifactDir.appendingPathComponent("index.json"))
        try payloadData.write(to: nestedDir.appendingPathComponent("weights.bin"))

        installed.addLocation(artifactDir)
        try await scan()

        let location = try XCTUnwrap(installed.report.locations.first)
        XCTAssertTrue(location.isArtifactRoot)
        let artifact = try XCTUnwrap(installed.preferredArtifact(for: .kimiK3))
        XCTAssertEqual(
            URL(fileURLWithPath: location.rootPath).standardizedFileURL.path,
            URL(fileURLWithPath: artifact.rootPath).standardizedFileURL.path)

        let receipt = try await installed.remove(artifact)

        XCTAssertEqual(receipt.removedRegularFileBytes, UInt64(indexData.count + payloadData.count))
        XCTAssertGreaterThanOrEqual(receipt.removedEntryCount, 3)
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: nestedDir.appendingPathComponent("weights.bin").path))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: artifactDir.appendingPathComponent("index.json").path))
        XCTAssertTrue(installed.locationKeys.isEmpty, "retired artifact-root bookmark must be forgotten")
    }

    func testAppRemovalOfDirectlyRegisteredContainerManifestRootForgetsBookmarkAndJobRecord()
        async throws
    {
        let artifactDir = root.appendingPathComponent("DirectQwen4OQ3e", isDirectory: true)
        let globalDir = artifactDir.appendingPathComponent("global00", isDirectory: true)
        try FileManager.default.createDirectory(at: globalDir, withIntermediateDirectories: true)
        let digest = String(repeating: "d", count: 64)
        let manifest = Data(
            """
            {
              "format": "qwen4_moe_container",
              "format_version": 2,
              "source": {
                "repo": "\(Qwen4OQ3EPublication.sourceRepository)",
                "revision": "\(Qwen4OQ3EPublication.sourceRevision)"
              },
              "files": {"global00/weights.bin": {"bytes": 32}},
              "metadata_files": {
                "config.json": {"bytes": 4, "sha256": "\(digest)"},
                "tiktoken.model": {"bytes": 4, "sha256": "\(digest)"}
              }
            }
            """.utf8)
        try manifest.write(to: artifactDir.appendingPathComponent("manifest.json"))
        try Data(repeating: 0x11, count: 32).write(
            to: globalDir.appendingPathComponent("weights.bin"))

        installed.addLocation(artifactDir)
        try await scan()

        let artifact = try XCTUnwrap(installed.preferredArtifact(for: .qwen4_35BA3B_oQ3e))
        let oq3eEntry = try XCTUnwrap(CatalogFixtures.entry(.qwen4_35BA3B_oQ3e))
        let plan = try XCTUnwrap(PlanBuilder.plan(for: oq3eEntry))
        let stateStore = InMemoryDownloadStateStore()
        let job = DownloadJobID()
        try stateStore.save(
            DownloadJobState(
                job: job, plan: plan, destinationPath: artifact.rootPath,
                destinationBookmark: Data("bookmark".utf8),
                artifactRootPath: artifact.rootPath,
                artifactRootDevice: nil, artifactRootInode: nil,
                options: DownloadOptions(), fileStates: [:], runState: .finished,
                createdAt: Date(), updatedAt: Date()))
        let conversations = root.appendingPathComponent(
            "DirectRemovalConversations", isDirectory: true)
        let model = AppModel(
            entries: CatalogFixtures.all,
            catalogSnapshot: CatalogFixtures.snapshot,
            store: ConversationStore(directory: conversations),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            storage: storage,
            downloadServices: AppDownloadServices(
                manager: MockDownloadManager(entries: CatalogFixtures.all),
                stateStore: stateStore, restoresPersistedJobs: false, setupError: nil),
            installed: installed, startDiscovery: false)

        let removed = await model.removeLocalCopy(artifact)

        XCTAssertTrue(removed)
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: globalDir.appendingPathComponent("weights.bin").path))
        XCTAssertTrue(installed.locationKeys.isEmpty)
        XCTAssertNil(try stateStore.load(job))
        XCTAssertNil(model.localCopyRemovalNotice(for: artifact))
    }

    /// When a covering parent location and a redundant child bookmark pointing
    /// to the same artifact root both exist, removing the artifact through the
    /// parent must also forget the now-dead child bookmark so Storage does not
    /// show an orphaned "Can't open" location after rescanning.
    func testRemovingArtifactViaParentLocationForgetsRedundantChildBookmark() async throws {
        try makeK3Artifact(payloadBytes: 64)
        let artifactURL = root.appendingPathComponent("k3-artifact", isDirectory: true)
        installed.addLocation(root)
        installed.addLocation(artifactURL)
        try await scan()
        XCTAssertEqual(installed.locationKeys.count, 2)

        let artifact = try XCTUnwrap(installed.preferredArtifact(for: .kimiK3))
        XCTAssertEqual(
            URL(fileURLWithPath: artifact.locationPath, isDirectory: true)
                .standardizedFileURL.path,
            root.standardizedFileURL.path)

        _ = try await installed.remove(artifact)
        try await scan()

        XCTAssertFalse(FileManager.default.fileExists(atPath: artifactURL.path))
        XCTAssertEqual(
            installed.locationKeys.count, 1,
            "redundant child bookmark for deleted artifact must be forgotten")
        XCTAssertEqual(
            URL(
                fileURLWithPath: try XCTUnwrap(
                    installed.recordedPath(of: try XCTUnwrap(installed.locationKeys.first))),
                isDirectory: true
            ).standardizedFileURL.path,
            root.standardizedFileURL.path)
        XCTAssertTrue(
            installed.report.locations.allSatisfy(\.isMounted),
            "no orphaned unopenable bookmark may remain after removal")
    }

    func testVerificationResolvesTheOwningLocationAndRemapsTheArtifact() async throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let scannedLocation = "/Volumes/OLD-MOUNT/models"
        let scannedArtifact = try scannedArtifact(
            descriptor,
            root: scannedLocation + "/published/k3",
            location: scannedLocation)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "verification-remap")
        let resolvedLocation = root.appendingPathComponent("new-mount/models", isDirectory: true)
        try FileManager.default.createDirectory(
            at: resolvedLocation.appendingPathComponent("published/k3", isDirectory: true),
            withIntermediateDirectories: true)
        _ = try storage.remember(resolvedLocation, as: key)
        let fixtureStorage = try XCTUnwrap(storage)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: scannedLocation,
                    displayName: "OLD-MOUNT",
                    isMounted: true,
                    storageKey: key,
                    artifacts: [scannedArtifact],
                    unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let observed = VerificationArtifactProbe()
        let scoped = InstalledModels(
            storage: storage,
            catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: report,
            verificationOperation: { artifact, _, authority, _, _ in
                await observed.record(
                    artifact, scope: fixtureStorage.lastResolvedScope)
                XCTAssertEqual(authority.rootURL.path, artifact.rootPath)
                XCTAssertFalse(
                    fixtureStorage.lastResolvedScope?.isReleased ?? true,
                    "the security scope must remain live while the verifier reads")
                return Self.successfulVerificationReport(for: descriptor.id)
            })

        await scoped.verify(scannedArtifact, .spotCheck())

        let remapped = await observed.artifact
        XCTAssertEqual(
            remapped?.rootPath,
            resolvedLocation.appendingPathComponent("published/k3", isDirectory: true)
                .standardizedFileURL.path)
        XCTAssertEqual(remapped?.locationPath, resolvedLocation.standardizedFileURL.path)
        let observedScope = await observed.scope
        let verificationScope = try XCTUnwrap(observedScope)
        XCTAssertTrue(verificationScope.isReleased)
    }

    func testConfirmedVerificationReplacesTheVisibleScanRowImmediately() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV4Flash))
        let artifact = try scannedArtifact(
            descriptor, root: "/Volumes/Test/v4", verification: .unverified)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: artifact.locationPath,
                    displayName: "Test",
                    isMounted: true,
                    storageKey: StorageKey("test"),
                    artifacts: [artifact], unreadable: [:], scannedAt: Date())
            ],
            scannedAt: Date())
        let checkedAt = Date(timeIntervalSince1970: 123_456)

        let rescannedArtifact = try scannedArtifact(
            descriptor, root: artifact.rootPath, verification: .unverified)
        let rescannedReport = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: artifact.locationPath,
                    displayName: "Test",
                    isMounted: true,
                    storageKey: StorageKey("test"),
                    artifacts: [rescannedArtifact], unreadable: [:],
                    scannedAt: Date(timeIntervalSince1970: 123_455))
            ],
            scannedAt: Date(timeIntervalSince1970: 123_455))

        let updated = InstalledModels.applyingVerification(
            .fullyVerified, checkedAt: checkedAt, to: artifact, in: rescannedReport)

        let visible = try XCTUnwrap(updated.installations(of: .deepseekV4Flash).first)
        XCTAssertEqual(visible.verification, .fullyVerified)
        XCTAssertEqual(visible.verifiedAt, checkedAt)
        XCTAssertEqual(visible.bytesOnDisk, artifact.bytesOnDisk)
        XCTAssertEqual(visible.index, artifact.index)
    }

    func testRegisteredRunReferenceRequiresMatchingCompleteEvidence() throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let location = root.appendingPathComponent("run-location", isDirectory: true)
        let artifactURL = location.appendingPathComponent("k3", isDirectory: true)
        try FileManager.default.createDirectory(at: artifactURL, withIntermediateDirectories: true)
        let artifact = try scannedArtifact(
            descriptor, root: artifactURL.path, location: location.path,
            verification: .fullyVerified)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "run-rooted-authority")
        _ = try storage.remember(location, as: key)
        let scoped = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled,
            ledger: InMemoryVerificationLedger(),
            initialReport: DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: location.path, displayName: "run-location",
                        isMounted: true, storageKey: key, artifacts: [artifact],
                        unreadable: [:], scannedAt: Date())
                ], scannedAt: Date()))

        XCTAssertThrowsError(try scoped.runnableArtifactReference(for: descriptor.id)) { error in
            guard case InstalledArtifactAccessError.verificationEvidenceUnavailable(let path) = error
            else { return XCTFail("unexpected error: \(error)") }
            XCTAssertEqual(path, artifact.rootPath)
        }
        XCTAssertTrue(storage.lastResolvedScope?.isReleased == true)
    }

    func testRootedVerificationSucceedsAndRecordsEvidenceWithoutURLReopen() async throws {
        let bytes = Data("rooted success".utf8)
        let digest = FileDigest.sha256(hex: FileDigestComputer.sha256(of: bytes))
        let file = RepoFile(
            path: "payload/weights.bin", sizeBytes: UInt64(bytes.count), digest: digest,
            isPayload: true)
        let treeBody = try JSONSerialization.data(withJSONObject: [[
            "type": "file", "path": file.path,
            "size": NSNumber(value: file.sizeBytes),
            "lfs": ["oid": digest.hex, "size": NSNumber(value: file.sizeBytes)],
        ]], options: [.sortedKeys])
        let base = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let descriptor = ModelDescriptor(
            id: base.id, displayName: base.displayName, architecture: base.architecture,
            layout: base.layout,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "fixture/K3-minirun", revision: String(repeating: "b", count: 40))),
            payloadBytes: file.sizeBytes, metadataBytes: 0,
            payloadFileCount: 1, metadataFileCount: 0,
            largestFileBytes: file.sizeBytes,
            minimumBudgetBytes: base.minimumBudgetBytes, runner: base.runner,
            licenseName: base.licenseName,
            licenseAcknowledgementRequired: base.licenseAcknowledgementRequired,
            notes: [])
        let catalog = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [descriptor])
        let registered = root.appendingPathComponent("rooted-success", isDirectory: true)
        let artifactURL = registered.appendingPathComponent("k3", isDirectory: true)
        try FileManager.default.createDirectory(
            at: artifactURL.appendingPathComponent("payload", isDirectory: true),
            withIntermediateDirectories: true)
        try bytes.write(to: artifactURL.appendingPathComponent(file.path))
        let authority = try ArtifactVerificationRoot.open(
            relativeComponents: ["k3"], beneath: registered)
        let artifact = try scannedArtifact(
            descriptor, root: artifactURL.path, location: registered.path)
        let ledger = RecordingVerificationLedger()
        let verifier = ArtifactVerifier(
            tree: HuggingFaceTreeClient(
                transport: RootedVerificationTreeTransport(
                    treeBody: treeBody, paths: [file.path]),
                endpoint: URL(string: "https://verification.invalid")!),
            catalog: catalog, ledger: ledger)

        let report = try await verifier.verify(artifact, .full, rootedAt: authority)

        XCTAssertTrue(report.isComplete)
        XCTAssertEqual(ledger.recordCount, 1)
    }

    func testIntermediateReplacementAfterCapabilityOpenCannotEarnVerificationEvidence()
        async throws
    {
        let base = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let revision = String(repeating: "a", count: 40)
        let registered = root.appendingPathComponent("race-registered", isDirectory: true)
        let intermediate = registered.appendingPathComponent("models", isDirectory: true)
        let artifactURL = intermediate.appendingPathComponent("k3", isDirectory: true)
        let payloadPath = "payload/weights.bin"
        let payloadURL = artifactURL.appendingPathComponent(payloadPath)
        let expected = Data("trusted artifact".utf8)
        try FileManager.default.createDirectory(
            at: payloadURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try expected.write(to: payloadURL)

        let outsideParent = root.appendingPathComponent("race-outside", isDirectory: true)
        let outsideArtifact = outsideParent.appendingPathComponent("k3", isDirectory: true)
        try FileManager.default.createDirectory(
            at: outsideArtifact.appendingPathComponent("payload", isDirectory: true),
            withIntermediateDirectories: true)
        try Data("attacker bytes!!".utf8).write(
            to: outsideArtifact.appendingPathComponent(payloadPath))

        let digest = FileDigest.sha256(hex: FileDigestComputer.sha256(of: expected))
        let file = RepoFile(
            path: payloadPath, sizeBytes: UInt64(expected.count), digest: digest,
            isPayload: true)
        let treeObject: [[String: Any]] = [[
            "type": "file", "path": file.path,
            "size": NSNumber(value: file.sizeBytes),
            "lfs": ["oid": digest.hex, "size": NSNumber(value: file.sizeBytes)],
        ]]
        let treeBody = try JSONSerialization.data(
            withJSONObject: treeObject, options: [.sortedKeys])
        let descriptor = ModelDescriptor(
            id: base.id, displayName: base.displayName, architecture: base.architecture,
            layout: base.layout,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(repoID: "fixture/K3-minirun", revision: revision)),
            payloadBytes: file.sizeBytes, metadataBytes: 0,
            payloadFileCount: 1, metadataFileCount: 0,
            largestFileBytes: file.sizeBytes,
            minimumBudgetBytes: base.minimumBudgetBytes, runner: base.runner,
            licenseName: base.licenseName,
            licenseAcknowledgementRequired: base.licenseAcknowledgementRequired,
            notes: [])
        let catalog = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .bundled, models: [descriptor])
        let artifact = try scannedArtifact(
            descriptor, root: artifactURL.path, location: registered.path)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "verification-race")
        _ = try storage.remember(registered, as: key)
        let ledger = RecordingVerificationLedger()
        let verificationGate = RootedVerificationProgressGate()
        let verifier = ArtifactVerifier(
            tree: HuggingFaceTreeClient(
                transport: RootedVerificationTreeTransport(
                    treeBody: treeBody, paths: [file.path]),
                endpoint: URL(string: "https://verification.invalid")!),
            catalog: catalog, ledger: ledger)
        let heldIntermediate = root.appendingPathComponent(
            "race-held-models", isDirectory: true)
        let scoped = InstalledModels(
            storage: storage, catalog: catalog, ledger: ledger,
            initialReport: DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: registered.path, displayName: "race-registered",
                        isMounted: true, storageKey: key, artifacts: [artifact],
                        unreadable: [:], scannedAt: Date())
                ], scannedAt: Date()),
            verificationOperation: { artifact, request, authority, resumption, progress in
                await verificationGate.pauseBeforeVerification()
                return try await verifier.verify(
                    artifact, request, rootedAt: authority, resumption: resumption,
                    onProgress: progress)
            })

        let verification = Task { await scoped.verify(artifact, .full) }
        await verificationGate.waitUntilStarted()
        let verificationScope = try XCTUnwrap(storage.lastResolvedScope)
        // The verifier has opened and checked its held artifact root. Replace
        // an intermediate component before its first payload open; every read
        // must still be relative to that held descriptor.
        try FileManager.default.moveItem(at: intermediate, to: heldIntermediate)
        try FileManager.default.createSymbolicLink(
            at: intermediate, withDestinationURL: outsideParent)
        await verificationGate.release()
        await verification.value

        XCTAssertEqual(ledger.recordCount, 0)
        XCTAssertTrue(verificationScope.isReleased)
        let outcome = try XCTUnwrap(scoped.verificationOutcome[artifact.rootPath])
        XCTAssertTrue(
            outcome.contains("could not establish") || outcome.contains("changed"),
            "unexpected outcome: \(outcome)")
    }

    func testVerificationRefusesAnArtifactOutsideItsOwningLocationWithoutCallingVerifier()
        async throws
    {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let scannedLocation = "/Volumes/Registered"
        let escapingArtifact = try scannedArtifact(
            descriptor,
            root: scannedLocation + "/../Other/k3",
            location: scannedLocation)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "verification-escape")
        _ = try storage.remember(root, as: key)
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: scannedLocation,
                    displayName: "Registered",
                    isMounted: true,
                    storageKey: key,
                    artifacts: [escapingArtifact],
                    unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let ledger = RecordingVerificationLedger()
        let probe = VerificationOperationProbe()
        let scoped = InstalledModels(
            storage: storage,
            catalog: ModelCatalog.bundled,
            ledger: ledger,
            initialReport: report,
            verificationOperation: { _, _, _, _, _ in
                await probe.markCalled()
                return Self.successfulVerificationReport(for: descriptor.id)
            })

        await scoped.verify(escapingArtifact, .full)

        let operationWasCalled = await probe.wasCalled
        XCTAssertFalse(operationWasCalled)
        XCTAssertEqual(ledger.recordCount, 0)
        XCTAssertTrue(
            storage.resolvedScopesSnapshot.first?.isReleased ?? false,
            "the verification scope must be released even if the follow-up scan resolves another")
        let outcome = try XCTUnwrap(scoped.verificationOutcome[escapingArtifact.rootPath])
        XCTAssertTrue(outcome.contains("outside its registered storage location"))
    }

    func testVerificationRefusesAnIntermediateSymlinkEscapeWithoutCallingVerifier() async throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let registered = root.appendingPathComponent("registered", isDirectory: true)
        let outside = root.appendingPathComponent("outside", isDirectory: true)
        let outsideArtifact = outside.appendingPathComponent("k3", isDirectory: true)
        try FileManager.default.createDirectory(
            at: outsideArtifact, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: registered, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            at: registered.appendingPathComponent("link", isDirectory: true),
            withDestinationURL: outside)
        let scannedRoot = registered.appendingPathComponent("link/k3", isDirectory: true).path
        let artifact = try scannedArtifact(
            descriptor, root: scannedRoot, location: registered.path)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "verification-symlink")
        _ = try storage.remember(registered, as: key)
        let ledger = RecordingVerificationLedger()
        let probe = VerificationOperationProbe()
        let scoped = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled, ledger: ledger,
            initialReport: DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: registered.path, displayName: "registered",
                        isMounted: true, storageKey: key, artifacts: [artifact],
                        unreadable: [:], scannedAt: Date())
                ], scannedAt: Date()),
            verificationOperation: { _, _, _, _, _ in
                await probe.markCalled()
                return Self.successfulVerificationReport(for: descriptor.id)
            })

        await scoped.verify(artifact, .spotCheck())

        let verifierWasCalled = await probe.wasCalled
        XCTAssertFalse(verifierWasCalled)
        XCTAssertEqual(ledger.recordCount, 0)
        let verificationScope = try XCTUnwrap(storage.resolvedScopesSnapshot.first)
        XCTAssertTrue(verificationScope.isReleased)
        XCTAssertTrue(
            scoped.verificationOutcome[artifact.rootPath]?
                .contains("outside its registered storage location") == true)
    }

    func testVerificationWithoutRegisteredStorageAuthorityFailsClosed() async throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let artifact = try scannedArtifact(
            descriptor, root: "/Volumes/Preview/k3", location: "/Volumes/Preview")
        let report = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: "/Volumes/Preview",
                    displayName: "Preview",
                    isMounted: true,
                    storageKey: nil,
                    artifacts: [artifact],
                    unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let ledger = RecordingVerificationLedger()
        let probe = VerificationOperationProbe()
        let scoped = InstalledModels(
            storage: storage,
            catalog: ModelCatalog.bundled,
            ledger: ledger,
            initialReport: report,
            verificationOperation: { _, _, _, _, _ in
                await probe.markCalled()
                return Self.successfulVerificationReport(for: descriptor.id)
            })

        await scoped.verify(artifact, .spotCheck())

        let operationWasCalled = await probe.wasCalled
        XCTAssertFalse(operationWasCalled)
        XCTAssertEqual(ledger.recordCount, 0)
        let outcome = try XCTUnwrap(scoped.verificationOutcome[artifact.rootPath])
        XCTAssertTrue(outcome.contains("no registered storage bookmark owns"))
    }

    func testCancellingVerificationStopsTheRetainedTaskAndWritesNoPositiveRecord() async throws {
        let descriptor = try XCTUnwrap(ModelCatalog.bundled.descriptor(.kimiK3))
        let location = root.appendingPathComponent("cancel-location", isDirectory: true)
        let artifactURL = location.appendingPathComponent(
            "k3-cancel-verification", isDirectory: true)
        try FileManager.default.createDirectory(
            at: artifactURL, withIntermediateDirectories: true)
        let artifact = try scannedArtifact(
            descriptor, root: artifactURL.path, location: location.path)
        let key = StorageKey(InstalledModels.locationKeyPrefix + "verification-cancel")
        _ = try storage.remember(location, as: key)
        let fixtureStorage = try XCTUnwrap(storage)
        let initialReport = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: location.path,
                    displayName: "Test",
                    isMounted: true,
                    storageKey: key,
                    artifacts: [artifact],
                    unreadable: [:],
                    scannedAt: Date())
            ],
            scannedAt: Date())
        let probe = VerificationCancellationProbe()
        let ledger = RecordingVerificationLedger()
        let cancellable = InstalledModels(
            storage: storage, catalog: ModelCatalog.bundled, ledger: ledger,
            initialReport: initialReport,
            verificationOperation: { _, _, _, _, _ in
                await probe.markStarted()
                XCTAssertFalse(fixtureStorage.lastResolvedScope?.isReleased ?? true)
                do {
                    try await Task.sleep(for: .seconds(60))
                    throw CancellationError()
                } catch {
                    if error is CancellationError { await probe.markCancelled() }
                    throw error
                }
            })

        let verification = Task { await cancellable.verify(artifact, .full) }
        await probe.waitUntilStarted()
        XCTAssertEqual(cancellable.verificationInFlight, artifact.rootPath)
        let verificationScope = try XCTUnwrap(storage.lastResolvedScope)

        cancellable.cancelVerification()
        await verification.value

        let didCancel = await probe.didCancel
        XCTAssertTrue(didCancel)
        XCTAssertNil(cancellable.verificationInFlight)
        XCTAssertNil(cancellable.verificationProgress)
        XCTAssertEqual(cancellable.verificationOutcome[artifact.rootPath], "Stopped")
        XCTAssertEqual(ledger.recordCount, 0)
        XCTAssertTrue(verificationScope.isReleased)
    }

    private func scannedArtifact(
        _ descriptor: ModelDescriptor,
        root: String,
        location: String = "/Volumes/Test",
        verification: ArtifactVerification = .unverified
    ) throws
        -> DiscoveredArtifact
    {
        DiscoveredArtifact(
            rootPath: root,
            locationPath: location,
            index: .unreadable,
            model: descriptor.id,
            displayName: descriptor.displayName,
            bytesOnDisk: descriptor.totalBytes,
            fileCount: descriptor.totalFileCount,
            expectedFileCount: descriptor.totalFileCount,
            expectedBytes: descriptor.totalBytes,
            verification: verification,
            verifiedAt: verification == .unverified ? nil : Date(),
            scannedAt: Date())
    }

    nonisolated private static func successfulVerificationReport(
        for model: ModelID
    ) -> VerificationReport {
        VerificationReport(
            job: DownloadJobID(), model: model, depth: .digestPayload, checkedAt: Date(),
            ok: ["payload.bin"], missing: [], wrongSize: [], wrongDigest: [], unreadable: [:],
            extraneous: [])
    }
}

private actor VerificationArtifactProbe {
    private(set) var artifact: DiscoveredArtifact?
    private(set) var scope: StorageScope?

    func record(_ artifact: DiscoveredArtifact, scope: StorageScope? = nil) {
        self.artifact = artifact
        self.scope = scope
    }
}

private actor RemovalArtifactProbe {
    private(set) var rootURL: URL?
    private(set) var scopeWasActive = false

    func record(rootURL: URL, scope: StorageScope?) {
        self.rootURL = rootURL
        scopeWasActive = !(scope?.isReleased ?? true)
    }
}

private actor InstalledModelScanGate {
    private let first: DiscoveryReport
    private let second: DiscoveryReport
    private var calls = 0
    private var firstStarted = false
    private var firstReleased = false
    private var startedWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    init(first: DiscoveryReport, second: DiscoveryReport) {
        self.first = first
        self.second = second
    }

    var callCount: Int { calls }

    func scan() async -> DiscoveryReport {
        calls += 1
        if calls == 1 {
            firstStarted = true
            let waiters = startedWaiters
            startedWaiters.removeAll()
            for waiter in waiters { waiter.resume() }
            if !firstReleased {
                await withCheckedContinuation { releaseWaiters.append($0) }
            }
            return first
        }
        return second
    }

    func waitUntilFirstScanStarted() async {
        guard !firstStarted else { return }
        await withCheckedContinuation { startedWaiters.append($0) }
    }

    func releaseFirstScan() {
        firstReleased = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

private actor RootedVerificationProgressGate {
    private var didStart = false
    private var didRelease = false
    private var startedWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func pauseBeforeVerification() async {
        if !didStart {
            didStart = true
            let waiters = startedWaiters
            startedWaiters.removeAll()
            for waiter in waiters { waiter.resume() }
        }
        guard !didRelease else { return }
        await withCheckedContinuation { releaseWaiters.append($0) }
    }

    func waitUntilStarted() async {
        guard !didStart else { return }
        await withCheckedContinuation { startedWaiters.append($0) }
    }

    func release() {
        didRelease = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }
}

private actor VerificationOperationProbe {
    private(set) var wasCalled = false
    func markCalled() { wasCalled = true }
}

private actor VerificationCancellationProbe {
    private var started = false
    private var cancelled = false
    private var startedWaiters: [CheckedContinuation<Void, Never>] = []

    var didCancel: Bool { cancelled }

    func markStarted() {
        started = true
        let waiters = startedWaiters
        startedWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    func waitUntilStarted() async {
        guard !started else { return }
        await withCheckedContinuation { startedWaiters.append($0) }
    }

    func markCancelled() { cancelled = true }
}

/// A ledger that answers with whatever was filed under a path.
///
/// It deliberately does not re-check evidence: whether the record a hand-off
/// writes is genuine is `MinirunKitTests`' question, and it is asked there with
/// a real verifier against real files. What is under test here is what the app
/// does once a genuine record exists — the row flips, and nobody reads 517 GB.
private final class PermissiveVerificationLedger: ArtifactVerificationLedger, @unchecked Sendable {
    private let lock = NSLock()
    private var records: [String: ArtifactVerificationRecord] = [:]

    /// The kit's ledgers file a record under a canonical spelling, because a
    /// rooted capability opens `/private/var/...` while a scan walks
    /// `/var/...` and those are one directory. A test ledger that skipped this
    /// would report a bug the shipping ledgers do not have.
    private static func key(_ path: String) -> String {
        URL(fileURLWithPath: path).resolvingSymlinksInPath().path
    }

    func record(_ record: ArtifactVerificationRecord) {
        lock.lock()
        records[Self.key(record.rootPath)] = record
        lock.unlock()
    }

    func record(matching lookup: ArtifactVerificationLookup) -> ArtifactVerificationRecord? {
        lock.lock()
        defer { lock.unlock() }
        return records[Self.key(lookup.rootPath)]
    }

    func forget(rootPath: String) {
        lock.lock()
        records.removeValue(forKey: Self.key(rootPath))
        lock.unlock()
    }
}

private final class RecordingVerificationLedger: ArtifactVerificationLedger, @unchecked Sendable {
    private let lock = NSLock()
    private var records: [ArtifactVerificationRecord] = []
    private var forgotten: [String] = []

    var recordCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return records.count
    }

    var forgottenPaths: [String] {
        lock.lock()
        defer { lock.unlock() }
        return forgotten
    }

    func record(_ record: ArtifactVerificationRecord) {
        lock.lock()
        records.append(record)
        lock.unlock()
    }

    func record(matching lookup: ArtifactVerificationLookup) -> ArtifactVerificationRecord? {
        nil
    }

    func forget(rootPath: String) {
        lock.lock()
        forgotten.append(rootPath)
        lock.unlock()
    }
}

// MARK: - DeepSeek V4.1: the listing moves from an earlier release to 1214

/// Complete trees by repository and commit, and which of them were asked for.
private final class PublishedTreesTransport: HTTPTransport, @unchecked Sendable {
    struct Published: Sendable {
        let body: Data
        let paths: [String]
    }

    private let lock = NSLock()
    private let published: [String: Published]
    private var served: [String] = []

    init(_ trees: [(HuggingFaceRepoRef, [(String, Data)])]) throws {
        var published: [String: Published] = [:]
        for (repository, files) in trees {
            let body = try JSONSerialization.data(
                withJSONObject: files.map { path, data -> [String: Any] in
                    [
                        "type": "file", "path": path, "size": data.count,
                        "lfs": [
                            "oid": FileDigestComputer.sha256(of: data), "size": data.count,
                        ] as [String: Any],
                    ]
                })
            published["\(repository.repoID)@\(repository.revision)"] = Published(
                body: body, paths: files.map { $0.0 })
        }
        self.published = published
    }

    /// `repo@revision` of every tree served, in order.
    var servedTrees: [String] {
        lock.lock()
        defer { lock.unlock() }
        return served
    }

    func data(for request: HTTPRequest) async throws -> HTTPResponse {
        let path = request.url.path
        for (key, tree) in published {
            let parts = key.split(separator: "@", maxSplits: 1).map(String.init)
            let base = "/api/models/\(parts[0])"
            if path == "\(base)/tree/\(parts[1])" {
                lock.lock()
                served.append(key)
                lock.unlock()
                return HTTPResponse(statusCode: 200, headers: [:], body: tree.body)
            }
            if path == "\(base)/revision/\(parts[1])" {
                let body = try JSONSerialization.data(withJSONObject: [
                    "sha": parts[1], "siblings": tree.paths.map { ["rfilename": $0] },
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

/// What a person who already holds an earlier V4.1 container, the original's
/// or 1017's, gets when the catalogue's V4.1 entry becomes the 1214 container.
///
/// Before `RetainedPublications`, every question about a container on disk was
/// asked of the one listed descriptor. Once the listing named another
/// repository, an earlier copy's record was withheld (it answers a question
/// about another repository), the row read *Not verified*, chat had no
/// runnable copy, and a fresh pass read the copy against the new tree and failed
/// on every file. `testWithoutRetentionTheMoveWithholdsTheRecordAndFailsThePass`
/// keeps that behaviour on record. With the retained publications the copy keeps
/// its evidence, chats, and verifies against its own publication, and nothing
/// is downloaded.
///
/// Fixture scale: four files per container, real verification, the real
/// ledger, the real locator, trees served by commit.
@MainActor
final class DeepSeekV41ReleaseHandoverTests: XCTestCase {
    private var root: URL!
    private var location: URL!
    private var storage: FixtureStorage!
    private var ledger: InMemoryVerificationLedger!

    /// A card-only commit after the pinned one, as the original repository has.
    private let laterCardCommit = HuggingFaceRepoRef(
        repoID: DeepSeekV41Release.original.publicationRepository,
        revision: String(repeating: "b", count: 40))

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-v41-handover-\(UUID().uuidString)")
        location = root.appendingPathComponent("drive", isDirectory: true)
        try FileManager.default.createDirectory(at: location, withIntermediateDirectories: true)
        storage = FixtureStorage()
        _ = try storage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "v41-handover"))
        ledger = InMemoryVerificationLedger()
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: The behaviour

    func testAVerifiedOriginalCopyKeepsItsEvidenceChatsAndVerifiesAfterTheMove() async throws {
        try await assertAVerifiedCopyOutlivesTheMove(
            .original, named: "DeepSeek V4.1 Flash")
    }

    func testAVerified1017CopyKeepsItsEvidenceChatsAndVerifiesAfterTheMove() async throws {
        try await assertAVerifiedCopyOutlivesTheMove(
            .release1017, named: "DeepSeek V4.1 Flash 1017")
    }

    private func assertAVerifiedCopyOutlivesTheMove(
        _ release: DeepSeekV41Release, named displayName: String
    ) async throws {
        XCTAssertTrue(
            RetainedPublications.all.contains { $0.descriptor.displayName == displayName })
        let held = files(release)
        let copy = try write(held, as: folderName(release))
        let transport = try trees()
        let installed = InstalledModels(
            storage: storage, catalog: try catalogue(listing: publication(release), held),
            ledger: ledger, treeTransport: transport)

        // As the earlier build had it: the listing is this release, and the
        // copy verifies.
        try await rescan(installed)
        try await verifyFully(try row(copy, in: installed), in: installed)
        XCTAssertEqual(try row(copy, in: installed).verification, .fullyVerified)

        // The listing moves to 1214.
        installed.updateCatalog(try after(retaining: [.original, .release1017]))
        try await rescan(installed)

        let moved = try row(copy, in: installed)
        XCTAssertEqual(moved.model, .deepseekV41Flash)
        XCTAssertEqual(moved.verification, .fullyVerified, "the copy's record still applies")
        XCTAssertEqual(moved.displayName, displayName)
        XCTAssertEqual(moved.expectedFileCount, held.count)
        XCTAssertEqual(moved.isComplete, true)
        // The model page links and names the repository the copy came from.
        XCTAssertEqual(installed.repository(of: moved), publication(release))

        // It is the copy chat runs, from evidence about its own publication,
        // and the product binding takes that evidence as its own release.
        XCTAssertEqual(installed.runnableArtifact(for: .deepseekV41Flash)?.rootPath, moved.rootPath)
        let reference = try XCTUnwrap(
            try installed.runnableArtifactReference(for: .deepseekV41Flash))
        let evidence = try XCTUnwrap(reference.runtimeAuthority?.evidence)
        reference.scope?.release()
        XCTAssertEqual(evidence.repository, publication(release))
        XCTAssertEqual(
            DeepSeekV41ProductArtifact.release(
                publishedBy: evidence.repository, index: evidence.index),
            release)

        // An explicit pass after the move reads the copy against its own tree.
        try await verifyFully(moved, in: installed)
        XCTAssertEqual(try row(copy, in: installed).verification, .fullyVerified)
        XCTAssertEqual(transport.servedTrees.last, key(publication(release)))
        XCTAssertFalse(
            transport.servedTrees.contains(key(publication(.release1214))),
            "nothing about the earlier copy asks for 1214's tree")
    }

    func testWithoutRetentionTheMoveWithholdsTheRecordAndFailsThePass() async throws {
        let held = files(.release1017)
        let copy = try write(held, as: folderName(.release1017))
        let transport = try trees()
        let installed = InstalledModels(
            storage: storage,
            catalog: try catalogue(listing: publication(.release1017), held),
            ledger: ledger, treeTransport: transport)
        try await rescan(installed)
        try await verifyFully(try row(copy, in: installed), in: installed)
        XCTAssertEqual(try row(copy, in: installed).verification, .fullyVerified)

        installed.updateCatalog(try after(retaining: []))
        try await rescan(installed)

        let moved = try row(copy, in: installed)
        XCTAssertEqual(moved.model, .deepseekV41Flash, "still identified by its upstream")
        XCTAssertEqual(moved.verification, .unverified, "the record is withheld")
        XCTAssertNil(installed.runnableArtifact(for: .deepseekV41Flash))
        XCTAssertNil(try installed.runnableArtifactReference(for: .deepseekV41Flash))

        try await verifyFully(moved, in: installed)
        XCTAssertEqual(transport.servedTrees.last, key(publication(.release1214)))
        XCTAssertEqual(try row(copy, in: installed).verification, .unverified)
    }

    func testACopyVerifiedAtALaterCardOnlyCommitAnswersToThatCommit() async throws {
        let later = files(.original, card: "original card, as revised twice\n")
        let copy = try write(later, as: folderName(.original))
        let transport = try trees(and: [(laterCardCommit, later)])
        // 0.6 resolved the listing to the repository's head, the later commit.
        let installed = InstalledModels(
            storage: storage, catalog: try catalogue(listing: laterCardCommit, later),
            ledger: ledger, treeTransport: transport)
        try await rescan(installed)
        try await verifyFully(try row(copy, in: installed), in: installed)

        // The retained publication is pinned at the earlier commit.
        installed.updateCatalog(try after(retaining: [.original, .release1017]))
        try await rescan(installed)

        XCTAssertEqual(try row(copy, in: installed).verification, .fullyVerified)
        let reference = try XCTUnwrap(
            try installed.runnableArtifactReference(for: .deepseekV41Flash))
        XCTAssertEqual(reference.runtimeAuthority?.evidence.repository, laterCardCommit)
        reference.scope?.release()

        try await verifyFully(try row(copy, in: installed), in: installed)
        XCTAssertEqual(try row(copy, in: installed).verification, .fullyVerified)
        XCTAssertEqual(transport.servedTrees.last, key(laterCardCommit))
    }

    /// The listed release runs before every earlier one, and of two earlier
    /// ones the later, though the original's copy is the largest of the three.
    func testTheLatestReleaseOnTheDriveIsTheOneThatRuns() async throws {
        let transport = try trees()
        let installed = InstalledModels(
            storage: storage, catalog: try after(retaining: [.original, .release1017]),
            ledger: ledger, treeTransport: transport)
        var largerThanTheNext = UInt64.max
        for release in DeepSeekV41Release.known {
            let copy = try write(files(release), as: folderName(release))
            try await rescan(installed)
            try await verifyFully(try row(copy, in: installed), in: installed)
            let added = try row(copy, in: installed)
            XCTAssertEqual(added.verification, .fullyVerified, release.name)
            XCTAssertLessThan(added.bytesOnDisk, largerThanTheNext, release.name)
            largerThanTheNext = added.bytesOnDisk

            XCTAssertEqual(
                installed.runnableArtifact(for: .deepseekV41Flash)?.rootPath, added.rootPath,
                release.name)
            XCTAssertEqual(
                installed.preferredArtifact(for: .deepseekV41Flash)?.rootPath, added.rootPath,
                release.name)
            XCTAssertEqual(installed.repository(of: added), publication(release))
        }
        XCTAssertEqual(installed.installations(of: .deepseekV41Flash).count, 3)
    }

    /// The page describes the copy that chats: its Source, its Hugging Face
    /// row, its size and its last check are 1214's, though the original's copy
    /// is the larger one.
    func testThePageDescribes1214BesideTheOriginal() async throws {
        try await assertThePageDescribes1214(beside: .original)
    }

    func testThePageDescribes1214Beside1017() async throws {
        try await assertThePageDescribes1214(beside: .release1017)
    }

    private func assertThePageDescribes1214(beside earlier: DeepSeekV41Release) async throws {
        let installed = InstalledModels(
            storage: storage, catalog: try after(retaining: [.original, .release1017]),
            ledger: ledger, treeTransport: try trees())
        let old = try write(files(earlier), as: folderName(earlier))
        try await rescan(installed)
        try await verifyFully(try row(old, in: installed), in: installed)
        let new = try write(files(.release1214), as: folderName(.release1214))
        try await rescan(installed)

        // Until 1214 is checked the earlier copy chats, and the page says so.
        // Check Files reads 1214, which can then take over.
        XCTAssertEqual(
            installed.runnableArtifact(for: .deepseekV41Flash), try row(old, in: installed))
        XCTAssertEqual(
            installed.describedCopy(of: .deepseekV41Flash), try row(old, in: installed))
        XCTAssertEqual(
            installed.copyToCheck(for: .deepseekV41Flash), try row(new, in: installed))

        try await verifyFully(try row(new, in: installed), in: installed)

        let listed = try row(new, in: installed)
        XCTAssertLessThan(listed.bytesOnDisk, try row(old, in: installed).bytesOnDisk)
        let described = try XCTUnwrap(installed.describedCopy(of: .deepseekV41Flash))
        XCTAssertEqual(described, installed.runnableArtifact(for: .deepseekV41Flash))
        XCTAssertEqual(described.rootPath, listed.rootPath)
        XCTAssertEqual(installed.repository(of: described), publication(.release1214))
        XCTAssertEqual(described.verifiedAt, listed.verifiedAt)
        XCTAssertEqual(installed.copyToCheck(for: .deepseekV41Flash), listed)
    }

    /// Locations names the release only where the copies hold more than one.
    func testLocationsNameTheReleaseOnlyWhereCopiesHoldMoreThanOne() async throws {
        let installed = InstalledModels(
            storage: storage, catalog: try after(retaining: [.original, .release1017]),
            ledger: ledger, treeTransport: try trees())
        let earlier = try write(files(.release1017), as: folderName(.release1017))
        _ = try write(files(.release1017), as: "second/" + folderName(.release1017))
        try await rescan(installed)
        var copies = installed.installations(of: .deepseekV41Flash)
        XCTAssertEqual(copies.count, 2)
        for copy in copies {
            XCTAssertNil(ModelLocationsView.release(of: copy, among: copies))
        }

        let listed = try write(files(.release1214), as: folderName(.release1214))
        try await rescan(installed)
        copies = installed.installations(of: .deepseekV41Flash)
        XCTAssertEqual(
            ModelLocationsView.release(of: try row(earlier, in: installed), among: copies),
            "DeepSeek V4.1 Flash 1017")
        XCTAssertEqual(
            ModelLocationsView.release(of: try row(listed, in: installed), among: copies),
            "DeepSeek V4.1 Flash 1214")
    }

    /// A 1017 download that was started before the move and finishes after it:
    /// its plan is 1017's, so its proof is recorded against 1017's publication
    /// and the copy chats without a file being read again.
    func testA1017TransferThatFinishesAfterTheMoveIsRecordedAsVerified() async throws {
        let held = files(.release1017)
        let copy = try write(held, as: folderName(.release1017))
        let transport = try trees()
        let installed = InstalledModels(
            storage: storage, catalog: try after(retaining: [.original, .release1017]),
            ledger: ledger, treeTransport: transport)
        try await rescan(installed)
        XCTAssertEqual(try row(copy, in: installed).verification, .unverified)

        installed.recordDownloadVerification(
            DownloadVerificationProof(
                model: .deepseekV41Flash, repository: publication(.release1017), rootPath: copy,
                files: try held.map { path, data in
                    try verifiedFile(path, data, in: copy)
                }, checkedAt: Date()))
        let deadline = Date().addingTimeInterval(10)
        while installed.verificationOutcome[copy] == nil, Date() < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        try await rescan(installed)

        let finished = try row(copy, in: installed)
        XCTAssertEqual(
            finished.verification, .fullyVerified,
            installed.verificationOutcome[copy] ?? "the proof was never spent")
        XCTAssertEqual(finished.displayName, "DeepSeek V4.1 Flash 1017")
        XCTAssertEqual(
            installed.runnableArtifact(for: .deepseekV41Flash)?.rootPath, finished.rootPath)
        XCTAssertEqual(transport.servedTrees, [key(publication(.release1017))])
    }

    /// **Nothing ships with an unpinned publication.** The app's own suite is
    /// what a public export runs, so it is held here too.
    func testEveryBundledPublicationIsPinnedToACommit() throws {
        for descriptor in ModelCatalog.bundled.models {
            let repository = try XCTUnwrap(descriptor.source.repo)
            XCTAssertTrue(
                repository.isPinnedCommit,
                "\(descriptor.id) is pinned to '\(repository.revision)', not a commit")
        }
        for retained in ModelCatalog.bundled.retained {
            XCTAssertEqual(retained.descriptor.source.repo?.isPinnedCommit, true)
        }
    }

    /// A fresh install has one V4.1 unit-bundle row, the 1214 publication, with
    /// the block ladder it shares with the original (beside the separate 2-bit
    /// GGML container row).
    func testAFreshInstallIsOfferedOnly1214() throws {
        let entries = AppCatalogAdapter.entries(from: ModelCatalog.bundled)
            .filter {
                $0.descriptor.architecture == .deepseekV41FlashMoE
                    && $0.descriptor.layout == .v41FlashUnitBundle
            }
        XCTAssertEqual(entries.count, 1)
        let entry = try XCTUnwrap(entries.first)
        XCTAssertEqual(entry.id, .deepseekV41Flash)
        XCTAssertEqual(entry.descriptor.displayName, "DeepSeek V4.1 Flash 1214")
        XCTAssertEqual(entry.provenanceSubtitle, DeepSeekV41Release.release1214.publicationRepository)
        XCTAssertNotNil(entry.memory.deepSeekLadder, "1214 has the original's block ladder")
        XCTAssertEqual(entry.memory.census, CatalogFixtures.deepseekV41Flash.memory.census)
        for release in [DeepSeekV41Release.original, .release1017] {
            XCTAssertTrue(
                ModelCatalog.bundled.retained.contains {
                    $0.isRepository(release.publicationRepository)
                }, release.name)
        }
    }

    /// An earlier copy is not evidence that the listing is stale, though it is
    /// larger than 1214's tree: it must not ask for a refresh or a resolve.
    func testAnEarlierCopyNeverAsksForTheListingToBeRefreshed() throws {
        let snapshot = try after(retaining: [.original, .release1017]).labelled(.cached)
        let listed = try XCTUnwrap(snapshot.descriptor(.deepseekV41Flash))
        for release in [DeepSeekV41Release.original, .release1017] {
            let held = files(release)
            let index = ArtifactIndexIdentity.parse(held[0].1)
            let bytes = UInt64(held.reduce(0) { $0 + $1.1.count })
            XCTAssertGreaterThan(bytes, listed.totalBytes, release.name)
            let artifact = DiscoveredArtifact(
                rootPath: location.appendingPathComponent(folderName(release)).path,
                locationPath: location.path, index: index, model: .deepseekV41Flash,
                displayName: "DeepSeek V4.1 Flash 1214", bytesOnDisk: bytes, fileCount: held.count,
                expectedFileCount: held.count, expectedBytes: bytes,
                verification: .fullyVerified, verifiedAt: Date(), scannedAt: Date())
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: location.path, displayName: "drive", isMounted: true,
                        storageKey: nil, artifacts: [artifact], unreadable: [:],
                        scannedAt: Date())
                ], scannedAt: Date())
            XCTAssertFalse(
                AppModel.publishedReferenceNeedsResolution(
                    PublishedModelReference(
                        id: .deepseekV41Flash, displayName: listed.displayName,
                        repository: publication(.release1214)),
                    snapshot: snapshot, report: report), release.name)
            XCTAssertFalse(
                AppModel.cachedCatalogNeedsRefresh(snapshot: snapshot, report: report),
                release.name)
            XCTAssertNotNil(snapshot.retainedPublication(for: .deepseekV41Flash, index: index))
        }
        XCTAssertNil(snapshot.retainedPublication(for: .deepseekV41Flash, index: .unreadable))
    }

    // MARK: Fixtures

    private func key(_ repository: HuggingFaceRepoRef) -> String {
        "\(repository.repoID)@\(repository.revision)"
    }

    /// A V4.1-shaped container of `release`: an index that states the release
    /// with its configuration and tokenizer from the same source, a card, one
    /// unit's manifest and one payload file whose bytes differ by release. Each
    /// earlier release's card is longer than the next one's by more than their
    /// indexes differ, so an earlier container is always the larger one.
    private func files(_ release: DeepSeekV41Release, card: String? = nil) -> [(String, Data)] {
        let number = DeepSeekV41Release.known.firstIndex(of: release) ?? 0
        let card = card ?? release.name + String(repeating: " card", count: 60 - 20 * number)
        let payload = Data(repeating: UInt8(7 + number), count: 4096)
        let index: [String: Any] = [
            "source_repo": release.sourceRepository,
            "source_revision": release.sourceRevision,
            "relationship": "byte-preserving repack",
            "units": [["unit": "layers00", "files": 1, "bytes": payload.count] as [String: Any]],
            "total_bytes": payload.count,
            "configuration": [
                "file": "config.json", "bytes": 2, "sha256": String(repeating: "2", count: 64),
                "source_repo": release.sourceRepository,
                "source_revision": release.sourceRevision,
            ] as [String: Any],
            "tokenizer": [
                "file": "tokenizer.json", "bytes": 2,
                "sha256": String(repeating: "1", count: 64),
                "source_repo": release.sourceRepository,
                "source_revision": release.sourceRevision, "license": "LICENSE",
            ] as [String: Any],
        ]
        let indexData = (try? JSONSerialization.data(
            withJSONObject: index, options: [.sortedKeys])) ?? Data()
        return [
            ("index.json", indexData),
            ("README.md", Data(card.utf8)),
            ("layers00/manifest.json", Data("{}".utf8)),
            ("layers00/layers00-a.bin", payload),
        ]
    }

    /// The commit this fixture publishes `release` at.
    private func publication(_ release: DeepSeekV41Release) -> HuggingFaceRepoRef {
        let digit = ["original": "a", "1017": "c", "1214": "d"][release.name] ?? "0"
        return HuggingFaceRepoRef(
            repoID: release.publicationRepository, revision: String(repeating: digit, count: 40))
    }

    /// The folder a download of `release` makes.
    private func folderName(_ release: DeepSeekV41Release) -> String {
        release.publicationRepository.split(separator: "/").last.map(String.init) ?? release.name
    }

    /// Every release's tree at its own publication, and `more`.
    private func trees(and more: [(HuggingFaceRepoRef, [(String, Data)])] = []) throws
        -> PublishedTreesTransport
    {
        try PublishedTreesTransport(
            DeepSeekV41Release.known.map { (publication($0), files($0)) } + more)
    }

    private func verifiedFile(_ path: String, _ data: Data, in folder: String) throws
        -> ArtifactVerifiedFile
    {
        var status = stat()
        guard lstat("\(folder)/\(path)", &status) == 0 else { throw POSIXError(.ENOENT) }
        return ArtifactVerifiedFile(
            path: path, expectedSizeBytes: UInt64(data.count),
            digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
            isPayload: RepoFileClassification.isPayload(path: path),
            filesystem: ArtifactFilesystemIdentity(
                device: UInt64(bitPattern: Int64(status.st_dev)), inode: UInt64(status.st_ino),
                sizeBytes: UInt64(status.st_size),
                modificationSeconds: Int64(status.st_mtimespec.tv_sec),
                modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                statusChangeSeconds: Int64(status.st_ctimespec.tv_sec),
                statusChangeNanoseconds: Int64(status.st_ctimespec.tv_nsec)))
    }

    private func write(_ files: [(String, Data)], as name: String) throws -> String {
        let directory = location.appendingPathComponent(name, isDirectory: true)
        for (path, data) in files {
            let url = directory.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        return directory.standardizedFileURL.path
    }

    private func descriptor(
        _ repository: HuggingFaceRepoRef, _ files: [(String, Data)], displayName: String
    ) throws -> ModelDescriptor {
        let shipped = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let payload = files.filter { RepoFileClassification.isPayload(path: $0.0) }
        let metadata = files.filter { !RepoFileClassification.isPayload(path: $0.0) }
        return ModelDescriptor(
            id: .deepseekV41Flash, displayName: displayName,
            architecture: shipped.architecture, layout: shipped.layout,
            source: .huggingFaceRepo(repository),
            payloadBytes: UInt64(payload.reduce(0) { $0 + $1.1.count }),
            metadataBytes: UInt64(metadata.reduce(0) { $0 + $1.1.count }),
            payloadFileCount: payload.count, metadataFileCount: metadata.count,
            largestFileBytes: UInt64(files.map { $0.1.count }.max() ?? 0),
            minimumBudgetBytes: shipped.minimumBudgetBytes, runner: shipped.runner,
            licenseName: shipped.licenseName,
            licenseAcknowledgementRequired: shipped.licenseAcknowledgementRequired,
            notes: [])
    }

    /// The catalogue an earlier build shipped: it lists `repository`.
    private func catalogue(listing repository: HuggingFaceRepoRef, _ files: [(String, Data)])
        throws -> ModelCatalogSnapshot
    {
        ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [try descriptor(repository, files, displayName: "DeepSeek V4.1 Flash 1214")],
            retained: [])
    }

    /// The catalogue after the move: 1214 listed, and these releases retained
    /// (none is how every build before `RetainedPublications` behaved).
    private func after(retaining releases: [DeepSeekV41Release]) throws -> ModelCatalogSnapshot {
        ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [
                try descriptor(
                    publication(.release1214), files(.release1214),
                    displayName: "DeepSeek V4.1 Flash 1214")
            ],
            retained: try releases.map { release in
                RetainedPublication(
                    descriptor: try descriptor(
                        publication(release), files(release),
                        displayName: release == .original
                            ? "DeepSeek V4.1 Flash" : "DeepSeek V4.1 Flash \(release.name)"),
                    sourceRepository: release.sourceRepository,
                    sourceRevision: release.sourceRevision)
            })
    }

    private func row(_ rootPath: String, in installed: InstalledModels) throws
        -> DiscoveredArtifact
    {
        try XCTUnwrap(
            installed.report.locations.flatMap(\.artifacts).first {
                URL(fileURLWithPath: $0.rootPath).standardizedFileURL.path == rootPath
            }, "no scanned row for \(rootPath)")
    }

    private func rescan(_ installed: InstalledModels) async throws {
        let before = installed.scanCount
        installed.refresh()
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            if !installed.isScanning && installed.scanCount > before { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("the scan did not finish")
    }

    private func verifyFully(_ artifact: DiscoveredArtifact, in installed: InstalledModels)
        async throws
    {
        await installed.verify(artifact, .full)
        try await rescan(installed)
    }

    /// P1-4: A transient error (such as offline network) while applying
    /// `DownloadVerificationProof` preserves the proof in `pendingDownloadEvidence`
    /// so the next `refresh()` retries and records `.fullyVerified`.
    func testPendingDownloadEvidenceSurvivesTransientErrorAndSucceedsOnNextRefresh() async throws {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let verifiedFiles = try files(.release1214).map { try verifiedFile($0.0, $0.1, in: copyPath) }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        var attempts = 0
        var settledPaths: [String] = []
        let installed = InstalledModels(
            storage: storage, catalog: catalog, ledger: ledger,
            downloadEvidenceOperation: { proof, _, _ in
                attempts += 1
                if attempts == 1 {
                    throw URLError(.notConnectedToInternet)
                }
                return ArtifactVerificationRecord(
                    rootPath: proof.rootPath, state: .fullyVerified, checkedAt: proof.checkedAt,
                    detail: "recorded on retry", evidence: nil)
            })
        installed.onDownloadEvidenceSettled = { settledPaths.append($0) }

        installed.recordDownloadVerification(proof)
        for _ in 0..<400 where attempts < 1 || installed.isScanning {
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertEqual(attempts, 1)
        XCTAssertTrue(
            installed.hasPendingDownloadEvidence,
            "transient error must keep proof queued for retry")
        XCTAssertTrue(settledPaths.isEmpty)

        // Next refresh (e.g. returning to foreground online) retries and succeeds.
        try await rescan(installed)
        for _ in 0..<400 where installed.hasPendingDownloadEvidence || installed.isScanning {
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertEqual(attempts, 2)
        XCTAssertFalse(installed.hasPendingDownloadEvidence)
        XCTAssertEqual(settledPaths.count, 1)
        let settledRoot = try XCTUnwrap(settledPaths.first)
        XCTAssertEqual(installed.verificationOutcome[settledRoot], "recorded on retry")
        XCTAssertNil(installed.verificationNotices[settledRoot])
    }

    /// P1-4: `retireFinishedDownloads` keeps a `.finished` job whose artifact is
    /// not yet verified in the ledger, and `restoreDownloads()` replays its
    /// persisted `DownloadVerificationProof` into the ledger and then retires it.
    func testRetireFinishedDownloadsKeepsUnverifiedJobAndReplaysProofOnRelaunch() async throws {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let verifiedFiles = try files(.release1214).map { try verifiedFile($0.0, $0.1, in: copyPath) }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        let realStorage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let bookmark = try realStorage.bookmarkData(
            for: URL(fileURLWithPath: copyPath, isDirectory: true))
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let finished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: location.path,
            parentBookmark: try realStorage.bookmarkData(for: location),
            artifactRootPath: URL(fileURLWithPath: copyPath).resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: proof)

        let store = InMemoryDownloadStateStore()
        try store.save(finished)

        // Unverified finished job is NOT retired prematurely.
        let unretired = AppModel.retireFinishedDownloads(
            try store.all(), in: store, canRetire: { _ in false })
        XCTAssertEqual(unretired.map(\.job), [jobID])
        XCTAssertNotNil(try store.load(jobID))

        // Relaunch replays the persisted proof into the ledger and retires the job.
        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: realStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://proof-replay.invalid")!)
        let installed = InstalledModels(
            storage: realStorage, catalog: catalog, ledger: ledger, treeTransport: transport)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: realStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            if model.installed.preferredArtifact(for: .deepseekV41Flash)?.verification
                == .fullyVerified && (try? store.load(jobID)) == nil
            {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(
            model.installed.preferredArtifact(for: .deepseekV41Flash)?.verification,
            .fullyVerified,
            "persisted DownloadVerificationProof must replay into the ledger on relaunch")
        XCTAssertNil(
            try store.load(jobID),
            "finished download job must retire once its ledger verification is recorded")
        XCTAssertTrue(
            model.downloadJobs.isEmpty,
            "relaunch proof replay must not leave a zombie paused controller in downloadJobs")
        XCTAssertNil(model.downloadPhase(of: .deepseekV41Flash))
        XCTAssertEqual(
            ModelPagePresentation.state(of: .deepseekV41Flash, in: model), .ready)
    }

    /// A1: Relaunch proof replay must never attach a `.paused` DownloadController:
    /// while offline before replay completes, the page surfaces `.needsCheck`
    /// with `downloadPhase == nil` and empty `downloadJobs`, and once online
    /// replay completes it transitions cleanly to `.ready` and retires the job.
    func testRelaunchProofReplayLeavesNoZombiePausedControllerOfflineOrAfterSettling() async throws
    {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let verifiedFiles = try files(.release1214).map {
            try verifiedFile($0.0, $0.1, in: copyPath)
        }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        let realStorage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let bookmark = try realStorage.bookmarkData(
            for: URL(fileURLWithPath: copyPath, isDirectory: true))
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let finished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: location.path,
            parentBookmark: try realStorage.bookmarkData(for: location),
            artifactRootPath: URL(fileURLWithPath: copyPath).resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: proof)

        let store = InMemoryDownloadStateStore()
        try store.save(finished)

        var attempts = 0
        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: realStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://proof-replay-offline.invalid")!)
        let verifier = ArtifactVerifier(
            tree: HuggingFaceTreeClient(transport: transport),
            catalog: catalog, ledger: ledger, checkpoints: nil)
        let installed = InstalledModels(
            storage: realStorage, catalog: catalog, ledger: ledger,
            downloadEvidenceOperation: { proof, index, authority in
                attempts += 1
                if attempts == 1 {
                    throw URLError(.notConnectedToInternet)
                }
                return try await verifier.recordEvidence(
                    fromDownload: proof, index: index, rootedAt: authority)
            },
            treeTransport: transport)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: realStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        let offlineDeadline = Date().addingTimeInterval(10)
        while Date() < offlineDeadline {
            if attempts >= 1, !installed.isScanning,
                installed.preferredArtifact(for: .deepseekV41Flash) != nil
            {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        // Offline before replay completes: no zombie `.paused` controller, page shows `.needsCheck`.
        XCTAssertEqual(attempts, 1)
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertNil(model.downloadPhase(of: .deepseekV41Flash))
        XCTAssertEqual(
            ModelPagePresentation.state(of: .deepseekV41Flash, in: model), .needsCheck)
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertEqual(try store.load(jobID)?.runState, .finished)

        // Back online: refresh retries proof replay, records `.fullyVerified`, retires job.
        try await rescan(installed)
        let onlineDeadline = Date().addingTimeInterval(10)
        while Date() < onlineDeadline {
            if installed.preferredArtifact(for: .deepseekV41Flash)?.verification == .fullyVerified,
                (try? store.load(jobID)) == nil
            {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertEqual(attempts, 2)
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertNil(model.downloadPhase(of: .deepseekV41Flash))
        XCTAssertEqual(
            ModelPagePresentation.state(of: .deepseekV41Flash, in: model), .ready)
        XCTAssertNil(try store.load(jobID))
        XCTAssertNil(model.artifactRegistrationError)
    }

    /// A2(a): A legacy 0.8.7/0.8.8 `.finished` job (`verificationProof == nil`)
    /// with an existing unverified folder retires cleanly on relaunch so the
    /// copy surfaces `.needsCheck` instead of being converted into a stuck `.paused` job.
    func testRestoreRetiresLegacyFinishedJobWithoutProofSoCopyShowsNeedsCheck() async throws {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }

        let realStorage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let _ = try realStorage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "legacy-loc"))
        let bookmark = try realStorage.bookmarkData(
            for: URL(fileURLWithPath: copyPath, isDirectory: true))
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let legacyFinished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: location.path,
            parentBookmark: try realStorage.bookmarkData(for: location),
            artifactRootPath: URL(fileURLWithPath: copyPath).resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: nil)

        let store = InMemoryDownloadStateStore()
        try store.save(legacyFinished)

        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: realStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://legacy-retire.invalid")!)
        let installed = InstalledModels(
            storage: realStorage, catalog: catalog, ledger: ledger, treeTransport: transport)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: realStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        try await rescan(installed)

        XCTAssertNil(try store.load(jobID), "legacy finished job with no proof must retire cleanly")
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertNil(model.downloadPhase(of: .deepseekV41Flash))
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertEqual(
            ModelPagePresentation.state(of: .deepseekV41Flash, in: model), .needsCheck)
    }

    /// A2(b): A 0.8.9 `.finished` job (`verificationProof != nil`) whose folder
    /// was deleted outside the app retires cleanly on relaunch with zero
    /// `downloadRecoveryIssues` and no `downloadServiceError`.
    func testRestoreRetiresFinishedJobWithProofWhenFolderDeletedExternally() async throws {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let verifiedFiles = try files(.release1214).map {
            try verifiedFile($0.0, $0.1, in: copyPath)
        }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        let realStorage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let bookmark = try realStorage.bookmarkData(
            for: URL(fileURLWithPath: copyPath, isDirectory: true))
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let finished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: location.path,
            parentBookmark: try realStorage.bookmarkData(for: location),
            artifactRootPath: URL(fileURLWithPath: copyPath).resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: proof)

        let store = InMemoryDownloadStateStore()
        try store.save(finished)

        // Delete the folder outside the app before relaunch.
        try FileManager.default.removeItem(atPath: copyPath)

        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: realStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://deleted-retire.invalid")!)
        let installed = InstalledModels(
            storage: realStorage, catalog: catalog, ledger: ledger, treeTransport: transport)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: realStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()

        XCTAssertNil(
            try store.load(jobID),
            "finished job whose folder was deleted externally must retire cleanly")
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertNil(model.artifactRegistrationError)
    }

    /// Rework Round 2 (a1): Under App Sandbox, bare `FileManager.default.fileExists`
    /// returns `false` before a security-scoped bookmark is started. Relaunch
    /// restore must NOT retire a finished job with a verification proof before
    /// resolving its security scope, and must replay the proof once scoped access
    /// is open.
    func testRestoreReplaysProofWhenUnscopedPathIsInaccessibleAndOnlyReadableUnderSecurityScope()
        async throws
    {
        let gatedParent = location.appendingPathComponent("sandboxed-drive", isDirectory: true)
        try FileManager.default.createDirectory(at: gatedParent, withIntermediateDirectories: true)
        defer { chmod(gatedParent.path, 0o755) }

        let copyDir = gatedParent.appendingPathComponent(
            "DeepSeek-V4.1-Flash-1214-minirun", isDirectory: true)
        for (path, data) in files(.release1214) {
            let url = copyDir.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        let copyPath = copyDir.standardizedFileURL.path

        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let verifiedFiles = try files(.release1214).map {
            try verifiedFile($0.0, $0.1, in: copyPath)
        }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        let coding = ScopeGatedURLCoding(gatedDirectory: gatedParent)
        let gatedStorage = StorageManager(
            store: SecurityScopedLocationStore(
                coding: coding, persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger(),
            coding: coding,
            ownContainer: nil)
        let bookmark = try gatedStorage.bookmarkData(for: copyDir)
        let parentBookmark = try gatedStorage.bookmarkData(for: gatedParent)
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let finished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: gatedParent.standardizedFileURL.path,
            parentBookmark: parentBookmark,
            artifactRootPath: copyDir.resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: proof)

        let store = InMemoryDownloadStateStore()
        try store.save(finished)

        // Lock down the parent directory so unscoped fileExists returns false,
        // matching macOS/iPadOS App Sandbox outside a security scope.
        XCTAssertEqual(chmod(gatedParent.path, 0o000), 0)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: copyPath),
            "precondition: unscoped fileExists must fail before bookmark scope opens")

        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: gatedStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://scoped-replay.invalid")!)
        let installed = InstalledModels(
            storage: gatedStorage, catalog: catalog, ledger: ledger, treeTransport: transport)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            runtimes: .product,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: gatedStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()
        let deadline = Date().addingTimeInterval(10)
        while Date() < deadline {
            if installed.preferredArtifact(for: .deepseekV41Flash)?.verification == .fullyVerified,
                (try? store.load(jobID)) == nil,
                !installed.isScanning,
                !installed.hasPendingDownloadEvidence
            {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertGreaterThan(coding.startCount, 0)
        XCTAssertEqual(coding.activeCount, 0, "every opened security scope must be released")
        XCTAssertEqual(
            installed.preferredArtifact(for: .deepseekV41Flash)?.verification, .fullyVerified)
        XCTAssertNil(try store.load(jobID))
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertNil(model.downloadPhase(of: .deepseekV41Flash))
        XCTAssertEqual(ModelPagePresentation.state(of: .deepseekV41Flash, in: model), .ready)
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertNil(model.downloadServiceError)
    }

    /// Rework Round 2 (a2): When a finished 0.8.9 job's registered covering
    /// drive is currently unmounted (e.g. external USB SSD unplugged at launch),
    /// relaunch restore must keep the durable job and proof instead of retiring
    /// it or emitting a restore failure.
    func testRestoreKeepsFinishedJobWhenRegisteredCoveringDriveIsUnmounted() async throws {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let verifiedFiles = try files(.release1214).map {
            try verifiedFile($0.0, $0.1, in: copyPath)
        }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        let baseStorage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let locKey = StorageKey(InstalledModels.locationKeyPrefix + "unmounted-usb")
        _ = try baseStorage.remember(location, as: locKey)
        let bookmark = try baseStorage.bookmarkData(
            for: URL(fileURLWithPath: copyPath, isDirectory: true))
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let finished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: location.path,
            parentBookmark: try baseStorage.bookmarkData(for: location),
            artifactRootPath: URL(fileURLWithPath: copyPath).resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: proof)

        let store = InMemoryDownloadStateStore()
        try store.save(finished)

        let unmountedStorage = UnmountedVolumeStorage(base: baseStorage)
        let unmountedReport = DiscoveryReport(
            locations: [
                LocationScan(
                    rootPath: location.path, displayName: "K3NVME", isMounted: false,
                    storageKey: locKey, artifacts: [], unreadable: [:], scannedAt: Date())
            ], scannedAt: Date())
        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: unmountedStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://unmounted-replay.invalid")!)
        let installed = InstalledModels(
            storage: unmountedStorage, catalog: catalog, ledger: ledger,
            initialReport: unmountedReport,
            scanOperation: { _, _, _ in unmountedReport },
            treeTransport: transport)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: unmountedStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()

        let kept = try XCTUnwrap(
            try store.load(jobID),
            "finished job on an unmounted covering drive must be kept until the drive returns")
        XCTAssertEqual(kept.runState, .finished)
        XCTAssertEqual(kept.verificationProof, proof)
        XCTAssertFalse(installed.hasPendingDownloadEvidence)
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertNil(model.artifactRegistrationError)
    }

    /// Rework Round 2 (b): When a finished 0.8.9 job's child model folder was
    /// deleted externally inside an ALREADY-REGISTERED mounted parent folder,
    /// relaunch restore resolves the covering location's `StorageKey`, observes
    /// the child folder missing under that scope, and retires the job cleanly
    /// without queuing `pendingDownloadEvidence` or reporting any error.
    func testRestoreRetiresFinishedJobWhenChildFolderDeletedInsideRegisteredCoveringFolder()
        async throws
    {
        let copyPath = try write(files(.release1214), as: "DeepSeek-V4.1-Flash-1214-minirun")
        let catalog = try after(retaining: [])
        let repo = publication(.release1214)
        let repoFiles = files(.release1214).map { path, data in
            RepoFile(
                path: path, sizeBytes: UInt64(data.count),
                digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        let verifiedFiles = try files(.release1214).map {
            try verifiedFile($0.0, $0.1, in: copyPath)
        }
        let proof = DownloadVerificationProof(
            model: .deepseekV41Flash, repository: repo, rootPath: copyPath,
            files: verifiedFiles, checkedAt: Date())

        let realStorage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        _ = try realStorage.remember(
            location, as: StorageKey(InstalledModels.locationKeyPrefix + "registered-parent"))
        let bookmark = try realStorage.bookmarkData(
            for: URL(fileURLWithPath: copyPath, isDirectory: true))
        var st = stat()
        XCTAssertEqual(stat(copyPath, &st), 0)
        let plan = DownloadPlan(
            model: .deepseekV41Flash, repo: repo, files: repoFiles, index: nil,
            reconciliation: IndexReconciliation.between(files: repoFiles, claim: nil))
        let jobID = DownloadJobID()
        let finished = DownloadJobState(
            job: jobID, plan: plan, destinationPath: copyPath,
            destinationBookmark: bookmark,
            parentPath: location.path,
            parentBookmark: nil,
            artifactRootPath: URL(fileURLWithPath: copyPath).resolvingSymlinksInPath().path,
            artifactRootDevice: UInt64(bitPattern: Int64(st.st_dev)),
            artifactRootInode: UInt64(st.st_ino),
            options: DownloadOptions(),
            fileStates: Dictionary(
                uniqueKeysWithValues: repoFiles.map {
                    ($0.path, FileState.verified(bytes: $0.sizeBytes, at: Date()))
                }),
            runState: .finished, createdAt: Date(), updatedAt: Date(),
            verificationProof: proof)

        let store = InMemoryDownloadStateStore()
        try store.save(finished)

        // Delete the child model folder outside the app while its registered parent stays mounted.
        try FileManager.default.removeItem(atPath: copyPath)

        let transport = try PublishedTreesTransport([(repo, files(.release1214))])
        let manager = DownloadManager(
            transport: transport, storage: realStorage, stateStore: store,
            catalogEndpoint: URL(string: "https://deleted-inside-covering.invalid")!)
        let installed = InstalledModels(
            storage: realStorage, catalog: catalog, ledger: ledger, treeTransport: transport)
        try await rescan(installed)
        let model = AppModel(
            entries: AppCatalogAdapter.entries(from: catalog),
            catalogSnapshot: catalog,
            store: .ephemeral(),
            userDefaults: UserDefaults(suiteName: "minirun.tests.\(UUID().uuidString)")!,
            persistsDefaults: false,
            storage: realStorage,
            verificationLedger: ledger,
            downloadServices: AppDownloadServices(
                manager: manager, stateStore: store, restoresPersistedJobs: true,
                setupError: nil),
            installed: installed,
            seedRecordedRuns: false, startDiscovery: false)

        await model.restoreDownloads()

        XCTAssertNil(
            try store.load(jobID),
            "deleted child inside a registered covering folder must retire cleanly")
        XCTAssertFalse(
            installed.hasPendingDownloadEvidence,
            "proof must not be queued for a child folder deleted inside a registered parent")
        XCTAssertTrue(model.downloadJobs.isEmpty)
        XCTAssertTrue(model.downloadRecoveryIssues.isEmpty)
        XCTAssertNil(model.downloadServiceError)
        XCTAssertNil(model.artifactRegistrationError)
    }
}

/// A `SecurityScopedURLCoding` that enforces real POSIX directory traversal
/// permissions (`0o000` outside an active scope, `0o755` while scoped) so
/// unscoped `fileExists` fails just like App Sandbox while scoped access works.
private final class ScopeGatedURLCoding: SecurityScopedURLCoding, @unchecked Sendable {
    let gatedDirectory: URL
    private let lock = NSLock()
    private(set) var startCount = 0
    private(set) var activeCount = 0

    init(gatedDirectory: URL) {
        self.gatedDirectory = gatedDirectory.standardizedFileURL
    }

    func bookmarkData(for url: URL) throws -> Data {
        Data(url.standardizedFileURL.path.utf8)
    }

    func resolve(_ data: Data) throws -> ResolvedBookmark {
        guard let path = String(data: data, encoding: .utf8), !path.isEmpty else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return ResolvedBookmark(
            url: URL(fileURLWithPath: path, isDirectory: true), isStale: false)
    }

    func startAccessing(_ url: URL) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        startCount += 1
        activeCount += 1
        if activeCount == 1 {
            chmod(gatedDirectory.path, 0o755)
        }
        return true
    }

    func stopAccessing(_ url: URL) {
        lock.lock()
        defer { lock.unlock() }
        activeCount = max(0, activeCount - 1)
        if activeCount == 0 {
            chmod(gatedDirectory.path, 0o000)
        }
    }
}

/// Storage wrapper that preserves remembered bookmarks while reporting the
/// volume unavailable on bookmark/scope resolution, simulating an unplugged drive.
private final class UnmountedVolumeStorage: StorageManaging, @unchecked Sendable {
    private let base: StorageManager

    init(base: StorageManager) { self.base = base }

    func volumes() throws -> [VolumeDescriptor] { try base.volumes() }
    func describe(_ url: URL) -> StorageInfo { base.describe(url) }
    func freeSpace(at url: URL) -> FreeSpace { base.freeSpace(at: url) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        base.canHold(bytes: bytes, at: url, headroomBytes: headroomBytes)
    }
    func scope(for url: URL) throws -> StorageScope {
        throw StorageError.volumeUnavailable(path: url.path)
    }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        try base.remember(url, as: key)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope {
        throw StorageError.volumeUnavailable(
            path: base.bookmark(key)?.recordedPath ?? key.rawValue)
    }
    func bookmark(_ key: StorageKey) -> StorageBookmark? { base.bookmark(key) }
    func forget(_ key: StorageKey) { base.forget(key) }
    func knownLocations() -> [StorageKey] { base.knownLocations() }
    func bookmarkData(for url: URL) throws -> Data { try base.bookmarkData(for: url) }
    func resolveBookmarkData(_ data: Data) throws -> ResolvedStorageBookmark {
        throw StorageError.volumeUnavailable(path: "unmounted")
    }
}

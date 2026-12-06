import Foundation
import MinirunKit
import XCTest
import iOSBench

@testable import MinirunApp

/// What an iPhone does with Qwen4's publication before any model runs: the
/// App's `DownloadManager` writing a subset of the live tree into a folder of
/// the App's own container (Files shows it as "On My iPhone, Minirun"), a
/// pause and a resume through the job's saved bookmark, as leaving the
/// foreground and coming back does, the closing verification, and the grant
/// the App takes to register the finished copy.
///
/// The iOS Simulator runs no model (MLX has no Metal device there) and holds
/// no 34 GB; this is the part of the phone's path it can run. Live: it reads
/// the public repository's tree and fetches about 50 MB from the Hub, so it
/// runs only with `MINIRUN_LIVE_HF=1`, like `PublishedModelResolutionTests`.
@MainActor
final class Qwen4PhoneDownloadTests: XCTestCase {

    /// The publication's root files, its configuration, the tokenizer and one
    /// layer's dense weights: 56 MB.
    static let subset: Set<String> = [
        "LICENSE", "README.md", ".gitattributes", "config.json", "generation_config.json",
        "tiktoken.model", "layer03/layer03-deterministic.bin",
    ]

    func testASubsetOfThePublicationLandsInTheAppsOwnFolderAcrossAPause() async throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["MINIRUN_LIVE_HF"] == "1",
            "set MINIRUN_LIVE_HF=1 to download part of Qwen4's publication from the Hub")
        let binding = Qwen4Binding(transport: URLSessionTransport())
        let bound = try await binding.bindPublication()
        let descriptor = try XCTUnwrap(bound)

        let fileManager = FileManager.default
        let documents = try fileManager.url(
            for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let picked = documents.appendingPathComponent(
            "Qwen4PhoneDownloadTests-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: picked, withIntermediateDirectories: true)
        let jobs = fileManager.temporaryDirectory.appendingPathComponent(
            "Qwen4PhoneDownloadJobs-\(UUID().uuidString)", isDirectory: true)
        try fileManager.createDirectory(at: jobs, withIntermediateDirectories: true)
        defer {
            try? fileManager.removeItem(at: picked)
            try? fileManager.removeItem(at: jobs)
        }

        // The App's storage over the system's own security-scoped bookmarks.
        let storage = StorageManager(
            store: SecurityScopedLocationStore(persistence: InMemoryBookmarkPersistence()),
            bookmarkLedger: InMemoryBookmarkLedger())
        let manager = DownloadManager(
            storage: storage, stateStore: FileDownloadStateStore(directory: jobs))
        let full = try await manager.plan(for: descriptor)
        XCTAssertEqual(full.files.count, 175)
        let files = full.files.filter { Self.subset.contains($0.path) }
        XCTAssertEqual(files.count, Self.subset.count)
        let plan = DownloadPlan(
            model: full.model, repo: full.repo, files: files, index: nil,
            reconciliation: IndexReconciliation.between(files: files, claim: nil))

        // As the destination sheet and the controller do: the picked folder's
        // grant, and the repository's folder created inside it.
        let layout = try XCTUnwrap(ArtifactFolderPolicy.resolve(picked: picked, plan: plan))
        XCTAssertEqual(layout.state, .absent)
        try fileManager.createDirectory(at: layout.directory, withIntermediateDirectories: true)
        let destination = try DownloadDestinationAuthorization.authorize(
            layout.directory, storage: storage)
        let job = try await manager.start(
            plan, into: DownloadDestination(directory: destination.directory, scope: destination.scope),
            options: DownloadOptions())

        // Leaving the foreground pauses the transfer; coming back resumes it
        // through the bookmark the job saved, with no picker in between.
        try await manager.pause(job)
        var last = await Self.terminal(of: manager.events(for: job))
        if case .paused = last {
            try await manager.resume(job, scope: nil)
            last = await Self.terminal(of: manager.events(for: job))
        } else {
            print("[qwen4-phone] the transfer ended before the pause took effect")
        }
        if case .failed(let error, _) = last { XCTFail("the transfer failed: \(error)") }
        guard case .finished(let summary) = last else {
            return XCTFail("the transfer did not finish: \(last.map { "\($0)" } ?? "no event")")
        }
        XCTAssertTrue(summary.verification.isComplete)
        XCTAssertEqual(summary.filesVerified.count, files.count)
        for file in files {
            let url = layout.directory.appendingPathComponent(file.path)
            let size = try XCTUnwrap(
                try fileManager.attributesOfItem(atPath: url.path)[.size] as? NSNumber)
            XCTAssertEqual(size.uint64Value, file.sizeBytes, file.path)
            // Readable while the phone is locked after its first unlock: the
            // reply that continues in the background reads these files.
            let protection = try url.resourceValues(forKeys: [.fileProtectionKey]).fileProtection
            XCTAssertTrue(
                protection == nil || protection == .completeUntilFirstUserAuthentication
                    || protection == URLFileProtection.none,
                "\(file.path) is protected \(protection.map { "\($0.rawValue)" } ?? "")")
        }

        // The grant the App takes to register the finished copy, from the
        // job's own saved bookmark.
        let saved = try XCTUnwrap(try FileDownloadStateStore(directory: jobs).load(job))
        let bookmark = try XCTUnwrap(saved.destinationBookmark)
        let resolved = try storage.resolveBookmarkData(bookmark)
        defer { resolved.scope.release() }
        XCTAssertEqual(
            resolved.scope.url.resolvingSymlinksInPath().standardizedFileURL.path,
            layout.directory.resolvingSymlinksInPath().standardizedFileURL.path)
        print(
            "[qwen4-phone] own-container bookmark scoped=\(resolved.scope.isScoped), "
                + "\(summary.bytesWritten) B in \(summary.wallSeconds) s")
    }

    /// The event a stream ends with: paused, finished, failed or cancelled.
    static func terminal(of stream: AsyncStream<DownloadEvent>) async -> DownloadEvent? {
        var last: DownloadEvent?
        for await event in stream {
            switch event {
            case .paused, .finished, .failed, .cancelled: return event
            default: last = event
            }
        }
        return last
    }
}

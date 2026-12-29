import Foundation
import MinirunKit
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
                displayName: "Qwen4-35B-A3B-oQ4e-mtp", repository: pinned.repository),
        ]
        for other in others {
            do {
                _ = try await model.resolvePublishedModel(other)
                XCTFail("\(other.id.rawValue) at \(other.repository.revision) was resolved")
            } catch {}
        }
        XCTAssertNil(model.entry(.discoveredHuggingFaceRepository(pinned.repository.repoID)))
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
        XCTAssertEqual(entry.descriptor.displayName, "Qwen4 35B-A3B (4-bit)")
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

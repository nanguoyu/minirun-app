import Foundation
import XCTest

@testable import MinirunKit

/// Which publication a container on disk answers to once the listing has moved
/// past its release (DeepSeek V4.1: the original to 1017). The app-level story,
/// a verified original copy that keeps its evidence, chats and verifies, is
/// `DeepSeekV41ReleaseHandoverTests` in the app's suite.
final class RetainedPublicationTests: XCTestCase {
    private let original = RetainedPublications.deepseekV41FlashOriginal

    /// The original is retained exactly as 0.5 and 0.6 listed it.
    func testTheOriginalIsRetainedAtThePublicationTheEarlierBuildsPinned() throws {
        XCTAssertEqual(RetainedPublications.all, [original])
        XCTAssertEqual(original.model, .deepseekV41Flash)
        XCTAssertEqual(original.repositoryID, "nanguoyu/DeepSeek-V4.1-Flash-minirun")
        XCTAssertEqual(original.pinnedRevision, "fbf8d74eae864a622d2773d62085b4a0bc99344e")
        XCTAssertEqual(original.sourceRepository, "deepseek-ai/DeepSeek-V4.1-Flash")
        XCTAssertEqual(original.sourceRevision, "df42c109f1defefcbfcedbe7d905718a12266e40")
        XCTAssertEqual(original.descriptor.displayName, "DeepSeek V4.1 Flash (original release)")
        let listed = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        XCTAssertFalse(original.isRepository(try XCTUnwrap(listed.source.repo).repoID))
        XCTAssertTrue(RetainedPublications.isRetained(repositoryID: "NANGUOYU/deepseek-v4.1-flash-minirun"))
        XCTAssertFalse(
            RetainedPublications.isRetained(
                repositoryID: PreparedCatalogEntries.deepseekV41Flash1017Repository))
    }

    func testAContainerAnswersToThePublicationOfTheReleaseItStates() throws {
        let catalog = ModelCatalog.bundled
        let listed = try XCTUnwrap(catalog.descriptor(.deepseekV41Flash))

        let originalCopy = index(source: original.sourceRepository, revision: original.sourceRevision)
        XCTAssertEqual(catalog.publication(for: .deepseekV41Flash, index: originalCopy), original.descriptor)
        XCTAssertEqual(catalog.retainedPublication(for: .deepseekV41Flash, index: originalCopy), original)

        for listedCopy in [
            index(
                source: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                revision: "08c8657f02291e11b6f6b63e0e16014f8e748518"),
            // The original's repository at another commit is not the release.
            index(source: original.sourceRepository, revision: String(repeating: "e", count: 40)),
            .unreadable,
        ] {
            XCTAssertEqual(catalog.publication(for: .deepseekV41Flash, index: listedCopy), listed)
            XCTAssertNil(catalog.retainedPublication(for: .deepseekV41Flash, index: listedCopy))
        }
        // Only for its own model.
        XCTAssertEqual(catalog.publication(for: .kimiK3, index: originalCopy), catalog.descriptor(.kimiK3))
    }

    /// A catalogue cached by an earlier build still lists the original's
    /// repository: that listing is the one an original copy answers to.
    func testAListingThatStillNamesTheOriginalRepositoryIsTheListedOne() throws {
        let cached = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .cached,
            models: [original.descriptor(recordedBy: nil)])
        let copy = index(source: original.sourceRepository, revision: original.sourceRevision)
        XCTAssertNil(cached.retainedPublication(for: .deepseekV41Flash, index: copy))
        XCTAssertEqual(
            cached.publication(for: .deepseekV41Flash, index: copy), cached.descriptor(.deepseekV41Flash))
    }

    /// A retained publication keeps an earlier container of a listed model
    /// working; it does not list a model.
    func testARetainedPublicationListsNothing() {
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .live, models: [])
        let copy = index(source: original.sourceRepository, revision: original.sourceRevision)
        XCTAssertNil(empty.publication(for: .deepseekV41Flash, index: copy))
        XCTAssertNil(empty.retainedPublication(for: .deepseekV41Flash, index: copy))
    }

    /// A later commit's tree is this release only when its payload is the
    /// pinned commit's, file for file and byte for byte in total.
    func testALaterCommitsDescriptorComesFromItsOwnTreeAndKeepsThePayload() throws {
        let pinned = HuggingFaceRepoRef(
            repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun", revision: String(repeating: "a", count: 40))
        let base = [
            file("index.json", 10), file("README.md", 100), file("layers00/manifest.json", 2),
            file("layers00/a.bin", 4096),
        ]
        let fixture = RetainedPublication(
            descriptor: HuggingFaceCatalogSource.descriptor(
                id: .deepseekV41Flash, layout: .v41FlashUnitBundle,
                architecture: .deepseekV41FlashMoE, repo: pinned, files: base,
                carryingOver: original.descriptor),
            sourceRepository: original.sourceRepository, sourceRevision: original.sourceRevision)
        let later = HuggingFaceRepoRef(repoID: pinned.repoID, revision: String(repeating: "b", count: 40))
        let laterCard = [
            file("index.json", 10), file("README.md", 180), file("layers00/manifest.json", 2),
            file("layers00/a.bin", 4096),
        ]
        let derived = try XCTUnwrap(fixture.descriptor(from: laterCard, at: later))
        XCTAssertEqual(derived.source.repo, later)
        XCTAssertEqual(derived.metadataBytes, 192)
        XCTAssertEqual(derived.displayName, fixture.descriptor.displayName)

        // Another payload, another repository, or a branch: not this release.
        XCTAssertNil(
            fixture.descriptor(
                from: [file("index.json", 10), file("layers00/a.bin", 4097)], at: later))
        XCTAssertNil(
            fixture.descriptor(
                from: laterCard,
                at: HuggingFaceRepoRef(
                    repoID: PreparedCatalogEntries.deepseekV41Flash1017Repository,
                    revision: later.revision)))
        XCTAssertNil(
            fixture.descriptor(
                from: laterCard, at: HuggingFaceRepoRef(repoID: pinned.repoID, revision: "main")))
        // With no record, the pinned commit.
        XCTAssertEqual(fixture.descriptor(recordedBy: nil), fixture.descriptor)
    }

    /// The table is the build's, never the fetched document's.
    func testASnapshotEncodesWithoutTheTableAndDecodesWithTheBuilds() throws {
        let snapshot = ModelCatalogSnapshot(
            generatedAt: Date(timeIntervalSince1970: 0), origin: .live,
            models: ModelCatalog.bundled.models, retained: [])
        let data = try MinirunKitJSON.encoder().encode(snapshot)
        let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(Set(object.keys), ["schemaVersion", "generatedAt", "origin", "models"])
        let decoded = try MinirunKitJSON.decoder().decode(ModelCatalogSnapshot.self, from: data)
        XCTAssertEqual(decoded.retained, RetainedPublications.all)
        XCTAssertEqual(decoded.models, snapshot.models)
        XCTAssertEqual(snapshot.labelled(.cached).retained, [])
    }

    /// A 1017 transfer must not adopt an original container's folder, nor the
    /// other way round; each still adopts its own.
    func testAFolderOfOneReleaseIsNotTheOtherPublicationsDestination() throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "retained-folder-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        func folder(_ name: String, source: String, revision: String) throws -> URL {
            let directory = scratch.appendingPathComponent(name, isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try JSONSerialization.data(
                withJSONObject: [
                    "source_repo": source, "source_revision": revision,
                    "units": [["unit": "layers00", "files": 1, "bytes": 1] as [String: Any]],
                    "total_bytes": 1,
                ] as [String: Any]
            ).write(to: directory.appendingPathComponent("index.json"))
            return directory
        }
        let originalFolder = try folder(
            "original", source: original.sourceRepository, revision: original.sourceRevision)
        let folder1017 = try folder(
            "1017", source: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision: "08c8657f02291e11b6f6b63e0e16014f8e748518")
        let plan1017 = HuggingFaceRepoRef(
            repoID: PreparedCatalogEntries.deepseekV41Flash1017Repository,
            revision: String(repeating: "c", count: 40))
        let planOriginal = HuggingFaceRepoRef(
            repoID: original.repositoryID, revision: original.pinnedRevision)

        XCTAssertEqual(
            ArtifactFolderPolicy.indexVerdict(
                in: originalFolder, repository: plan1017, model: .deepseekV41Flash),
            .names(original.sourceRepository))
        XCTAssertEqual(
            ArtifactFolderPolicy.indexVerdict(
                in: folder1017, repository: planOriginal, model: .deepseekV41Flash),
            .names("deepseek-ai/DeepSeek-V4.1-Flash-1017"))
        XCTAssertEqual(
            ArtifactFolderPolicy.indexVerdict(
                in: folder1017, repository: plan1017, model: .deepseekV41Flash),
            .matches)
        XCTAssertEqual(
            ArtifactFolderPolicy.indexVerdict(
                in: originalFolder, repository: planOriginal, model: .deepseekV41Flash),
            .matches)
    }

    private func index(source: String, revision: String) -> ArtifactIndexIdentity {
        ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: source, revision: revision)],
            format: nil, relationship: "byte-preserving repack", declaredFileCount: 557,
            declaredBytes: 517_260_264_264, topLevelKeys: [])
    }

    private func file(_ path: String, _ size: UInt64) -> RepoFile {
        RepoFile(
            path: path, sizeBytes: size, digest: .sha256(hex: String(repeating: "0", count: 64)),
            isPayload: RepoFileClassification.isPayload(path: path))
    }
}

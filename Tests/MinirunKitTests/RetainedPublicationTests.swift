import Foundation
import XCTest

@testable import MinirunKit

/// Which publication a container on disk answers to once the listing has moved
/// past its release (DeepSeek V4.1: the original to 1017 to 1214). The app-level story,
/// a verified earlier copy that keeps its evidence, chats and verifies, is
/// `DeepSeekV41ReleaseHandoverTests` in the app's suite.
final class RetainedPublicationTests: XCTestCase {
    private let original = RetainedPublications.deepseekV41FlashOriginal
    private let release1017 = RetainedPublications.deepseekV41Flash1017

    /// The original is retained exactly as 0.5 and 0.6 listed it.
    func testTheOriginalIsRetainedAtThePublicationTheEarlierBuildsPinned() throws {
        XCTAssertEqual(RetainedPublications.all, [original, release1017])
        XCTAssertEqual(original.model, .deepseekV41Flash)
        XCTAssertEqual(original.repositoryID, "nanguoyu/DeepSeek-V4.1-Flash-minirun")
        XCTAssertEqual(original.pinnedRevision, "fbf8d74eae864a622d2773d62085b4a0bc99344e")
        XCTAssertEqual(original.sourceRepository, "deepseek-ai/DeepSeek-V4.1-Flash")
        XCTAssertEqual(original.sourceRevision, "df42c109f1defefcbfcedbe7d905718a12266e40")
        XCTAssertEqual(original.descriptor.displayName, "DeepSeek V4.1 Flash")
        XCTAssertEqual(original.descriptor.precisionTag, "4-bit")
        let listed = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        XCTAssertFalse(original.isRepository(try XCTUnwrap(listed.source.repo).repoID))
        XCTAssertTrue(RetainedPublications.isRetained(repositoryID: "NANGUOYU/deepseek-v4.1-flash-minirun"))
        XCTAssertFalse(
            RetainedPublications.isRetained(
                repositoryID: PreparedCatalogEntries.deepseekV41Flash1214Repository))
    }

    /// 1017 is retained exactly as the builds before 1214 listed it.
    func test1017IsRetainedAtThePublicationTheEarlierBuildsPinned() throws {
        XCTAssertEqual(release1017.model, .deepseekV41Flash)
        XCTAssertEqual(release1017.repositoryID, "nanguoyu/DeepSeek-V4.1-Flash-1017-minirun")
        XCTAssertEqual(release1017.pinnedRevision, "f05a3185ea1372c37328a61c060a486f942677b9")
        XCTAssertEqual(release1017.sourceRepository, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        XCTAssertEqual(release1017.sourceRevision, "08c8657f02291e11b6f6b63e0e16014f8e748518")
        XCTAssertEqual(release1017.descriptor.displayName, "DeepSeek V4.1 Flash 1017")
        XCTAssertEqual(release1017.descriptor.precisionTag, "4-bit")
        XCTAssertEqual(release1017.descriptor.payloadFileCount, 557)
        XCTAssertEqual(release1017.descriptor.payloadBytes, 517_260_264_264)
        XCTAssertEqual(release1017.descriptor.metadataFileCount, 67)
        XCTAssertEqual(release1017.descriptor.metadataBytes, 7_066_074)
        let listed = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        XCTAssertFalse(release1017.isRepository(try XCTUnwrap(listed.source.repo).repoID))
        XCTAssertTrue(
            RetainedPublications.isRetained(
                repositoryID: "NANGUOYU/deepseek-v4.1-flash-1017-minirun"))
    }

    func testAContainerAnswersToThePublicationOfTheReleaseItStates() throws {
        let catalog = ModelCatalog.bundled
        let listed = try XCTUnwrap(catalog.descriptor(.deepseekV41Flash))

        let originalCopy = index(source: original.sourceRepository, revision: original.sourceRevision)
        for retained in [original, release1017] {
            let copy = index(source: retained.sourceRepository, revision: retained.sourceRevision)
            XCTAssertEqual(
                catalog.publication(for: .deepseekV41Flash, index: copy), retained.descriptor)
            XCTAssertEqual(
                catalog.retainedPublication(for: .deepseekV41Flash, index: copy), retained)
        }

        for listedCopy in [
            index(
                source: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                revision: "1589ebaad349c28fa53ee02584ff0b48c1728522"),
            // A retained repository at another commit is not the release, and
            // neither is one release's repository at another's commit.
            index(source: original.sourceRepository, revision: String(repeating: "e", count: 40)),
            index(source: release1017.sourceRepository, revision: original.sourceRevision),
            .unreadable,
        ] {
            XCTAssertEqual(catalog.publication(for: .deepseekV41Flash, index: listedCopy), listed)
            XCTAssertNil(catalog.retainedPublication(for: .deepseekV41Flash, index: listedCopy))
        }
        // Only for its own model.
        XCTAssertEqual(catalog.publication(for: .kimiK3, index: originalCopy), catalog.descriptor(.kimiK3))
    }

    /// A catalogue cached by an earlier build still lists a retained
    /// repository: that listing is the one a copy of that release answers to.
    func testAListingThatStillNamesARetainedRepositoryIsTheListedOne() throws {
        for retained in [original, release1017] {
            let cached = ModelCatalogSnapshot(
                generatedAt: Date(), origin: .cached,
                models: [retained.descriptor(recordedBy: nil)])
            let copy = index(source: retained.sourceRepository, revision: retained.sourceRevision)
            XCTAssertNil(cached.retainedPublication(for: .deepseekV41Flash, index: copy))
            XCTAssertEqual(
                cached.publication(for: .deepseekV41Flash, index: copy),
                cached.descriptor(.deepseekV41Flash))
        }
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
                    repoID: release1017.repositoryID, revision: later.revision)))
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
        XCTAssertEqual(decoded.retained, RetainedPublications.defaultRetained)
        XCTAssertEqual(decoded.models, snapshot.models)
        XCTAssertEqual(snapshot.labelled(.cached).retained, [])
    }

    func testDeepSeekV4FlashEarlierCommitRetainsPreTokenizerCopyOnly() throws {
        let earlier = RetainedPublications.deepseekV4FlashEarlier
        XCTAssertTrue(earlier.isEarlierCommitOfListing)
        XCTAssertTrue(earlier.lacksChatMetadata)
        XCTAssertFalse(RetainedPublications.all.contains(earlier))
        XCTAssertFalse(
            RetainedPublications.isRetained(
                repositoryID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun"))

        let catalog = ModelCatalog.bundled
        let listed = try XCTUnwrap(catalog.descriptor(.deepseekV4Flash))
        XCTAssertEqual(listed.source.repo?.revision, "44467e2442de88338cc2491204573902084ef4f3")

        let index37bfd = ArtifactIndexIdentity.parse(try RecordedFixtures.indexJSON(RecordedFixtures.deepseekV4Flash))
        XCTAssertEqual(
            catalog.retainedPublication(for: .deepseekV4Flash, index: index37bfd), earlier)
        XCTAssertEqual(
            catalog.publication(for: .deepseekV4Flash, index: index37bfd), earlier.descriptor)

        let index4446Data = try JSONSerialization.data(
            withJSONObject: [
                "source_repo": earlier.sourceRepository,
                "source_revision": earlier.sourceRevision,
                "relationship": "byte-preserving repack",
                "units": [["unit": "global00", "files": 577, "bytes": 166_893_192_184]],
                "total_bytes": 166_893_192_184,
                "configuration": [
                    "file": "config.json", "bytes": 1_888,
                    "sha256": String(repeating: "a", count: 64),
                    "source_repo": earlier.sourceRepository,
                    "source_revision": earlier.sourceRevision,
                ],
                "tokenizer": [
                    "file": "tokenizer.json", "bytes": 6_367_146,
                    "sha256": String(repeating: "b", count: 64),
                    "source_repo": earlier.sourceRepository,
                    "source_revision": earlier.sourceRevision,
                    "license": "LICENSE",
                ],
            ] as [String: Any])
        let index4446 = ArtifactIndexIdentity.parse(index4446Data)
        XCTAssertNotNil(index4446.configuration)
        XCTAssertNotNil(index4446.tokenizer)
        XCTAssertNil(catalog.retainedPublication(for: .deepseekV4Flash, index: index4446))
        XCTAssertEqual(catalog.publication(for: .deepseekV4Flash, index: index4446), listed)

        // When a cached snapshot still lists 37bfd0311d68 itself, the copy
        // answers to that listing rather than a retained earlier commit.
        let cached087 = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .cached, models: [earlier.descriptor])
        XCTAssertNil(cached087.retainedPublication(for: .deepseekV4Flash, index: index37bfd))
    }

    /// A transfer of one release must not adopt a folder that holds another;
    /// each still adopts its own.
    func testAFolderOfOneReleaseIsNotAnotherPublicationsDestination() throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "retained-folder-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let releases = [
            (original.sourceRepository, original.sourceRevision, original.repositoryID),
            (release1017.sourceRepository, release1017.sourceRevision, release1017.repositoryID),
            (
                "deepseek-ai/DeepSeek-V4.1-Flash-1214", "1589ebaad349c28fa53ee02584ff0b48c1728522",
                PreparedCatalogEntries.deepseekV41Flash1214Repository
            ),
        ]
        for (number, held) in releases.enumerated() {
            let folder = scratch.appendingPathComponent("\(number)", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try JSONSerialization.data(
                withJSONObject: [
                    "source_repo": held.0, "source_revision": held.1,
                    "units": [["unit": "layers00", "files": 1, "bytes": 1] as [String: Any]],
                    "total_bytes": 1,
                ] as [String: Any]
            ).write(to: folder.appendingPathComponent("index.json"))
            for planned in releases {
                let plan = HuggingFaceRepoRef(
                    repoID: planned.2, revision: String(repeating: "c", count: 40))
                XCTAssertEqual(
                    ArtifactFolderPolicy.indexVerdict(
                        in: folder, repository: plan, model: .deepseekV41Flash),
                    planned.2 == held.2 ? .matches : .names(held.0),
                    "\(planned.2) into a folder of \(held.0)")
            }
        }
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

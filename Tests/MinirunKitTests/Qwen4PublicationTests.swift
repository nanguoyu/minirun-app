import Foundation
import XCTest

@testable import MinirunKit

/// Qwen4-35B-A3B's catalogue entry, built only over its publication's tree
/// at the pinned commit.
final class Qwen4PublicationTests: XCTestCase {
    private var location: URL!
    private var container: URL!

    override func setUpWithError() throws {
        location = FileManager.default.temporaryDirectory.appendingPathComponent(
            "qwen4-publication-\(UUID().uuidString)", isDirectory: true)
        container = location.appendingPathComponent("Qwen4-container", isDirectory: true)
        try writeContainer()
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: location)
    }

    // MARK: The publication

    /// **Fails a release build while the catalogue pins the candidate.** A
    /// release ships only the promoted `main` commit
    /// (`Qwen4Publication.promotedRevision`).
    func testAReleaseShipsOnlyThePromotedMainCommit() {
        #if DEBUG
            XCTAssertEqual(
                Qwen4Publication.revision,
                Qwen4Publication.promotedRevision ?? Qwen4Publication.candidateRevision)
        #else
            XCTAssertTrue(
                Qwen4Publication.pinsPromotedMain,
                "the Qwen4 catalogue entry pins the candidate commit "
                    + "\(Qwen4Publication.candidateRevision); fill promotedRevision with the "
                    + "promoted main commit before a release")
        #endif
    }

    /// The bundled catalogue is what a release offers without any setting:
    /// Qwen4 may join it only at the promoted commit.
    func testQwen4IsInTheShippedCatalogueOnlyAtThePromotedCommit() {
        guard let shipped = ModelCatalog.bundled.descriptor(.qwen4_35BA3B) else { return }
        XCTAssertTrue(Qwen4Publication.pinsPromotedMain)
        XCTAssertEqual(shipped.source.repo?.revision, Qwen4Publication.promotedRevision)
    }

    /// The publication moved to container v2 (`EXPB` co-located expert bundles)
    /// on 2026-12-11; both earlier v1 commits (`c129955a` at `b2ba2a33` with
    /// `format_version: 1`, and `a50c7c30` at `1818a053`) stay earlier
    /// releases, recognised by the source and container format version their
    /// manifests state and run at their own commits.
    func testThePinIsTheThirdPublicationAndTheEarlierV1ReleasesAreRetained() throws {
        XCTAssertEqual(Qwen4Publication.promotedRevision, "6426c575ca44ebeb1aa7817eb5a8039575a81d88")
        XCTAssertEqual(Qwen4Publication.candidateRevision, "cbd622da8b04273f18705e51fa79b68bf1cdd6a1")
        XCTAssertEqual(Qwen4Publication.sourceRevision, "b2ba2a33a33b9885ec2795ad418bcf54735499d1")
        XCTAssertEqual(Qwen4Publication.containerFormatVersion, 2)
        let v1Second = HuggingFaceRepoRef(
            repoID: Qwen4Publication.repository,
            revision: "c129955a689b02c36e86663124b3d3b7b6d97ffd")
        let v1First = HuggingFaceRepoRef(
            repoID: Qwen4Publication.repository,
            revision: "a50c7c30f3ed592dcc189531705125e75ce455b7")
        XCTAssertFalse(Qwen4Publication.isPinnedPublication(v1Second))
        XCTAssertFalse(Qwen4Publication.isPinnedPublication(v1First))
        XCTAssertTrue(Qwen4Publication.isRunnablePublication(v1Second))
        XCTAssertTrue(Qwen4Publication.isRunnablePublication(v1First))
        XCTAssertTrue(Qwen4Publication.isRunnablePublication(try XCTUnwrap(Qwen4Publication.published)))
        XCTAssertFalse(
            Qwen4Publication.isRunnablePublication(
                HuggingFaceRepoRef(
                    repoID: Qwen4Publication.repository,
                    revision: Qwen4Publication.candidateRevision)))

        let secondRelease = try XCTUnwrap(Qwen4Publication.earlierRelease(v1Second))
        XCTAssertEqual(secondRelease.sourceRevision, Qwen4Publication.sourceRevision)
        XCTAssertEqual(secondRelease.containerFormatVersion, 1)
        XCTAssertEqual(secondRelease.payloadFileCount + secondRelease.metadataFileCount, 175)
        XCTAssertEqual(secondRelease.payloadBytes + secondRelease.metadataBytes, 34_390_043_669)

        let firstRelease = try XCTUnwrap(Qwen4Publication.earlierRelease(v1First))
        XCTAssertEqual(firstRelease.sourceRevision, "1818a053e7a73515b84be7661dd628c4db7e375f")
        XCTAssertEqual(firstRelease.payloadFileCount + firstRelease.metadataFileCount, 175)
        XCTAssertEqual(firstRelease.payloadBytes + firstRelease.metadataBytes, 34_390_043_665)

        XCTAssertEqual(Qwen4Publication.retained.count, 2)
        XCTAssertTrue(Qwen4Publication.retained.allSatisfy(\.isEarlierCommitOfListing))
        XCTAssertEqual(Qwen4Publication.retained.map(\.pinnedRevision), [v1Second.revision, v1First.revision])

        func index(_ revision: String, formatVersion: Int?) -> ArtifactIndexIdentity {
            ArtifactIndexIdentity(
                shape: .singleSourceUnits,
                repositories: [
                    ArtifactSourceRepo(repoID: Qwen4Publication.sourceRepository, revision: revision)
                ],
                format: "qwen4_moe_container", relationship: "byte-preserving repack",
                declaredFileCount: 85, declaredBytes: 34_381_373_440, topLevelKeys: [],
                containerFormatVersion: formatVersion)
        }
        let listed = PreparedCatalogEntries.qwen4Template
        let listing = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live,
            models: [
                ModelDescriptor(
                    id: listed.id, displayName: listed.displayName,
                    architecture: listed.architecture, layout: listed.layout,
                    source: .huggingFaceRepo(try XCTUnwrap(Qwen4Publication.published)),
                    payloadBytes: 1, metadataBytes: 1, payloadFileCount: 1, metadataFileCount: 1,
                    largestFileBytes: 1, minimumBudgetBytes: nil, runner: listed.runner,
                    licenseName: listed.licenseName,
                    licenseAcknowledgementRequired: listed.licenseAcknowledgementRequired,
                    notes: [])
            ],
            retained: RetainedPublications.all + Qwen4Publication.retained)
        XCTAssertEqual(
            listing.publication(
                for: .qwen4_35BA3B, index: index(firstRelease.sourceRevision, formatVersion: 1))?
                .source.repo, v1First)
        XCTAssertEqual(
            listing.publication(
                for: .qwen4_35BA3B, index: index(secondRelease.sourceRevision, formatVersion: 1))?
                .source.repo, v1Second)
        XCTAssertEqual(
            listing.publication(
                for: .qwen4_35BA3B, index: index(Qwen4Publication.sourceRevision, formatVersion: 2))?
                .source.repo, Qwen4Publication.published)
    }

    func testThePublicationIsTheOwnedRepositoryAtAnImmutableCommit() throws {
        let published = try XCTUnwrap(Qwen4Publication.published)
        XCTAssertEqual(published.repoID, "nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun")
        XCTAssertTrue(published.isPinnedCommit)
        XCTAssertEqual(published.revision, Qwen4Publication.revision)
        XCTAssertTrue(Qwen4Publication.isQwen4Repository(published.repoID))
        let commit = String(repeating: "a", count: 40)
        XCTAssertNil(Qwen4Publication.published(repository: "", revision: ""))
        XCTAssertNil(
            Qwen4Publication.published(repository: Qwen4Publication.repository, revision: "main"))
        XCTAssertNil(
            Qwen4Publication.published(repository: "someone/Qwen4-35B-A3B-minirun", revision: commit))
    }

    // MARK: The container's own identity

    /// The container has no `index.json`: its manifest states the source,
    /// the data files and the configuration and tokenizer, and the scan reads
    /// it.
    func testTheManifestStatesTheContainersIdentity() throws {
        let identity = try XCTUnwrap(
            ArtifactIndexIdentity.containerManifest(
                try Data(contentsOf: container.appendingPathComponent("manifest.json"))))
        XCTAssertEqual(identity.shape, .singleSourceUnits)
        XCTAssertEqual(
            identity.repositories,
            [ArtifactSourceRepo(
                repoID: Qwen4Publication.sourceRepository,
                revision: Qwen4Publication.sourceRevision)])
        XCTAssertEqual(identity.format, "qwen4_moe_container")
        XCTAssertEqual(identity.containerFormatVersion, 1)
        XCTAssertEqual(identity.relationship, "byte-preserving repack")
        XCTAssertEqual(identity.declaredFileCount, 4)
        XCTAssertEqual(identity.declaredBytes, 160)
        XCTAssertEqual(identity.configuration?.file, "config.json")
        XCTAssertEqual(identity.tokenizer?.file, "tiktoken.model")
        XCTAssertEqual(identity.tokenizer?.license, "LICENSE")
        XCTAssertEqual(identity.tokenizer?.sourceRepo, Qwen4Publication.sourceRepository)
        // Another document is not a container's.
        XCTAssertNil(ArtifactIndexIdentity.containerManifest(Data("{\"format\": \"x\"}".utf8)))
        let found = try XCTUnwrap(
            ArtifactLocator(
                catalog: ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
            ).scan(location).artifacts.first)
        XCTAssertEqual(found.index, identity)
        XCTAssertNil(found.model, "with no Qwen4 entry in the catalogue it stays unidentified")
    }

    /// **A release binds Qwen4 only from the pinned publication.** There is
    /// no other repository a Qwen4 entry or its evidence may name: the stand-in
    /// a container on a drive was once bound under, from a table built out of
    /// its own manifest, is refused, and so is the candidate once main is
    /// promoted. Holds in every build configuration.
    func testAReleaseBindsQwen4OnlyFromThePinnedPublication() throws {
        let files = try publishedTree()
        let formerStandIn = "unpublished/Qwen4-35B-A3B-oQ4e-minirun"
        XCTAssertFalse(Qwen4Publication.isQwen4Repository(formerStandIn))
        XCTAssertThrowsError(
            try PreparedCatalogEntries.qwen4A(
                repository: HuggingFaceRepoRef(
                    repoID: formerStandIn, revision: String(repeating: "a", count: 40)),
                files: files))
        XCTAssertTrue(Qwen4Publication.isPinnedPublication(try XCTUnwrap(Qwen4Publication.published)))
        XCTAssertFalse(
            Qwen4Publication.isPinnedPublication(
                HuggingFaceRepoRef(
                    repoID: formerStandIn, revision: Qwen4Publication.revision)))
        if Qwen4Publication.pinsPromotedMain {
            XCTAssertFalse(
                Qwen4Publication.isPinnedPublication(
                    HuggingFaceRepoRef(
                        repoID: Qwen4Publication.repository,
                        revision: Qwen4Publication.candidateRevision)))
        }
    }

    // MARK: The entry

    func testThePreparedEntryIsBuiltFromThePublishedTree() throws {
        let published = try XCTUnwrap(Qwen4Publication.published)
        let entry = try PreparedCatalogEntries.qwen4A(repository: published, files: try publishedTree())
        XCTAssertEqual(entry.id, .qwen4_35BA3B)
        XCTAssertEqual(entry.architecture, .qwen4MoE)
        XCTAssertEqual(entry.layout, .qwen4Container)
        XCTAssertEqual(entry.runner, .decodeRunner)
        XCTAssertEqual(entry.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(entry.precisionTag, "4-bit (oQ4e-mtp)")
        XCTAssertEqual(entry.compactName, "Qwen4 35B-A3B (oQ4e-mtp)")
        XCTAssertEqual(entry.payloadFileCount, 4)
        XCTAssertEqual(entry.payloadBytes, 160)
        XCTAssertEqual(entry.source.repo, published)
        XCTAssertTrue(entry.notes.isEmpty)
    }

    func testTheEntryRefusesAnotherRepositoryABranchAndAStrayPayload() throws {
        let published = try XCTUnwrap(Qwen4Publication.published)
        let files = try publishedTree()
        XCTAssertThrowsError(
            try PreparedCatalogEntries.qwen4A(
                repository: HuggingFaceRepoRef(
                    repoID: "nanguoyu/Other-minirun", revision: published.revision),
                files: files))
        XCTAssertThrowsError(
            try PreparedCatalogEntries.qwen4A(
                repository: HuggingFaceRepoRef(repoID: Qwen4Publication.repository, revision: "main"),
                files: files))
        let stray = files + [
            RepoFile(
                path: "layer00/layer00-w1.mxfp4tile", sizeBytes: 1,
                digest: .sha256(hex: String(repeating: "0", count: 64)), isPayload: true)
        ]
        XCTAssertThrowsError(try PreparedCatalogEntries.qwen4A(repository: published, files: stray))
    }

    // MARK: Identification

    func testAContainerIsIdentifiedOnlyWhileTheCatalogueCarriesQwen4() throws {
        let index = try XCTUnwrap(
            ArtifactIndexIdentity.containerManifest(
                try Data(contentsOf: container.appendingPathComponent("manifest.json"))))
        let empty = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [])
        XCTAssertNil(ArtifactIdentityMatcher(catalog: empty).match(index))
        let entry = try PreparedCatalogEntries.qwen4A(
            repository: try XCTUnwrap(Qwen4Publication.published), files: try publishedTree())
        let carrying = ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [entry])
        XCTAssertEqual(ArtifactIdentityMatcher(catalog: carrying).match(index), .qwen4_35BA3B)
    }

    /// Qwen4 `oQ3e-mtp` ships in the bundled catalogue at its promoted `main`
    /// commit (`3e853d8b...`), is recognized offline and online, and stays
    /// strictly distinct from 4-bit `oQ4e-mtp` and 3-bit `IQ3_XXS`.
    func testQwen4OQ3EIsPinnedInBundledCatalogAndMatchesUpstreamCleanly() throws {
        XCTAssertTrue(Qwen4OQ3EPublication.pinsPromotedMain)
        XCTAssertEqual(
            Qwen4OQ3EPublication.repository, "nanguoyu/Qwen4-35B-A3B-oQ3e-mtp-minirun")
        XCTAssertEqual(
            Qwen4OQ3EPublication.promotedRevision, "3e853d8b6746b9ffc7a52a17e38bfb318e193aca")
        XCTAssertEqual(
            Qwen4OQ3EPublication.candidateRevision, "3750aa4487c74d1716d8bcc431992b271755fe19")
        XCTAssertEqual(
            Qwen4OQ3EPublication.sourceRepository, "mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
        XCTAssertEqual(
            Qwen4OQ3EPublication.sourceRevision, "1aec04a401ea582d5d6cd50a91e8b4acfe51516e")
        XCTAssertEqual(Qwen4OQ3EPublication.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(Qwen4OQ3EPublication.precisionTag, "3-bit (oQ3e-mtp)")
        XCTAssertEqual(Qwen4OQ3EPublication.compactName, "Qwen4 35B-A3B (oQ3e-mtp)")

        let shipped = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_oQ3e))
        XCTAssertEqual(shipped.id, ModelID("qwen4-35b-a3b-oq3e"))
        XCTAssertEqual(shipped.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(shipped.precisionTag, "3-bit (oQ3e-mtp)")
        XCTAssertEqual(shipped.compactName, "Qwen4 35B-A3B (oQ3e-mtp)")
        XCTAssertEqual(shipped.architecture, .qwen4MoE)
        XCTAssertEqual(shipped.layout, .qwen4Container)
        XCTAssertEqual(shipped.source.repo, Qwen4OQ3EPublication.published)
        XCTAssertEqual(shipped.payloadFileCount, 85)
        XCTAssertEqual(shipped.payloadBytes, 30_022_475_776)
        XCTAssertEqual(shipped.metadataFileCount, 8)
        XCTAssertEqual(shipped.metadataBytes, 7_321_312)
        XCTAssertEqual(shipped.largestFileBytes, 12_850_503_680)
        XCTAssertEqual(shipped.runner, .decodeRunner)
        XCTAssertEqual(
            HuggingFaceCatalogSource.recognizedRepos[Qwen4OQ3EPublication.repository],
            .qwen4_35BA3B_oQ3e)
        XCTAssertFalse(Qwen4Publication.isQwen4Repository(Qwen4OQ3EPublication.repository))
        XCTAssertFalse(Qwen4OQ3EPublication.isRepository(Qwen4Publication.repository))

        let oq3eIdentity = ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [
                ArtifactSourceRepo(
                    repoID: Qwen4OQ3EPublication.sourceRepository,
                    revision: Qwen4OQ3EPublication.sourceRevision)
            ],
            format: "qwen4_moe_container", relationship: "byte-preserving repack",
            declaredFileCount: 85, declaredBytes: 30_022_475_776, topLevelKeys: [],
            containerFormatVersion: 2)
        let matcher = ArtifactIdentityMatcher(catalog: ModelCatalog.bundled)
        XCTAssertEqual(matcher.match(oq3eIdentity), .qwen4_35BA3B_oQ3e)

        // 4-bit oQ4e manifest must never misidentify as oQ3e.
        let oq4eIdentity = try XCTUnwrap(
            ArtifactIndexIdentity.containerManifest(
                try Data(contentsOf: container.appendingPathComponent("manifest.json"))))
        XCTAssertNil(matcher.match(oq4eIdentity))
    }

    // MARK: Container v2 (EXPB co-located expert bundles)

    func testContainerManifestReadsFormatVersionAndRejectsMalformedVersion() throws {
        let baseData = try Data(contentsOf: container.appendingPathComponent("manifest.json"))
        let baseObject = try XCTUnwrap(
            JSONSerialization.jsonObject(with: baseData) as? [String: Any])

        var v2 = baseObject
        v2["format_version"] = 2
        let v2Identity = try XCTUnwrap(
            ArtifactIndexIdentity.containerManifest(try JSONSerialization.data(withJSONObject: v2)))
        XCTAssertEqual(v2Identity.containerFormatVersion, 2)

        var omitted = baseObject
        omitted.removeValue(forKey: "format_version")
        let omittedIdentity = try XCTUnwrap(
            ArtifactIndexIdentity.containerManifest(
                try JSONSerialization.data(withJSONObject: omitted)))
        XCTAssertNil(omittedIdentity.containerFormatVersion)

        for invalid: Any in [true, false, "2", 0, -1, 1.5] {
            var bad = baseObject
            bad["format_version"] = invalid
            XCTAssertNil(
                ArtifactIndexIdentity.containerManifest(
                    try JSONSerialization.data(withJSONObject: bad)),
                "malformed format_version \(invalid) must fail closed")
        }
    }

    func testThePreparedEntryAcceptsV2ExpertBundleTree() throws {
        let v2Commit = HuggingFaceRepoRef(
            repoID: Qwen4Publication.repository, revision: String(repeating: "2", count: 40))
        let files = v2Tree()
        let entry = try PreparedCatalogEntries.qwen4A(repository: v2Commit, files: files)
        XCTAssertEqual(entry.id, .qwen4_35BA3B)
        XCTAssertEqual(entry.payloadFileCount, 4)
        XCTAssertEqual(entry.payloadBytes, 64 + 96 + 48 + 16)
        XCTAssertEqual(entry.source.repo, v2Commit)

        let strayBundle = files + [
            RepoFile(
                path: "layer00/layer00-other.bundle", sizeBytes: 16,
                digest: .sha256(hex: String(repeating: "e", count: 64)), isPayload: true)
        ]
        XCTAssertThrowsError(
            try PreparedCatalogEntries.qwen4A(repository: v2Commit, files: strayBundle))
    }

    func testRetainedPublicationDistinguishesSameSourceV1AndV2Containers() throws {
        let v1Commit = try XCTUnwrap(Qwen4Publication.published)
        let v2Commit = HuggingFaceRepoRef(
            repoID: Qwen4Publication.repository, revision: String(repeating: "2", count: 40))
        let listedV2 = try PreparedCatalogEntries.qwen4A(repository: v2Commit, files: v2Tree())
        let retainedV1Release = Qwen4Publication.Release(
            revision: v1Commit.revision,
            sourceRevision: Qwen4Publication.sourceRevision,
            payloadFileCount: 6, payloadBytes: 224, metadataFileCount: 4,
            metadataBytes: 128, largestFileBytes: 64, containerFormatVersion: 1)
        let retainedV1 = RetainedPublication(
            descriptor: try PreparedCatalogEntries.qwen4A(repository: v1Commit, files: v1Tree()),
            sourceRepository: Qwen4Publication.sourceRepository,
            sourceRevision: retainedV1Release.sourceRevision,
            isEarlierCommitOfListing: true,
            containerFormatVersion: retainedV1Release.containerFormatVersion)
        let catalog = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [listedV2],
            retained: RetainedPublications.all + [retainedV1])

        func identity(formatVersion: Int?) -> ArtifactIndexIdentity {
            ArtifactIndexIdentity(
                shape: .singleSourceUnits,
                repositories: [
                    ArtifactSourceRepo(
                        repoID: Qwen4Publication.sourceRepository,
                        revision: Qwen4Publication.sourceRevision)
                ],
                format: "qwen4_moe_container", relationship: "byte-preserving repack",
                declaredFileCount: 4, declaredBytes: 224, topLevelKeys: [],
                containerFormatVersion: formatVersion)
        }

        XCTAssertEqual(
            catalog.publication(for: .qwen4_35BA3B, index: identity(formatVersion: 1))?.source.repo,
            v1Commit)
        XCTAssertEqual(
            catalog.publication(for: .qwen4_35BA3B, index: identity(formatVersion: 2))?.source.repo,
            v2Commit)
        XCTAssertEqual(
            catalog.publication(for: .qwen4_35BA3B, index: identity(formatVersion: nil))?
                .source.repo,
            v2Commit)
    }

    func testPublicationUpdatePlanFromV1ToV2KeepsUnchangedFilesAndRemovesLegacyTiles() throws {
        let v1Commit = try XCTUnwrap(Qwen4Publication.published)
        let v2Commit = HuggingFaceRepoRef(
            repoID: Qwen4Publication.repository, revision: String(repeating: "2", count: 40))
        let installed = v1Tree()
        let target = v2Tree()
        let sizesOnDisk = Dictionary(
            uniqueKeysWithValues: installed.map { ($0.path, $0.sizeBytes) })

        let plan = try PublicationUpdatePlan.between(
            model: .qwen4_35BA3B, from: v1Commit, installed: installed,
            to: v2Commit, target: target, sizeOnDisk: { sizesOnDisk[$0] })

        XCTAssertEqual(
            plan.kept.map(\.path),
            [
                "LICENSE",
                "config.json",
                "global00/global00-head.tile",
                "layer00/layer00-deterministic.bin",
                "ple01/ple01-ngram.rowpage",
                "tiktoken.model",
            ])
        XCTAssertEqual(
            plan.fetch.map(\.path),
            ["README.md", "layer00/layer00-experts.bundle", "manifest.json"])
        XCTAssertEqual(
            plan.removing,
            [
                "layer00/layer00-down.tile",
                "layer00/layer00-gate.tile",
                "layer00/layer00-up.tile",
            ])
        XCTAssertEqual(plan.intent.leading, ["manifest.json"])
    }

    private func sharedTreeFiles() -> [RepoFile] {
        func file(_ path: String, _ size: UInt64, _ byte: Character) -> RepoFile {
            RepoFile(
                path: path, sizeBytes: size,
                digest: .sha256(hex: String(repeating: byte, count: 64)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        return [
            file("LICENSE", 28, "1"),
            file("config.json", 32, "2"),
            file("global00/global00-head.tile", 48, "3"),
            file("layer00/layer00-deterministic.bin", 64, "4"),
            file("ple01/ple01-ngram.rowpage", 16, "5"),
            file("tiktoken.model", 16, "6"),
        ]
    }

    private func v1Tree() -> [RepoFile] {
        func file(_ path: String, _ size: UInt64, _ byte: Character) -> RepoFile {
            RepoFile(
                path: path, sizeBytes: size,
                digest: .sha256(hex: String(repeating: byte, count: 64)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        return (sharedTreeFiles() + [
            file("README.md", 100, "a"),
            file("manifest.json", 200, "b"),
            file("layer00/layer00-gate.tile", 32, "c"),
            file("layer00/layer00-up.tile", 32, "d"),
            file("layer00/layer00-down.tile", 32, "e"),
        ]).sorted { $0.path < $1.path }
    }

    private func v2Tree() -> [RepoFile] {
        func file(_ path: String, _ size: UInt64, _ byte: Character) -> RepoFile {
            RepoFile(
                path: path, sizeBytes: size,
                digest: .sha256(hex: String(repeating: byte, count: 64)),
                isPayload: RepoFileClassification.isPayload(path: path))
        }
        return (sharedTreeFiles() + [
            file("README.md", 120, "f"),
            file("manifest.json", 220, "0"),
            file("layer00/layer00-experts.bundle", 96, "9"),
        ]).sorted { $0.path < $1.path }
    }

    /// The fixture container's files as the Hub lists a published tree.
    private func publishedTree() throws -> [RepoFile] {
        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: container, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]))
        let base = container.resolvingSymlinksInPath().standardizedFileURL.path
        var files: [RepoFile] = []
        for case let url as URL in enumerator
        where try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
            let path = String(
                url.resolvingSymlinksInPath().standardizedFileURL.path.dropFirst(base.count + 1))
            let data = try Data(contentsOf: url)
            files.append(
                RepoFile(
                    path: path, sizeBytes: UInt64(data.count),
                    digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                    isPayload: RepoFileClassification.isPayload(path: path)))
        }
        return files.sorted { $0.path < $1.path }
    }

    // MARK: Fixture

    /// A container of three units with the manifest the builder seals and the
    /// licence its publication carries; no `index.json`, as published.
    private func writeContainer() throws {
        let payload: [(String, Data)] = [
            ("layer00/layer00-deterministic.bin", Data(repeating: 1, count: 64)),
            ("layer00/layer00-gate.tile", Data(repeating: 2, count: 32)),
            ("global00/global00-head.tile", Data(repeating: 3, count: 48)),
            ("ple01/ple01-ngram.rowpage", Data(repeating: 4, count: 16)),
        ]
        let small: [(String, Data)] = [
            ("config.json", Data("{\"model_type\": \"qwen4_moe\"}\n".utf8)),
            ("tiktoken.model", Data("tokens\n".utf8)),
        ]
        for (path, data) in payload + small {
            let url = container.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        func table(_ entries: [(String, Data)]) -> [String: Any] {
            Dictionary(
                uniqueKeysWithValues: entries.map {
                    ($0.0, ["bytes": $0.1.count, "sha256": FileDigestComputer.sha256(of: $0.1)])
                })
        }
        let manifest: [String: Any] = [
            "format": "qwen4_moe_container",
            "format_version": 1,
            "source": [
                "repo": Qwen4Publication.sourceRepository,
                "revision": Qwen4Publication.sourceRevision,
            ],
            "files": table(payload),
            "metadata_files": table(small),
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(
            to: container.appendingPathComponent("manifest.json"))
        try Data("Apache License, Version 2.0\n".utf8).write(
            to: container.appendingPathComponent("LICENSE"))
    }
}

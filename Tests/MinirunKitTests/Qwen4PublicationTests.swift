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

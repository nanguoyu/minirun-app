import Foundation
import XCTest

@testable import MinirunKit

/// The shipped DeepSeek V4.1 Flash entry is the 1017 container (ADR 0024,
/// steps note), the original is a retained publication, and the builder a gate
/// arm uses for another 1017 tree.
final class PreparedCatalogEntriesTests: XCTestCase {
    private let revision = String(repeating: "7", count: 40)

    /// What `model-catalog.json` carries until step 8b has promoted 1017's
    /// candidate: this text in place of the commit. The commit is filled in
    /// that one place, the file's `revision` for `deepseek-v41-flash`.
    static let unpromotedRevision = "UNPROMOTED-fill-in-the-main-commit-step-8b-promotes"

    /// The candidate branch's commit (step 8a). It is not the publication and
    /// must never be filled in as one.
    static let candidateCommit = "ba3eeda5c5e3599684e640b142ad0e9c0c251070"

    /// `model-catalog.json` as pinned for the promoted 1017 release
    /// (`f05a3185ea1372c37328a61c060a486f942677b9`, including Hub-managed
    /// `.gitattributes`). Any change to it is a catalogue change and moves this
    /// digest in the same commit. Last moved on 2026-12-04, when V4.1's
    /// `minimumBudgetBytes` became 3,410,000,000 and its floor note named the
    /// host buffers a run keeps between reads.
    func testTheShippedCatalogueIsByteForByteTheReviewedOne() throws {
        let url = try XCTUnwrap(BundledCatalog.resourceURL())
        XCTAssertEqual(
            FileDigestComputer.sha256(of: try Data(contentsOf: url)),
            "4dc730fd1e30220bf2d8e7f86f8c872ff1a83f22b4ef25bed0a584a9e1625e03")
        XCTAssertEqual(ModelCatalog.bundled.models.count, 4)
    }

    /// **Nothing ships with an unpinned V4.1 publication.** This fails until
    /// the commit step 8b promotes to `main` of
    /// `nanguoyu/DeepSeek-V4.1-Flash-1017-minirun` is filled in as the
    /// `deepseek-v41-flash` revision in `Sources/MinirunKit/Resources/model-catalog.json`.
    func testTheShippedV41EntryIsPinnedToThePromotedCommit() throws {
        let repository = try XCTUnwrap(
            ModelCatalog.bundled.descriptor(.deepseekV41Flash)?.source.repo)
        XCTAssertEqual(repository.repoID, PreparedCatalogEntries.deepseekV41Flash1017Repository)
        XCTAssertNotEqual(
            repository.revision, Self.unpromotedRevision,
            "model-catalog.json still names no publication for DeepSeek V4.1 Flash 1017: fill "
                + "in the commit step 8b printed as `[publish] candidate ... -> main <commit>` "
                + "(docs/archive/v41-flash-1017-steps.md, step 11)")
        XCTAssertTrue(
            repository.isPinnedCommit,
            "\(repository.revision) is not a 40-hex commit")
        XCTAssertNotEqual(
            repository.revision, Self.candidateCommit,
            "the candidate branch's commit is not the promoted publication")
    }

    /// The shipped entry is the original's model, layout, runner, floor and
    /// licence under 1017's publication, with the counts of 1017's tree: the
    /// staged tree's digest table, checked file for file on the Mac on
    /// 2026-12-04, plus the Hub-managed `.gitattributes` (1 file, 41,914 bytes),
    /// with the card's size left to the publisher's own test.
    func testTheShippedV41EntryIs1017sTreeWithTheOriginalsModel() throws {
        let shipped = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        let original = RetainedPublications.deepseekV41FlashOriginal.descriptor
        XCTAssertEqual(shipped.displayName, "DeepSeek V4.1 Flash")
        XCTAssertEqual(shipped.architecture, original.architecture)
        XCTAssertEqual(shipped.layout, original.layout)
        XCTAssertEqual(shipped.runner, original.runner)
        XCTAssertEqual(shipped.minimumBudgetBytes, original.minimumBudgetBytes)
        XCTAssertEqual(shipped.licenseName, original.licenseName)

        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let tableURL = root.appendingPathComponent(
            "docs/experiments/data/2026-12-04-v41-1017-mac-floor/transfer/"
                + "v41-1017-unpublished-tree.json")
        // The experiment records stay private; the public export, marked by
        // the manifest at its root, does not carry the table.
        let isPublicExport = FileManager.default.fileExists(
            atPath: root.appendingPathComponent("PUBLIC_SOURCE_MANIFEST.json").path)
        try XCTSkipIf(
            isPublicExport && !FileManager.default.fileExists(atPath: tableURL.path),
            "the 1017 digest table is a private experiment record")
        let table = try JSONSerialization.jsonObject(with: Data(contentsOf: tableURL))
            as? [[String: Any]]
        let entries = try XCTUnwrap(table).map {
            ($0["path"] as? String ?? "", ($0["size"] as? NSNumber)?.uint64Value ?? 0)
        }
        XCTAssertEqual(entries.count, 623)
        let payload = entries.filter { RepoFileClassification.isPayload(path: $0.0) }
        let hubGitAttributesFileCount = 1
        XCTAssertEqual(shipped.payloadFileCount, payload.count)
        XCTAssertEqual(shipped.payloadBytes, payload.reduce(0) { $0 + $1.1 })
        XCTAssertEqual(
            shipped.metadataFileCount,
            entries.count - payload.count + hubGitAttributesFileCount)
        XCTAssertEqual(shipped.metadataFileCount, original.metadataFileCount)
        XCTAssertEqual(shipped.largestFileBytes, entries.map { $0.1 }.max())
        // The payload is the original's, file for file and byte for byte in
        // total (ADR 0024 decision 3).
        XCTAssertEqual(shipped.payloadFileCount, original.payloadFileCount)
        XCTAssertEqual(shipped.payloadBytes, original.payloadBytes)
    }

    /// A fresh install is offered 1017 only: the live catalogue recognises
    /// 1017's publication as the V4.1 entry, and a 1017 container on a drive
    /// is identified.
    func testTheLiveCatalogueAndTheMatcherKnow1017() {
        XCTAssertEqual(
            HuggingFaceCatalogSource.recognizedRepos[
                PreparedCatalogEntries.deepseekV41Flash1017Repository],
            .deepseekV41Flash)
        XCTAssertNil(
            HuggingFaceCatalogSource.recognizedRepos["nanguoyu/DeepSeek-V4.1-Flash-minirun"])
        let matcher = ArtifactIdentityMatcher(catalog: ModelCatalog.bundled)
        XCTAssertEqual(
            matcher.match(index(source: "deepseek-ai/DeepSeek-V4.1-Flash-1017")),
            .deepseekV41Flash)
        XCTAssertEqual(
            matcher.match(index(source: "deepseek-ai/DeepSeek-V4.1-Flash")), .deepseekV41Flash)
    }

    func testThe1017BuilderIsTheShippedEntryOverAnotherTree() throws {
        let repository = HuggingFaceRepoRef(
            repoID: PreparedCatalogEntries.deepseekV41Flash1017Repository, revision: revision)
        let files = [
            file("index.json", 9_000), file("README.md", 5_000),
            file("layers00/manifest.json", 4_000),
            file("layers00/layers00-w1.mxfp4tile", 1_000_000),
            file("layers00/layers00-attn.bin", 2_000_000),
        ]
        let descriptor = try PreparedCatalogEntries.deepseekV41Flash1017(
            repository: repository, files: files)
        let shipped = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))

        XCTAssertEqual(descriptor.id, .deepseekV41Flash)
        XCTAssertEqual(descriptor.displayName, shipped.displayName)
        XCTAssertEqual(descriptor.notes, shipped.notes)
        XCTAssertEqual(descriptor.source, .huggingFaceRepo(repository))
        XCTAssertEqual(descriptor.architecture, shipped.architecture)
        XCTAssertEqual(descriptor.layout, shipped.layout)
        XCTAssertEqual(descriptor.runner, shipped.runner)
        XCTAssertEqual(descriptor.minimumBudgetBytes, shipped.minimumBudgetBytes)
        XCTAssertEqual(descriptor.licenseName, shipped.licenseName)
        XCTAssertEqual(descriptor.payloadFileCount, 2)
        XCTAssertEqual(descriptor.payloadBytes, 3_000_000)
        XCTAssertEqual(descriptor.metadataFileCount, 3)
        XCTAssertEqual(descriptor.metadataBytes, 18_000)
        XCTAssertEqual(descriptor.largestFileBytes, 2_000_000)
    }

    func testTheUnpublishedStandInIsAcceptedUnderItsOwnName() throws {
        let descriptor = try PreparedCatalogEntries.deepseekV41Flash1017(
            repository: HuggingFaceRepoRef(
                repoID: PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository,
                revision: revision),
            files: [file("index.json", 10), file("layers00/a.bin", 20)])
        XCTAssertEqual(
            descriptor.source.repo?.repoID,
            PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository)
    }

    func testAnotherRepositoryABranchOrATreeWithoutPayloadIsRefused() {
        let files = [file("index.json", 10), file("layers00/a.bin", 20)]
        for repository in [
            HuggingFaceRepoRef(repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun", revision: revision),
            HuggingFaceRepoRef(
                repoID: PreparedCatalogEntries.deepseekV41Flash1017Repository, revision: "main"),
        ] {
            XCTAssertThrowsError(
                try PreparedCatalogEntries.deepseekV41Flash1017(
                    repository: repository, files: files), repository.repoID)
        }
        XCTAssertThrowsError(
            try PreparedCatalogEntries.deepseekV41Flash1017(
                repository: HuggingFaceRepoRef(
                    repoID: PreparedCatalogEntries.deepseekV41Flash1017Repository,
                    revision: revision),
                files: [file("index.json", 10)]))
    }


    private func file(_ path: String, _ size: UInt64) -> RepoFile {
        RepoFile(
            path: path, sizeBytes: size, digest: .sha256(hex: String(repeating: "0", count: 64)),
            isPayload: RepoFileClassification.isPayload(path: path))
    }

    private func index(source: String) -> ArtifactIndexIdentity {
        ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: source, revision: revision)],
            format: nil, relationship: "byte-preserving repack", declaredFileCount: 557,
            declaredBytes: 517_260_264_264, topLevelKeys: [])
    }
}

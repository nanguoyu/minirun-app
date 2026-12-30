import Foundation
import XCTest

@testable import MinirunKit

/// The shipped DeepSeek V4.1 Flash entry is the 1214 container (ADR 0024),
/// the earlier releases are retained publications, and the builder a gate
/// arm uses for another V4.1 tree.
final class PreparedCatalogEntriesTests: XCTestCase {
    private let revision = String(repeating: "7", count: 40)

    /// `model-catalog.json` as pinned for the promoted releases, including both
    /// verbatim GSQ-RCO containers (`qwen4-35b-a3b-gsq-rco` and
    /// `deepseek-v41-flash-gsq-rco`) and 3-bit affine `qwen4-35b-a3b-oq3e`.
    /// Any change to it is a catalogue change and moves this digest in the same
    /// commit.
    func testTheShippedCatalogueIsByteForByteTheReviewedOne() throws {
        let url = try XCTUnwrap(BundledCatalog.resourceURL())
        XCTAssertEqual(
            FileDigestComputer.sha256(of: try Data(contentsOf: url)),
            "f8facc862f778a88aedfe1ecf0eaf683225125847779e88c956da8402e0a6f23")
        XCTAssertEqual(ModelCatalog.bundled.models.count, 7)
    }

    /// The commit `docs/experiments/2026-12-15-v41-1214-publish.md` records as
    /// `main` of `nanguoyu/DeepSeek-V4.1-Flash-1214-minirun`.
    func testTheShippedV41EntryIsPinnedToThePublishedCommit() throws {
        let repository = try XCTUnwrap(
            ModelCatalog.bundled.descriptor(.deepseekV41Flash)?.source.repo)
        XCTAssertEqual(repository.repoID, PreparedCatalogEntries.deepseekV41Flash1214Repository)
        XCTAssertEqual(repository.revision, "3b745e9f83d3419192cadc711193e91c606acf72")
        XCTAssertTrue(repository.isPinnedCommit)
    }

    /// The shipped entry is the earlier releases' model, layout, runner, floor
    /// and licence under 1214's publication, and its counts and bytes are the
    /// ones of the digest table written from the published tree.
    func testTheShippedV41EntryIs1214sPublishedTreeWithTheEarlierReleasesModel() throws {
        let shipped = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash))
        XCTAssertEqual(shipped.displayName, "DeepSeek V4.1 Flash 1214")
        XCTAssertEqual(shipped.precisionTag, "4-bit")
        for retained in RetainedPublications.all.map(\.descriptor) {
            XCTAssertEqual(shipped.architecture, retained.architecture)
            XCTAssertEqual(shipped.layout, retained.layout)
            XCTAssertEqual(shipped.runner, retained.runner)
            XCTAssertEqual(shipped.minimumBudgetBytes, retained.minimumBudgetBytes)
            XCTAssertEqual(shipped.licenseName, retained.licenseName)
            // The payload is every release's, file for file and byte for byte
            // in total (ADR 0024 decision 3).
            XCTAssertEqual(shipped.payloadFileCount, retained.payloadFileCount)
            XCTAssertEqual(shipped.payloadBytes, retained.payloadBytes)
        }

        let entries = try Self.digestTable(
            "2026-12-15-v41-1214-publish/v41-1214-published-tree.json")
        XCTAssertEqual(entries.count, 624)
        try Self.assertCounts(of: shipped, are: entries)
        XCTAssertEqual(shipped.totalBytes, 517_267_338_274)
    }

    /// The retained 1017 entry keeps the counts it shipped with: its staged
    /// tree's table, with the 6,286-byte card promotion replaced the staged one
    /// by and the Hub's own `.gitattributes` (41,914 bytes).
    func testTheRetained1017EntryKeepsItsPublishedTreesCounts() throws {
        var entries = try Self.digestTable(
            "2026-12-04-v41-1017-mac-floor/transfer/v41-1017-unpublished-tree.json")
        XCTAssertEqual(entries.count, 623)
        entries["README.md"] = 6_286
        entries[".gitattributes"] = 41_914
        try Self.assertCounts(
            of: RetainedPublications.deepseekV41Flash1017.descriptor, are: entries)
    }

    /// Path to size of one digest table under `docs/experiments/data`: a bare
    /// array, or an object whose `files` holds it.
    private static func digestTable(_ path: String) throws -> [String: UInt64] {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appendingPathComponent("docs/experiments/data/" + path)
        // The experiment records stay private; the public export, marked by
        // the manifest at its root, does not carry the table.
        let isPublicExport = FileManager.default.fileExists(
            atPath: root.appendingPathComponent("PUBLIC_SOURCE_MANIFEST.json").path)
        try XCTSkipIf(
            isPublicExport && !FileManager.default.fileExists(atPath: url.path),
            "the digest table is a private experiment record")
        let document = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        let rows = try XCTUnwrap(
            document as? [[String: Any]]
                ?? (document as? [String: Any])?["files"] as? [[String: Any]])
        return try Dictionary(
            rows.map {
                (
                    try XCTUnwrap($0["path"] as? String),
                    try XCTUnwrap($0["size"] as? NSNumber).uint64Value
                )
            }, uniquingKeysWith: { first, _ in first })
    }

    private static func assertCounts(
        of descriptor: ModelDescriptor, are entries: [String: UInt64],
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let payload = entries.filter { RepoFileClassification.isPayload(path: $0.key) }
        let metadata = entries.filter { !RepoFileClassification.isPayload(path: $0.key) }
        XCTAssertEqual(descriptor.payloadFileCount, payload.count, file: file, line: line)
        XCTAssertEqual(
            descriptor.payloadBytes, payload.values.reduce(0, +), file: file, line: line)
        XCTAssertEqual(descriptor.metadataFileCount, metadata.count, file: file, line: line)
        XCTAssertEqual(
            descriptor.metadataBytes, metadata.values.reduce(0, +), file: file, line: line)
        XCTAssertEqual(descriptor.largestFileBytes, entries.values.max(), file: file, line: line)
    }

    /// A fresh install is offered 1214 only: the live catalogue recognises
    /// 1214's publication as the V4.1 entry and neither earlier one, and a
    /// container of every release on a drive is identified.
    func testTheLiveCatalogueKnows1214AndTheMatcherEveryRelease() {
        let recognized = HuggingFaceCatalogSource.recognizedRepos
        XCTAssertEqual(
            recognized[PreparedCatalogEntries.deepseekV41Flash1214Repository], .deepseekV41Flash)
        for retained in RetainedPublications.all {
            XCTAssertNil(recognized[retained.repositoryID], retained.repositoryID)
        }
        let matcher = ArtifactIdentityMatcher(catalog: ModelCatalog.bundled)
        for upstream in [
            "deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        ] {
            XCTAssertEqual(matcher.match(index(source: upstream)), .deepseekV41Flash, upstream)
        }
        XCTAssertNil(matcher.match(index(source: "deepseek-ai/DeepSeek-V4.1-Flash-1215")))
    }

    /// The 4-bit and the 2-bit entry both hold 1214's weights, and neither is
    /// taken for the other: by the upstream a container states, by the
    /// repository that publishes it, or by the folder it lies in.
    func testThe4BitAndThe2BitContainerOf1214AreNeverTakenForEachOther() throws {
        let catalog = ModelCatalog.bundled
        let matcher = ArtifactIdentityMatcher(catalog: catalog)
        let fourBit = try XCTUnwrap(catalog.descriptor(.deepseekV41Flash)?.source.repo).repoID
        let twoBit = try XCTUnwrap(catalog.descriptor(.deepseekV41Flash_GSQRCO)?.source.repo).repoID
        XCTAssertNotEqual(fourBit.lowercased(), twoBit.lowercased())

        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "v41-two-bit-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let cases: [(source: String, model: ModelID, otherFolder: String)] = [
            ("deepseek-ai/DeepSeek-V4.1-Flash-1214", .deepseekV41Flash, twoBit),
            (fourBit, .deepseekV41Flash, twoBit),
            ("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", .deepseekV41Flash_GSQRCO, fourBit),
            (twoBit, .deepseekV41Flash_GSQRCO, fourBit),
        ]
        for (number, test) in cases.enumerated() {
            XCTAssertEqual(matcher.match(index(source: test.source)), test.model, test.source)
            // In a folder with the other publication's name, scanned from disk.
            let location = scratch.appendingPathComponent("\(number)", isDirectory: true)
            let folder = location.appendingPathComponent(
                test.otherFolder.split(separator: "/").last.map(String.init) ?? "",
                isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try JSONSerialization.data(
                withJSONObject: [
                    "source_repo": test.source, "source_revision": revision,
                    "units": [["unit": "layers00", "files": 1, "bytes": 1] as [String: Any]],
                    "total_bytes": 1,
                ] as [String: Any]
            ).write(to: folder.appendingPathComponent("index.json"))
            let found = ArtifactLocator(catalog: catalog).scan(location).artifacts
            XCTAssertEqual(found.map(\.model), [test.model], test.source)
        }
    }

    func testThe1214BuilderIsTheShippedEntryOverAnotherTree() throws {
        let repository = HuggingFaceRepoRef(
            repoID: PreparedCatalogEntries.deepseekV41Flash1214Repository, revision: revision)
        let files = [
            file("index.json", 9_000), file("README.md", 5_000),
            file("layers00/manifest.json", 4_000),
            file("layers00/layers00-w1.mxfp4tile", 1_000_000),
            file("layers00/layers00-attn.bin", 2_000_000),
        ]
        let descriptor = try PreparedCatalogEntries.deepseekV41Flash(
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

    /// The stand-in is a 1017 container's, so it carries the 1017 entry's name.
    func testTheUnpublishedStandInIsThe1017EntryUnderItsOwnName() throws {
        let descriptor = try PreparedCatalogEntries.deepseekV41Flash(
            repository: HuggingFaceRepoRef(
                repoID: PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository,
                revision: revision),
            files: [file("index.json", 10), file("layers00/a.bin", 20)])
        XCTAssertEqual(
            descriptor.source.repo?.repoID,
            PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository)
        XCTAssertEqual(
            descriptor.displayName,
            RetainedPublications.deepseekV41Flash1017.descriptor.displayName)
    }

    func testAnotherRepositoryABranchOrATreeWithoutPayloadIsRefused() {
        let files = [file("index.json", 10), file("layers00/a.bin", 20)]
        for repository in [
            HuggingFaceRepoRef(repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun", revision: revision),
            HuggingFaceRepoRef(
                repoID: "nanguoyu/DeepSeek-V4.1-Flash-1017-minirun", revision: revision),
            HuggingFaceRepoRef(
                repoID: "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun",
                revision: revision),
            HuggingFaceRepoRef(
                repoID: PreparedCatalogEntries.deepseekV41Flash1214Repository, revision: "main"),
        ] {
            XCTAssertThrowsError(
                try PreparedCatalogEntries.deepseekV41Flash(
                    repository: repository, files: files), repository.repoID)
        }
        XCTAssertThrowsError(
            try PreparedCatalogEntries.deepseekV41Flash(
                repository: HuggingFaceRepoRef(
                    repoID: PreparedCatalogEntries.deepseekV41Flash1214Repository,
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

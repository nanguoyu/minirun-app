import Darwin
import Foundation
import XCTest

@testable import MinirunKit
@testable import MinirunRunners

/// ADR 0024 at fixture scale: which containers the runner and the gate accept,
/// what they refuse, and how an unpublished container is verified.
final class DeepSeekV41ReleaseTests: XCTestCase {
    private var scratch: URL!

    override func setUpWithError() throws {
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent(
            "v41-release-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: scratch)
    }

    // MARK: - The table

    func testTheTableNamesEveryReleaseAndTheOriginalFirst() {
        XCTAssertEqual(DeepSeekV41Release.known, [.original, .release1017, .release1214])
        XCTAssertEqual(DeepSeekV41Release.named("original"), .original)
        XCTAssertEqual(DeepSeekV41Release.named("1017"), .release1017)
        XCTAssertEqual(DeepSeekV41Release.named("1214"), .release1214)
        XCTAssertNil(DeepSeekV41Release.named("1018"))
        for release in DeepSeekV41Release.known {
            XCTAssertEqual(release.inferenceRepository, "deepseek-ai/DeepSeek-V4.1-Flash")
            XCTAssertEqual(release.inferenceRevision, "314113f8a7dadb388215396ba5fbee2c610a04d6")
        }
        // 1214 is the shipped V4.1 entry; the earlier releases are retained.
        XCTAssertEqual(
            DeepSeekV41Release.release1214.publicationRepository,
            ModelCatalog.bundled.descriptor(.deepseekV41Flash)?.source.repo?.repoID)
        XCTAssertEqual(
            DeepSeekV41Release.release1214.publicationRepository,
            PreparedCatalogEntries.deepseekV41Flash1214Repository)
        for (release, retained) in [
            (DeepSeekV41Release.original, RetainedPublications.deepseekV41FlashOriginal),
            (.release1017, RetainedPublications.deepseekV41Flash1017),
        ] {
            XCTAssertEqual(release.publicationRepository, retained.repositoryID)
            XCTAssertEqual(release.sourceRepository, retained.sourceRepository)
            XCTAssertEqual(release.sourceRevision, retained.sourceRevision)
        }
    }

    func testAReleaseIsItsRepositoryAtItsFullCommitAndNothingElse() {
        let original = DeepSeekV41Release.original
        let release1017 = DeepSeekV41Release.release1017
        let release1214 = DeepSeekV41Release.release1214
        for release in DeepSeekV41Release.known {
            XCTAssertEqual(
                DeepSeekV41Release.identify(
                    sourceRepository: release.sourceRepository,
                    sourceRevision: release.sourceRevision), release)
        }
        XCTAssertEqual(
            DeepSeekV41Release.identify(
                sourceRepository: "DeepSeek-AI/deepseek-v4.1-flash",
                sourceRevision: original.sourceRevision), original)
        for (repository, revision) in [
            // 1017's repository at the original's commit, and the other way.
            (release1017.sourceRepository, original.sourceRevision),
            (original.sourceRepository, release1017.sourceRevision),
            // 1214's repository at 1017's commit, and the other way.
            (release1214.sourceRepository, release1017.sourceRevision),
            (release1017.sourceRepository, release1214.sourceRevision),
            // 1214 at another commit, or named by its own publication.
            (release1214.sourceRepository, String(repeating: "b", count: 40)),
            (release1214.publicationRepository, release1214.sourceRevision),
            // The 2-bit container's upstream, even at 1214's commit.
            ("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", release1214.sourceRevision),
            // The inference revision is not a weights release.
            (original.sourceRepository, original.inferenceRevision),
            (original.sourceRepository, "df42c109"),
            (original.sourceRepository, original.sourceRevision.uppercased()),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1018", release1017.sourceRevision),
        ] {
            XCTAssertNil(
                DeepSeekV41Release.identify(sourceRepository: repository, sourceRevision: revision),
                "\(repository)@\(revision)")
        }
    }

    /// The Swift table and `v41_sources.py` describe the same releases.
    func testTheToolsDescribeTheSameReleases() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let tool = root.appendingPathComponent("Tools/v41_flash/v41_sources.py")
        // The container tools stay private; the public export, marked by the
        // manifest at its root, does not carry them.
        try XCTSkipIf(
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent("PUBLIC_SOURCE_MANIFEST.json").path)
                && !FileManager.default.fileExists(atPath: tool.path),
            "the V4.1 container tools are private")
        let sources = try String(contentsOf: tool, encoding: .utf8)
        for release in DeepSeekV41Release.known {
            XCTAssertTrue(
                sources.contains(
                    "    name=\"\(release.name)\",\n"
                        + "    repo_id=\"\(release.sourceRepository)\",\n"
                        + "    revision=\"\(release.sourceRevision)\",\n"),
                release.name)
            XCTAssertTrue(
                sources.contains("publication_repo=\"\(release.publicationRepository)\""),
                release.name)
        }
    }

    // MARK: - The runner

    func testTheRunnerAcceptsEveryReleaseByWhatTheContainerStates() throws {
        for release in DeepSeekV41Release.known {
            let authority = try container(
                "accept-\(release.name)", source: release.sourceRepository,
                revision: release.sourceRevision)
            XCTAssertNoThrow(
                try DeepSeekV41DecodeRunner.validateExecutionEvidence(authority), release.name)
        }
    }

    func testTheRunnerRefusesWeightsThatAreNotAKnownRelease() throws {
        let cases = [
            ("unknown-revision", DeepSeekV41Release.original.sourceRepository,
             String(repeating: "b", count: 40)),
            ("crossed", DeepSeekV41Release.release1017.sourceRepository,
             DeepSeekV41Release.original.sourceRevision),
            ("1214-at-1017", DeepSeekV41Release.release1214.sourceRepository,
             DeepSeekV41Release.release1017.sourceRevision),
            ("1017-at-1214", DeepSeekV41Release.release1017.sourceRepository,
             DeepSeekV41Release.release1214.sourceRevision),
            ("1214-unknown-revision", DeepSeekV41Release.release1214.sourceRepository,
             String(repeating: "b", count: 40)),
            ("unknown-repository", "deepseek-ai/DeepSeek-V4.1-Flash-1018",
             DeepSeekV41Release.release1017.sourceRevision),
        ]
        for (name, repository, revision) in cases {
            let authority = try container(name, source: repository, revision: revision)
            XCTAssertThrowsError(
                try DeepSeekV41DecodeRunner.validateExecutionEvidence(authority), name
            ) { error in
                XCTAssertTrue(
                    String(describing: error).contains("not a known DeepSeek V4.1 release"),
                    "\(name): \(error)")
            }
        }
    }

    // MARK: - The gate's configuration

    func testTheDefaultArmIsTheOriginalAgainstItsPublication() throws {
        let configuration = try DeepSeekV41ProductGateConfiguration.load(environment: environment())
        XCTAssertEqual(
            configuration.publication,
            .published(revision: "fbf8d74eae864a622d2773d62085b4a0bc99344e"))
        XCTAssertEqual(
            try configuration.release(statedBy: index(.original)), .original)
        XCTAssertEqual(
            configuration.resultFilename("completion"),
            "deepseek-v41-product-completion-product.json")
    }

    func testAnUnpublishedArmIsExplicitExclusiveAndNamedInItsRecord() throws {
        let tree = scratch.appendingPathComponent("tree.json").path
        let configuration = try DeepSeekV41ProductGateConfiguration.load(
            environment: environment(
                publication: "", unpublished: tree,
                source: DeepSeekV41Release.release1017.sourceRevision))
        XCTAssertEqual(
            configuration.publication,
            .unpublished(tree: URL(fileURLWithPath: tree).standardizedFileURL))
        XCTAssertEqual(
            try configuration.release(statedBy: index(.release1017)), .release1017)
        XCTAssertEqual(
            configuration.resultFilename("stop"),
            "deepseek-v41-product-stop-product-unpublished.json")

        // Both, neither, the shipped catalogue, the original, or 1214: refused.
        XCTAssertThrowsError(
            try DeepSeekV41ProductGateConfiguration.load(
                environment: environment(unpublished: tree)))
        XCTAssertThrowsError(
            try DeepSeekV41ProductGateConfiguration.load(
                environment: environment(publication: "")))
        var bundled = environment(publication: "", unpublished: tree)
        bundled["MINIRUN_V41_PRODUCT_CATALOG"] = "bundled"
        XCTAssertThrowsError(try DeepSeekV41ProductGateConfiguration.load(environment: bundled))
        let original = try DeepSeekV41ProductGateConfiguration.load(
            environment: environment(publication: "", unpublished: tree))
        XCTAssertThrowsError(try original.release(statedBy: index(.original)))
        let published = try DeepSeekV41ProductGateConfiguration.load(
            environment: environment(
                publication: "", unpublished: tree,
                source: DeepSeekV41Release.release1214.sourceRevision))
        XCTAssertThrowsError(try published.release(statedBy: index(.release1214)))
    }

    func testTheContainerMustBeTheReleaseTheArmStates() throws {
        let configuration = try DeepSeekV41ProductGateConfiguration.load(environment: environment())
        // The arm states the original's revision; the container is 1017.
        XCTAssertThrowsError(try configuration.release(statedBy: index(.release1017)))
        // The arm states 1214's; the container is 1017, and the other way.
        for (stated, held) in [
            (DeepSeekV41Release.release1214, DeepSeekV41Release.release1017),
            (.release1017, .release1214),
        ] {
            XCTAssertThrowsError(
                try DeepSeekV41ProductGateConfiguration.load(
                    environment: environment(source: stated.sourceRevision)
                ).release(statedBy: index(held)))
        }
        XCTAssertThrowsError(
            try configuration.release(
                statedBy: index(
                    source: "deepseek-ai/DeepSeek-V4.1-Flash",
                    revision: String(repeating: "c", count: 40))))

        // Every release has a pin in this build, so any published arm may use
        // the bundled catalogue; the pin is checked when the arm verifies.
        for release in DeepSeekV41Release.known {
            var bundled = environment(source: release.sourceRevision)
            bundled["MINIRUN_V41_PRODUCT_CATALOG"] = "bundled"
            XCTAssertEqual(
                try DeepSeekV41ProductGateConfiguration.load(environment: bundled)
                    .release(statedBy: index(release)),
                release)
        }
    }

    /// What an arm at this build's own pin is verified against: the bundled
    /// entry for 1214, the retained publication for the earlier releases, and
    /// no other commit or release's commit.
    func testAPinnedArmIsHeldToItsOwnReleasesPublication() throws {
        let pins: [(DeepSeekV41Release, String)] = [
            (.original, "fbf8d74eae864a622d2773d62085b4a0bc99344e"),
            (.release1017, "f05a3185ea1372c37328a61c060a486f942677b9"),
            (.release1214, "3b745e9f83d3419192cadc711193e91c606acf72"),
        ]
        XCTAssertEqual(pins.map(\.0), DeepSeekV41Release.known)
        for (release, revision) in pins {
            let catalog = try DeepSeekV41GateArtifact.pinnedCatalog(
                release: release, index: index(release), revision: revision)
            XCTAssertEqual(
                catalog.publication(for: .deepseekV41Flash, index: index(release))?.source.repo,
                HuggingFaceRepoRef(repoID: release.publicationRepository, revision: revision))
            for (other, otherRevision) in pins where other != release {
                XCTAssertThrowsError(
                    try DeepSeekV41GateArtifact.pinnedCatalog(
                        release: release, index: index(release), revision: otherRevision),
                    "\(release.name) at \(other.name)'s commit")
                XCTAssertThrowsError(
                    try DeepSeekV41GateArtifact.pinnedCatalog(
                        release: release, index: index(other), revision: otherRevision),
                    "\(release.name) over \(other.name)'s container")
            }
        }
    }

    func testEachReleaseIsHeldToItsOwnReference() throws {
        var reference = environment(source: DeepSeekV41Release.release1017.sourceRevision)
        reference["MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS"] = "reference"
        let configuration = try DeepSeekV41ProductGateConfiguration.load(environment: reference)
        XCTAssertEqual(configuration.expectation, .releaseReference)
        XCTAssertEqual(
            try configuration.expectedTokenIDs(for: .release1017),
            DeepSeekV41StandingReference.release1017.tokenIDs)
        XCTAssertEqual(
            try configuration.expectedTokenIDs(for: .original),
            DeepSeekV41StandingReference.original.tokenIDs)
        XCTAssertEqual(
            try configuration.expectedTokenIDs(for: .release1214),
            DeepSeekV41StandingReference.release1214.tokenIDs)

        // `reference` needs the standing prompt.
        reference["MINIRUN_V41_PRODUCT_PROMPT"] = "and of hungary?"
        XCTAssertThrowsError(
            try DeepSeekV41ProductGateConfiguration.load(environment: reference)
                .expectedTokenIDs(for: .release1017))

        // Explicit ids on the standing prompt must be a prefix of the release's.
        var prefix = environment()
        prefix["MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS"] = "671,6102,294"
        XCTAssertEqual(
            try DeepSeekV41ProductGateConfiguration.load(environment: prefix)
                .expectedTokenIDs(for: .original), [671, 6102, 294])
        prefix["MINIRUN_V41_PRODUCT_EXPECTED_TOKEN_IDS"] = "671,6102,295"
        XCTAssertThrowsError(
            try DeepSeekV41ProductGateConfiguration.load(environment: prefix)
                .expectedTokenIDs(for: .release1017))

        // Unstated is a recording arm, as before.
        XCTAssertNil(
            try DeepSeekV41ProductGateConfiguration.load(environment: environment())
                .expectedTokenIDs(for: .release1017))
    }

    func testTheReferencesAreTiedToTheirReleases() {
        XCTAssertEqual(
            DeepSeekV41StandingReference.all.map(\.release), DeepSeekV41Release.known)
        XCTAssertEqual(DeepSeekV41StandingReference.of(.release1017)?.tokenIDs.count, 18)
        XCTAssertEqual(
            DeepSeekV41StandingReference.of(.release1017)?.referenceLogitsSHA256,
            "5e237746f50d7f317f8d15efa07886384c8cda81682308002eb878ab9651059c")
        // The Mac's digest from the one floor arm of 2026-12-04.
        XCTAssertEqual(
            DeepSeekV41StandingReference.of(.release1017)?.minirunLogitsSHA256,
            "1bf4aee47b8dbfe169389c4a439e090f51e117e1e42b17115c6642efa6c476b4")
        // The cluster's answer over 1214 (job 4470633): the same ids from
        // other logits, and no Mac digest yet.
        let of1214 = DeepSeekV41StandingReference.of(.release1214)
        XCTAssertEqual(of1214?.tokenIDs, DeepSeekV41StandingReference.release1017.tokenIDs)
        XCTAssertEqual(
            of1214?.referenceLogitsSHA256,
            "d7ffebd84351166d80ad675e95b9063e5cec2359a5ac23a69c1444882d3475da")
        XCTAssertNil(of1214?.minirunLogitsSHA256)
        // The shipped V4.1 is 1214, and its reference is the gate's; the
        // earlier ones stay for containers of their releases.
        XCTAssertEqual(DeepSeekV41StandingReference.shipped, .release1214)
        XCTAssertEqual(
            DeepSeekV41StandingReference.shipped.release.publicationRepository,
            ModelCatalog.bundled.descriptor(.deepseekV41Flash)?.source.repo?.repoID)
        XCTAssertEqual(
            DeepSeekV41StandingReference.original.minirunLogitsSHA256,
            "c28a895301d9df31faf844229c3e572f3f52f2052a83dde71de856ec51f9f11e")
        for release in DeepSeekV41Release.known {
            XCTAssertEqual(
                DeepSeekV41AppChatGateTests.expectation(for: release),
                DeepSeekV41StandingReference.of(release))
        }
    }

    // MARK: - The unpublished tree

    func testTheUnpublishedTreeIsServedForItsOwnRevisionAndNothingElse() async throws {
        let body = try treeBody([("index.json", Data("{}".utf8)), ("layers00/a.bin", Data([1]))])
        let table = try DeepSeekV41UnpublishedTree(body: body)
        XCTAssertEqual(
            table.repository.repoID,
            PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository)
        XCTAssertEqual(table.repository.revision, String(FileDigestComputer.sha256(of: body).prefix(40)))
        XCTAssertTrue(table.repository.isPinnedCommit)

        let files = try await table.client.files(in: table.repository)
        XCTAssertEqual(files.map(\.path), ["index.json", "layers00/a.bin"])
        let other = HuggingFaceRepoRef(
            repoID: table.repository.repoID, revision: String(repeating: "d", count: 40))
        do {
            _ = try await table.client.files(in: other)
            XCTFail("another revision was served")
        } catch {}
    }

    func testATableWithoutAnIndexOrWithoutSHA256IsRefused() throws {
        XCTAssertThrowsError(
            try DeepSeekV41UnpublishedTree(body: try treeBody([("layers00/a.bin", Data([1]))])))
        let gitBlob = try JSONSerialization.data(withJSONObject: [
            ["type": "file", "path": "index.json", "size": 2, "oid": String(repeating: "a", count: 40)]
        ])
        XCTAssertThrowsError(try DeepSeekV41UnpublishedTree(body: gitBlob))
    }

    func testAPreparedCatalogueIsItsReleasesOwnAndHasTheOriginalsPayload() throws {
        let body = try treeBody([("index.json", Data("{}".utf8)), ("layers00/a.bin", Data([1]))])
        let table = try DeepSeekV41UnpublishedTree(body: body)
        XCTAssertThrowsError(
            try DeepSeekV41GateArtifact.preparedCatalog(
                release: .original, repository: table.repository, files: table.files))
        XCTAssertThrowsError(
            try DeepSeekV41GateArtifact.preparedCatalog(
                release: .release1017, repository: table.repository, files: table.files)
        ) { error in
            XCTAssertTrue(String(describing: error).contains("the original's is 557 files"))
        }

        // The whole payload, in 557 files: 1214 at a named commit of its own
        // repository, and 1017 as the unpublished stand-in, never crossed.
        let total: UInt64 = 517_260_264_264
        let whole = (0..<557).map { number in
            RepoFile(
                path: "layers00/\(number).bin", sizeBytes: number == 0 ? total - 556 : 1,
                digest: .sha256(hex: String(repeating: "0", count: 64)), isPayload: true)
        }
        let commit = String(repeating: "a", count: 40)
        let publication1214 = HuggingFaceRepoRef(
            repoID: DeepSeekV41Release.release1214.publicationRepository, revision: commit)
        for (release, repository) in [
            (DeepSeekV41Release.release1214, publication1214), (.release1017, table.repository),
        ] {
            let catalog = try DeepSeekV41GateArtifact.preparedCatalog(
                release: release, repository: repository, files: whole)
            // The container is asked about the tree the arm names, not about
            // its release's retained publication.
            XCTAssertEqual(
                catalog.publication(for: .deepseekV41Flash, index: index(release))?.source.repo,
                repository)
        }
        for (release, repository) in [
            (DeepSeekV41Release.release1017, publication1214), (.release1214, table.repository),
            (
                .release1017,
                HuggingFaceRepoRef(
                    repoID: DeepSeekV41Release.release1017.publicationRepository, revision: commit)
            ),
        ] {
            XCTAssertThrowsError(
                try DeepSeekV41GateArtifact.preparedCatalog(
                    release: release, repository: repository, files: whole),
                "\(release.name) from \(repository.repoID)")
        }
    }

    /// The whole unpublished path through the product verifier, at fixture
    /// size: a full pass over every file against the table, evidence that names
    /// the stand-in, and a refusal once one byte differs.
    func testAnUnpublishedContainerIsFullyVerifiedAgainstItsTable() async throws {
        let root = scratch.appendingPathComponent("container", isDirectory: true)
        let contents = [
            ("index.json", Data("{\"source_repo\":\"x\"}".utf8)),
            ("layers00/manifest.json", Data("{}".utf8)),
            ("layers00/layers00-a.bin", Data(repeating: 7, count: 4096)),
        ]
        for (path, data) in contents {
            let url = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        let table = try DeepSeekV41UnpublishedTree(body: try treeBody(contents))
        let descriptor = try PreparedCatalogEntries.deepseekV41Flash(
            repository: table.repository, files: table.files)
        let catalog = ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [descriptor])

        func verify() async throws -> (VerificationReport, InMemoryVerificationLedger, String) {
            let ledger = InMemoryVerificationLedger()
            let scanned = try XCTUnwrap(
                ArtifactLocator(catalog: catalog, verificationLedger: ledger, maximumDepth: 0)
                    .scan(root).artifacts.first)
            XCTAssertNil(scanned.model, "the shipped matcher does not know this upstream")
            let artifact = DiscoveredArtifact(
                rootPath: scanned.rootPath, locationPath: scanned.locationPath,
                index: scanned.index, model: .deepseekV41Flash,
                displayName: descriptor.displayName, bytesOnDisk: scanned.bytesOnDisk,
                fileCount: scanned.fileCount, expectedFileCount: descriptor.totalFileCount,
                expectedBytes: descriptor.totalBytes, verification: scanned.verification,
                verifiedAt: nil, scannedAt: scanned.scannedAt)
            let report = try await ArtifactVerifier(
                tree: table.client, catalog: catalog, ledger: ledger
            ).verify(
                artifact, .full,
                rootedAt: try ArtifactVerificationRoot.open(
                    relativeComponents: ["container"], beneath: scratch))
            return (report, ledger, artifact.rootPath)
        }

        let (report, ledger, rootPath) = try await verify()
        XCTAssertTrue(report.isComplete)
        let record = try XCTUnwrap(
            ledger.record(
                matching: ArtifactVerificationLookup(
                    rootPath: rootPath, model: .deepseekV41Flash,
                    repository: table.repository,
                    index: ArtifactIndexIdentity.parse(contents[0].1))))
        XCTAssertEqual(record.evidence?.repository, table.repository)

        try Data(repeating: 8, count: 4096).write(
            to: root.appendingPathComponent("layers00/layers00-a.bin"))
        let tampered = try? await verify()
        XCTAssertNotEqual(tampered?.0.isComplete, true, "a changed byte still verified")
    }

    // MARK: - Fixtures

    private func environment(
        publication: String = "fbf8d74eae864a622d2773d62085b4a0bc99344e",
        unpublished: String? = nil,
        source: String = "df42c109f1defefcbfcedbe7d905718a12266e40"
    ) -> [String: String] {
        var environment = [
            "MINIRUN_V41_PRODUCT_GATE": "1",
            "MINIRUN_V41_PRODUCT_ARTIFACT": scratch.appendingPathComponent("artifact").path,
            "MINIRUN_V41_PRODUCT_OUT": scratch.appendingPathComponent("out").path,
            "MINIRUN_V41_PRODUCT_PUBLICATION_REVISION": publication,
            "MINIRUN_V41_PRODUCT_SOURCE_REVISION": source,
            "MINIRUN_V41_PRODUCT_PROMPT": DeepSeekV41StandingReference.prompt,
            "MINIRUN_V41_PRODUCT_BUDGET_BYTES": "3410000000",
        ]
        if let unpublished { environment["MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE"] = unpublished }
        return environment
    }

    private func index(_ release: DeepSeekV41Release) -> ArtifactIndexIdentity {
        index(source: release.sourceRepository, revision: release.sourceRevision)
    }

    private func index(source: String, revision: String) -> ArtifactIndexIdentity {
        ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: source, revision: revision)],
            format: nil, relationship: "byte-preserving repack", declaredFileCount: 1,
            declaredBytes: 1, topLevelKeys: [])
    }

    private func treeBody(_ contents: [(String, Data)]) throws -> Data {
        try JSONSerialization.data(
            withJSONObject: contents.map { path, data -> [String: Any] in
                [
                    "type": "file", "path": path, "size": data.count,
                    "lfs": [
                        "oid": FileDigestComputer.sha256(of: data), "size": data.count,
                    ] as [String: Any],
                ]
            })
    }

    /// A V4.1-shaped container whose index states `source@revision`, with the
    /// configuration and tokenizer from the same source, and complete evidence
    /// over every file in it.
    private func container(
        _ name: String, source: String, revision: String
    ) throws -> ArtifactRuntimeAuthority {
        let root = scratch.appendingPathComponent(name, isDirectory: true)
        let digest = String(repeating: "0", count: 64)
        let index: [String: Any] = [
            "source_repo": source, "source_revision": revision,
            "relationship": "byte-preserving repack",
            "units": [["unit": "layers00", "files": 1, "bytes": 4]], "total_bytes": 4,
            "configuration": [
                "file": "config.json", "bytes": 2, "sha256": digest,
                "source_repo": source, "source_revision": revision,
            ],
            "tokenizer": [
                "file": "tokenizer.json", "bytes": 2, "sha256": digest,
                "source_repo": source, "source_revision": revision, "license": "LICENSE",
            ],
        ]
        let contents: [(String, Data, Bool)] = [
            ("index.json", try JSONSerialization.data(withJSONObject: index), false),
            ("config.json", Data("{}".utf8), false),
            ("inference-config.json", Data("{}".utf8), false),
            ("tokenizer.json", Data("{}".utf8), false),
            ("LICENSE", Data("MIT".utf8), false),
            ("layers00/layers00-a.bin", Data([1, 2, 3, 4]), true),
        ]
        var files: [ArtifactVerifiedFile] = []
        for (path, data, isPayload) in contents {
            let url = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
            let descriptor = Darwin.open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
            guard descriptor >= 0 else { throw POSIXError(.EIO) }
            defer { _ = Darwin.close(descriptor) }
            let filesystem = try ArtifactFilesystemEvidence.identity(
                of: descriptor, path: path, expectedDirectory: false)
            files.append(
                ArtifactVerifiedFile(
                    path: path, expectedSizeBytes: filesystem.sizeBytes,
                    digest: .sha256(hex: FileDigestComputer.sha256(of: data)),
                    isPayload: isPayload, filesystem: filesystem))
        }
        let rooted = try ArtifactVerificationRoot.open(
            relativeComponents: [name], beneath: scratch)
        let identity = ArtifactDigestPlanIdentity.compute(
            files.map {
                RepoFile(
                    path: $0.path, sizeBytes: $0.expectedSizeBytes, digest: $0.digest,
                    isPayload: $0.isPayload)
            })
        let payload = files.filter(\.isPayload).reduce(UInt64(0)) { $0 + $1.expectedSizeBytes }
        let metadata = files.filter { !$0.isPayload }
            .reduce(UInt64(0)) { $0 + $1.expectedSizeBytes }
        let evidence = ArtifactVerificationEvidence(
            model: .deepseekV41Flash,
            repository: HuggingFaceRepoRef(
                repoID: DeepSeekV41Release.original.publicationRepository,
                revision: String(repeating: "a", count: 40)),
            treeIdentity: identity,
            completenessAuthorityIdentity: identity,
            selectedPlanIdentity: identity,
            treeFileCount: files.count,
            treePayloadFileCount: files.filter(\.isPayload).count,
            treeMetadataFileCount: files.filter { !$0.isPayload }.count,
            treeBytes: payload + metadata,
            treePayloadBytes: payload,
            treeMetadataBytes: metadata,
            selectedBytes: payload + metadata,
            index: ArtifactIndexIdentity.parse(contents[0].1),
            root: rooted.artifactIdentity,
            files: files)
        return try ArtifactRuntimeAuthority(root: rooted, evidence: evidence)
    }
}

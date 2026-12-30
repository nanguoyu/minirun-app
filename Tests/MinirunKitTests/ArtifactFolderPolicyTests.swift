import Foundation
import XCTest

@testable import MinirunKit

/// The rule that keeps a 517 GB repository out of a drive's root.
///
/// The shipped behaviour wrote the repository files straight into the folder
/// the operator confirmed, so picking the volume `/Volumes/K3NVME` put
/// `index.json`, `LICENSE` and `layer00/` beside his own directories. These
/// tests pin the replacement: the picked folder is the parent, the artifact
/// gets a folder named exactly as the repository is published, and each of the
/// four states that folder can be in decides something different.
final class ArtifactFolderPolicyTests: XCTestCase {

    private var root: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minirun-folder-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() {
        if let root { try? FileManager.default.removeItem(at: root) }
        super.tearDown()
    }

    // MARK: - Fixtures

    private func makePlan(
        model: ModelID = .kimiK3, repoID: String = "nanguoyu/Kimi-K3-minirun"
    ) -> DownloadPlan {
        let files = [
            RepoFile(
                path: "layer00/layer00-w1.mxfp4tile", sizeBytes: 4096,
                digest: .sha256(hex: String(repeating: "a", count: 64)), isPayload: true),
            RepoFile(
                path: "layer00/manifest.json", sizeBytes: 64,
                digest: .gitBlobSHA1(hex: String(repeating: "c", count: 40)), isPayload: false),
            RepoFile(
                path: "index.json", sizeBytes: 128,
                digest: .gitBlobSHA1(hex: String(repeating: "d", count: 40)), isPayload: false),
            RepoFile(
                path: "LICENSE", sizeBytes: 16,
                digest: .gitBlobSHA1(hex: String(repeating: "e", count: 40)), isPayload: false),
        ]
        return DownloadPlan(
            model: model,
            repo: HuggingFaceRepoRef(
                repoID: repoID, revision: "159987d3ac437e0aceaff0763d43ddeb549b1842"),
            files: files, index: nil,
            reconciliation: IndexReconciliation.between(files: files, claim: nil))
    }

    /// Shaped like the documents `Tools/*/build_*_artifact.py` write: the
    /// upstream repository under `source_repo`, its commit under
    /// `source_revision`, and the totals beside them.
    private func writeIndex(
        in directory: URL, sourceRepo: String,
        sourceRevision: String = String(repeating: "1", count: 40)
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let document: [String: Any] = [
            "format": "quantized_tile_container",
            "source_repo": sourceRepo,
            "source_revision": sourceRevision,
            "files": 372,
            "bytes": 17_213_128_704,
        ]
        let data = try JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])
        try data.write(to: directory.appendingPathComponent("index.json"))
    }

    private func makeFile(_ url: URL, bytes: Int = 8) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 0x5A, count: bytes).write(to: url)
    }

    // MARK: - The name

    func testTheSubfolderIsTheRepositoryNameExactlyAsPublished() {
        let published = [
            "nanguoyu/DeepSeek-V4.1-Flash-minirun": "DeepSeek-V4.1-Flash-minirun",
            "nanguoyu/Kimi-K3-minirun": "Kimi-K3-minirun",
            "nanguoyu/DeepSeek-V4-Flash-0731-minirun": "DeepSeek-V4-Flash-0731-minirun",
            "nanguoyu/MiniMax-H3-minirun": "MiniMax-H3-minirun",
        ]
        for (repoID, name) in published {
            XCTAssertEqual(ArtifactFolderPolicy.subfolderName(forRepositoryID: repoID), name)
        }
    }

    func testANameIsNotDerivedFromARepositoryIDThisPackageWouldRefuseInAURL() {
        for repoID in [
            "nanguoyu", "nanguoyu/a/b", "nanguoyu/..", "nanguoyu/", "/Kimi-K3-minirun",
            "nanguoyu/Kimi K3", "nanguoyu/Kimi%2FK3",
        ] {
            XCTAssertNil(
                ArtifactFolderPolicy.subfolderName(forRepositoryID: repoID),
                "\(repoID) should publish no folder name")
        }
    }

    // MARK: - Where the bytes go

    func testAPickedVolumeBecomesTheParentAndTheArtifactGetsItsOwnFolder() throws {
        let plan = makePlan()
        let layout = try XCTUnwrap(ArtifactFolderPolicy.resolve(picked: root, plan: plan))

        XCTAssertEqual(layout.parent.path, root.standardizedFileURL.path)
        XCTAssertEqual(
            layout.directory.path,
            root.standardizedFileURL.appendingPathComponent("Kimi-K3-minirun").path)
        XCTAssertEqual(layout.subfolderName, "Kimi-K3-minirun")
        XCTAssertEqual(layout.state, .absent)
        XCTAssertEqual(
            layout.previewSentence, "Will be saved to " + layout.directory.path)
        XCTAssertTrue(layout.chooserMessage.contains("Kimi-K3-minirun"))
    }

    /// *Continue with kept files* re-enters the picker with the job's recorded
    /// destination, which already is the artifact folder.
    func testAnArtifactFolderPickedDirectlyDoesNotNestASecondOneInsideItself() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: artifact, withIntermediateDirectories: true)

        let layout = try XCTUnwrap(ArtifactFolderPolicy.resolve(picked: artifact, plan: plan))

        XCTAssertEqual(layout.directory.path, artifact.standardizedFileURL.path)
        XCTAssertEqual(layout.parent.path, root.standardizedFileURL.path)
        XCTAssertEqual(layout.state, .empty)
    }

    func testAModelWithNoPublishableRepositoryNameResolvesNoLayout() {
        let plan = makePlan(repoID: "nanguoyu")
        XCTAssertNil(ArtifactFolderPolicy.resolve(picked: root, plan: plan))
    }

    // MARK: - The four states

    func testAFolderThatDoesNotExistIsAbsent() {
        let plan = makePlan()
        XCTAssertEqual(
            ArtifactFolderPolicy.classify(
                root.appendingPathComponent("Kimi-K3-minirun"), plan: plan),
            .absent)
    }

    func testAnEmptyFolderIsReused() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try FileManager.default.createDirectory(at: artifact, withIntermediateDirectories: true)

        XCTAssertEqual(ArtifactFolderPolicy.classify(artifact, plan: plan), .empty)
    }

    func testAFolderHoldingOnlyFinderDebrisIsStillEmpty() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try makeFile(artifact.appendingPathComponent(".DS_Store"))

        XCTAssertEqual(ArtifactFolderPolicy.classify(artifact, plan: plan), .empty)
    }

    func testAFolderWhoseIndexNamesThisArtifactsUpstreamIsReusable() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try writeIndex(in: artifact, sourceRepo: "moonshotai/Kimi-K3")
        try makeFile(artifact.appendingPathComponent("layer00/layer00-w1.mxfp4tile"), bytes: 4096)

        XCTAssertEqual(ArtifactFolderPolicy.classify(artifact, plan: plan), .reusable)
    }

    func testAFolderWhoseIndexNamesThePublishingRepositoryIsReusable() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try writeIndex(in: artifact, sourceRepo: "nanguoyu/Kimi-K3-minirun")
        try makeFile(artifact.appendingPathComponent("holiday-photo.heic"))

        XCTAssertEqual(ArtifactFolderPolicy.classify(artifact, plan: plan), .reusable)
    }

    func testAHalfFinishedTransferWithNoIndexYetIsStillItsOwnFolder() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try makeFile(artifact.appendingPathComponent("layer00/layer00-w1.mxfp4tile"), bytes: 1024)
        try makeFile(
            artifact.appendingPathComponent("index.json" + DownloadManager.partSuffix))

        XCTAssertEqual(ArtifactFolderPolicy.classify(artifact, plan: plan), .reusable)
    }

    func testAFolderOfNothingButPartFilesIsReusableEvenBeforeAPlanExists() throws {
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try makeFile(
            artifact.appendingPathComponent("index.json" + DownloadManager.partSuffix))

        XCTAssertEqual(
            ArtifactFolderPolicy.classify(
                artifact,
                repository: HuggingFaceRepoRef(
                    repoID: "nanguoyu/Kimi-K3-minirun",
                    revision: "159987d3ac437e0aceaff0763d43ddeb549b1842"),
                model: .kimiK3),
            .reusable)
    }

    func testAFolderHoldingSomethingElseIsRefusedByName() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try makeFile(artifact.appendingPathComponent("tax-return-2025.pdf"))

        let state = ArtifactFolderPolicy.classify(artifact, plan: plan)

        XCTAssertEqual(
            state,
            .occupied(
                reason: artifact.standardizedFileURL.path
                    + " already exists and holds something else"))
        XCTAssertFalse(state.allowsWriting)
    }

    func testAFolderHoldingAnotherModelsArtifactSaysWhichOne() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try writeIndex(in: artifact, sourceRepo: "deepseek-ai/DeepSeek-V4.1-Flash")

        let refusal = try XCTUnwrap(
            ArtifactFolderPolicy.classify(artifact, plan: plan).refusal)

        XCTAssertTrue(refusal.contains(artifact.standardizedFileURL.path))
        XCTAssertTrue(refusal.contains("deepseek-ai/DeepSeek-V4.1-Flash"))
    }

    func testASymlinkWhereTheFolderShouldBeIsRefusedRatherThanFollowed() throws {
        let plan = makePlan()
        let elsewhere = root.appendingPathComponent("elsewhere", isDirectory: true)
        try FileManager.default.createDirectory(at: elsewhere, withIntermediateDirectories: true)
        let artifact = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: artifact, withDestinationURL: elsewhere)

        let refusal = try XCTUnwrap(
            ArtifactFolderPolicy.classify(artifact, plan: plan).refusal)

        XCTAssertTrue(refusal.contains("symbolic link"))
    }

    func testAFileWhereTheFolderShouldBeIsRefused() throws {
        let plan = makePlan()
        let artifact = root.appendingPathComponent("Kimi-K3-minirun")
        try makeFile(artifact)

        let refusal = try XCTUnwrap(
            ArtifactFolderPolicy.classify(artifact, plan: plan).refusal)

        XCTAssertTrue(refusal.contains("is not a folder"))
    }

    func testTheOwnersDriveRootStopsBeingAWritableDestination() throws {
        // What actually happened: `k3-artifact` was already on the volume and
        // the transfer wrote beside it. The volume is now only ever a parent.
        let plan = makePlan(model: .deepseekV41Flash, repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("k3-artifact", isDirectory: true),
            withIntermediateDirectories: true)

        let layout = try XCTUnwrap(ArtifactFolderPolicy.resolve(picked: root, plan: plan))

        XCTAssertEqual(
            layout.directory.lastPathComponent, "DeepSeek-V4.1-Flash-minirun")
        XCTAssertEqual(layout.state, .absent)
        XCTAssertTrue(layout.state.allowsWriting)
    }

    // MARK: - Container manifests and nested artifact refusal

    private func writeContainerManifest(
        in directory: URL, format: String, formatVersion: Int, layout: String? = nil,
        sourceRepo: String, sourceRevision: String = String(repeating: "2", count: 40),
        tokenizerFilename: String = "tiktoken.model"
    ) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var document: [String: Any] = [
            "format": format,
            "format_version": formatVersion,
            "source": [
                "repo": sourceRepo,
                "revision": sourceRevision,
            ],
            "files": [
                "layer00/layer00-experts.expb": ["bytes": 65_536]
            ],
            "metadata_files": [
                "config.json": [
                    "bytes": 2_048,
                    "sha256": String(repeating: "a", count: 64),
                ],
                tokenizerFilename: [
                    "bytes": 4_096,
                    "sha256": String(repeating: "b", count: 64),
                ],
            ],
        ]
        if let layout { document["layout"] = layout }
        let data = try JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])
        try data.write(to: directory.appendingPathComponent("manifest.json"))
    }

    func testManifestRootedContainersAreClassifiedAsReusableForTheirOwnModel() throws {
        let cases: [(model: ModelID, repoID: String, format: String, version: Int, layout: String?, sourceRepo: String, tokenizer: String)] = [
            (
                .qwen4_35BA3B, "nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun",
                "qwen4_moe_container", 2, nil,
                "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "tiktoken.model"
            ),
            (
                .qwen4_35BA3B_GSQRCO, "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun",
                "qwen4_moe_container", 3, nil,
                "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "tiktoken.model"
            ),
            (
                .deepseekV41Flash_GSQRCO, "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun",
                "v41_flash_layer_streams", 2, "gguf",
                "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "tokenizer.json"
            ),
        ]

        for entry in cases {
            let folderName = try XCTUnwrap(
                ArtifactFolderPolicy.subfolderName(forRepositoryID: entry.repoID))
            let folder = root.appendingPathComponent(folderName, isDirectory: true)
            try writeContainerManifest(
                in: folder, format: entry.format, formatVersion: entry.version,
                layout: entry.layout, sourceRepo: entry.sourceRepo,
                tokenizerFilename: entry.tokenizer)
            let repo = HuggingFaceRepoRef(
                repoID: entry.repoID, revision: String(repeating: "c", count: 40))

            XCTAssertEqual(
                ArtifactFolderPolicy.classify(folder, repository: repo, model: entry.model),
                .reusable,
                "manifest.json-rooted \(entry.model.rawValue) folder should be reusable")
            let resolved = try XCTUnwrap(
                ArtifactFolderPolicy.resolve(picked: folder, repository: repo, model: entry.model))
            XCTAssertEqual(resolved.directory.path, folder.standardizedFileURL.path)
            XCTAssertEqual(resolved.state, .reusable)
        }
    }

    func testManifestRootedFolderHoldingAnotherModelIsRefusedByName() throws {
        let folder = root.appendingPathComponent(
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun", isDirectory: true)
        try writeContainerManifest(
            in: folder, format: "qwen4_moe_container", formatVersion: 2,
            sourceRepo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
        let repo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun",
            revision: String(repeating: "c", count: 40))

        let refusal = try XCTUnwrap(
            ArtifactFolderPolicy.classify(
                folder, repository: repo, model: .qwen4_35BA3B_GSQRCO
            ).refusal)
        XCTAssertTrue(refusal.contains("mlx-community/Qwen4-35B-A3B-oQ4e-mtp"))
    }

    func testResolveRefusesNestingAnotherModelInsideAnExistingManifestRootedArtifact() throws {
        let qwen4Bit = root.appendingPathComponent(
            "Qwen4-35B-A3B-oQ4e-mtp-minirun", isDirectory: true)
        try writeContainerManifest(
            in: qwen4Bit, format: "qwen4_moe_container", formatVersion: 2,
            sourceRepo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")

        let qwen3BitRepo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun",
            revision: String(repeating: "d", count: 40))
        let layout = try XCTUnwrap(
            ArtifactFolderPolicy.resolve(
                picked: qwen4Bit, repository: qwen3BitRepo, model: .qwen4_35BA3B_GSQRCO))

        XCTAssertFalse(layout.state.allowsWriting)
        let refusal = try XCTUnwrap(layout.state.refusal)
        XCTAssertTrue(refusal.contains(qwen4Bit.standardizedFileURL.path))
        XCTAssertTrue(refusal.contains("mlx-community/Qwen4-35B-A3B-oQ4e-mtp"))
    }

    func testResolveRefusesNestingAnotherModelInsideAnExistingIndexRootedArtifact() throws {
        let kimi = root.appendingPathComponent("Kimi-K3-minirun", isDirectory: true)
        try writeIndex(in: kimi, sourceRepo: "moonshotai/Kimi-K3")

        let v41Repo = HuggingFaceRepoRef(
            repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun",
            revision: String(repeating: "e", count: 40))
        let layout = try XCTUnwrap(
            ArtifactFolderPolicy.resolve(
                picked: kimi, repository: v41Repo, model: .deepseekV41Flash))

        XCTAssertFalse(layout.state.allowsWriting)
        let refusal = try XCTUnwrap(layout.state.refusal)
        XCTAssertTrue(refusal.contains(kimi.standardizedFileURL.path))
        XCTAssertTrue(refusal.contains("moonshotai/Kimi-K3"))
    }

    func testResolveAllowsNonContainerManifestInPickedParentFolder() throws {
        let parent = root.appendingPathComponent("Downloads", isDirectory: true)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        try Data(#"{"name":"unrelated-web-app"}"#.utf8)
            .write(to: parent.appendingPathComponent("manifest.json"))

        let qwen3BitRepo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun",
            revision: String(repeating: "d", count: 40))
        let layout = try XCTUnwrap(
            ArtifactFolderPolicy.resolve(
                picked: parent, repository: qwen3BitRepo, model: .qwen4_35BA3B_GSQRCO))

        XCTAssertEqual(layout.state, .absent)
        XCTAssertTrue(layout.state.allowsWriting)
    }

    func testResolveResumesCustomNamedAndFinderDeduplicatedSameModelArtifactRootInPlace() throws {
        let custom = root.appendingPathComponent("my-qwen4", isDirectory: true)
        try writeContainerManifest(
            in: custom, format: "qwen4_moe_container", formatVersion: 2,
            sourceRepo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")

        let qwen4BitRepo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun",
            revision: String(repeating: "f", count: 40))
        let customLayout = try XCTUnwrap(
            ArtifactFolderPolicy.resolve(
                picked: custom, repository: qwen4BitRepo, model: .qwen4_35BA3B))

        XCTAssertEqual(customLayout.directory.path, custom.standardizedFileURL.path)
        XCTAssertEqual(customLayout.parent.path, root.standardizedFileURL.path)
        XCTAssertEqual(customLayout.subfolderName, "my-qwen4")
        XCTAssertEqual(customLayout.state, .reusable)
        XCTAssertTrue(customLayout.state.allowsWriting)

        let deduplicated = root.appendingPathComponent(
            "Qwen4-35B-A3B-oQ3e-mtp-minirun 2", isDirectory: true)
        try writeContainerManifest(
            in: deduplicated, format: "qwen4_moe_container", formatVersion: 2,
            sourceRepo: "mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
        let qwen3BitRepo = HuggingFaceRepoRef(
            repoID: "nanguoyu/Qwen4-35B-A3B-oQ3e-mtp-minirun",
            revision: String(repeating: "e", count: 40))
        let dedupLayout = try XCTUnwrap(
            ArtifactFolderPolicy.resolve(
                picked: deduplicated, repository: qwen3BitRepo, model: .qwen4_35BA3B_oQ3e))

        XCTAssertEqual(dedupLayout.directory.path, deduplicated.standardizedFileURL.path)
        XCTAssertEqual(dedupLayout.parent.path, root.standardizedFileURL.path)
        XCTAssertEqual(dedupLayout.subfolderName, "Qwen4-35B-A3B-oQ3e-mtp-minirun 2")
        XCTAssertEqual(dedupLayout.state, .reusable)
        XCTAssertTrue(dedupLayout.state.allowsWriting)
    }

    func testResolveStillRefusesCustomNamedArtifactRootHoldingIncompatibleRelease() throws {
        let oldCopy = root.appendingPathComponent("v41-1017-copy", isDirectory: true)
        let earlier = RetainedPublications.deepseekV41Flash1017
        try writeIndex(
            in: oldCopy, sourceRepo: earlier.sourceRepository,
            sourceRevision: earlier.sourceRevision)

        let v411214Repo = HuggingFaceRepoRef(
            repoID: "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun",
            revision: String(repeating: "a", count: 40))
        let layout = try XCTUnwrap(
            ArtifactFolderPolicy.resolve(
                picked: oldCopy, repository: v411214Repo, model: .deepseekV41Flash))

        XCTAssertFalse(layout.state.allowsWriting)
        let refusal = try XCTUnwrap(layout.state.refusal)
        XCTAssertTrue(refusal.contains(oldCopy.standardizedFileURL.path))
        XCTAssertTrue(refusal.contains(earlier.sourceRepository))
    }
}

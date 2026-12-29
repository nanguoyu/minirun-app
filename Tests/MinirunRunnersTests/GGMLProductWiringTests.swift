import Darwin
import Foundation
import ModelAdapters
import StorageCore
import XCTest

@testable import MinirunKit
@testable import MinirunRunners

/// Verification of Step 5C-1 GSQ-RCO product wiring in `MinirunRunners`:
/// 1. `Qwen4GGMLProductArtifact` fail-closed acceptance, evidence validation,
///    rooted open/tamper rejection, and artifact key binding.
/// 2. `DeepSeekV41GGMLProductArtifact` fail-closed acceptance, evidence validation,
///    end-to-end rooted container + vocabulary loading (including `bos`/`eos`
///    and `vocabularySize` checks), and tamper/mismatch rejection.
/// 3. `GGMLDialLadder` exact agreement with `Qwen4GGMLMemoryPlan` and
///    `DeepSeekV41GGMLMemoryPlan` across floor, snap points, residency ceiling,
///    and binary-searched `replyCeiling`.
/// 4. Configurable `model`, `layout`, and `hasDraftHead` on both GGML runners
///    plus zero `MLX` / `MLXBridge` import verification.
final class GGMLProductWiringTests: XCTestCase {

    // MARK: - Helpers

    private func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Tests/MinirunRunnersTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // repo root
    }

    private func makeTempDir(_ tag: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-ggml-wiring-\(tag)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeAuthority(
        container: URL,
        beneath location: URL,
        model: ModelID,
        repository: HuggingFaceRepoRef,
        index: ArtifactIndexIdentity,
        excludingPaths: Set<String> = []
    ) throws -> ArtifactRuntimeAuthority {
        let root = try ArtifactVerificationRoot.open(
            relativeComponents: [container.lastPathComponent], beneath: location)
        let keys: Set<URLResourceKey> = [.isRegularFileKey]
        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: container,
                includingPropertiesForKeys: Array(keys),
                options: [.skipsHiddenFiles]))
        let canonicalRoot = container.resolvingSymlinksInPath().standardizedFileURL.path
        var files: [ArtifactVerifiedFile] = []
        for case let url as URL in enumerator {
            guard try url.resourceValues(forKeys: keys).isRegularFile == true else { continue }
            let canonical = url.resolvingSymlinksInPath().standardizedFileURL.path
            let relative = String(canonical.dropFirst(canonicalRoot.count + 1))
            if excludingPaths.contains(relative) { continue }
            let descriptor = Darwin.open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
            guard descriptor >= 0 else { throw POSIXError(.EIO) }
            defer { _ = Darwin.close(descriptor) }
            let identity = try ArtifactFilesystemEvidence.identity(
                of: descriptor, path: relative, expectedDirectory: false)
            let digest = try FileDigestComputer.sha256(ofFileAt: url)
            files.append(
                ArtifactVerifiedFile(
                    path: relative,
                    expectedSizeBytes: identity.sizeBytes,
                    digest: .sha256(hex: digest),
                    isPayload: RepoFileClassification.isPayload(path: relative),
                    filesystem: identity))
        }
        files.sort { (lhs: ArtifactVerifiedFile, rhs: ArtifactVerifiedFile) -> Bool in
            lhs.path < rhs.path
        }
        let repoFiles = files.map { (file: ArtifactVerifiedFile) -> RepoFile in
            RepoFile(
                path: file.path,
                sizeBytes: file.expectedSizeBytes,
                digest: file.digest,
                isPayload: file.isPayload)
        }
        let plan = ArtifactDigestPlanIdentity.compute(repoFiles)
        let payload = files
            .filter { (file: ArtifactVerifiedFile) -> Bool in file.isPayload }
            .reduce(UInt64(0)) { (acc: UInt64, file: ArtifactVerifiedFile) -> UInt64 in
                acc + file.expectedSizeBytes
            }
        let metadata = files
            .filter { (file: ArtifactVerifiedFile) -> Bool in !file.isPayload }
            .reduce(UInt64(0)) { (acc: UInt64, file: ArtifactVerifiedFile) -> UInt64 in
                acc + file.expectedSizeBytes
            }
        let evidence = ArtifactVerificationEvidence(
            model: model,
            repository: repository,
            treeIdentity: plan,
            completenessAuthorityIdentity: plan,
            selectedPlanIdentity: plan,
            treeFileCount: files.count,
            treePayloadFileCount: files.filter { (file: ArtifactVerifiedFile) -> Bool in file.isPayload }.count,
            treeMetadataFileCount: files.filter { (file: ArtifactVerifiedFile) -> Bool in !file.isPayload }.count,
            treeBytes: payload + metadata,
            treePayloadBytes: payload,
            treeMetadataBytes: metadata,
            selectedBytes: payload + metadata,
            index: index,
            root: root.artifactIdentity,
            files: files)
        return try ArtifactRuntimeAuthority(root: root, evidence: evidence)
    }

    private func realQwen4_35B_IQ3XXS_Census(hasMTP: Bool = true) -> Qwen4GGMLMemoryCensus {
        var strides = Array(repeating: UInt64(1_179_648), count: 40)
        if hasMTP {
            strides.append(1_769_472)
        }
        return Qwen4GGMLMemoryCensus(
            numberOfLayers: 40,
            gdnLayerCount: 30,
            qsaLayerCount: 10,
            hiddenSize: 2_048,
            vocabularySize: 248_320,
            maximumPositionCount: 1_048_576,
            hyperConnectionCount: 4,
            hyperConnectionLowRank: 256,
            linearKeyHeadCount: 16,
            linearValueHeadCount: 32,
            linearKeyHeadDimension: 128,
            linearValueHeadDimension: 128,
            linearConvolutionKernel: 4,
            attentionHeadCount: 16,
            keyValueHeadCount: 2,
            attentionHeadDimension: 256,
            rotaryDimension: 64,
            indexerHeadCount: 4,
            indexerHeadDimension: 128,
            indexerCompressRatio: 16,
            routedExpertCount: 256,
            expertsPerToken: 8,
            expertIntermediateSize: 512,
            sharedExpertIntermediateSize: 512,
            pleEmbedDimension: 2_048,
            pleConvolutionKernel: 4,
            ngramSize: 3,
            ngramHeadCount: 16,
            layerDenseStreamBytes: 1_490_000_000,
            maxDenseStreamBufferBytes: 76_218_368,
            finalMixerBytes: 8_421_376,
            headBufferBytes: 417_177_600,
            headRowBytes: 1_680,
            embeddingRowBytes: 4_096,
            engramPageBytes: 4_096,
            engramFileBytes: 21_845_839_872,
            expertBundleStridesByLayer: strides,
            hasPLE: true,
            hasMTP: hasMTP,
            mtpDenseStreamBytes: hasMTP ? 45_088_768 : 0)
    }

    private func realV41_40L_IQ1M_Census() -> DeepSeekV41GGMLMemoryCensus {
        var layerStreams = Array(repeating: UInt64(122_896_384), count: 40)
        layerStreams[1] = 231_112_704
        layerStreams[2] = 144_359_424
        layerStreams[8] = 144_359_424
        layerStreams[14] = 252_575_744
        layerStreams[20] = 139_116_544
        let layerTotal = layerStreams.reduce(UInt64(0)) { (acc: UInt64, val: UInt64) -> UInt64 in
            acc + val
        }
        let maxLayer = layerStreams.max() ?? 0
        let strides = Array(repeating: UInt64(7_481_344), count: 40)
        return DeepSeekV41GGMLMemoryCensus(
            numberOfLayers: 40,
            hiddenSize: 5_120,
            vocabularySize: 129_280,
            maximumPositionCount: 1_048_576,
            hyperConnectionMultiplicity: 4,
            numberOfAttentionHeads: 64,
            attentionHeadDimension: 512,
            ropeHeadDimension: 128,
            queryLowRank: 1_536,
            outputGroups: 8,
            outputLowRank: 1_024,
            slidingWindow: 128,
            kvSourceRatios: [2, 2, 2, 1],
            indexSourceRatios: [2, 2, 2, 1, 1, 1, 1, 1],
            indexHeadCount: 16,
            indexHeadDimension: 128,
            indexTopK: 2_048,
            routedExpertCount: 384,
            expertsPerToken: 6,
            expertIntermediateSize: 2_304,
            engramLayerCount: 2,
            engramMaximumNGramSize: 4,
            engramHeadCount: 8,
            engramHeadDimension: 256,
            layerDenseStreamBytes: layerTotal,
            maxLayerDenseStreamBytes: maxLayer,
            globalNormStreamBytes: 32_768,
            headBufferBytes: 455_065_600,
            headRowBytes: 3_520,
            embeddingRowBytes: 3_520,
            engramPageBytes: 4_096,
            engramFileBytes: 112_352_346_112,
            expertBundleStridesByLayer: strides)
    }

    // MARK: - 1. Qwen4GGMLProductArtifact

    func testQwen4GGMLProductArtifactAcceptsAndRejects() throws {
        XCTAssertEqual(
            Qwen4GGMLProductArtifact.publicationRepository,
            "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun")
        XCTAssertEqual(
            Qwen4GGMLProductArtifact.pinnedRevision,
            "e5388744aa4ff33ef1fd043580a700fc227bddeb")
        XCTAssertEqual(
            Qwen4GGMLProductArtifact.sourceRepository,
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
        XCTAssertEqual(
            Qwen4GGMLProductArtifact.sourceRevision,
            "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121")

        let validIndex = ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [
                ArtifactSourceRepo(
                    repoID: Qwen4GGMLProductArtifact.sourceRepository,
                    revision: Qwen4GGMLProductArtifact.sourceRevision)
            ],
            format: "qwen4_moe_container",
            relationship: "byte-preserving repack",
            declaredFileCount: 85,
            declaredBytes: 37_460_971_520,
            tokenizer: ArtifactTokenizerIdentity(
                file: "tiktoken.model",
                bytes: UInt64(Qwen4Tokenizer.tiktokenModelBytes),
                sha256: Qwen4Tokenizer.tiktokenModelSHA256,
                sourceRepo: Qwen4GGMLProductArtifact.sourceRepository,
                sourceRevision: Qwen4GGMLProductArtifact.sourceRevision,
                license: "LICENSE"),
            configuration: ArtifactConfigurationIdentity(
                file: "config.json",
                bytes: 2_048,
                sha256: String(repeating: "a", count: 64),
                sourceRepo: Qwen4GGMLProductArtifact.sourceRepository,
                sourceRevision: Qwen4GGMLProductArtifact.sourceRevision),
            topLevelKeys: ["files", "format", "format_version", "metadata_files", "source"],
            containerFormatVersion: 3)

        XCTAssertTrue(Qwen4GGMLProductArtifact.accepts(validIndex))

        // Wrong format version (v2 MLX container is not v3 GGML).
        let v2Index = ArtifactIndexIdentity(
            shape: validIndex.shape,
            repositories: validIndex.repositories,
            format: validIndex.format,
            relationship: validIndex.relationship,
            declaredFileCount: validIndex.declaredFileCount,
            declaredBytes: validIndex.declaredBytes,
            tokenizer: validIndex.tokenizer,
            configuration: validIndex.configuration,
            topLevelKeys: validIndex.topLevelKeys,
            containerFormatVersion: 2)
        XCTAssertFalse(Qwen4GGMLProductArtifact.accepts(v2Index))

        // Wrong tokenizer SHA-256.
        let badTokIndex = ArtifactIndexIdentity(
            shape: validIndex.shape,
            repositories: validIndex.repositories,
            format: validIndex.format,
            relationship: validIndex.relationship,
            declaredFileCount: validIndex.declaredFileCount,
            declaredBytes: validIndex.declaredBytes,
            tokenizer: ArtifactTokenizerIdentity(
                file: "tiktoken.model",
                bytes: UInt64(Qwen4Tokenizer.tiktokenModelBytes),
                sha256: String(repeating: "0", count: 64),
                sourceRepo: Qwen4GGMLProductArtifact.sourceRepository,
                sourceRevision: Qwen4GGMLProductArtifact.sourceRevision,
                license: "LICENSE"),
            configuration: validIndex.configuration,
            topLevelKeys: validIndex.topLevelKeys,
            containerFormatVersion: 3)
        XCTAssertFalse(Qwen4GGMLProductArtifact.accepts(badTokIndex))

        // Wrong upstream revision.
        let badRevIndex = ArtifactIndexIdentity(
            shape: validIndex.shape,
            repositories: [
                ArtifactSourceRepo(
                    repoID: Qwen4GGMLProductArtifact.sourceRepository,
                    revision: String(repeating: "f", count: 40))
            ],
            format: validIndex.format,
            relationship: validIndex.relationship,
            declaredFileCount: validIndex.declaredFileCount,
            declaredBytes: validIndex.declaredBytes,
            tokenizer: validIndex.tokenizer,
            configuration: validIndex.configuration,
            topLevelKeys: validIndex.topLevelKeys,
            containerFormatVersion: 3)
        XCTAssertFalse(Qwen4GGMLProductArtifact.accepts(badRevIndex))

    }

    func testQwen4GGMLProductArtifactEvidenceValidationAndTamperRejection() throws {
        let root = try makeTempDir("qwen4-evidence")
        defer { try? FileManager.default.removeItem(at: root) }
        let containerDir = root.appendingPathComponent("qwen4-gsq", isDirectory: true)
        try FileManager.default.createDirectory(at: containerDir, withIntermediateDirectories: true)

        let configData = Data("{\"model_type\":\"qwen4\"}".utf8)
        let manifestData = Data("{\"format\":\"qwen4_moe_container\",\"format_version\":3}".utf8)
        let tokenizerData = Data("not-real-tiktoken".utf8)
        let licenseData = Data("Apache License, Version 2.0\n".utf8)

        try configData.write(to: containerDir.appendingPathComponent("config.json"))
        try manifestData.write(to: containerDir.appendingPathComponent("manifest.json"))
        try tokenizerData.write(to: containerDir.appendingPathComponent("tiktoken.model"))
        try licenseData.write(to: containerDir.appendingPathComponent("LICENSE"))
        let layerDir = containerDir.appendingPathComponent("layer00", isDirectory: true)
        try FileManager.default.createDirectory(at: layerDir, withIntermediateDirectories: true)
        try Data(repeating: 0xAB, count: 64).write(
            to: layerDir.appendingPathComponent("layer00-experts.expb"))

        let index = ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [
                ArtifactSourceRepo(
                    repoID: Qwen4GGMLProductArtifact.sourceRepository,
                    revision: Qwen4GGMLProductArtifact.sourceRevision)
            ],
            format: "qwen4_moe_container",
            relationship: "byte-preserving repack",
            declaredFileCount: 85,
            declaredBytes: 37_460_971_520,
            tokenizer: ArtifactTokenizerIdentity(
                file: "tiktoken.model",
                bytes: UInt64(Qwen4Tokenizer.tiktokenModelBytes),
                sha256: Qwen4Tokenizer.tiktokenModelSHA256,
                sourceRepo: Qwen4GGMLProductArtifact.sourceRepository,
                sourceRevision: Qwen4GGMLProductArtifact.sourceRevision,
                license: "LICENSE"),
            configuration: ArtifactConfigurationIdentity(
                file: "config.json",
                bytes: UInt64(configData.count),
                sha256: FileDigestComputer.sha256(of: configData),
                sourceRepo: Qwen4GGMLProductArtifact.sourceRepository,
                sourceRevision: Qwen4GGMLProductArtifact.sourceRevision),
            topLevelKeys: ["files", "format", "format_version", "metadata_files", "source"],
            containerFormatVersion: 3)

        let validAuthority = try makeAuthority(
            container: containerDir,
            beneath: root,
            model: .qwen4_35BA3B_GSQRCO,
            repository: Qwen4GGMLProductArtifact.pinnedPublication,
            index: index)
        XCTAssertNoThrow(try Qwen4GGMLProductArtifact.validateExecutionEvidence(validAuthority))

        // Wrong model ID (non-GSQ Qwen4) must fail closed.
        let wrongModelAuthority = try makeAuthority(
            container: containerDir,
            beneath: root,
            model: .qwen4_35BA3B,
            repository: Qwen4GGMLProductArtifact.pinnedPublication,
            index: index)
        XCTAssertThrowsError(
            try Qwen4GGMLProductArtifact.validateExecutionEvidence(wrongModelAuthority))

        // Wrong publication revision must fail closed.
        let wrongRevAuthority = try makeAuthority(
            container: containerDir,
            beneath: root,
            model: .qwen4_35BA3B_GSQRCO,
            repository: HuggingFaceRepoRef(
                repoID: Qwen4GGMLProductArtifact.publicationRepository,
                revision: String(repeating: "1", count: 40)),
            index: index)
        XCTAssertThrowsError(
            try Qwen4GGMLProductArtifact.validateExecutionEvidence(wrongRevAuthority))

        // Missing LICENSE in verified tree must fail closed.
        let missingLicenseAuthority = try makeAuthority(
            container: containerDir,
            beneath: root,
            model: .qwen4_35BA3B_GSQRCO,
            repository: Qwen4GGMLProductArtifact.pinnedPublication,
            index: index,
            excludingPaths: ["LICENSE"])
        XCTAssertThrowsError(
            try Qwen4GGMLProductArtifact.validateExecutionEvidence(missingLicenseAuthority))

        // `loadTokenizer` rejects tampered/wrong-size tiktoken.model.
        XCTAssertThrowsError(try Qwen4GGMLProductArtifact.loadTokenizer(validAuthority))

        // Product runner validate(_:) invokes Qwen4GGMLProductArtifact.validateExecutionEvidence.
        let productRunner = Qwen4GGMLDecodeRunner(
            model: .qwen4_35BA3B_GSQRCO,
            layout: .qwen4GGMLContainer)
        let validReq = RunRequest(
            model: .qwen4_35BA3B_GSQRCO,
            artifact: ArtifactReference(root: containerDir, runtimeAuthority: validAuthority),
            prompt: .tokenIDs([1, 2, 3]),
            memoryBudgetBytes: 4_000_000_000,
            maximumNewTokens: 4,
            workingDirectory: root)
        XCTAssertNoThrow(try productRunner.validate(validReq))

        let badPubReq = RunRequest(
            model: .qwen4_35BA3B_GSQRCO,
            artifact: ArtifactReference(root: containerDir, runtimeAuthority: wrongRevAuthority),
            prompt: .tokenIDs([1, 2, 3]),
            memoryBudgetBytes: 4_000_000_000,
            maximumNewTokens: 4,
            workingDirectory: root)
        XCTAssertThrowsError(try productRunner.validate(badPubReq))

        // `artifactKey` changes when revision changes.
        XCTAssertNotEqual(
            Qwen4GGMLProductArtifact.artifactKey(validAuthority),
            Qwen4GGMLProductArtifact.artifactKey(wrongRevAuthority))
    }

    // MARK: - 2. DeepSeekV41GGMLProductArtifact

    func testDeepSeekV41GGMLProductArtifactAcceptsAndRejects() throws {
        XCTAssertEqual(
            DeepSeekV41GGMLProductArtifact.publicationRepository,
            "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun")
        XCTAssertEqual(
            DeepSeekV41GGMLProductArtifact.pinnedRevision,
            "80acb7eaedd1c3e63cf27942c066a0f1cea59364")
        XCTAssertEqual(
            DeepSeekV41GGMLProductArtifact.sourceRepository,
            "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
        XCTAssertEqual(
            DeepSeekV41GGMLProductArtifact.sourceRevision,
            "02631ea947c2548e52b520d72a8fe63d43804bf5")

        let validIndex = ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [
                ArtifactSourceRepo(
                    repoID: DeepSeekV41GGMLProductArtifact.sourceRepository,
                    revision: DeepSeekV41GGMLProductArtifact.sourceRevision)
            ],
            format: "v41_flash_layer_streams",
            relationship: "byte-preserving repack",
            declaredFileCount: 85,
            declaredBytes: 233_431_220_224,
            tokenizer: ArtifactTokenizerIdentity(
                file: "tokenizer.json",
                bytes: 4_765_701,
                sha256: "19fba197a4e8c872d257272dbece70e86a1b002b8a765dce88dc855b89fade28",
                sourceRepo: DeepSeekV41GGMLProductArtifact.sourceRepository,
                sourceRevision: DeepSeekV41GGMLProductArtifact.sourceRevision,
                license: "LICENSE"),
            configuration: ArtifactConfigurationIdentity(
                file: "config.json",
                bytes: 3_642,
                sha256: "692e6a86ee808cc173ea44ba3b05280fe72656fef95487d6612d5aa49dabde41",
                sourceRepo: DeepSeekV41GGMLProductArtifact.sourceRepository,
                sourceRevision: DeepSeekV41GGMLProductArtifact.sourceRevision),
            topLevelKeys: ["files", "format", "format_version", "layout", "metadata_files", "source"],
            containerFormatVersion: 2)

        XCTAssertTrue(DeepSeekV41GGMLProductArtifact.accepts(validIndex))

        // Reject wrong containerFormatVersion.
        let v1Index = ArtifactIndexIdentity(
            shape: validIndex.shape,
            repositories: validIndex.repositories,
            format: validIndex.format,
            relationship: validIndex.relationship,
            declaredFileCount: validIndex.declaredFileCount,
            declaredBytes: validIndex.declaredBytes,
            tokenizer: validIndex.tokenizer,
            configuration: validIndex.configuration,
            topLevelKeys: validIndex.topLevelKeys,
            containerFormatVersion: 1)
        XCTAssertFalse(DeepSeekV41GGMLProductArtifact.accepts(v1Index))

        // Reject wrong source repository.
        let wrongRepoIndex = ArtifactIndexIdentity(
            shape: validIndex.shape,
            repositories: [
                ArtifactSourceRepo(
                    repoID: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    revision: DeepSeekV41GGMLProductArtifact.sourceRevision)
            ],
            format: validIndex.format,
            relationship: validIndex.relationship,
            declaredFileCount: validIndex.declaredFileCount,
            declaredBytes: validIndex.declaredBytes,
            tokenizer: validIndex.tokenizer,
            configuration: validIndex.configuration,
            topLevelKeys: validIndex.topLevelKeys,
            containerFormatVersion: 2)
        XCTAssertFalse(DeepSeekV41GGMLProductArtifact.accepts(wrongRepoIndex))

        // Reject wrong tokenizer filename.
        let wrongTokFile = ArtifactIndexIdentity(
            shape: validIndex.shape,
            repositories: validIndex.repositories,
            format: validIndex.format,
            relationship: validIndex.relationship,
            declaredFileCount: validIndex.declaredFileCount,
            declaredBytes: validIndex.declaredBytes,
            tokenizer: ArtifactTokenizerIdentity(
                file: "tiktoken.model",
                bytes: 4_765_701,
                sha256: "19fba197a4e8c872d257272dbece70e86a1b002b8a765dce88dc855b89fade28",
                sourceRepo: DeepSeekV41GGMLProductArtifact.sourceRepository,
                sourceRevision: DeepSeekV41GGMLProductArtifact.sourceRevision,
                license: "LICENSE"),
            configuration: validIndex.configuration,
            topLevelKeys: validIndex.topLevelKeys,
            containerFormatVersion: 2)
        XCTAssertFalse(DeepSeekV41GGMLProductArtifact.accepts(wrongTokFile))
    }

    #if os(macOS)
    func testDeepSeekV41GGMLProductArtifactOpenContainerLoadTokenizerAndTamperChecks() throws {
        let root = repoRoot()
        let testBuilderURL = root.appendingPathComponent("Tools/gsq_rco/test_build_v41_gsq_artifact.py")
        guard FileManager.default.fileExists(atPath: testBuilderURL.path) else {
            throw XCTSkip("Tools/gsq_rco excluded in public export")
        }

        let workDir = try makeTempDir("v41-e2e")
        defer { try? FileManager.default.removeItem(at: workDir) }

        let pyCode = #"""
import sys
from pathlib import Path
repo_root = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
src_repo = sys.argv[3]
src_rev = sys.argv[4]
sys.path.insert(0, str(repo_root))
from Tools.gsq_rco import build_v41_gsq_artifact as builder
from Tools.gsq_rco import test_build_v41_gsq_artifact as fixture

shards, _ = fixture.create_synthetic_v41_gguf(work_dir / "src")
out_dir = work_dir / "container"
builder.build_v41_gsq_container(
    shards,
    out_dir,
    overwrite=True,
    engram_chunk_pages=1,
    source_repo=src_repo,
    source_revision=src_rev,
)
(out_dir / "LICENSE").write_text("MIT License\n", encoding="utf-8")
"""#
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        proc.arguments = [
            "-c", pyCode,
            root.path,
            workDir.path,
            DeepSeekV41GGMLProductArtifact.sourceRepository,
            DeepSeekV41GGMLProductArtifact.sourceRevision,
        ]
        let pipe = Pipe()
        proc.standardError = pipe
        proc.standardOutput = pipe
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let output = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            XCTFail("Python synthetic V4.1 container build failed (\(proc.terminationStatus)): \(output)")
            return
        }

        let containerDir = workDir.appendingPathComponent("container", isDirectory: true)
        let manifestData = try Data(contentsOf: containerDir.appendingPathComponent("manifest.json"))
        let index = try XCTUnwrap(ArtifactIndexIdentity.containerManifest(manifestData))
        XCTAssertTrue(DeepSeekV41GGMLProductArtifact.accepts(index))

        let authority = try makeAuthority(
            container: containerDir,
            beneath: workDir,
            model: .deepseekV41Flash_GSQRCO,
            repository: DeepSeekV41GGMLProductArtifact.pinnedPublication,
            index: index)

        // Open container and load tokenizer through fail-closed rooted gates.
        let container = try DeepSeekV41GGMLProductArtifact.openContainer(authority)
        XCTAssertEqual(container.manifest.source.repo, DeepSeekV41GGMLProductArtifact.sourceRepository)
        XCTAssertEqual(container.manifest.source.revision, DeepSeekV41GGMLProductArtifact.sourceRevision)

        let vocabulary = try DeepSeekV41GGMLProductArtifact.loadTokenizer(authority)
        XCTAssertEqual(vocabulary.vocabularySize, container.config.vocabularySize)
        XCTAssertEqual(
            try vocabulary.id(for: DeepSeekV41ChatControl.beginningOfSentence.rawValue),
            container.config.bosTokenID)
        XCTAssertEqual(
            try vocabulary.id(for: DeepSeekV41ChatControl.endOfSentence.rawValue),
            container.config.eosTokenID)

        // Build GGMLDialLadder directly from the opened container and verify agreement.
        let containerLadder = try GGMLDialLadder(
            container: container,
            policy: DeepSeekV41GGMLMemoryPolicy(
                maximumBufferBytes: 1 << 30,
                nonWeightGPUReserveBytes: 64 << 20))
        let cFloor = containerLadder.floorBytes(plannedPositions: 32)
        XCTAssertGreaterThan(cFloor, 0)
        XCTAssertNotNil(containerLadder.planSummary(budgetBytes: cFloor, plannedPositions: 32))
        XCTAssertNil(containerLadder.planSummary(budgetBytes: cFloor - 1, plannedPositions: 32))
        XCTAssertFalse(containerLadder.snapPoints(plannedPositions: 32).isEmpty)

        // Missing LICENSE or engram-token-map.json in verified tree must fail closed.
        let noLicense = try makeAuthority(
            container: containerDir,
            beneath: workDir,
            model: .deepseekV41Flash_GSQRCO,
            repository: DeepSeekV41GGMLProductArtifact.pinnedPublication,
            index: index,
            excludingPaths: ["LICENSE"])
        XCTAssertThrowsError(try DeepSeekV41GGMLProductArtifact.validateExecutionEvidence(noLicense))

        let noEngramMap = try makeAuthority(
            container: containerDir,
            beneath: workDir,
            model: .deepseekV41Flash_GSQRCO,
            repository: DeepSeekV41GGMLProductArtifact.pinnedPublication,
            index: index,
            excludingPaths: ["engram-token-map.json"])
        XCTAssertThrowsError(try DeepSeekV41GGMLProductArtifact.validateExecutionEvidence(noEngramMap))

        // Tampered config.json digest relative to index must fail closed.
        let tamperedIndex = ArtifactIndexIdentity(
            shape: index.shape,
            repositories: index.repositories,
            format: index.format,
            relationship: index.relationship,
            declaredFileCount: index.declaredFileCount,
            declaredBytes: index.declaredBytes,
            tokenizer: index.tokenizer,
            configuration: ArtifactConfigurationIdentity(
                file: "config.json",
                bytes: index.configuration!.bytes,
                sha256: String(repeating: "0", count: 64),
                sourceRepo: DeepSeekV41GGMLProductArtifact.sourceRepository,
                sourceRevision: DeepSeekV41GGMLProductArtifact.sourceRevision),
            topLevelKeys: index.topLevelKeys,
            containerFormatVersion: 2)
        let tamperedAuthority = try makeAuthority(
            container: containerDir,
            beneath: workDir,
            model: .deepseekV41Flash_GSQRCO,
            repository: DeepSeekV41GGMLProductArtifact.pinnedPublication,
            index: tamperedIndex)
        XCTAssertThrowsError(try DeepSeekV41GGMLProductArtifact.openContainer(tamperedAuthority))

        // Omitting source.repo / source.revision from manifest.json must fail closed
        // unconditionally in openContainer(_:).
        let strippedDir = workDir.appendingPathComponent("container-no-source-provenance", isDirectory: true)
        try FileManager.default.copyItem(at: containerDir, to: strippedDir)
        let strippedManifestURL = strippedDir.appendingPathComponent("manifest.json")
        var strippedObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try Data(contentsOf: strippedManifestURL)) as? [String: Any])
        var strippedSource = try XCTUnwrap(strippedObj["source"] as? [String: Any])
        strippedSource.removeValue(forKey: "repo")
        strippedSource.removeValue(forKey: "revision")
        strippedObj["source"] = strippedSource
        try JSONSerialization.data(withJSONObject: strippedObj).write(to: strippedManifestURL)
        let strippedAuthority = try makeAuthority(
            container: strippedDir,
            beneath: workDir,
            model: .deepseekV41Flash_GSQRCO,
            repository: DeepSeekV41GGMLProductArtifact.pinnedPublication,
            index: index)
        XCTAssertThrowsError(
            try DeepSeekV41GGMLProductArtifact.openContainer(strippedAuthority)
        ) { (error: Error) -> Void in
            guard case RunError.artifactNotReady = error else {
                return XCTFail("expected RunError.artifactNotReady when manifest omits source.repo/revision, got \(error)")
            }
        }
    }
    #endif

    // MARK: - 3. GGMLDialLadder Agreement & Monotonicity

    func testGGMLDialLadderQwen4ExactAgreementAndMonotonicity() throws {
        let census = realQwen4_35B_IQ3XXS_Census(hasMTP: true)
        let policy = Qwen4GGMLMemoryPolicy(
            name: "Mac-64GB",
            deviceCeilingBytes: 64 << 30,
            physicalMemoryBytes: 64 << 30,
            processLimitBytes: nil,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 << 30)
        let ladder = GGMLDialLadder(census: census, policy: policy)

        XCTAssertEqual(ladder.numberOfLayers, 40)
        XCTAssertEqual(ladder.maximumPositionCount, 1_048_576)
        XCTAssertNil(ladder.residencyCeilingBytes)

        let planned = 4_096
        let floor = ladder.floorBytes(plannedPositions: planned)
        let directFloor = try Qwen4GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: planned, policy: policy)
        XCTAssertEqual(floor, directFloor)

        let floorPlan = try XCTUnwrap(ladder.planSummary(budgetBytes: floor, plannedPositions: planned))
        XCTAssertLessThanOrEqual(floorPlan.requiredBytes, floor)
        XCTAssertNil(ladder.planSummary(budgetBytes: floor - 1, plannedPositions: planned))

        let allPoints = ladder.snapPoints(plannedPositions: planned, includingExpertRungs: true)
        let corePoints = ladder.snapPoints(plannedPositions: planned, includingExpertRungs: false)
        XCTAssertGreaterThan(allPoints.count, corePoints.count)
        XCTAssertGreaterThanOrEqual(corePoints.count, 3)  // Floor, Resident head, Full residency
        XCTAssertTrue(allPoints.last?.holdsAllExperts == true)

        let middleDots: [Character] = ["\u{00B7}", "\u{2022}", "\u{2219}", "\u{22C5}", "\u{30FB}"]
        var prevBytes: UInt64 = 0
        var prevSaved: UInt64 = 0
        var prevWidth = 0
        for point in allPoints {
            XCTAssertGreaterThan(point.bytes, prevBytes)
            XCTAssertGreaterThanOrEqual(point.savedBytesPerToken, prevSaved)
            XCTAssertGreaterThanOrEqual(point.expertSlabWidth, prevWidth)
            for dot in middleDots {
                XCTAssertFalse(point.label.contains(dot), "middle dot in snap point label: \(point.label)")
            }
            let verified = try XCTUnwrap(
                ladder.planSummary(budgetBytes: point.bytes, plannedPositions: planned))
            XCTAssertEqual(verified.residentWeightBytes, point.residentWeightBytes)
            XCTAssertEqual(verified.savedBytesPerToken, point.savedBytesPerToken)
            XCTAssertEqual(verified.expertSlabWidth, point.expertSlabWidth)
            XCTAssertEqual(verified.holdsAllExperts, point.holdsAllExperts)
            prevBytes = point.bytes
            prevSaved = point.savedBytesPerToken
            prevWidth = point.expertSlabWidth
        }

        // Residency ceiling filters out snap points exceeding it.
        let capBytes: UInt64 = 6 << 30
        let cappedLadder = GGMLDialLadder(
            census: census, policy: policy, residencyCeilingBytes: capBytes)
        XCTAssertEqual(cappedLadder.residencyCeilingBytes, capBytes)
        let cappedPoints = cappedLadder.snapPoints(plannedPositions: planned, includingExpertRungs: true)
        XCTAssertFalse(cappedPoints.isEmpty)
        for point in cappedPoints {
            XCTAssertLessThanOrEqual(point.bytes, capBytes)
        }

        // Reply ceiling exact boundary & monotonicity.
        XCTAssertEqual(ladder.replyCeiling(budgetBytes: floor - 1, promptTokens: planned), 0)
        let tightBudget = floor + (32 << 20)
        let widerBudget = floor + (128 << 20)
        let ceilTight = ladder.replyCeiling(budgetBytes: tightBudget, promptTokens: 512)
        let ceilWider = ladder.replyCeiling(budgetBytes: widerBudget, promptTokens: 512)
        XCTAssertGreaterThan(ceilTight, 0)
        XCTAssertGreaterThanOrEqual(ceilWider, ceilTight)
        XCTAssertNotNil(
            ladder.planSummary(budgetBytes: tightBudget, plannedPositions: 512 + ceilTight - 1))
        if 512 + ceilTight <= ladder.maximumPositionCount {
            XCTAssertNil(
                ladder.planSummary(budgetBytes: tightBudget, plannedPositions: 512 + ceilTight))
        }
        let ceilLongerPrompt = ladder.replyCeiling(budgetBytes: tightBudget, promptTokens: 1_024)
        XCTAssertLessThanOrEqual(ceilLongerPrompt, ceilTight)
    }

    func testGGMLDialLadderDeepSeekV41ExactAgreementAndMonotonicity() throws {
        let census = realV41_40L_IQ1M_Census()
        let policy = DeepSeekV41GGMLMemoryPolicy(
            name: "Mac-192GB",
            deviceCeilingBytes: 192 << 30,
            physicalMemoryBytes: 192 << 30,
            processLimitBytes: nil,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 << 30)
        let ladder = GGMLDialLadder(census: census, policy: policy)

        XCTAssertEqual(ladder.numberOfLayers, 40)
        XCTAssertEqual(ladder.maximumPositionCount, 1_048_576)

        let planned = 4_096
        let floor = ladder.floorBytes(plannedPositions: planned)
        let directFloor = try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
            census: census, plannedPositions: planned, policy: policy)
        XCTAssertEqual(floor, directFloor)
        XCTAssertNotNil(ladder.planSummary(budgetBytes: floor, plannedPositions: planned))
        XCTAssertNil(ladder.planSummary(budgetBytes: floor - 1, plannedPositions: planned))

        let allPoints = ladder.snapPoints(plannedPositions: planned, includingExpertRungs: true)
        let corePoints = ladder.snapPoints(plannedPositions: planned, includingExpertRungs: false)
        XCTAssertGreaterThan(allPoints.count, corePoints.count)
        // 4 architectural rungs: Floor, Resident dense, Resident dense + head, Full residency.
        XCTAssertEqual(corePoints.count, 4)
        XCTAssertTrue(allPoints.last?.holdsAllExperts == true)

        var prevBytes: UInt64 = 0
        var prevSaved: UInt64 = 0
        for point in allPoints {
            XCTAssertGreaterThan(point.bytes, prevBytes)
            XCTAssertGreaterThanOrEqual(point.savedBytesPerToken, prevSaved)
            let verified = try XCTUnwrap(
                ladder.planSummary(budgetBytes: point.bytes, plannedPositions: planned))
            XCTAssertEqual(verified.residentWeightBytes, point.residentWeightBytes)
            XCTAssertEqual(verified.savedBytesPerToken, point.savedBytesPerToken)
            XCTAssertEqual(verified.expertSlabWidth, point.expertSlabWidth)
            XCTAssertEqual(verified.holdsAllExperts, point.holdsAllExperts)
            prevBytes = point.bytes
            prevSaved = point.savedBytesPerToken
        }

        // Exact reply ceiling boundary on tight V4.1 budget.
        let tightBudget = floor + (64 << 20)
        let ceilTokens = ladder.replyCeiling(budgetBytes: tightBudget, promptTokens: 256)
        XCTAssertGreaterThan(ceilTokens, 0)
        XCTAssertNotNil(
            ladder.planSummary(budgetBytes: tightBudget, plannedPositions: 256 + ceilTokens - 1))
        if 256 + ceilTokens <= ladder.maximumPositionCount {
            XCTAssertNil(
                ladder.planSummary(budgetBytes: tightBudget, plannedPositions: 256 + ceilTokens))
        }
    }

    func testGGMLDialLadderCleanMappingAgreementForQwen4AndV41() throws {
        let planned = 4_096

        // 1. Qwen4 internal clean-mapped census: ladder matches planner byte-for-byte.
        let baseQ4 = realQwen4_35B_IQ3XXS_Census(hasMTP: true)
        let cleanQ4 = Qwen4GGMLMemoryCensus(
            numberOfLayers: baseQ4.numberOfLayers,
            gdnLayerCount: baseQ4.gdnLayerCount,
            qsaLayerCount: baseQ4.qsaLayerCount,
            hiddenSize: baseQ4.hiddenSize,
            vocabularySize: baseQ4.vocabularySize,
            maximumPositionCount: baseQ4.maximumPositionCount,
            hyperConnectionCount: baseQ4.hyperConnectionCount,
            hyperConnectionLowRank: baseQ4.hyperConnectionLowRank,
            linearKeyHeadCount: baseQ4.linearKeyHeadCount,
            linearValueHeadCount: baseQ4.linearValueHeadCount,
            linearKeyHeadDimension: baseQ4.linearKeyHeadDimension,
            linearValueHeadDimension: baseQ4.linearValueHeadDimension,
            linearConvolutionKernel: baseQ4.linearConvolutionKernel,
            attentionHeadCount: baseQ4.attentionHeadCount,
            keyValueHeadCount: baseQ4.keyValueHeadCount,
            attentionHeadDimension: baseQ4.attentionHeadDimension,
            rotaryDimension: baseQ4.rotaryDimension,
            indexerHeadCount: baseQ4.indexerHeadCount,
            indexerHeadDimension: baseQ4.indexerHeadDimension,
            indexerCompressRatio: baseQ4.indexerCompressRatio,
            routedExpertCount: baseQ4.routedExpertCount,
            expertsPerToken: baseQ4.expertsPerToken,
            expertIntermediateSize: baseQ4.expertIntermediateSize,
            sharedExpertIntermediateSize: baseQ4.sharedExpertIntermediateSize,
            pleEmbedDimension: baseQ4.pleEmbedDimension,
            pleConvolutionKernel: baseQ4.pleConvolutionKernel,
            ngramSize: baseQ4.ngramSize,
            ngramHeadCount: baseQ4.ngramHeadCount,
            layerDenseStreamBytes: baseQ4.layerDenseStreamBytes,
            maxDenseStreamBufferBytes: baseQ4.maxDenseStreamBufferBytes,
            finalMixerBytes: baseQ4.finalMixerBytes,
            headBufferBytes: baseQ4.headBufferBytes,
            headRowBytes: baseQ4.headRowBytes,
            embeddingRowBytes: baseQ4.embeddingRowBytes,
            engramPageBytes: baseQ4.engramPageBytes,
            engramFileBytes: baseQ4.engramFileBytes,
            expertBundleStridesByLayer: baseQ4.expertBundleStridesByLayer,
            hasPLE: baseQ4.hasPLE,
            hasMTP: baseQ4.hasMTP,
            mtpDenseStreamBytes: baseQ4.mtpDenseStreamBytes,
            mapsCleanResidentWeights: true)
        let q4Policy = Qwen4GGMLMemoryPolicy(
            name: "Mac-64GB",
            deviceCeilingBytes: 64 << 30,
            physicalMemoryBytes: 64 << 30,
            processLimitBytes: nil,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 4 << 30)
        let q4Ladder = GGMLDialLadder(census: cleanQ4, policy: q4Policy)
        let q4Floor = q4Ladder.floorBytes(plannedPositions: planned)
        XCTAssertEqual(
            q4Floor,
            try Qwen4GGMLMemoryPlan.minimumFloorBytes(
                census: cleanQ4, plannedPositions: planned, policy: q4Policy))
        XCTAssertNotNil(q4Ladder.planSummary(budgetBytes: q4Floor, plannedPositions: planned))
        XCTAssertNil(q4Ladder.planSummary(budgetBytes: q4Floor - 1, plannedPositions: planned))

        let q4Plan4GB = try Qwen4GGMLMemoryPlan.plan(
            census: cleanQ4, budgetBytes: 4_000_000_000,
            plannedPositions: planned, policy: q4Policy)
        let q4Summary4GB = try XCTUnwrap(
            q4Ladder.planSummary(budgetBytes: 4_000_000_000, plannedPositions: planned))
        XCTAssertEqual(q4Summary4GB.cleanMappedResidentBytes, q4Plan4GB.cleanMappedResidentBytes)
        XCTAssertGreaterThan(q4Summary4GB.cleanMappedResidentBytes, 1_900_000_000)
        XCTAssertEqual(q4Summary4GB.expertSlabWidth, q4Plan4GB.expertSlabWidth)
        XCTAssertEqual(q4Summary4GB.requiredBytes, q4Plan4GB.requiredBytes)
        XCTAssertEqual(q4Summary4GB.totalResidentMetalBytes, q4Plan4GB.totalResidentMetalBytes)

        let q4Snaps = q4Ladder.snapPoints(plannedPositions: planned, includingExpertRungs: true)
        XCTAssertTrue(q4Snaps.last?.holdsAllExperts == true)
        let q4FloorSummary = try XCTUnwrap(
            q4Ladder.planSummary(budgetBytes: q4Floor, plannedPositions: planned))
        XCTAssertTrue(q4FloorSummary.residentHead, "clean-mapped Qwen4 floor should hold resident head")
        XCTAssertFalse(
            q4Snaps.contains { (point: GGMLDialSnapPoint) -> Bool in point.label == "Resident output head" },
            "must not emit mislabeled 'Resident output head' snap point when Floor already holds resident head")
        var prevQ4: UInt64 = 0
        var prevQ4Summary: GGMLDialPlanSummary?
        for point in q4Snaps {
            XCTAssertGreaterThan(point.bytes, prevQ4)
            let s = try XCTUnwrap(q4Ladder.planSummary(budgetBytes: point.bytes, plannedPositions: planned))
            XCTAssertEqual(s.expertSlabWidth, point.expertSlabWidth)
            XCTAssertEqual(s.holdsAllExperts, point.holdsAllExperts)
            if let prev = prevQ4Summary {
                XCTAssertTrue(
                    s.residentDenseStreams != prev.residentDenseStreams
                        || s.residentHead != prev.residentHead
                        || s.expertSlabWidth > prev.expertSlabWidth,
                    "snap point '\(point.label)' must strictly advance residency over previous point")
            }
            prevQ4 = point.bytes
            prevQ4Summary = s
        }

        // 2. DeepSeek V4.1 internal clean-mapped census: ladder matches planner byte-for-byte.
        let baseV41 = realV41_40L_IQ1M_Census()
        let cleanV41 = DeepSeekV41GGMLMemoryCensus(
            numberOfLayers: baseV41.numberOfLayers,
            hiddenSize: baseV41.hiddenSize,
            vocabularySize: baseV41.vocabularySize,
            maximumPositionCount: baseV41.maximumPositionCount,
            hyperConnectionMultiplicity: baseV41.hyperConnectionMultiplicity,
            numberOfAttentionHeads: baseV41.numberOfAttentionHeads,
            attentionHeadDimension: baseV41.attentionHeadDimension,
            ropeHeadDimension: baseV41.ropeHeadDimension,
            queryLowRank: baseV41.queryLowRank,
            outputGroups: baseV41.outputGroups,
            outputLowRank: baseV41.outputLowRank,
            slidingWindow: baseV41.slidingWindow,
            kvSourceRatios: baseV41.kvSourceRatios,
            indexSourceRatios: baseV41.indexSourceRatios,
            indexHeadCount: baseV41.indexHeadCount,
            indexHeadDimension: baseV41.indexHeadDimension,
            indexTopK: baseV41.indexTopK,
            routedExpertCount: baseV41.routedExpertCount,
            expertsPerToken: baseV41.expertsPerToken,
            expertIntermediateSize: baseV41.expertIntermediateSize,
            engramLayerCount: baseV41.engramLayerCount,
            engramMaximumNGramSize: baseV41.engramMaximumNGramSize,
            engramHeadCount: baseV41.engramHeadCount,
            engramHeadDimension: baseV41.engramHeadDimension,
            layerDenseStreamBytes: baseV41.layerDenseStreamBytes,
            maxLayerDenseStreamBytes: baseV41.maxLayerDenseStreamBytes,
            globalNormStreamBytes: baseV41.globalNormStreamBytes,
            headBufferBytes: baseV41.headBufferBytes,
            headRowBytes: baseV41.headRowBytes,
            embeddingRowBytes: baseV41.embeddingRowBytes,
            engramPageBytes: baseV41.engramPageBytes,
            engramFileBytes: baseV41.engramFileBytes,
            expertBundleStridesByLayer: baseV41.expertBundleStridesByLayer,
            mapsCleanResidentWeights: true)
        let v41Policy = DeepSeekV41GGMLMemoryPolicy(
            name: "Mac-192GB",
            deviceCeilingBytes: 192 << 30,
            physicalMemoryBytes: 192 << 30,
            processLimitBytes: nil,
            residencyCeilingBytes: nil,
            maximumBufferBytes: 8 << 30)
        let v41Ladder = GGMLDialLadder(census: cleanV41, policy: v41Policy)
        let v41Floor = v41Ladder.floorBytes(plannedPositions: planned)
        XCTAssertEqual(
            v41Floor,
            try DeepSeekV41GGMLMemoryPlan.minimumFloorBytes(
                census: cleanV41, plannedPositions: planned, policy: v41Policy))
        XCTAssertNotNil(v41Ladder.planSummary(budgetBytes: v41Floor, plannedPositions: planned))
        XCTAssertNil(v41Ladder.planSummary(budgetBytes: v41Floor - 1, plannedPositions: planned))

        let v41Plan20GB = try DeepSeekV41GGMLMemoryPlan.plan(
            census: cleanV41, budgetBytes: 20_000_000_000,
            plannedPositions: planned, policy: v41Policy)
        let v41Summary20GB = try XCTUnwrap(
            v41Ladder.planSummary(budgetBytes: 20_000_000_000, plannedPositions: planned))
        XCTAssertEqual(v41Summary20GB.cleanMappedResidentBytes, v41Plan20GB.cleanMappedResidentBytes)
        XCTAssertGreaterThan(v41Summary20GB.cleanMappedResidentBytes, 5_500_000_000)
        XCTAssertEqual(v41Summary20GB.expertSlabWidth, v41Plan20GB.expertSlabWidth)
        XCTAssertEqual(v41Summary20GB.requiredBytes, v41Plan20GB.requiredBytes)
        XCTAssertEqual(v41Summary20GB.totalResidentMetalBytes, v41Plan20GB.totalResidentMetalBytes)

        let v41Snaps = v41Ladder.snapPoints(plannedPositions: planned, includingExpertRungs: true)
        XCTAssertTrue(v41Snaps.last?.holdsAllExperts == true)
        let v41FloorSummary = try XCTUnwrap(
            v41Ladder.planSummary(budgetBytes: v41Floor, plannedPositions: planned))
        XCTAssertTrue(v41FloorSummary.residentDenseStreams)
        XCTAssertTrue(v41FloorSummary.residentHead)
        XCTAssertFalse(
            v41Snaps.contains { (point: GGMLDialSnapPoint) -> Bool in
                point.label == "Resident dense layers"
                    || point.label == "Resident dense layers and output head"
            },
            "must not emit spurious dense/head snap points when Floor already holds resident dense + head")
        var prevV41: UInt64 = 0
        var prevV41Summary: GGMLDialPlanSummary?
        for point in v41Snaps {
            XCTAssertGreaterThan(point.bytes, prevV41)
            let s = try XCTUnwrap(v41Ladder.planSummary(budgetBytes: point.bytes, plannedPositions: planned))
            XCTAssertEqual(s.expertSlabWidth, point.expertSlabWidth)
            XCTAssertEqual(s.holdsAllExperts, point.holdsAllExperts)
            if let prev = prevV41Summary {
                XCTAssertTrue(
                    s.residentDenseStreams != prev.residentDenseStreams
                        || s.residentHead != prev.residentHead
                        || s.expertSlabWidth > prev.expertSlabWidth,
                    "snap point '\(point.label)' must strictly advance residency over previous point")
            }
            prevV41 = point.bytes
            prevV41Summary = s
        }
    }

    // MARK: - 4. Configurable Runner Capabilities & Validation

    func testRunnersSupportConfigurableModelLayoutAndDraftHead() throws {
        // Default initializers preserve backward-compatible identities.
        let defaultQwen4 = Qwen4GGMLDecodeRunner()
        XCTAssertEqual(defaultQwen4.capabilities.model, .qwen4_35BA3B)
        XCTAssertEqual(defaultQwen4.capabilities.layout, .qwen4Container)
        XCTAssertTrue(defaultQwen4.capabilities.hasDraftHead)
        XCTAssertFalse(defaultQwen4.capabilities.requiresMLX)

        var noMTPPolicy = Qwen4GGMLMemoryPolicy.current
        noMTPPolicy.enableMTP = false
        let noMTPQwen4 = Qwen4GGMLDecodeRunner(policy: noMTPPolicy)
        XCTAssertFalse(noMTPQwen4.capabilities.hasDraftHead)

        let productQwen4 = Qwen4GGMLDecodeRunner(
            model: .qwen4_35BA3B_GSQRCO,
            layout: .qwen4GGMLContainer)
        XCTAssertEqual(productQwen4.capabilities.model, .qwen4_35BA3B_GSQRCO)
        XCTAssertEqual(productQwen4.capabilities.layout, .qwen4GGMLContainer)
        XCTAssertTrue(productQwen4.capabilities.hasDraftHead)

        let defaultV41 = DeepSeekV41GGMLDecodeRunner()
        XCTAssertEqual(defaultV41.capabilities.model, .deepseekV41Flash)
        XCTAssertEqual(defaultV41.capabilities.layout, .v41FlashUnitBundle)
        XCTAssertFalse(defaultV41.capabilities.hasDraftHead)
        XCTAssertFalse(defaultV41.capabilities.requiresMLX)

        let productV41 = DeepSeekV41GGMLDecodeRunner(
            model: .deepseekV41Flash_GSQRCO,
            layout: .v41FlashGGMLContainer)
        XCTAssertEqual(productV41.capabilities.model, .deepseekV41Flash_GSQRCO)
        XCTAssertEqual(productV41.capabilities.layout, .v41FlashGGMLContainer)

        // Mismatched model ID in RunRequest is refused by validate(_:).
        let dummyRoot = URL(fileURLWithPath: "/tmp/nonexistent-ggml-dir")
        let mismatchedQwen4Request = RunRequest(
            model: .qwen4_35BA3B,
            artifact: ArtifactReference(root: dummyRoot),
            prompt: .tokenIDs([1, 2, 3]),
            memoryBudgetBytes: 4_000_000_000,
            maximumNewTokens: 4,
            workingDirectory: dummyRoot)
        XCTAssertThrowsError(try productQwen4.validate(mismatchedQwen4Request))

        let mismatchedV41Request = RunRequest(
            model: .deepseekV41Flash,
            artifact: ArtifactReference(root: dummyRoot),
            prompt: .tokenIDs([1, 2, 3]),
            memoryBudgetBytes: 4_000_000_000,
            maximumNewTokens: 4,
            workingDirectory: dummyRoot)
        XCTAssertThrowsError(try productV41.validate(mismatchedV41Request))

        // GSQ-RCO product runners must refuse runtimeAuthority == nil even when
        // config.json and manifest.json exist on disk.
        let unverifiedDir = try makeTempDir("unverified-gsq")
        defer { try? FileManager.default.removeItem(at: unverifiedDir) }
        try Data("{}".utf8).write(to: unverifiedDir.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: unverifiedDir.appendingPathComponent("manifest.json"))

        let unverifiedQwen4Request = RunRequest(
            model: .qwen4_35BA3B_GSQRCO,
            artifact: ArtifactReference(root: unverifiedDir, runtimeAuthority: nil),
            prompt: .tokenIDs([1, 2, 3]),
            memoryBudgetBytes: 4_000_000_000,
            maximumNewTokens: 4,
            workingDirectory: unverifiedDir)
        XCTAssertThrowsError(
            try productQwen4.validate(unverifiedQwen4Request)
        ) { (error: Error) -> Void in
            guard case RunError.artifactNotReady = error else {
                return XCTFail("expected RunError.artifactNotReady for Qwen4 GSQ-RCO without authority, got \(error)")
            }
        }

        let unverifiedV41Request = RunRequest(
            model: .deepseekV41Flash_GSQRCO,
            artifact: ArtifactReference(root: unverifiedDir, runtimeAuthority: nil),
            prompt: .tokenIDs([1, 2, 3]),
            memoryBudgetBytes: 4_000_000_000,
            maximumNewTokens: 4,
            workingDirectory: unverifiedDir)
        XCTAssertThrowsError(
            try productV41.validate(unverifiedV41Request)
        ) { (error: Error) -> Void in
            guard case RunError.artifactNotReady = error else {
                return XCTFail("expected RunError.artifactNotReady for V4.1 GSQ-RCO without authority, got \(error)")
            }
        }
    }

    // MARK: - 5. Zero MLX Import Boundary

    func testGGMLProductWiringFilesHaveZeroMLXImports() throws {
        let root = repoRoot()
        let files = [
            "Sources/MinirunRunners/Qwen4GGMLProductArtifact.swift",
            "Sources/MinirunRunners/DeepSeekV41GGMLProductArtifact.swift",
            "Sources/MinirunRunners/GGMLDialLadder.swift",
            "Sources/MinirunRunners/Qwen4GGMLDecodeRunner.swift",
            "Sources/MinirunRunners/DeepSeekV41GGMLDecodeRunner.swift",
            "Sources/MinirunRunners/Qwen4GGMLMemoryPlan.swift",
            "Sources/MinirunRunners/DeepSeekV41GGMLMemoryPlan.swift",
        ]
        for relative in files {
            let source = try String(contentsOf: root.appendingPathComponent(relative), encoding: .utf8)
            XCTAssertFalse(
                source.contains("import MLX"),
                "\(relative) must not import MLX or MLXBridge")
        }
    }
}

import Foundation
import XCTest

@testable import MinirunKit

final class GSQRCOProductCatalogTests: XCTestCase {
    private static let qwen4PubRepo = "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun"
    private static let qwen4PubRev = "e5388744aa4ff33ef1fd043580a700fc227bddeb"
    private static let qwen4SrcRepo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    private static let qwen4SrcRev = "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"
    private static let qwen4TokenizerSHA256 =
        "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"

    private static let v41PubRepo = "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun"
    private static let v41PubRev = "80acb7eaedd1c3e63cf27942c066a0f1cea59364"
    private static let v41SrcRepo = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    private static let v41SrcRev = "02631ea947c2548e52b520d72a8fe63d43804bf5"
    private static let v41ConfigSHA256 =
        "692e6a86ee808cc173ea44ba3b05280fe72656fef95487d6612d5aa49dabde41"
    private static let v41TokenizerSHA256 =
        "19fba197a4e8c872d257272dbece70e86a1b002b8a765dce88dc855b89fade28"

    func testBundledCatalogCarriesBothPinnedGSQRCOEntries() throws {
        let qwen4 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.qwen4_35BA3B_GSQRCO))
        XCTAssertEqual(qwen4.id, ModelID("qwen4-35b-a3b-gsq-rco"))
        XCTAssertEqual(qwen4.displayName, "Qwen4 35B-A3B")
        XCTAssertEqual(qwen4.precisionTag, "3-bit (GSQ-RCO IQ3_XXS)")
        XCTAssertEqual(qwen4.compactName, "Qwen4 35B-A3B (GSQ-RCO IQ3_XXS)")
        XCTAssertEqual(qwen4.architecture, .qwen4MoE)
        XCTAssertEqual(qwen4.layout, .qwen4GGMLContainer)
        XCTAssertEqual(
            qwen4.source.repo,
            HuggingFaceRepoRef(repoID: Self.qwen4PubRepo, revision: Self.qwen4PubRev))
        XCTAssertEqual(qwen4.payloadBytes, 37_460_971_520)
        XCTAssertEqual(qwen4.metadataBytes, 5_405_641)
        XCTAssertEqual(qwen4.payloadFileCount, 85)
        XCTAssertEqual(qwen4.metadataFileCount, 8)
        XCTAssertEqual(qwen4.largestFileBytes, 21_845_839_872)
        XCTAssertEqual(qwen4.minimumBudgetBytes, 2_300_000_000)
        XCTAssertEqual(qwen4.runner, .decodeRunner)
        XCTAssertEqual(qwen4.licenseName, "Apache-2.0 (repository tag license:apache-2.0)")
        XCTAssertTrue(qwen4.licenseAcknowledgementRequired)

        let v41 = try XCTUnwrap(ModelCatalog.bundled.descriptor(.deepseekV41Flash_GSQRCO))
        XCTAssertEqual(v41.id, ModelID("deepseek-v41-flash-gsq-rco"))
        XCTAssertEqual(v41.displayName, "DeepSeek V4.1 Flash 1214")
        XCTAssertEqual(v41.precisionTag, "2-bit (GSQ-RCO IQ1_M)")
        XCTAssertEqual(v41.compactName, "DeepSeek V4.1 Flash 1214 (GSQ-RCO IQ1_M)")
        XCTAssertEqual(v41.architecture, .deepseekV41FlashMoE)
        XCTAssertEqual(v41.layout, .v41FlashGGMLContainer)
        XCTAssertEqual(
            v41.source.repo,
            HuggingFaceRepoRef(repoID: Self.v41PubRepo, revision: Self.v41PubRev))
        XCTAssertEqual(v41.payloadBytes, 233_431_220_224)
        XCTAssertEqual(v41.metadataBytes, 6_445_267)
        XCTAssertEqual(v41.payloadFileCount, 85)
        XCTAssertEqual(v41.metadataFileCount, 8)
        XCTAssertEqual(v41.largestFileBytes, 56_176_173_056)
        XCTAssertEqual(v41.minimumBudgetBytes, 3_410_000_000)
        XCTAssertEqual(v41.runner, .decodeRunner)
        XCTAssertEqual(v41.licenseName, "MIT (repository tag license:mit)")
        XCTAssertTrue(v41.licenseAcknowledgementRequired)

        // Recognized repos map automatically picks up both entries from ModelCatalog.bundled.
        XCTAssertEqual(HuggingFaceCatalogSource.recognizedRepos[Self.qwen4PubRepo], .qwen4_35BA3B_GSQRCO)
        XCTAssertEqual(HuggingFaceCatalogSource.recognizedRepos[Self.v41PubRepo], .deepseekV41Flash_GSQRCO)

        // App-visible text carries no middle dots.
        let middleDots: [Character] = ["\u{00B7}", "\u{2022}", "\u{2219}", "\u{22C5}", "\u{30FB}"]
        for descriptor in [qwen4, v41] {
            let texts = [descriptor.displayName, descriptor.licenseName] + descriptor.notes
            for text in texts {
                for dot in middleDots {
                    XCTAssertFalse(text.contains(dot), "middle dot found in: \(text)")
                }
            }
        }
    }

    func testRepoFileClassificationClassifiesGSQRCOExtensionsAsPayload() {
        let payloads = [
            "layer00/layer00-experts.expb",
            "layer00/layer00-deterministic.bin",
            "mtp00/mtp00-experts.expb",
            "mtp00/mtp00-deterministic.bin",
            "ple01/ple01-ngram.rowpage",
            "engram01/engram01-table.engrampage",
            "engram14/engram14-table.engrampage",
            "global00/global00-head.bin",
            "global00/global00-embedding.bin",
            "global00/global00-deterministic.bin",
        ]
        for path in payloads {
            XCTAssertTrue(
                RepoFileClassification.isPayload(path: path),
                "expected payload classification for \(path)")
        }

        let metadata = [
            "manifest.json",
            "config.json",
            "tiktoken.model",
            "tokenizer.json",
            "tokenizer_config.json",
            "engram-token-map.json",
            "LICENSE",
            "README.md",
            ".gitattributes",
        ]
        for path in metadata {
            XCTAssertFalse(
                RepoFileClassification.isPayload(path: path),
                "expected metadata classification for \(path)")
        }

        // Exact 93-file V4.1 GSQ-RCO tree shape -> 85 payload, 8 metadata.
        var v41Tree: [String] = []
        for layer in 0..<40 {
            let unit = String(format: "layer%02d", layer)
            v41Tree.append("\(unit)/\(unit)-experts.expb")
            v41Tree.append("\(unit)/\(unit)-deterministic.bin")
        }
        v41Tree.append(contentsOf: [
            "engram01/engram01-table.engrampage",
            "engram14/engram14-table.engrampage",
            "global00/global00-deterministic.bin",
            "global00/global00-embedding.bin",
            "global00/global00-head.bin",
            "manifest.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "engram-token-map.json",
            "LICENSE",
            "README.md",
            ".gitattributes",
        ])
        XCTAssertEqual(v41Tree.count, 93)
        XCTAssertEqual(v41Tree.filter({ (path: String) -> Bool in RepoFileClassification.isPayload(path: path) }).count, 85)
        XCTAssertEqual(v41Tree.filter({ (path: String) -> Bool in !RepoFileClassification.isPayload(path: path) }).count, 8)
    }

    func testContainerManifestParsesV41GGMLV2AndQwen4GGMLV3() throws {
        let v41ManifestObj: [String: Any] = [
            "format": "v41_flash_layer_streams",
            "format_version": 2,
            "layout": "gguf",
            "source": [
                "repo": Self.v41SrcRepo,
                "revision": Self.v41SrcRev,
                "architecture": "deepseek41",
            ],
            "files": [
                "layer00/layer00-experts.expb": ["bytes": 1_048_576],
                "engram01/engram01-table.engrampage": ["bytes": 2_097_152],
                "global00/global00-head.bin": ["bytes": 524_288],
            ],
            "metadata_files": [
                "config.json": ["bytes": 3_642, "sha256": Self.v41ConfigSHA256],
                "tokenizer.json": ["bytes": 4_765_701, "sha256": Self.v41TokenizerSHA256],
            ],
        ]
        let v41Data = try JSONSerialization.data(withJSONObject: v41ManifestObj)
        let v41Identity = try XCTUnwrap(ArtifactIndexIdentity.containerManifest(v41Data))
        XCTAssertEqual(v41Identity.shape, .singleSourceUnits)
        XCTAssertEqual(v41Identity.format, "v41_flash_layer_streams")
        XCTAssertEqual(v41Identity.relationship, "byte-preserving repack")
        XCTAssertEqual(v41Identity.containerFormatVersion, 2)
        XCTAssertEqual(v41Identity.declaredFileCount, 3)
        XCTAssertEqual(v41Identity.declaredBytes, 1_048_576 + 2_097_152 + 524_288)
        XCTAssertEqual(
            v41Identity.repositories,
            [ArtifactSourceRepo(repoID: Self.v41SrcRepo, revision: Self.v41SrcRev)])
        XCTAssertEqual(v41Identity.configuration?.file, "config.json")
        XCTAssertEqual(v41Identity.configuration?.bytes, 3_642)
        XCTAssertEqual(v41Identity.configuration?.sha256, Self.v41ConfigSHA256)
        XCTAssertEqual(v41Identity.tokenizer?.file, "tokenizer.json")
        XCTAssertEqual(v41Identity.tokenizer?.bytes, 4_765_701)
        XCTAssertEqual(v41Identity.tokenizer?.sha256, Self.v41TokenizerSHA256)
        XCTAssertEqual(v41Identity.tokenizer?.license, "LICENSE")

        // Fail-closed rejections for V4.1 v2 container manifest.
        var badVersion = v41ManifestObj
        badVersion["format_version"] = 1
        XCTAssertNil(
            ArtifactIndexIdentity.containerManifest(
                try JSONSerialization.data(withJSONObject: badVersion)))

        var badLayout = v41ManifestObj
        badLayout["layout"] = "mlx"
        XCTAssertNil(
            ArtifactIndexIdentity.containerManifest(
                try JSONSerialization.data(withJSONObject: badLayout)))

        var missingTokenizer = v41ManifestObj
        missingTokenizer["metadata_files"] = [
            "config.json": ["bytes": 3_642, "sha256": Self.v41ConfigSHA256]
        ]
        XCTAssertNil(
            ArtifactIndexIdentity.containerManifest(
                try JSONSerialization.data(withJSONObject: missingTokenizer)))

        var missingSourceRepo = v41ManifestObj
        missingSourceRepo["source"] = ["architecture": "deepseek41"]
        XCTAssertNil(
            ArtifactIndexIdentity.containerManifest(
                try JSONSerialization.data(withJSONObject: missingSourceRepo)))

        // Qwen4 v3 container manifest.
        let qwen4ManifestObj: [String: Any] = [
            "format": "qwen4_moe_container",
            "format_version": 3,
            "source": [
                "repo": Self.qwen4SrcRepo,
                "revision": Self.qwen4SrcRev,
                "layout": "gguf",
            ],
            "files": [
                "layer00/layer00-experts.expb": ["bytes": 65_536],
                "ple01/ple01-ngram.rowpage": ["bytes": 131_072],
            ],
            "metadata_files": [
                "config.json": ["bytes": 2_048, "sha256": String(repeating: "a", count: 64)],
                "tiktoken.model": ["bytes": 4_827_458, "sha256": Self.qwen4TokenizerSHA256],
            ],
        ]
        let qwen4Data = try JSONSerialization.data(withJSONObject: qwen4ManifestObj)
        let qwen4Identity = try XCTUnwrap(ArtifactIndexIdentity.containerManifest(qwen4Data))
        XCTAssertEqual(qwen4Identity.shape, .singleSourceUnits)
        XCTAssertEqual(qwen4Identity.format, "qwen4_moe_container")
        XCTAssertEqual(qwen4Identity.relationship, "byte-preserving repack")
        XCTAssertEqual(qwen4Identity.containerFormatVersion, 3)
        XCTAssertEqual(qwen4Identity.declaredFileCount, 2)
        XCTAssertEqual(qwen4Identity.declaredBytes, 65_536 + 131_072)
        XCTAssertEqual(qwen4Identity.tokenizer?.file, "tiktoken.model")
        XCTAssertEqual(qwen4Identity.tokenizer?.bytes, 4_827_458)
        XCTAssertEqual(qwen4Identity.tokenizer?.sha256, Self.qwen4TokenizerSHA256)
        XCTAssertEqual(qwen4Identity.tokenizer?.license, "LICENSE")

        // Upstream matcher identifies both GSQ-RCO models.
        let matcher = ArtifactIdentityMatcher(catalog: ModelCatalog.bundled)
        XCTAssertEqual(matcher.match(qwen4Identity), .qwen4_35BA3B_GSQRCO)
        XCTAssertEqual(matcher.match(v41Identity), .deepseekV41Flash_GSQRCO)

        // ArtifactLocator discovers both containers on disk from manifest.json alone.
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("minirun-gsq-locator-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let qwenDir = root.appendingPathComponent("qwen4-gsq", isDirectory: true)
        let v41Dir = root.appendingPathComponent("v41-gsq", isDirectory: true)
        try FileManager.default.createDirectory(at: qwenDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: v41Dir, withIntermediateDirectories: true)
        try qwen4Data.write(to: qwenDir.appendingPathComponent("manifest.json"))
        try v41Data.write(to: v41Dir.appendingPathComponent("manifest.json"))

        let locator = ArtifactLocator(catalog: ModelCatalog.bundled)
        let scan = locator.scan(root)
        let discoveredModels = Set(scan.artifacts.compactMap(\.model))
        XCTAssertEqual(discoveredModels, [.qwen4_35BA3B_GSQRCO, .deepseekV41Flash_GSQRCO])
    }
}

import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

/// The upstream repository and commit a DeepSeek-V4.1 GGML container repacks.
public struct DeepSeekV41GGMLContainerSource: Sendable, Equatable {
    public let repository: String
    public let revision: String

    public init(repository: String, revision: String) {
        self.repository = repository
        self.revision = revision
    }

    func names(repository: String, revision: String?) -> Bool {
        repository.caseInsensitiveCompare(self.repository) == .orderedSame
            && revision == self.revision
    }
}

/// Fail-closed execution gate and rooted container/vocabulary opener for the
/// published DeepSeek-V4.1-Flash-1214 GSQ-RCO (`IQ1_M` + `Engram-IQ4_NL`)
/// `format_version: 2` (`layout: "gguf"`) container.
///
/// Mirrors ``Qwen4GGMLProductArtifact`` with zero MLX dependency: every file is
/// opened beneath the held ``ArtifactRuntimeAuthority``, bound to the pinned
/// publication commit, upstream source repository/commit, sealed `config.json`
/// and `tokenizer.json`, `engram-token-map.json`, and verified `LICENSE`.
public enum DeepSeekV41GGMLProductArtifact {
    public static let publicationRepository =
        "nanguoyu/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-minirun"
    public static let pinnedRevision = "80acb7eaedd1c3e63cf27942c066a0f1cea59364"
    public static let sourceRepository = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
    public static let sourceRevision = "02631ea947c2548e52b520d72a8fe63d43804bf5"

    public static let format = DeepSeekV41GGMLManifest.format
    public static let containerFormatVersion = DeepSeekV41GGMLManifest.formatVersion
    public static let relationship = "byte-preserving repack"
    public static let manifestFile = "manifest.json"
    public static let configurationFile = "config.json"
    public static let tokenizerFile = "tokenizer.json"
    public static let engramTokenMapFile = "engram-token-map.json"
    public static let licenseFile = "LICENSE"

    public static var pinnedSource: DeepSeekV41GGMLContainerSource {
        DeepSeekV41GGMLContainerSource(repository: sourceRepository, revision: sourceRevision)
    }

    public static var pinnedPublication: HuggingFaceRepoRef {
        HuggingFaceRepoRef(repoID: publicationRepository, revision: pinnedRevision)
    }

    /// Structural gate from the parsed `manifest.json` identity alone, before
    /// any file is opened.
    public static func accepts(
        _ index: ArtifactIndexIdentity,
        source: DeepSeekV41GGMLContainerSource = pinnedSource
    ) -> Bool {
        guard index.shape == .singleSourceUnits,
            index.format == format,
            index.containerFormatVersion == containerFormatVersion,
            index.relationship == relationship,
            (index.declaredFileCount ?? 0) > 0,
            (index.declaredBytes ?? 0) > 0,
            index.repositories.count == 1,
            source.names(
                repository: index.repositories[0].repoID,
                revision: index.repositories[0].revision),
            let configuration = index.configuration,
            configuration.file == configurationFile,
            source.names(
                repository: configuration.sourceRepo,
                revision: configuration.sourceRevision),
            let tokenizer = index.tokenizer,
            tokenizer.file == tokenizerFile,
            tokenizer.license == licenseFile,
            tokenizer.bytes > 0,
            source.names(
                repository: tokenizer.sourceRepo,
                revision: tokenizer.sourceRevision)
        else { return false }
        return true
    }

    /// Verifies that `authority` holds complete verification evidence for
    /// `.deepseekV41Flash_GSQRCO` at the pinned publication commit and carries
    /// every required rooted metadata file (`manifest.json`, `config.json`,
    /// `tokenizer.json`, `engram-token-map.json`, `LICENSE`).
    public static func validateExecutionEvidence(
        _ authority: ArtifactRuntimeAuthority,
        source: DeepSeekV41GGMLContainerSource = pinnedSource,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws {
        let evidence = authority.evidence
        guard evidence.model == .deepseekV41Flash_GSQRCO else {
            throw RunError.artifactNotReady(
                "verification evidence belongs to \(evidence.model), not DeepSeek V4.1 Flash GSQ-RCO")
        }
        guard
            evidence.repository.repoID.caseInsensitiveCompare(publication.repoID) == .orderedSame,
            evidence.repository.revision == publication.revision,
            evidence.repository.isPinnedCommit
        else {
            throw RunError.artifactNotReady(
                "\(evidence.repository.repoID)@\(evidence.repository.revision) is not "
                    + "\(publication.repoID)@\(publication.revision), the DeepSeek V4.1 GSQ-RCO "
                    + "publication this build runs")
        }
        guard accepts(evidence.index, source: source),
            let tokenizer = evidence.index.tokenizer
        else {
            throw RunError.artifactLayoutMismatch(
                expected: .v41FlashGGMLContainer, atPath: authority.rootURL.path)
        }
        let paths = Set(authority.verifiedRepositoryPaths)
        let required = [
            manifestFile, configurationFile, tokenizer.file, engramTokenMapFile, tokenizer.license,
        ]
        if let missing = required.first(where: { (path: String) -> Bool in !paths.contains(path) }) {
            throw RunError.artifactNotReady(
                "the fully verified tree omits \(missing), which a DeepSeek V4.1 GSQ-RCO run opens")
        }
    }

    /// Opens ``DeepSeekV41GGMLContainer`` strictly beneath the held verified
    /// root, unconditionally checks `manifest.source.repo`/`revision`, and
    /// validates the live root binding.
    public static func openContainer(
        _ authority: ArtifactRuntimeAuthority,
        source: DeepSeekV41GGMLContainerSource = pinnedSource,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws -> DeepSeekV41GGMLContainer {
        try validateExecutionEvidence(authority, source: source, publication: publication)
        guard let identity = authority.evidence.index.configuration else {
            throw RunError.artifactNotReady(
                "the container states no DeepSeek V4.1 GSQ-RCO configuration")
        }
        let configuration = try verifiedData(
            file: identity.file,
            expectedBytes: identity.bytes,
            expectedSHA256: identity.sha256,
            beneath: authority,
            maximumBytes: 4 << 20)
        let manifest = try authority.openFile(manifestFile).readAll(maximumBytes: 64 << 20)
        let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) { (path: String) throws -> Int32 in
            try authority.openFileDescriptor(path)
        }
        let container = try DeepSeekV41GGMLContainer(
            config: configuration,
            manifest: manifest,
            fileAccess: access,
            referencePrefix: "",
            storageDirectory: authority.rootURL)
        guard let manifestRepo = container.manifest.source.repo,
            source.names(repository: manifestRepo, revision: container.manifest.source.revision)
        else {
            throw RunError.artifactNotReady(
                "manifest.json names \(container.manifest.source.repo ?? "<missing>")@"
                    + "\(container.manifest.source.revision ?? "<missing>"), not the source its evidence states")
        }
        try authority.validateCurrentBinding()
        return container
    }

    /// Loads the rooted verified `tokenizer.json` into ``DeepSeekV4Vocabulary``,
    /// checks `LICENSE` identity, verifies `vocabularySize` and `bos`/`eos`
    /// controls against `config.json`, and validates the live root binding.
    public static func loadTokenizer(
        _ authority: ArtifactRuntimeAuthority,
        source: DeepSeekV41GGMLContainerSource = pinnedSource,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws -> DeepSeekV4Vocabulary {
        try validateExecutionEvidence(authority, source: source, publication: publication)
        guard let configIdentity = authority.evidence.index.configuration else {
            throw RunError.artifactNotReady(
                "the container states no DeepSeek V4.1 GSQ-RCO configuration")
        }
        guard let tokenizerIdentity = authority.evidence.index.tokenizer else {
            throw RunError.artifactNotReady(
                "the container states no DeepSeek V4.1 GSQ-RCO tokenizer")
        }
        let configData = try verifiedData(
            file: configIdentity.file,
            expectedBytes: configIdentity.bytes,
            expectedSHA256: configIdentity.sha256,
            beneath: authority,
            maximumBytes: 4 << 20)
        let config = try DeepSeekV41Config(ggufConfigJSON: configData)

        let tokenizerData = try verifiedData(
            file: tokenizerIdentity.file,
            expectedBytes: tokenizerIdentity.bytes,
            expectedSHA256: tokenizerIdentity.sha256,
            beneath: authority,
            maximumBytes: 32 << 20)
        let licence = try authority.openFile(tokenizerIdentity.license)
        try licence.validateCurrentIdentity()

        let vocabulary = try DeepSeekV4Vocabulary(data: tokenizerData)
        guard vocabulary.vocabularySize == config.vocabularySize else {
            throw RunError.artifactNotReady(
                "the DeepSeek V4.1 GSQ-RCO tokenizer vocabularySize \(vocabulary.vocabularySize) "
                    + "disagrees with config.json vocabularySize \(config.vocabularySize)")
        }
        let beginning = try vocabulary.id(for: DeepSeekV41ChatControl.beginningOfSentence.rawValue)
        let end = try vocabulary.id(for: DeepSeekV41ChatControl.endOfSentence.rawValue)
        guard beginning == config.bosTokenID, end == config.eosTokenID else {
            throw RunError.artifactNotReady(
                "the DeepSeek V4.1 GSQ-RCO chat controls do not match config.json bos/eos token ids")
        }
        try authority.validateCurrentBinding()
        return vocabulary
    }

    static func verifiedData(
        file: String,
        expectedBytes: UInt64,
        expectedSHA256: String,
        beneath authority: ArtifactRuntimeAuthority,
        maximumBytes: UInt64
    ) throws -> Data {
        let verified = try authority.openFile(file)
        guard verified.expectedSizeBytes == expectedBytes else {
            throw RunError.artifactNotReady(
                "\(file) has a different size from the identity its manifest states")
        }
        let data = try verified.readAll(maximumBytes: maximumBytes)
        guard UInt64(data.count) == expectedBytes,
            FileDigestComputer.sha256(of: data) == expectedSHA256.lowercased()
        else {
            throw RunError.artifactNotReady(
                "\(file) does not match the size and SHA-256 its manifest states")
        }
        return data
    }

    /// Stable key binding a held session to this verified root and tree.
    public static func artifactKey(_ authority: ArtifactRuntimeAuthority) -> String {
        let evidence = authority.evidence
        return "\(authority.rootURL.standardizedFileURL.path)\u{0}"
            + "\(evidence.repository.repoID)@\(evidence.repository.revision)\u{0}"
            + evidence.treeIdentity
    }
}

import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

/// Fail-closed execution gate and rooted container/tokenizer opener for the
/// published Qwen4-35B-A3B GSQ-RCO (`IQ3_XXS` + `ngram-Q8_0`, `mtp00` included)
/// `format_version: 3` (`source.layout: "gguf"`) container.
///
/// Mirrors ``Qwen4ProductArtifact`` with zero MLX dependency: every file is
/// opened beneath the held ``ArtifactRuntimeAuthority``, bound to the pinned
/// publication commit, upstream source repository/commit, official Qwen4
/// `tiktoken.model` size and SHA-256, and verified `LICENSE`.
public enum Qwen4GGMLProductArtifact {
    public static let publicationRepository = "nanguoyu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-minirun"
    public static let pinnedRevision = "e5388744aa4ff33ef1fd043580a700fc227bddeb"
    public static let sourceRepository = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    public static let sourceRevision = "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"

    public static let format = Qwen4Manifest.format
    public static let containerFormatVersion = 3
    public static let relationship = "byte-preserving repack"
    public static let manifestFile = "manifest.json"
    public static let configurationFile = "config.json"
    public static let tokenizerFile = "tiktoken.model"
    public static let licenseFile = "LICENSE"

    public static var pinnedSource: Qwen4ContainerSource {
        Qwen4ContainerSource(repository: sourceRepository, revision: sourceRevision)
    }

    public static var pinnedPublication: HuggingFaceRepoRef {
        HuggingFaceRepoRef(repoID: publicationRepository, revision: pinnedRevision)
    }

    /// Structural gate from the parsed `manifest.json` identity alone, before
    /// any file is opened.
    public static func accepts(
        _ index: ArtifactIndexIdentity,
        source: Qwen4ContainerSource = pinnedSource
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
            tokenizer.bytes == UInt64(Qwen4Tokenizer.tiktokenModelBytes),
            tokenizer.sha256 == Qwen4Tokenizer.tiktokenModelSHA256,
            source.names(
                repository: tokenizer.sourceRepo,
                revision: tokenizer.sourceRevision)
        else { return false }
        return true
    }

    /// Verifies that `authority` holds complete verification evidence for
    /// `.qwen4_35BA3B_GSQRCO` at the pinned publication commit and carries
    /// every required rooted metadata file (`manifest.json`, `config.json`,
    /// `tiktoken.model`, `LICENSE`).
    public static func validateExecutionEvidence(
        _ authority: ArtifactRuntimeAuthority,
        source: Qwen4ContainerSource = pinnedSource,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws {
        let evidence = authority.evidence
        guard evidence.model == .qwen4_35BA3B_GSQRCO else {
            throw RunError.artifactNotReady(
                "verification evidence belongs to \(evidence.model), not Qwen4-35B-A3B GSQ-RCO")
        }
        guard
            evidence.repository.repoID.caseInsensitiveCompare(publication.repoID) == .orderedSame,
            evidence.repository.revision == publication.revision,
            evidence.repository.isPinnedCommit
        else {
            throw RunError.artifactNotReady(
                "\(evidence.repository.repoID)@\(evidence.repository.revision) is not "
                    + "\(publication.repoID)@\(publication.revision), the Qwen4 GSQ-RCO publication "
                    + "this build runs")
        }
        guard accepts(evidence.index, source: source),
            let tokenizer = evidence.index.tokenizer
        else {
            throw RunError.artifactLayoutMismatch(
                expected: .qwen4GGMLContainer, atPath: authority.rootURL.path)
        }
        let paths = Set(authority.verifiedRepositoryPaths)
        let required = [manifestFile, configurationFile, tokenizer.file, tokenizer.license]
        if let missing = required.first(where: { (path: String) -> Bool in !paths.contains(path) }) {
            throw RunError.artifactNotReady(
                "the fully verified tree omits \(missing), which a Qwen4 GSQ-RCO run opens")
        }
    }

    /// Opens ``Qwen4GGMLContainer`` strictly beneath the held verified root and
    /// checks `manifest.sourceRepository`, `manifest.sourceRevision`, and the
    /// live root binding.
    public static func openContainer(
        _ authority: ArtifactRuntimeAuthority,
        source: Qwen4ContainerSource = pinnedSource,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws -> Qwen4GGMLContainer {
        try validateExecutionEvidence(authority, source: source, publication: publication)
        guard let identity = authority.evidence.index.configuration else {
            throw RunError.artifactNotReady("the container states no Qwen4 GSQ-RCO configuration")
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
        let container = try Qwen4GGMLContainer(
            config: configuration,
            manifest: manifest,
            fileAccess: access,
            referencePrefix: "",
            storageDirectory: authority.rootURL)
        guard
            source.names(
                repository: container.manifest.sourceRepository,
                revision: container.manifest.sourceRevision)
        else {
            throw RunError.artifactNotReady(
                "manifest.json names \(container.manifest.sourceRepository)@"
                    + "\(container.manifest.sourceRevision), not the source its evidence states")
        }
        try authority.validateCurrentBinding()
        return container
    }

    /// Loads the rooted verified `tiktoken.model`, checks `LICENSE` identity,
    /// and validates the live root binding.
    public static func loadTokenizer(
        _ authority: ArtifactRuntimeAuthority,
        source: Qwen4ContainerSource = pinnedSource,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws -> Qwen4Tokenizer {
        try validateExecutionEvidence(authority, source: source, publication: publication)
        guard let identity = authority.evidence.index.tokenizer else {
            throw RunError.artifactNotReady("the container states no Qwen4 GSQ-RCO tokenizer")
        }
        let data = try verifiedData(
            file: identity.file,
            expectedBytes: identity.bytes,
            expectedSHA256: identity.sha256,
            beneath: authority,
            maximumBytes: 16 << 20)
        let licence = try authority.openFile(identity.license)
        try licence.validateCurrentIdentity()
        let tokenizer = try Qwen4Tokenizer(data: data)
        try authority.validateCurrentBinding()
        return tokenizer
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

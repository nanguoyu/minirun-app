import Foundation
import MinirunKit
import ModelAdapters
import StorageCore

/// What makes a verified directory a Qwen4-35B-A3B container this build runs,
/// and the rooted opens that read it.
///
/// The rule is V4.1's (`DeepSeekV41ProductArtifact`): the container states its
/// own source, configuration and tokenizer; complete
/// verification binds every file of the tree; and the loaders here accept only
/// the files that verified evidence names, opened beneath the held artifact
/// root. A repository name, a mutable branch, a spot check or a path never
/// makes the model executable.
///
/// The container carries no `index.json`: its identity is what its own
/// `manifest.json` states (`ArtifactIndexIdentity.containerManifest`): the
/// `singleSourceUnits` shape, `format` `qwen4_moe_container`, a
/// byte-preserving repack of ``Qwen4Publication/sourceRepository`` at its
/// pinned revision, the configuration (`config.json`) and tokenizer
/// (`tiktoken.model`, with the publication's `LICENSE`) of the same source.
/// The tokenizer must be the official file the tokenizer was written against,
/// by size and SHA-256.
/// The repository and revision a container repacks.
public struct Qwen4ContainerSource: Sendable, Equatable {
    public let repository: String
    public let revision: String

    public init(repository: String, revision: String) {
        self.repository = repository
        self.revision = revision
    }

    /// Artifact A, the only source this build runs in the product.
    public static let artifactA = Qwen4ContainerSource(
        repository: Qwen4Publication.sourceRepository, revision: Qwen4Publication.sourceRevision)

    func names(repository: String, revision: String?) -> Bool {
        repository.caseInsensitiveCompare(self.repository) == .orderedSame
            && revision == self.revision
    }
}

public enum Qwen4ProductArtifact {
    public static let format = Qwen4Manifest.format
    public static let relationship = "byte-preserving repack"
    public static let configurationFile = "config.json"
    public static let tokenizerFile = "tiktoken.model"
    public static let manifestFile = "manifest.json"

    /// The structural gate, from the index alone, before anything is opened.
    public static func accepts(
        _ index: ArtifactIndexIdentity, source: Qwen4ContainerSource = .artifactA
    ) -> Bool {
        guard index.shape == .singleSourceUnits,
            index.format == format,
            index.relationship == relationship,
            (index.declaredFileCount ?? 0) > 0,
            (index.declaredBytes ?? 0) > 0,
            index.repositories.count == 1,
            source.names(repository: index.repositories[0].repoID, revision: index.repositories[0].revision),
            let configuration = index.configuration,
            configuration.file == configurationFile,
            source.names(
                repository: configuration.sourceRepo, revision: configuration.sourceRevision),
            let tokenizer = index.tokenizer,
            tokenizer.file == tokenizerFile,
            tokenizer.bytes == UInt64(Qwen4Tokenizer.tiktokenModelBytes),
            tokenizer.sha256 == Qwen4Tokenizer.tiktokenModelSHA256,
            source.names(repository: tokenizer.sourceRepo, revision: tokenizer.sourceRevision)
        else { return false }
        return true
    }

    /// The publication a product run's evidence must name: the pinned one.
    public static var pinnedPublication: HuggingFaceRepoRef {
        HuggingFaceRepoRef(repoID: Qwen4Publication.repository, revision: Qwen4Publication.revision)
    }

    /// The facts a run checks without reading a model byte: the evidence is
    /// Qwen4's, verified against `publication` (the pinned publication in the
    /// product; a runner suite's fixture states its own), over an identity
    /// this build accepts, and the verified tree holds every metadata file the
    /// run opens. A container that only attests to itself is never one.
    public static func validateExecutionEvidence(
        _ authority: ArtifactRuntimeAuthority, source: Qwen4ContainerSource = .artifactA,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws {
        let evidence = authority.evidence
        guard evidence.model == .qwen4_35BA3B else {
            throw RunError.artifactNotReady(
                "verification evidence belongs to \(evidence.model), not Qwen4-35B-A3B")
        }
        guard
            evidence.repository.repoID.caseInsensitiveCompare(publication.repoID) == .orderedSame,
            evidence.repository.revision == publication.revision,
            evidence.repository.isPinnedCommit
        else {
            throw RunError.artifactNotReady(
                "\(evidence.repository.repoID)@\(evidence.repository.revision) is not "
                    + "\(publication.repoID)@\(publication.revision), the Qwen4 publication "
                    + "this build runs")
        }
        guard accepts(evidence.index, source: source), let tokenizer = evidence.index.tokenizer else {
            throw RunError.artifactLayoutMismatch(
                expected: .qwen4Container, atPath: authority.rootURL.path)
        }
        let paths = Set(authority.verifiedRepositoryPaths)
        let required = [manifestFile, configurationFile, tokenizer.file, tokenizer.license]
        if let missing = required.first(where: { !paths.contains($0) }) {
            throw RunError.artifactNotReady(
                "the fully verified tree omits \(missing), which a Qwen4 run opens")
        }
    }

    /// The container, every file opened beneath the held root.
    public static func openContainer(
        _ authority: ArtifactRuntimeAuthority, source: Qwen4ContainerSource = .artifactA,
        publication: HuggingFaceRepoRef = pinnedPublication
    ) throws -> Qwen4Container {
        try validateExecutionEvidence(authority, source: source, publication: publication)
        guard let identity = authority.evidence.index.configuration else {
            throw RunError.artifactNotReady("the container states no Qwen4 configuration")
        }
        let configuration = try verifiedData(
            file: identity.file, expectedBytes: identity.bytes, expectedSHA256: identity.sha256,
            beneath: authority, maximumBytes: 4 << 20)
        let manifest = try authority.openFile(manifestFile).readAll(maximumBytes: 64 << 20)
        let access = ModelFileAccess(identityAssurance: .rootedDescriptorIdentity) { path in
            try authority.openFileDescriptor(path)
        }
        let container = try Qwen4Container(
            config: configuration, manifest: manifest, fileAccess: access, referencePrefix: "")
        guard source.names(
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

    /// The tokenizer the index binds: its size and SHA-256 the index's and
    /// the official file's, its licence present in the verified tree.
    public static func loadTokenizer(
        _ authority: ArtifactRuntimeAuthority, publication: HuggingFaceRepoRef = pinnedPublication
    ) throws -> Qwen4Tokenizer {
        try validateExecutionEvidence(authority, publication: publication)
        guard let identity = authority.evidence.index.tokenizer else {
            throw RunError.artifactNotReady("the container states no Qwen4 tokenizer")
        }
        let data = try verifiedData(
            file: identity.file, expectedBytes: identity.bytes, expectedSHA256: identity.sha256,
            beneath: authority, maximumBytes: 16 << 20)
        let licence = try authority.openFile(identity.license)
        try licence.validateCurrentIdentity()
        let tokenizer = try Qwen4Tokenizer(data: data)
        try authority.validateCurrentBinding()
        return tokenizer
    }

    static func verifiedData(
        file: String, expectedBytes: UInt64, expectedSHA256: String,
        beneath authority: ArtifactRuntimeAuthority, maximumBytes: UInt64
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

    /// A key that changes whenever the verified tree or its root does: what a
    /// conversation's held model and state are bound to.
    public static func artifactKey(_ authority: ArtifactRuntimeAuthority) -> String {
        let evidence = authority.evidence
        return "\(authority.rootURL.standardizedFileURL.path)\u{0}"
            + "\(evidence.repository.repoID)@\(evidence.repository.revision)\u{0}"
            + evidence.treeIdentity
    }
}

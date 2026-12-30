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

    /// Artifact A (4-bit `oQ4e-mtp`), the source `.qwen4_35BA3B` runs in the product.
    public static let artifactA = Qwen4ContainerSource(
        repository: Qwen4Publication.sourceRepository, revision: Qwen4Publication.sourceRevision)

    /// 3-bit `oQ3e-mtp`, the source `.qwen4_35BA3B_oQ3e` runs in the product.
    public static let artifactOQ3E = Qwen4ContainerSource(
        repository: Qwen4OQ3EPublication.sourceRepository,
        revision: Qwen4OQ3EPublication.sourceRevision)

    /// Every source a `.qwen4_35BA3B` product copy may repack: artifact A at the pinned
    /// revision, and A at the revision each earlier release of the
    /// publication repacks (``Qwen4Publication/earlierReleases``). A copy of
    /// an earlier release chats with the head it holds until it is updated,
    /// so the structural gate admits its source as a run does
    /// (``Qwen4ProductArtifact/validateExecutionEvidence(_:source:publication:model:)``),
    /// which still holds the copy's evidence to that release's own commit.
    public static var product: [Qwen4ContainerSource] {
        var sources = [artifactA]
        for release in Qwen4Publication.earlierReleases {
            let candidate = Qwen4ContainerSource(
                repository: Qwen4Publication.sourceRepository, revision: release.sourceRevision)
            if !sources.contains(candidate) {
                sources.append(candidate)
            }
        }
        return sources
    }

    /// Every source a product copy of `model` may repack. Keeps `.qwen4_35BA3B`
    /// and `.qwen4_35BA3B_oQ3e` strictly isolated so neither accepts the other's
    /// container.
    public static func product(for model: ModelID) -> [Qwen4ContainerSource] {
        switch model {
        case .qwen4_35BA3B:
            return product
        case .qwen4_35BA3B_oQ3e:
            return [artifactOQ3E]
        default:
            return []
        }
    }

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

    /// The product's structural gate for `.qwen4_35BA3B`: ``accepts(_:source:)``
    /// for any source a 4-bit product copy may repack (``Qwen4ContainerSource/product``).
    public static func acceptsProductCopy(_ index: ArtifactIndexIdentity) -> Bool {
        acceptsProductCopy(index, for: .qwen4_35BA3B)
    }

    /// The product's structural gate for `model`: admits only the sources
    /// ``Qwen4ContainerSource/product(for:)`` authorizes for that model.
    public static func acceptsProductCopy(
        _ index: ArtifactIndexIdentity, for model: ModelID
    ) -> Bool {
        Qwen4ContainerSource.product(for: model).contains { accepts(index, source: $0) }
    }

    /// The pinned publication a `.qwen4_35BA3B` product run's evidence must name.
    public static var pinnedPublication: HuggingFaceRepoRef {
        HuggingFaceRepoRef(repoID: Qwen4Publication.repository, revision: Qwen4Publication.revision)
    }

    /// The pinned publication a `.qwen4_35BA3B_oQ3e` product run's evidence must name.
    public static var pinnedOQ3EPublication: HuggingFaceRepoRef {
        HuggingFaceRepoRef(
            repoID: Qwen4OQ3EPublication.repository, revision: Qwen4OQ3EPublication.revision)
    }

    /// Default upstream container source for a Qwen4 container model.
    public static func defaultSource(for model: ModelID) -> Qwen4ContainerSource {
        model == .qwen4_35BA3B_oQ3e ? .artifactOQ3E : .artifactA
    }

    /// Default pinned publication for a Qwen4 container model.
    public static func defaultPublication(for model: ModelID) -> HuggingFaceRepoRef {
        model == .qwen4_35BA3B_oQ3e ? pinnedOQ3EPublication : pinnedPublication
    }

    /// The source and publication a run's evidence is held to. The product's
    /// 4-bit pair (``Qwen4ContainerSource/artifactA`` at ``pinnedPublication``)
    /// also admits an earlier release of the publication that the copy was
    /// verified against (``Qwen4Publication/earlierReleases``), held to the
    /// source that release repacks: a copy not yet updated keeps chatting
    /// with the head it has. A suite or another model (`oQ3e-mtp`) that states
    /// its own pair is held strictly to it.
    static func resolved(
        _ evidence: ArtifactVerificationEvidence, source: Qwen4ContainerSource,
        publication: HuggingFaceRepoRef, model: ModelID = .qwen4_35BA3B
    ) -> (source: Qwen4ContainerSource, publication: HuggingFaceRepoRef) {
        guard model == .qwen4_35BA3B, source == .artifactA, publication == pinnedPublication,
            let earlier = Qwen4Publication.earlierRelease(evidence.repository)
        else { return (source, publication) }
        return (
            Qwen4ContainerSource(
                repository: Qwen4Publication.sourceRepository, revision: earlier.sourceRevision),
            earlier.reference
        )
    }

    /// The facts a run checks without reading a model byte: the evidence is
    /// `model`'s, verified against `publication` (the pinned publication in the
    /// product; a runner suite's fixture states its own), over an identity
    /// this build accepts, and the verified tree holds every metadata file the
    /// run opens. A container that only attests to itself is never one.
    public static func validateExecutionEvidence(
        _ authority: ArtifactRuntimeAuthority, source: Qwen4ContainerSource = .artifactA,
        publication: HuggingFaceRepoRef = pinnedPublication,
        model: ModelID = .qwen4_35BA3B
    ) throws {
        let evidence = authority.evidence
        let (source, publication) = resolved(
            evidence, source: source, publication: publication, model: model)
        guard evidence.model == model else {
            throw RunError.artifactNotReady(
                "verification evidence belongs to \(evidence.model), not \(model.rawValue)")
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
        publication: HuggingFaceRepoRef = pinnedPublication,
        model: ModelID = .qwen4_35BA3B
    ) throws -> Qwen4Container {
        try validateExecutionEvidence(
            authority, source: source, publication: publication, model: model)
        let source = resolved(
            authority.evidence, source: source, publication: publication, model: model).source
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
            config: configuration, manifest: manifest, fileAccess: access, referencePrefix: "",
            storageDirectory: authority.rootURL)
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
        _ authority: ArtifactRuntimeAuthority,
        source: Qwen4ContainerSource = .artifactA,
        publication: HuggingFaceRepoRef = pinnedPublication,
        model: ModelID = .qwen4_35BA3B
    ) throws -> Qwen4Tokenizer {
        try validateExecutionEvidence(
            authority, source: source, publication: publication, model: model)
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

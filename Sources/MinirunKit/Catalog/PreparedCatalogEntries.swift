import Foundation

/// Catalogue entries built from a given tree rather than read from the
/// bundled JSON.
///
/// Nothing here is read by ``ModelCatalog``, ``HuggingFaceCatalogSource`` or
/// ``ArtifactIdentityMatcher``. The DeepSeek V4.1 Flash 1017 entry is
/// shipped (it is the bundled V4.1 entry); what stays
/// here is the builder a gate arm uses for a 1017 tree the bundled catalogue
/// does not pin: the unpublished stand-in, or a publication commit given to
/// the arm.
public enum PreparedCatalogEntries {
    /// The repository that publishes the 1017 container (ADR 0024), the
    /// bundled catalogue's DeepSeek V4.1 Flash entry.
    public static let deepseekV41Flash1017Repository = "nanguoyu/DeepSeek-V4.1-Flash-1017-minirun"

    /// The name a 1017 container that has not been published goes by in a
    /// gate arm's verification evidence and run record. It is not a Hugging
    /// Face repository and is never fetched from one: its tree is a digest table
    /// written beside the container, served by the arm itself.
    public static let deepseekV41Flash1017UnpublishedRepository =
        "unpublished/DeepSeek-V4.1-Flash-1017-minirun"

    /// The bundled DeepSeek V4.1 Flash entry over another tree of the 1017
    /// container: the same model, name, runner, floor, licence and notes, with
    /// the counts and sizes taken from `files`, the complete tree at
    /// `repository`, exactly as a live catalogue derives them. It refuses any
    /// repository but 1017's publication and its unpublished stand-in, a
    /// branch, and a tree without payload.
    public static func deepseekV41Flash1017(
        repository: HuggingFaceRepoRef, files: [RepoFile]
    ) throws -> ModelDescriptor {
        guard
            [deepseekV41Flash1017Repository, deepseekV41Flash1017UnpublishedRepository]
                .contains(where: {
                    $0.caseInsensitiveCompare(repository.repoID) == .orderedSame
                })
        else {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) is not the DeepSeek V4.1 Flash 1017 container")
        }
        guard repository.isPinnedCommit else {
            throw CatalogError.unpinnedRevision(
                repoID: repository.repoID, given: repository.revision)
        }
        guard files.contains(where: \.isPayload) else {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) at \(repository.revision) lists no payload files")
        }
        guard let shipped = ModelCatalog.bundled.descriptor(.deepseekV41Flash),
            shipped.source.repo?.repoID.caseInsensitiveCompare(deepseekV41Flash1017Repository)
                == .orderedSame
        else {
            throw CatalogError.unknownModel(.deepseekV41Flash)
        }
        return HuggingFaceCatalogSource.descriptor(
            id: shipped.id, layout: shipped.layout, architecture: shipped.architecture,
            repo: repository, files: files, carryingOver: shipped)
    }
}

/// Where Qwen4-35B-A3B's Minirun container is published, and the source it
/// was built from.
///
/// The container is on the Hub at ``repository``. It was uploaded to a
/// candidate branch (``candidateRevision``,
/// `docs/experiments/2026-12-05-qwen4-container-publish.md`) and promoted to
/// `main` (``promotedRevision``), which the entry pins. A candidate pinned in
/// its place fails `Qwen4PublicationTests` in a release build. The App binds
/// the entry at launch from this publication's tree on the Hub
/// (`Qwen4Binding`); the bundled catalogue does not carry it. A copy is
/// verified only against that tree: there is no other repository a Qwen4
/// entry or its verification evidence may name.
public enum Qwen4Publication {
    /// The publication repository.
    public static let repository = "nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun"
    /// The entry's name, which Find Models also shows for the repository.
    public static let displayName = "Qwen4 35B-A3B"
    /// The candidate branch's commit, read back and download-checked on
    /// 2026-12-05 (`minirun-upload-9d67296154fdbda8c9e6`).
    public static let candidateRevision = "0efb7a5e1b85733b731182a8e9fcde388f44e530"
    /// `main`'s commit, promoted from the candidate on 2026-12-05: the
    /// publication revision.
    public static let promotedRevision: String? = "a50c7c30f3ed592dcc189531705125e75ce455b7"

    /// The revision the catalogue pins: the promoted commit, or the
    /// candidate until there is one.
    public static var revision: String { promotedRevision ?? candidateRevision }

    /// Whether the pinned revision is the promoted `main` commit, which a
    /// release may ship; the candidate may not.
    public static var pinsPromotedMain: Bool { promotedRevision != nil }

    /// The artifact the container repacks (ADR 0026, artifact A).
    public static let sourceRepository = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    public static let sourceRevision = "1818a053e7a73515b84be7661dd628c4db7e375f"
    /// The official repository the tokenizer and configuration come from,
    /// byte for byte (design section 1.2).
    public static let officialRepository = "Qwen/Qwen4-35B-A3B"
    public static let officialRevision = "849378c8db0d4537b7c6731738147378729d8920"

    /// The publication at the pinned revision.
    public static var published: HuggingFaceRepoRef? {
        published(repository: repository, revision: revision)
    }

    static func published(repository: String, revision: String) -> HuggingFaceRepoRef? {
        let reference = HuggingFaceRepoRef(repoID: repository, revision: revision)
        guard HuggingFaceRepoRef.isCanonicalRepositoryID(repository),
            repository.lowercased().hasPrefix("nanguoyu/"), repository.hasSuffix("-minirun"),
            reference.isPinnedCommit
        else { return nil }
        return reference
    }

    /// Whether `repoID` names the publication repository.
    public static func isQwen4Repository(_ repoID: String) -> Bool {
        repository.caseInsensitiveCompare(repoID) == .orderedSame
    }

    /// Whether `reference` is the publication at the pinned revision: the
    /// only tree a Qwen4 copy is verified against and the only evidence a
    /// product run accepts.
    public static func isPinnedPublication(_ reference: HuggingFaceRepoRef) -> Bool {
        isQwen4Repository(reference.repoID) && reference.revision == revision
    }
}

extension PreparedCatalogEntries {
    /// Qwen4-35B-A3B (artifact A) in its Minirun container, over the
    /// publication's tree. The counts and sizes come from `files`, the
    /// complete tree at `repository`, as a live catalogue derives them.
    /// Refuses any other repository, a branch, and a tree whose payload is not
    /// the container's three kinds of file.
    public static func qwen4A(
        repository: HuggingFaceRepoRef, files: [RepoFile]
    ) throws -> ModelDescriptor {
        guard Qwen4Publication.isQwen4Repository(repository.repoID) else {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) is not the Qwen4-35B-A3B container")
        }
        guard repository.isPinnedCommit else {
            throw CatalogError.unpinnedRevision(
                repoID: repository.repoID, given: repository.revision)
        }
        let payload = files.filter(\.isPayload)
        guard !payload.isEmpty else {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) at \(repository.revision) lists no payload files")
        }
        let kinds = ["-deterministic.bin", ".tile", ".rowpage"]
        if let stray = payload.first(where: { file in !kinds.contains { file.path.hasSuffix($0) } }) {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) publishes \(stray.path), which is not a Qwen4 container file")
        }
        return HuggingFaceCatalogSource.descriptor(
            id: .qwen4_35BA3B, layout: .qwen4Container, architecture: .qwen4MoE,
            repo: repository, files: files, carryingOver: qwen4Template)
    }

    /// The text the entry carries whatever tree it is built over.
    static let qwen4Template = ModelDescriptor(
        id: .qwen4_35BA3B,
        displayName: Qwen4Publication.displayName,
        architecture: .qwen4MoE,
        layout: .qwen4Container,
        source: .huggingFaceRepo(
            HuggingFaceRepoRef(
                repoID: Qwen4Publication.repository,
                revision: String(repeating: "0", count: 40))),
        payloadBytes: 0,
        metadataBytes: 0,
        payloadFileCount: 0,
        metadataFileCount: 0,
        largestFileBytes: 0,
        minimumBudgetBytes: nil,
        runner: .decodeRunner,
        licenseName: "Apache 2.0",
        licenseAcknowledgementRequired: true,
        notes: [])
}

import Foundation

/// Catalogue entries built from a given tree rather than read from the
/// bundled JSON.
///
/// Nothing here is read by ``ModelCatalog``, ``HuggingFaceCatalogSource`` or
/// ``ArtifactIdentityMatcher``. The DeepSeek V4.1 Flash entry is shipped;
/// what stays here is the builder a gate arm uses
/// for a V4.1 tree this build does not pin: a 1214 publication commit given to the arm, or the 1017 container's
/// unpublished stand-in.
public enum PreparedCatalogEntries {
    /// The repository that publishes the 1214 container, the bundled
    /// catalogue's DeepSeek V4.1 Flash entry.
    public static let deepseekV41Flash1214Repository = "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun"

    /// The name a 1017 container that has not been published goes by in a
    /// gate arm's verification evidence and run record. It is not a Hugging
    /// Face repository and is never fetched from one: its tree is a digest table
    /// written beside the container, served by the arm itself.
    public static let deepseekV41Flash1017UnpublishedRepository =
        "unpublished/DeepSeek-V4.1-Flash-1017-minirun"

    /// The DeepSeek V4.1 Flash entry over another tree of a container this
    /// build knows: the same model, name, runner, floor, licence and notes,
    /// with the counts and sizes taken from `files`, the complete tree at
    /// `repository`, exactly as a live catalogue derives them. 1214's
    /// publication carries over the bundled entry, the 1017 stand-in the
    /// retained 1017 publication. It refuses any other repository, a branch,
    /// and a tree without payload.
    public static func deepseekV41Flash(
        repository: HuggingFaceRepoRef, files: [RepoFile]
    ) throws -> ModelDescriptor {
        func names(_ repoID: String) -> Bool {
            repoID.caseInsensitiveCompare(repository.repoID) == .orderedSame
        }
        let known: ModelDescriptor
        if names(deepseekV41Flash1017UnpublishedRepository) {
            known = RetainedPublications.deepseekV41Flash1017.descriptor
        } else if names(deepseekV41Flash1214Repository),
            let shipped = ModelCatalog.bundled.descriptor(.deepseekV41Flash),
            let listed = shipped.source.repo, names(listed.repoID)
        {
            known = shipped
        } else {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) is not a DeepSeek V4.1 Flash container this build prepares")
        }
        guard repository.isPinnedCommit else {
            throw CatalogError.unpinnedRevision(
                repoID: repository.repoID, given: repository.revision)
        }
        guard files.contains(where: \.isPayload) else {
            throw CatalogError.malformedResponse(
                "\(repository.repoID) at \(repository.revision) lists no payload files")
        }
        return HuggingFaceCatalogSource.descriptor(
            id: known.id, layout: known.layout, architecture: known.architecture,
            repo: repository, files: files, carryingOver: known)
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
    /// The entry's clean model title, which Models also shows for the repository.
    public static let displayName = "Qwen4 35B-A3B"
    /// Uniform precision label shown beside file size.
    public static let precisionTag = "4-bit (oQ4e-mtp)"
    /// Compact variant-aware name for single-line surfaces without file size.
    public static var compactName: String {
        ModelNameFormatting.compactName(baseName: displayName, precisionTag: precisionTag)
    }
    /// The candidate branch's commit, read back and download-checked on
    /// 2026-12-11 (`minirun-upload-ad2f5579298f48860b90`): A at `b2ba2a33`,
    /// container v2 (`EXPB` co-located expert bundles).
    public static let candidateRevision = "cbd622da8b04273f18705e51fa79b68bf1cdd6a1"
    /// `main`'s commit, promoted from the candidate on 2026-12-11: the
    /// publication revision (container v2 `EXPB`). Earlier v1 publications
    /// (`c129955a`, `a50c7c30`) stay in ``earlierReleases``.
    public static let promotedRevision: String? = "6426c575ca44ebeb1aa7817eb5a8039575a81d88"
    /// Container `format_version` of the pinned publication (`2` for `EXPB`
    /// co-located expert bundles).
    public static let containerFormatVersion = 2

    /// The revision the catalogue pins: the promoted commit, or the
    /// candidate until there is one.
    public static var revision: String { promotedRevision ?? candidateRevision }

    /// Whether the pinned revision is the promoted `main` commit, which a
    /// release may ship; the candidate may not.
    public static var pinsPromotedMain: Bool { promotedRevision != nil }

    /// The artifact the container repacks (ADR 0026, artifact A).
    public static let sourceRepository = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    public static let sourceRevision = "b2ba2a33a33b9885ec2795ad418bcf54735499d1"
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
    /// tree a new copy is downloaded and verified against, and the one an
    /// update moves a copy to.
    public static func isPinnedPublication(_ reference: HuggingFaceRepoRef) -> Bool {
        isQwen4Repository(reference.repoID) && reference.revision == revision
    }

    /// A promoted commit of the publication, and the source commit it repacks,
    /// with its tree's counts as the App classifies them.
    public struct Release: Sendable, Equatable {
        public let revision: String
        public let sourceRevision: String
        public let payloadFileCount: Int
        public let payloadBytes: UInt64
        public let metadataFileCount: Int
        public let metadataBytes: UInt64
        public let largestFileBytes: UInt64
        /// Container `format_version` when this release shares `sourceRevision`
        /// with a later container format (`1` for separate v1 tile files).
        public let containerFormatVersion: Int?

        public init(
            revision: String, sourceRevision: String, payloadFileCount: Int, payloadBytes: UInt64,
            metadataFileCount: Int, metadataBytes: UInt64, largestFileBytes: UInt64,
            containerFormatVersion: Int? = nil
        ) {
            self.revision = revision
            self.sourceRevision = sourceRevision
            self.payloadFileCount = payloadFileCount
            self.payloadBytes = payloadBytes
            self.metadataFileCount = metadataFileCount
            self.metadataBytes = metadataBytes
            self.largestFileBytes = largestFileBytes
            self.containerFormatVersion = containerFormatVersion
        }

        public var reference: HuggingFaceRepoRef {
            HuggingFaceRepoRef(repoID: Qwen4Publication.repository, revision: revision)
        }
    }

    /// Earlier promoted commits of the publication, newest first. A copy of
    /// one is verified against its own commit and chats as it did, with the
    /// MTP head it holds, until it is updated in place to ``revision``
    /// (``PublicationUpdatePlan``). Nothing lists or downloads them.
    public static let earlierReleases: [Release] = [
        // Promoted 2026-12-07 from A at `b2ba2a33`, container v1 separate
        // expert tiles; same source commit as v2, disambiguated by
        // `containerFormatVersion == 1`.
        Release(
            revision: "c129955a689b02c36e86663124b3d3b7b6d97ffd",
            sourceRevision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1",
            payloadFileCount: 167, payloadBytes: 34_382_716_928, metadataFileCount: 8,
            metadataBytes: 7_326_741, largestFileBytes: 12_850_503_680,
            containerFormatVersion: 1),
        // Promoted 2026-12-05 from A at `1818a053`, the first MTP head; its
        // tree as the Hub lists it.
        Release(
            revision: "a50c7c30f3ed592dcc189531705125e75ce455b7",
            sourceRevision: "1818a053e7a73515b84be7661dd628c4db7e375f",
            payloadFileCount: 167, payloadBytes: 34_382_716_928, metadataFileCount: 8,
            metadataBytes: 7_326_737, largestFileBytes: 12_850_503_680),
    ]

    /// The earlier release `reference` names, or nil.
    public static func earlierRelease(_ reference: HuggingFaceRepoRef) -> Release? {
        guard isQwen4Repository(reference.repoID) else { return nil }
        return earlierReleases.first { $0.revision == reference.revision }
    }

    /// Whether a product run may read a copy verified against `reference`:
    /// the pinned publication, or an earlier release of it.
    public static func isRunnablePublication(_ reference: HuggingFaceRepoRef) -> Bool {
        isPinnedPublication(reference) || earlierRelease(reference) != nil
    }

    /// The earlier releases as the catalogue retains them: recognised by the
    /// source commit a container's manifest states, checked against their own
    /// commit's tree.
    public static var retained: [RetainedPublication] {
        earlierReleases.map { release in
            RetainedPublication(
                descriptor: ModelDescriptor(
                    id: .qwen4_35BA3B, displayName: displayName, precisionTag: precisionTag,
                    architecture: .qwen4MoE,
                    layout: .qwen4Container, source: .huggingFaceRepo(release.reference),
                    payloadBytes: release.payloadBytes, metadataBytes: release.metadataBytes,
                    payloadFileCount: release.payloadFileCount,
                    metadataFileCount: release.metadataFileCount,
                    largestFileBytes: release.largestFileBytes, minimumBudgetBytes: nil,
                    runner: .decodeRunner, licenseName: "Apache 2.0",
                    licenseAcknowledgementRequired: true, notes: []),
                sourceRepository: sourceRepository, sourceRevision: release.sourceRevision,
                isEarlierCommitOfListing: true,
                containerFormatVersion: release.containerFormatVersion)
        }
    }
}

/// Where Qwen4-35B-A3B (`oQ3e-mtp`, 3-bit affine routed experts, mixed-bit
/// dense layers, and MTP draft head) is published, and the source it repacks.
///
/// Unlike ``Qwen4Publication`` (4-bit `oQ4e-mtp`), `oQ3e-mtp` ships directly in
/// the bundled catalogue (`model-catalog.json`) at its promoted `main` commit
/// so it is immediately available offline and online.
public enum Qwen4OQ3EPublication {
    /// The publication repository.
    public static let repository = "nanguoyu/Qwen4-35B-A3B-oQ3e-mtp-minirun"
    /// The entry's clean model title.
    public static let displayName = "Qwen4 35B-A3B"
    /// Uniform precision label shown beside file size.
    public static let precisionTag = "3-bit (oQ3e-mtp)"
    /// Compact variant-aware name for single-line surfaces without file size.
    public static var compactName: String {
        ModelNameFormatting.compactName(baseName: displayName, precisionTag: precisionTag)
    }
    /// The candidate branch's commit (`minirun-upload-faecb770a1fd41202258`),
    /// container v2 (`EXPB` co-located expert bundles).
    public static let candidateRevision = "3750aa4487c74d1716d8bcc431992b271755fe19"
    /// `main`'s commit, promoted from the candidate commit.
    public static let promotedRevision: String? = "3e853d8b6746b9ffc7a52a17e38bfb318e193aca"
    /// Container `format_version` of the pinned publication (`2` for `EXPB`
    /// co-located expert bundles).
    public static let containerFormatVersion = 2

    /// The revision the catalogue pins: the promoted commit, or the
    /// candidate until there is one.
    public static var revision: String { promotedRevision ?? candidateRevision }

    /// Whether the pinned revision is the promoted `main` commit.
    public static var pinsPromotedMain: Bool { promotedRevision != nil }

    /// The upstream MLX artifact the container repacks byte for byte.
    public static let sourceRepository = "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"
    public static let sourceRevision = "1aec04a401ea582d5d6cd50a91e8b4acfe51516e"
    /// The official repository the tokenizer and configuration come from.
    public static let officialRepository = "Qwen/Qwen4-35B-A3B"
    public static let officialRevision = "849378c8db0d4537b7c6731738147378729d8920"

    /// The publication at the pinned revision.
    public static var published: HuggingFaceRepoRef? {
        Qwen4Publication.published(repository: repository, revision: revision)
    }

    /// Whether `repoID` names the `oQ3e-mtp` publication repository.
    public static func isRepository(_ repoID: String) -> Bool {
        repository.caseInsensitiveCompare(repoID) == .orderedSame
    }

    /// Whether `reference` is the `oQ3e-mtp` publication at its pinned revision.
    public static func isPinnedPublication(_ reference: HuggingFaceRepoRef) -> Bool {
        isRepository(reference.repoID) && reference.revision == revision
    }
}

extension PreparedCatalogEntries {
    /// Qwen4-35B-A3B (artifact A) in its Minirun container, over the
    /// publication's tree. The counts and sizes come from `files`, the
    /// complete tree at `repository`, as a live catalogue derives them.
    /// Refuses any other repository, a branch, and a tree whose payload is not
    /// the container's four kinds of file (`-deterministic.bin`, `.tile`,
    /// `.rowpage`, or v2 `-experts.bundle`).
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
        let kinds = ["-deterministic.bin", ".tile", ".rowpage", "-experts.bundle"]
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
        precisionTag: Qwen4Publication.precisionTag,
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

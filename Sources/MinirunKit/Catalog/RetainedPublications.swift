import Foundation

/// A publication this build no longer offers but still verifies and runs.
///
/// When a catalogue entry moves to a new container of the same model (DeepSeek
/// V4.1 Flash moved from the original release to 1017, then to 1214), a person
/// may already hold the earlier container, verified. The catalogue holds one
/// descriptor per model id, and every check of a container on disk used to be
/// made against that one descriptor: the earlier container would be asked
/// about the new publication's tree, its record would be withheld as
/// answering another question, and a fresh pass would fail on every payload
/// digest. Nothing on the disk would be wrong; the question would be.
///
/// A retained publication keeps the earlier question askable. It is recognised
/// by what the container states about itself, the upstream repository and
/// revision in its own `index.json`, never by a folder name, and only for the
/// model it belongs to. It is not listed, not offered for download and not
/// resolved from the Hub: the commit it is checked against is the one the
/// holder's own verification record names when that is an immutable commit of
/// the same repository, and ``pinnedRevision`` otherwise.
public struct RetainedPublication: Sendable, Equatable {
    /// The publication as this build last listed it, at its pinned commit.
    public let descriptor: ModelDescriptor
    /// The upstream the container's `index.json` names, and at which commit.
    public let sourceRepository: String
    public let sourceRevision: String
    /// An earlier commit of the repository the listing names, rather than
    /// another repository: Qwen4's publication moved to a new commit when
    /// its source's MTP head was updated, and a copy of the earlier commit is
    /// that commit's until it is updated in place
    /// (``PublicationUpdatePlan``). Such a release is recognised only while
    /// the listing names the same repository at another commit.
    public let isEarlierCommitOfListing: Bool
    /// The container `format_version` this release holds when two commits of
    /// the same publication repack the same upstream revision into different
    /// container layouts (for example Qwen4 container v1 separate tiles vs v2
    /// co-located expert bundles). Nil matches any format version.
    public let containerFormatVersion: Int?
    /// When true, matches only containers whose `index.json` lacks both
    /// `configuration` and `tokenizer` metadata (such as DeepSeek V4 Flash at
    /// `37bfd0311d68`, before `44467e2442de` added `config.json` and
    /// `tokenizer.json` for the same upstream commit).
    public let lacksChatMetadata: Bool

    public init(
        descriptor: ModelDescriptor, sourceRepository: String, sourceRevision: String,
        isEarlierCommitOfListing: Bool = false, containerFormatVersion: Int? = nil,
        lacksChatMetadata: Bool = false
    ) {
        precondition(
            descriptor.source.repo?.isPinnedCommit == true,
            "a retained publication is pinned to an immutable commit")
        self.descriptor = descriptor
        self.sourceRepository = sourceRepository
        self.sourceRevision = sourceRevision
        self.isEarlierCommitOfListing = isEarlierCommitOfListing
        self.containerFormatVersion = containerFormatVersion
        self.lacksChatMetadata = lacksChatMetadata
    }

    public var model: ModelID { descriptor.id }
    public var repositoryID: String { descriptor.source.repo?.repoID ?? "" }
    public var pinnedRevision: String { descriptor.source.repo?.revision ?? "" }

    /// Whether `index` is a container of this publication's release: exactly
    /// one source, this upstream at this full commit, and this release's
    /// container format version when specified.
    public func holds(_ index: ArtifactIndexIdentity) -> Bool {
        guard index.repositories.count == 1, let source = index.repositories.first else {
            return false
        }
        guard source.repoID.caseInsensitiveCompare(sourceRepository) == .orderedSame,
            source.revision == sourceRevision
        else { return false }
        if let expected = containerFormatVersion, index.containerFormatVersion != expected {
            return false
        }
        if lacksChatMetadata, index.configuration != nil || index.tokenizer != nil {
            return false
        }
        return true
    }

    /// Whether `repoID` names this publication's repository.
    public func isRepository(_ repoID: String) -> Bool {
        repositoryID.caseInsensitiveCompare(repoID) == .orderedSame
    }

    /// The publication a container of this release answers to.
    ///
    /// The holder's own record chooses the commit when it names an immutable
    /// commit of this repository: the original V4.1 repository moved on two
    /// card-only commits after the pinned one, and a copy downloaded at the
    /// later head carries the later card. The record only chooses which
    /// question is asked; the ledger still answers it against the files on
    /// disk, and a pass still reads them against that commit's tree.
    ///
    /// The counts are the pinned commit's. A later commit's card has another
    /// size, so a verifier derives that commit's descriptor from its own tree
    /// (``descriptor(from:at:)``) rather than reconcile it against these.
    public func descriptor(recordedBy record: ArtifactVerificationRecord?) -> ModelDescriptor {
        // An earlier commit of the listed repository answers at its own
        // commit only: a record of a later commit of the same repository is
        // the listed publication's, not this release's.
        guard !isEarlierCommitOfListing,
            let recorded = record?.evidence?.repository,
            isRepository(recorded.repoID), recorded.isPinnedCommit,
            recorded.revision != pinnedRevision
        else { return descriptor }
        return replacingSource(with: recorded)
    }

    /// This publication's descriptor at `repository`, with the counts of the
    /// complete tree `files` that commit publishes, or nil when that tree is not
    /// this release: another repository, a branch, or a payload that is not
    /// file for file and byte for byte the pinned commit's.
    public func descriptor(from files: [RepoFile], at repository: HuggingFaceRepoRef)
        -> ModelDescriptor?
    {
        guard isRepository(repository.repoID), repository.isPinnedCommit else { return nil }
        let derived = HuggingFaceCatalogSource.descriptor(
            id: descriptor.id, layout: descriptor.layout, architecture: descriptor.architecture,
            repo: repository, files: files, carryingOver: descriptor)
        guard derived.payloadFileCount == descriptor.payloadFileCount,
            derived.payloadBytes == descriptor.payloadBytes
        else { return nil }
        return derived
    }

    private func replacingSource(with repository: HuggingFaceRepoRef) -> ModelDescriptor {
        ModelDescriptor(
            id: descriptor.id, displayName: descriptor.displayName,
            precisionTag: descriptor.precisionTag,
            architecture: descriptor.architecture, layout: descriptor.layout,
            source: .huggingFaceRepo(repository),
            payloadBytes: descriptor.payloadBytes, metadataBytes: descriptor.metadataBytes,
            payloadFileCount: descriptor.payloadFileCount,
            metadataFileCount: descriptor.metadataFileCount,
            largestFileBytes: descriptor.largestFileBytes,
            minimumBudgetBytes: descriptor.minimumBudgetBytes, runner: descriptor.runner,
            licenseName: descriptor.licenseName,
            licenseAcknowledgementRequired: descriptor.licenseAcknowledgementRequired,
            notes: descriptor.notes)
    }
}

/// The publications this build retains, in the order they were retired.
public enum RetainedPublications {
    /// DeepSeek V4.1 Flash, original release: `deepseek-ai/DeepSeek-V4.1-Flash`
    /// at `df42c109`, published as `nanguoyu/DeepSeek-V4.1-Flash-minirun`.
    ///
    /// The values are the bundled catalogue's entry as it shipped in 0.5 and
    /// 0.6, at the commit that catalogue pinned, and agree with the tree
    /// recorded on the day it was published (`RecordedFixtures.deepseekV41Flash`).
    /// The 1017 container replaced it in the catalogue (ADR 0024, steps note);
    /// a copy someone already holds is still verified and still chats.
    public static let deepseekV41FlashOriginal = RetainedPublication(
        descriptor: ModelDescriptor(
            id: .deepseekV41Flash,
            displayName: "DeepSeek V4.1 Flash",
            precisionTag: "4-bit",
            architecture: .deepseekV41FlashMoE,
            layout: .v41FlashUnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4.1-Flash-minirun",
                    revision: "fbf8d74eae864a622d2773d62085b4a0bc99344e")),
            payloadBytes: 517_260_264_264,
            metadataBytes: 8_854_542,
            payloadFileCount: 557,
            metadataFileCount: 67,
            largestFileBytes: 8_192_016_384,
            minimumBudgetBytes: 3_410_000_000,
            runner: .decodeRunner,
            licenseName: "MIT (repository tag license:mit)",
            licenseAcknowledgementRequired: true,
            notes: [
                "DeepSeek's original release of V4.1 Flash, the container this build listed "
                    + "before the 1017 release replaced it. A copy already on a drive is "
                    + "verified against its own publication and chats as before."
            ]),
        sourceRepository: "deepseek-ai/DeepSeek-V4.1-Flash",
        sourceRevision: "df42c109f1defefcbfcedbe7d905718a12266e40")

    /// DeepSeek V4.1 Flash, 1017 release: `deepseek-ai/DeepSeek-V4.1-Flash-1017`
    /// at `08c8657f`, published as `nanguoyu/DeepSeek-V4.1-Flash-1017-minirun`.
    ///
    /// The values are the bundled catalogue's entry as it shipped from 0.7, at
    /// the commit that catalogue pinned. The 1214 container replaced it in the
    /// catalogue; a copy someone already holds, or finishes downloading, is
    /// still verified and still chats.
    public static let deepseekV41Flash1017 = RetainedPublication(
        descriptor: ModelDescriptor(
            id: .deepseekV41Flash,
            displayName: "DeepSeek V4.1 Flash 1017",
            precisionTag: "4-bit",
            architecture: .deepseekV41FlashMoE,
            layout: .v41FlashUnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4.1-Flash-1017-minirun",
                    revision: "f05a3185ea1372c37328a61c060a486f942677b9")),
            payloadBytes: 517_260_264_264,
            metadataBytes: 7_066_074,
            payloadFileCount: 557,
            metadataFileCount: 67,
            largestFileBytes: 8_192_016_384,
            minimumBudgetBytes: 3_410_000_000,
            runner: .decodeRunner,
            licenseName: "MIT (repository tag license:mit)",
            licenseAcknowledgementRequired: true,
            notes: [
                "DeepSeek's 1017 release of V4.1 Flash, the container this build listed "
                    + "before the 1214 release replaced it. A copy already on a drive is "
                    + "verified against its own publication and chats as before."
            ]),
        sourceRepository: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        sourceRevision: "08c8657f02291e11b6f6b63e0e16014f8e748518")

    /// DeepSeek V4 Flash 0731 at its initial 2026-08-11 commit `37bfd0311d68`,
    /// before `44467e2442de` added `config.json` and `tokenizer.json`.
    ///
    /// A copy verified at `37bfd0311d68` keeps its complete verification
    /// identity while the catalogue lists `44467e2442de`, so the model page
    /// offers the 4-file (6.4 MB) incremental update that carries forward all
    /// 577 payload files rather than treating the copy as incomplete.
    public static let deepseekV4FlashEarlier = RetainedPublication(
        descriptor: ModelDescriptor(
            id: .deepseekV4Flash,
            displayName: "DeepSeek V4 Flash 0731",
            precisionTag: "4-bit",
            architecture: .deepseekV4FlashMoE,
            layout: .v4FlashUnitBundle,
            source: .huggingFaceRepo(
                HuggingFaceRepoRef(
                    repoID: "nanguoyu/DeepSeek-V4-Flash-0731-minirun",
                    revision: "37bfd0311d681018c5bb74a24625c0522c1f0883")),
            payloadBytes: 166_893_192_184,
            metadataBytes: 527_260,
            payloadFileCount: 577,
            metadataFileCount: 51,
            largestFileBytes: 1_140_867_072,
            minimumBudgetBytes: 2_000_000_000,
            runner: .decodeRunner,
            licenseName: "MIT (repository tag license:mit)",
            licenseAcknowledgementRequired: true,
            notes: [
                "628 files: 577 payload, 51 metadata. The initial 2026-08-11 commit before "
                    + "config.json and tokenizer.json were added at 44467e2442de."
            ]),
        sourceRepository: "deepseek-ai/DeepSeek-V4-Flash-0731",
        sourceRevision: "7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        isEarlierCommitOfListing: true,
        lacksChatMetadata: true)

    /// Retired-repository publications this build no longer lists on the Hub.
    public static let all: [RetainedPublication] = [
        deepseekV41FlashOriginal, deepseekV41Flash1017,
    ]

    /// Earlier commits of still-listed repositories retained so verified copies
    /// can update in place to the current commit without re-downloading payload
    /// files.
    public static let earlierCommits: [RetainedPublication] = [
        deepseekV4FlashEarlier,
    ]

    /// The full retained table carried by default on ``ModelCatalogSnapshot``.
    public static let defaultRetained: [RetainedPublication] = all + earlierCommits

    /// Whether `repoID` names a retained publication's repository.
    public static func isRetained(repositoryID repoID: String) -> Bool {
        all.contains { $0.isRepository(repoID) }
    }

    /// The retained publication of `model` whose release `index` states.
    public static func publication(
        of model: ModelID, holding index: ArtifactIndexIdentity,
        in retained: [RetainedPublication] = all
    ) -> RetainedPublication? {
        retained.first { $0.model == model && $0.holds(index) }
    }

    /// Whether a directory whose `index.json` is `index` contradicts a plan to
    /// fill it from `plannedRepository`, although both name the same model: the
    /// index is a retained release and the plan is another publication, or the
    /// plan is a retained publication and the index another release. A 1214
    /// transfer must not take a 1017 container's folder as its own.
    public static func contradicts(
        _ index: ArtifactIndexIdentity, plannedRepository: String,
        in retained: [RetainedPublication] = all
    ) -> Bool {
        retained.contains { publication in
            publication.holds(index) != publication.isRepository(plannedRepository)
        }
    }
}

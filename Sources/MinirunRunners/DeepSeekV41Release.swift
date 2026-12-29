import Foundation
import MinirunKit
import ModelAdapters

/// One upstream release of DeepSeek V4.1 Flash weights that a container may be
/// converted from, and the repository Minirun publishes that container as.
///
/// ADR 0024 makes `deepseek-ai/DeepSeek-V4.1-Flash-1017` a second container
/// beside the original rather than a new revision of it: different safetensors
/// bytes, the same configuration, tokenizer, tensor table and inference code.
/// `deepseek-ai/DeepSeek-V4.1-Flash-1214` is a third on the same terms.
/// So a container is recognised by what it states about itself, the source
/// repository and revision in its own `index.json`, and that pair is looked up
/// here. A pair this table does not name is refused by the runner, the App
/// binding and the gate alike; nothing falls back to the original.
///
/// The inference code is the same for every release: the runner implements
/// ``DeepSeekV41UpstreamInference``, which names the original repository at
/// `314113f8`, whichever release the weights come from. A run record therefore
/// carries the weights source from the container and the inference source from
/// that constant, and for 1017 and 1214 the two name different repositories.
///
/// `Tools/v41_flash/v41_sources.py` describes the same releases for the
/// conversion and publication tools; the two tables are held equal by
/// `DeepSeekV41ReleaseTests`.
public struct DeepSeekV41Release: Sendable, Hashable, CustomStringConvertible {
    /// The name `v41_sources.py` gives the release (`--source`).
    public let name: String
    /// The upstream repository the safetensors bytes were read from.
    public let sourceRepository: String
    /// The full commit of ``sourceRepository`` the bytes were read at.
    public let sourceRevision: String
    /// The Minirun repository that publishes the container. Its commits are
    /// pinned elsewhere: the bundled catalogue holds the listed release's and
    /// `RetainedPublications` the earlier ones'.
    public let publicationRepository: String

    public var inferenceRepository: String { DeepSeekV41UpstreamInference.repository }
    public var inferenceRevision: String { DeepSeekV41UpstreamInference.revision }

    public var description: String {
        "DeepSeek V4.1 Flash \(name) (\(sourceRepository)@\(sourceRevision.prefix(8)))"
    }

    /// The release every default names: the container published since
    /// September as `nanguoyu/DeepSeek-V4.1-Flash-minirun`.
    public static let original = DeepSeekV41Release(
        name: "original",
        sourceRepository: "deepseek-ai/DeepSeek-V4.1-Flash",
        sourceRevision: "df42c109f1defefcbfcedbe7d905718a12266e40",
        publicationRepository: "nanguoyu/DeepSeek-V4.1-Flash-minirun")

    /// `deepseek-ai/DeepSeek-V4.1-Flash-1017` (ADR 0024).
    public static let release1017 = DeepSeekV41Release(
        name: "1017",
        sourceRepository: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        sourceRevision: "08c8657f02291e11b6f6b63e0e16014f8e748518",
        publicationRepository: "nanguoyu/DeepSeek-V4.1-Flash-1017-minirun")

    /// `deepseek-ai/DeepSeek-V4.1-Flash-1214`, the release the catalogue lists.
    /// The 2-bit entry comes from the same upstream weights but from another
    /// repository's GGUF, so it is not one of these containers.
    public static let release1214 = DeepSeekV41Release(
        name: "1214",
        sourceRepository: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        sourceRevision: "1589ebaad349c28fa53ee02584ff0b48c1728522",
        publicationRepository: "nanguoyu/DeepSeek-V4.1-Flash-1214-minirun")

    /// Every release a V4.1 container may be converted from, in the order
    /// DeepSeek published them.
    public static let known: [DeepSeekV41Release] = [original, release1017, release1214]

    public static func named(_ name: String) -> DeepSeekV41Release? {
        known.first { $0.name == name }
    }

    /// The release whose weights are `repository` at `revision`, or nil.
    ///
    /// The repository compares without case, as Hugging Face resolves it; the
    /// revision compares exactly, so an abbreviated or upper-case commit is not
    /// a release.
    public static func identify(
        sourceRepository repository: String, sourceRevision revision: String
    ) -> DeepSeekV41Release? {
        known.first {
            $0.sourceRepository.caseInsensitiveCompare(repository) == .orderedSame
                && $0.sourceRevision == revision
        }
    }

    /// The release a container's `index.json` states: exactly one source, with
    /// its revision, in the unit-bundle shape every V4.1 container has.
    public static func identify(_ index: ArtifactIndexIdentity) -> DeepSeekV41Release? {
        guard index.shape == .singleSourceUnits, index.repositories.count == 1,
            let source = index.repositories.first, let revision = source.revision
        else { return nil }
        return identify(sourceRepository: source.repoID, sourceRevision: revision)
    }
}

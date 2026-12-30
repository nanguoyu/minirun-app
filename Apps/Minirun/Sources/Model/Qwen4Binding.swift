import Foundation
import MinirunKit
import MinirunRunners

/// Qwen4-35B-A3B's catalogue entry, bound at launch from its publication
/// (``Qwen4Publication``): the pinned repository at its promoted `main`
/// commit, and nothing else.
///
/// The publication's tree is fetched from the Hub like any owned repository's
/// and the entry built over it (``PreparedCatalogEntries/qwen4A(repository:files:)``),
/// so a download and its verification are the generic ones, and a copy on a
/// drive is verified only against that tree, as every other model's is. A
/// container is never bound from its own manifest.
///
/// The entry built from the Hub is kept (``remembered(in:)``) the way the
/// catalogue keeps its last successful response, so a copy verified while
/// online stays usable offline; with neither, there is no Qwen4 entry, and a
/// Qwen4 container on a drive stays unidentified, as another model's does
/// without a catalogue.
@MainActor
final class Qwen4Binding {
    static let rememberedEntryKey = "minirun.qwen4.publicationEntry"

    private let treeClient: HuggingFaceTreeClient
    private let defaults: UserDefaults?

    /// The entry, once the publication is bound.
    private(set) var descriptor: ModelDescriptor?
    /// Why the last attempt to bind was refused.
    private(set) var refusal: String?
    var isPreparing = false

    /// `defaults` keeps the entry between launches; nil keeps nothing.
    init(transport: any HTTPTransport, defaults: UserDefaults? = nil) {
        self.treeClient = HuggingFaceTreeClient(transport: transport)
        self.defaults = defaults
        descriptor = defaults.flatMap(Self.remembered(in:))
    }

    /// The entry a previous launch built from the publication's tree, while
    /// it is still the pinned publication's.
    static func remembered(in defaults: UserDefaults) -> ModelDescriptor? {
        guard let data = defaults.data(forKey: rememberedEntryKey),
            let descriptor = try? JSONDecoder().decode(ModelDescriptor.self, from: data),
            descriptor.id == .qwen4_35BA3B,
            let repository = descriptor.source.repo,
            Qwen4Publication.isPinnedPublication(repository)
        else { return nil }
        return descriptor.carryingThisBuildsName()
    }

    /// Bind the publication at its pinned revision.
    @discardableResult
    func bindPublication() async throws -> ModelDescriptor? {
        guard let repository = Qwen4Publication.published else { return nil }
        let files = try await treeClient.files(in: repository)
        let descriptor = try PreparedCatalogEntries.qwen4A(repository: repository, files: files)
        self.descriptor = descriptor
        refusal = nil
        if let defaults, let data = try? JSONEncoder().encode(descriptor) {
            defaults.set(data, forKey: Self.rememberedEntryKey)
        }
        return descriptor
    }

    func noteRefusal(_ error: Error) {
        refusal = String(describing: error)
    }

    /// The row Find Models shows for the publication: the entry's id and
    /// name at the pinned revision, the only tree this binding builds from.
    static var reference: PublishedModelReference? {
        Qwen4Publication.published.map {
            PublishedModelReference(
                id: .qwen4_35BA3B, displayName: Qwen4Publication.displayName,
                precisionTag: Qwen4Publication.precisionTag, repository: $0)
        }
    }

    /// Whether `published` names the publication's repository, at any
    /// revision and under any id: a row this binding owns, for which the
    /// generic published-model resolution must not build an entry.
    static func claims(_ published: PublishedModelReference) -> Bool {
        Qwen4Publication.isQwen4Repository(published.repository.repoID)
    }

    /// `listing` with the publication's repository as this binding's row.
    ///
    /// The live index names the repository at whatever `main` is now and,
    /// because the bundled catalogue does not carry Qwen4, under the id the
    /// generic source gives a repository it does not recognise. Resolving
    /// that row built an unrecognised entry, which ``applying(to:)`` then
    /// replaced with the bound one, so the row never found its entry and its
    /// page said it "was not retained". The row is the binding's instead: the
    /// bound entry's id and name, at the pinned revision.
    static func claiming(_ listing: [PublishedModelReference]) -> [PublishedModelReference] {
        listing.compactMap { published in
            claims(published) ? reference : published
        }
    }

    /// `snapshot` with the bound entry in place of any row of the same
    /// repository (a published repository the live catalogue lists as
    /// unrecognised) or of the same model.
    func applying(to snapshot: ModelCatalogSnapshot) -> ModelCatalogSnapshot {
        guard let descriptor else { return snapshot }
        let current = descriptor.carryingThisBuildsName()
        let repository = current.source.repo?.repoID.lowercased()
        let others = snapshot.models.filter { model in
            model.id != current.id
                && (repository == nil || model.source.repo?.repoID.lowercased() != repository)
        }
        // Earlier commits of the publication stay recognised, so a copy not
        // yet updated is verified against its own commit and keeps chatting.
        let earlier = Qwen4Publication.retained.filter { release in
            !snapshot.retained.contains(release)
        }
        return ModelCatalogSnapshot(
            schemaVersion: snapshot.schemaVersion,
            generatedAt: snapshot.generatedAt,
            origin: snapshot.origin,
            models: others + [current],
            retained: snapshot.retained + earlier)
    }
}

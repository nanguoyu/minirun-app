import Foundation
import MinirunKit
import ModelAdapters
import XCTest

@testable import MinirunRunners

/// Where a V4.1 gate arm's container is published, if anywhere.
enum DeepSeekV41GatePublication: Equatable {
    /// The release's own repository at this immutable commit.
    case published(revision: String)
    /// No publication exists yet: the container is verified against the digest
    /// table at this path (``DeepSeekV41UnpublishedTree``).
    case unpublished(tree: URL)
}

/// What a gate arm holds its generated ids to.
enum DeepSeekV41GateExpectation: Equatable {
    /// A recording arm.
    case unstated
    /// These ids, as a prefix of the run's.
    case ids([Int])
    /// The identified release's ``DeepSeekV41StandingReference``.
    case releaseReference
}

/// The digest table an unpublished V4.1 container is verified against.
///
/// A published container is verified against its repository's tree, which the
/// Hub serves and Minirun did not write. A container that has not been
/// published has no such tree, so this arm takes one as a stated input: a JSON
/// array in the Hub's own tree format (`type`, `path`, `size`,
/// `lfs.oid`, `lfs.size`), one entry per file, written on the cluster by
/// `Tools/v41_flash/write_unpublished_tree.py` over the staged container the
/// cluster verified. The Mac's full verification then reads every byte of its
/// copy against it, through the same `ArtifactVerifier` a published container
/// goes through.
///
/// It is served by ``Transport`` from an `.invalid` host, so nothing here can
/// reach the Hub, and it is named ``PreparedCatalogEntries/deepseekV41Flash1017UnpublishedRepository``
/// at a revision that is the table's own SHA-256 cut to forty characters. That
/// pair is what the verification evidence, and so the run record's
/// `publicationRepository` and `publicationRevision`, carry.
struct DeepSeekV41UnpublishedTree {
    static let endpoint = URL(string: "https://unpublished.minirun.invalid")!

    let files: [RepoFile]
    let body: Data
    let repository: HuggingFaceRepoRef

    init(contentsOf url: URL) throws {
        try self.init(body: Data(contentsOf: url))
    }

    init(body: Data) throws {
        let files = try HuggingFaceTreeClient.decodePage(body)
        guard files.contains(where: { $0.path == "index.json" }) else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE", "a table without index.json")
        }
        for file in files {
            guard case .sha256 = file.digest else {
                throw V41ProductGateConfigurationError.invalid(
                    "MINIRUN_V41_PRODUCT_UNPUBLISHED_TREE",
                    "\(file.path) carries no SHA-256")
            }
        }
        self.files = files
        self.body = body
        self.repository = HuggingFaceRepoRef(
            repoID: PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository,
            revision: String(FileDigestComputer.sha256(of: body).prefix(40)))
    }

    var client: HuggingFaceTreeClient {
        HuggingFaceTreeClient(
            transport: Transport(body: body, repository: repository, files: files),
            endpoint: Self.endpoint)
    }

    /// Answers the two requests a complete tree takes, the tree page and the
    /// repository-info sibling set, for this repository at this revision only.
    struct Transport: HTTPTransport {
        let body: Data
        let repository: HuggingFaceRepoRef
        let files: [RepoFile]

        func data(for request: HTTPRequest) async throws -> HTTPResponse {
            guard request.url.host == DeepSeekV41UnpublishedTree.endpoint.host else {
                throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
            }
            let base = "/api/models/\(repository.repoID)"
            switch request.url.path {
            case "\(base)/tree/\(repository.revision)":
                return HTTPResponse(statusCode: 200, headers: [:], body: body)
            case "\(base)/revision/\(repository.revision)":
                return HTTPResponse(
                    statusCode: 200, headers: [:],
                    body: try JSONSerialization.data(withJSONObject: [
                        "sha": repository.revision,
                        "siblings": files.map { ["rfilename": $0.path] },
                    ]))
            default:
                return HTTPResponse(statusCode: 404, headers: [:], body: nil)
            }
        }

        func download(_ request: HTTPRequest, into sink: HTTPDownloadSink) async throws
            -> HTTPResponse
        {
            throw HTTPTransportError.notHTTP(url: request.url.absoluteString)
        }
    }
}

/// A V4.1 container verified for a gate arm: which release it is, which
/// publication it was verified against, and the rooted authority the runner
/// takes. Shared by the product gate and the session gate.
struct DeepSeekV41GateArtifact {
    let release: DeepSeekV41Release
    let publication: HuggingFaceRepoRef
    let authority: ArtifactRuntimeAuthority
    let vocabulary: DeepSeekV4Vocabulary

    /// The container's release, from its own `index.json`; the catalogue
    /// entry for that release's publication (or for the unpublished stand-in);
    /// then a full verification and the authority built from its evidence.
    static func verify(
        _ configuration: DeepSeekV41ProductGateConfiguration, label: String
    ) async throws -> DeepSeekV41GateArtifact {
        let root = configuration.artifactRoot.standardizedFileURL
        let index = ArtifactIndexIdentity.parse(
            try Data(contentsOf: root.appendingPathComponent("index.json")))
        let release = try configuration.release(statedBy: index)
        print(
            "[\(label)] container states \(release); inference "
                + "\(release.inferenceRepository)@\(release.inferenceRevision.prefix(8))")

        let tokenProvider = configuration.huggingFaceToken.map { token in
            { @Sendable in token as String? }
        }
        let transport = URLSessionTransport()
        let hub = HuggingFaceTreeClient(transport: transport, token: tokenProvider)
        let catalog: ModelCatalogSnapshot
        let tree: HuggingFaceTreeClient
        switch configuration.publication {
        case .published(let revision)
        where release != .release1214 || configuration.usesBundledCatalog:
            catalog = try pinnedCatalog(release: release, index: index, revision: revision)
            tree = hub
        case .published(let revision):
            // 1214 at the commit the arm names: the shipped entry over that
            // commit's own complete tree, so the gate sees what is published
            // there rather than what this build pins.
            let publication = HuggingFaceRepoRef(
                repoID: release.publicationRepository, revision: revision)
            catalog = try preparedCatalog(
                release: release, repository: publication,
                files: try await hub.files(in: publication))
            tree = hub
        case .unpublished(let path):
            let table = try DeepSeekV41UnpublishedTree(contentsOf: path)
            print(
                "[\(label)] UNPUBLISHED: verifying against \(path.path), recorded as "
                    + "\(table.repository.repoID)@\(table.repository.revision)")
            catalog = try preparedCatalog(
                release: release, repository: table.repository, files: table.files)
            tree = table.client
        }
        let descriptor = try XCTUnwrap(catalog.descriptor(.deepseekV41Flash))
        let publication = try XCTUnwrap(descriptor.source.repo)

        let ledger = InMemoryVerificationLedger()
        let location = ArtifactLocator(
            catalog: catalog, verificationLedger: ledger, maximumDepth: 0
        ).scan(root)
        let scanned = try XCTUnwrap(
            location.artifacts.first(where: { $0.rootPath == root.path }),
            "the armed path holds no artifact")
        // Every release's upstream identifies a V4.1 container.
        guard scanned.model == .deepseekV41Flash else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_ARTIFACT (matched as "
                    + "\(scanned.model.map(\.rawValue) ?? "nothing"))", root.path)
        }
        let artifact = scanned
        guard artifact.isComplete == true else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_ARTIFACT (a short or metadata-stale local tree)",
                root.path)
        }

        let rooted = try ArtifactVerificationRoot.open(relativeComponents: [], beneath: root)
        let verifier = ArtifactVerifier(tree: tree, catalog: catalog, ledger: ledger)
        let report = try await verifier.verify(
            artifact, configuration.verificationRequest, rootedAt: rooted,
            onProgress: { progress in
                guard progress.filesChecked == progress.filesToCheck
                    || progress.filesChecked.isMultiple(of: 16)
                else { return }
                print(
                    "[\(label)] verified \(progress.filesChecked)/"
                        + "\(progress.filesToCheck) files, \(progress.bytesChecked)/"
                        + "\(progress.bytesToCheck) bytes")
            })
        guard report.isComplete else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_ARTIFACT (verification returned a refusal report)",
                root.path)
        }
        let record = try XCTUnwrap(
            ledger.record(
                matching: ArtifactVerificationLookup(
                    rootPath: artifact.rootPath, model: artifact.model,
                    repository: publication, index: artifact.index)),
            "the verification pass did not leave applicable evidence")
        let authority = try ArtifactRuntimeAuthority(
            root: rooted, evidence: try XCTUnwrap(record.evidence))
        let vocabulary = try DeepSeekV4Vocabulary(
            data: authority.openFile(
                try XCTUnwrap(authority.evidence.index.tokenizer).file
            ).readAll(maximumBytes: 32 << 20))
        return DeepSeekV41GateArtifact(
            release: release, publication: publication, authority: authority,
            vocabulary: vocabulary)
    }

    /// A one-entry catalogue at the shipped app's own pin for `release`.
    ///
    /// For 1214 it is the bundled V4.1 entry, asked for with
    /// `MINIRUN_V41_PRODUCT_CATALOG=bundled`. For the original and 1017 it is
    /// the retained publication (`RetainedPublications`) whichever catalogue
    /// the arm asks for: the listing no longer carries their repositories, so
    /// they have no live route. The original's pinned commit is also the one a
    /// drive that holds the publication byte for byte answers to while the
    /// repository's head has moved on card-only commits (the 2026-11-10 record).
    static func pinnedCatalog(
        release: DeepSeekV41Release, index: ArtifactIndexIdentity, revision: String
    ) throws -> ModelCatalogSnapshot {
        let pinned = try XCTUnwrap(
            ModelCatalog.bundled.publication(for: .deepseekV41Flash, index: index))
        let published = try XCTUnwrap(pinned.source.repo)
        guard
            published.repoID.caseInsensitiveCompare(release.publicationRepository)
                == .orderedSame, published.revision == revision
        else {
            throw V41ProductGateConfigurationError.invalid(
                "MINIRUN_V41_PRODUCT_PUBLICATION_REVISION (this build pins "
                    + "\(published.repoID)@\(published.revision))", revision)
        }
        return ModelCatalogSnapshot(generatedAt: Date(), origin: .bundled, models: [pinned])
    }

    /// A one-entry catalogue for a tree this build does not pin: a 1214
    /// publication commit the arm names, or 1017's unpublished stand-in. It
    /// retains nothing, so the container is asked about this tree and not about
    /// the retained publication of its release.
    ///
    /// ADR 0024 decision 3 holds only while the release's payload is the
    /// original's, file for file and byte for byte in total, so a tree that
    /// says otherwise is refused here rather than run on the original's
    /// arithmetic and memory budget.
    static func preparedCatalog(
        release: DeepSeekV41Release, repository: HuggingFaceRepoRef, files: [RepoFile]
    ) throws -> ModelCatalogSnapshot {
        let expected: String
        switch release {
        case .release1214: expected = release.publicationRepository
        case .release1017: expected = PreparedCatalogEntries.deepseekV41Flash1017UnpublishedRepository
        default:
            throw V41ProductGateConfigurationError.invalid(
                "the release", "\(release.name) has no prepared catalogue entry")
        }
        guard repository.repoID.caseInsensitiveCompare(expected) == .orderedSame else {
            throw V41ProductGateConfigurationError.invalid(
                "the \(release.name) tree's repository", repository.repoID)
        }
        let descriptor = try PreparedCatalogEntries.deepseekV41Flash(
            repository: repository, files: files)
        let original = RetainedPublications.deepseekV41FlashOriginal.descriptor
        guard descriptor.payloadFileCount == original.payloadFileCount,
            descriptor.payloadBytes == original.payloadBytes
        else {
            throw V41ProductGateConfigurationError.invalid(
                "the \(release.name) tree's payload",
                "\(descriptor.payloadFileCount) files, \(descriptor.payloadBytes) B; the "
                    + "original's is \(original.payloadFileCount) files, "
                    + "\(original.payloadBytes) B")
        }
        return ModelCatalogSnapshot(
            generatedAt: Date(), origin: .live, models: [descriptor], retained: [])
    }

    /// The run record names the weights the container holds, the inference code
    /// the runner implements and the publication it was verified against, each
    /// separately (ADR 0024 decision 4).
    func assertRecordNamesItsSources(
        _ data: Data, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        struct Sources: Decodable {
            let publicationRepository: String
            let publicationRevision: String
            let sourceRepository: String
            let sourceRevision: String
            let inferenceRepository: String
            let inferenceRevision: String
        }
        let record = try JSONDecoder().decode(Sources.self, from: data)
        XCTAssertEqual(record.publicationRepository, publication.repoID, file: file, line: line)
        XCTAssertEqual(record.publicationRevision, publication.revision, file: file, line: line)
        XCTAssertEqual(record.sourceRepository, release.sourceRepository, file: file, line: line)
        XCTAssertEqual(record.sourceRevision, release.sourceRevision, file: file, line: line)
        XCTAssertEqual(record.inferenceRepository, release.inferenceRepository, file: file, line: line)
        XCTAssertEqual(record.inferenceRevision, release.inferenceRevision, file: file, line: line)
    }
}

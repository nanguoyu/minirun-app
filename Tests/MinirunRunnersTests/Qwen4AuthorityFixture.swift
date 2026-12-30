import Darwin
import Foundation
import XCTest

@testable import MinirunKit
@testable import MinirunRunners

/// A Qwen4 container made into what the App hands a runner: the identity its
/// manifest states, the licence its publication carries, and complete
/// verification evidence over every file, held as a rooted
/// ``ArtifactRuntimeAuthority``.
///
/// The evidence is assembled here rather than by a verification pass, the way
/// the other runner suites assemble theirs: what these tests exercise is the
/// runner's use of the authority, and the verifier's own pass over a Qwen4
/// table is `Qwen4PublicationTests`'. File digests are the manifest's sealed
/// ones where it has them.
enum Qwen4AuthorityFixture {
    /// The repository a fixture's evidence names. It is not the publication,
    /// so a product runner (``Qwen4ProductArtifact/pinnedPublication``)
    /// refuses it; a suite states it as the publication its runner accepts
    /// (``publication(of:)``).
    static let fixtureRepository = "fixture/Qwen4-35B-A3B-container"

    /// The publication `authority`'s evidence names, for a runner a suite
    /// builds over it.
    static func publication(of authority: ArtifactRuntimeAuthority) -> HuggingFaceRepoRef {
        authority.evidence.repository
    }

    /// The fixture's own source, as its manifest names it.
    static func source(of container: URL) throws -> Qwen4ContainerSource {
        let manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: container.appendingPathComponent("manifest.json")))
            as? [String: Any]
        guard let source = manifest?["source"] as? [String: Any],
            let repo = source["repo"] as? String, let revision = source["revision"] as? String
        else { throw Qwen4ModelFixture.Failure("the manifest names no source") }
        return Qwen4ContainerSource(repository: repo, revision: revision)
    }

    /// The identity the container states, as a scan reads it: its manifest's
    /// (`ArtifactIndexIdentity.containerManifest`), with the licence its
    /// publication carries written beside it.
    ///
    /// The fixture's manifest records no tokenizer, because a runner never
    /// opens one (the App's tokenizer does): a stand-in file goes where the
    /// identity says the official one is, and the identity states the
    /// official file the runner's gate checks.
    static func identity(
        of container: URL, source: Qwen4ContainerSource
    ) throws -> ArtifactIndexIdentity {
        let manager = FileManager.default
        let licence = container.appendingPathComponent("LICENSE")
        if !manager.fileExists(atPath: licence.path) {
            try Data("Apache License, Version 2.0\n".utf8).write(to: licence)
        }
        let manifest = try Data(contentsOf: container.appendingPathComponent("manifest.json"))
        if let stated = ArtifactIndexIdentity.containerManifest(manifest) { return stated }
        let tokenizer = container.appendingPathComponent("tiktoken.model")
        if !manager.fileExists(atPath: tokenizer.path) {
            try Data("stand-in\n".utf8).write(to: tokenizer)
        }
        let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: manifest) as? [String: Any])
        let files = try XCTUnwrap(object["files"] as? [String: [String: Any]])
        let config = try Data(contentsOf: container.appendingPathComponent("config.json"))
        return ArtifactIndexIdentity(
            shape: .singleSourceUnits,
            repositories: [ArtifactSourceRepo(repoID: source.repository, revision: source.revision)],
            format: "qwen4_moe_container", relationship: "byte-preserving repack",
            declaredFileCount: files.count,
            declaredBytes: files.values.reduce(UInt64(0)) {
                $0 + UInt64($1["bytes"] as? Int ?? 0)
            },
            tokenizer: ArtifactTokenizerIdentity(
                file: "tiktoken.model", bytes: 4_827_458,
                sha256: "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
                sourceRepo: source.repository, sourceRevision: source.revision,
                license: "LICENSE"),
            configuration: ArtifactConfigurationIdentity(
                file: "config.json", bytes: UInt64(config.count),
                sha256: FileDigestComputer.sha256(of: config), sourceRepo: source.repository,
                sourceRevision: source.revision),
            topLevelKeys: object.keys.sorted())
    }

    /// Complete evidence over every file under `container`, which must be a
    /// direct child of `location`, held as a rooted authority.
    /// `repository` is the publication the evidence names; nil names the
    /// fixture's own (``fixtureRepository``).
    static func authority(
        for container: URL, beneath location: URL, index: ArtifactIndexIdentity,
        sealed: [String: String] = [:], repository: HuggingFaceRepoRef? = nil,
        model: ModelID = .qwen4_35BA3B
    ) throws -> ArtifactRuntimeAuthority {
        let root = try ArtifactVerificationRoot.open(
            relativeComponents: [container.lastPathComponent], beneath: location)
        let keys: Set<URLResourceKey> = [.isRegularFileKey]
        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: container, includingPropertiesForKeys: Array(keys),
                options: [.skipsHiddenFiles]))
        let canonicalRoot = container.resolvingSymlinksInPath().standardizedFileURL.path
        var files: [ArtifactVerifiedFile] = []
        for case let url as URL in enumerator {
            guard try url.resourceValues(forKeys: keys).isRegularFile == true else { continue }
            let canonical = url.resolvingSymlinksInPath().standardizedFileURL.path
            let relative = String(canonical.dropFirst(canonicalRoot.count + 1))
            let descriptor = Darwin.open(url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
            guard descriptor >= 0 else { throw POSIXError(.EIO) }
            defer { _ = Darwin.close(descriptor) }
            let identity = try ArtifactFilesystemEvidence.identity(
                of: descriptor, path: relative, expectedDirectory: false)
            let digest = try sealed[relative] ?? FileDigestComputer.sha256(ofFileAt: url)
            files.append(
                ArtifactVerifiedFile(
                    path: relative, expectedSizeBytes: identity.sizeBytes,
                    digest: .sha256(hex: digest),
                    isPayload: RepoFileClassification.isPayload(path: relative),
                    filesystem: identity))
        }
        files.sort { $0.path < $1.path }
        let repoFiles = files.map {
            RepoFile(
                path: $0.path, sizeBytes: $0.expectedSizeBytes, digest: $0.digest,
                isPayload: $0.isPayload)
        }
        let plan = ArtifactDigestPlanIdentity.compute(repoFiles)
        let payload = files.filter(\.isPayload).reduce(UInt64(0)) { $0 + $1.expectedSizeBytes }
        let metadata = files.filter { !$0.isPayload }.reduce(UInt64(0)) {
            $0 + $1.expectedSizeBytes
        }
        let evidence = ArtifactVerificationEvidence(
            model: model,
            repository: repository
                ?? HuggingFaceRepoRef(
                    repoID: fixtureRepository,
                    revision: String(plan.prefix(40)).padding(
                        toLength: 40, withPad: "0", startingAt: 0)),
            treeIdentity: plan, completenessAuthorityIdentity: plan, selectedPlanIdentity: plan,
            treeFileCount: files.count,
            treePayloadFileCount: files.filter(\.isPayload).count,
            treeMetadataFileCount: files.filter { !$0.isPayload }.count,
            treeBytes: payload + metadata, treePayloadBytes: payload,
            treeMetadataBytes: metadata, selectedBytes: payload + metadata,
            index: index, root: root.artifactIdentity, files: files)
        return try ArtifactRuntimeAuthority(root: root, evidence: evidence)
    }

    /// The digests a container's manifest seals, by path.
    static func sealedDigests(of container: URL) throws -> [String: String] {
        let manifest = try XCTUnwrap(
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: container.appendingPathComponent("manifest.json")))
                as? [String: Any])
        var digests = [String: String]()
        for key in ["files", "metadata_files"] {
            for (path, record) in manifest[key] as? [String: [String: Any]] ?? [:] {
                if let digest = record["sha256"] as? String { digests[path] = digest }
            }
        }
        return digests
    }
}

import Foundation
import MinirunKit
import XCTest

@testable import MinirunRunners

/// A copy of an earlier release of Qwen4's publication
/// (``Qwen4Publication/earlierReleases``) chats with the head it holds until
/// it is updated. Two gates decide whether it may: the structural one the App
/// asks before it offers the model at all
/// (``Qwen4ProductArtifact/acceptsProductCopy(_:)``), and the run's own
/// (``Qwen4ProductArtifact/validateExecutionEvidence(_:source:publication:)``).
/// The first admitted only the pinned source while the second admitted the
/// earlier release too, so a verified copy of the release before 0.7.2 read
/// as needing an update and could not start a chat. These tests hold the two
/// gates to one rule.
final class Qwen4EarlierReleaseTests: XCTestCase {
    private var location: URL!
    private var container: URL!

    override func setUpWithError() throws {
        location = try Qwen4ModelFixture.makeScratch("earlier-release-\(UUID().uuidString.prefix(8))")
        container = try Qwen4ModelFixture.unpack("a", into: location)
    }

    override func tearDownWithError() throws {
        Qwen4ModelFixture.removeScratch(location)
    }

    private var earlier: Qwen4Publication.Release {
        Qwen4Publication.earlierReleases.first { $0.sourceRevision != Qwen4Publication.sourceRevision }
            ?? Qwen4Publication.earlierReleases[0]
    }

    private var earlierSource: Qwen4ContainerSource {
        Qwen4ContainerSource(
            repository: Qwen4Publication.sourceRepository, revision: earlier.sourceRevision)
    }

    private var pinnedPublication: HuggingFaceRepoRef { Qwen4ProductArtifact.pinnedPublication }

    private func index(_ source: Qwen4ContainerSource) throws -> ArtifactIndexIdentity {
        try Qwen4AuthorityFixture.identity(of: container, source: source)
    }

    private func authority(
        source: Qwen4ContainerSource, publication: HuggingFaceRepoRef
    ) throws -> ArtifactRuntimeAuthority {
        try Qwen4AuthorityFixture.authority(
            for: container, beneath: location, index: try index(source),
            sealed: try Qwen4AuthorityFixture.sealedDigests(of: container),
            repository: publication)
    }

    func testTheProductGateAdmitsThePinnedSourceAndEveryEarlierRelease() throws {
        XCTAssertFalse(Qwen4Publication.earlierReleases.isEmpty)
        XCTAssertTrue(Qwen4ProductArtifact.acceptsProductCopy(try index(.artifactA)))
        for release in Qwen4Publication.earlierReleases {
            let source = Qwen4ContainerSource(
                repository: Qwen4Publication.sourceRepository, revision: release.sourceRevision)
            XCTAssertTrue(
                Qwen4ProductArtifact.acceptsProductCopy(try index(source)), release.revision)
            // The gate with a stated source is that source's alone.
            if source != .artifactA {
                XCTAssertFalse(Qwen4ProductArtifact.accepts(try index(source)), release.revision)
            }
            XCTAssertTrue(
                Qwen4ProductArtifact.accepts(try index(source), source: source), release.revision)
        }
        XCTAssertEqual(Qwen4ContainerSource.product.first, .artifactA)
        let distinctSources = Set(
            [Qwen4Publication.sourceRevision]
                + Qwen4Publication.earlierReleases.map(\.sourceRevision))
        XCTAssertEqual(Qwen4ContainerSource.product.count, distinctSources.count)
    }

    func testTheProductGateRefusesASourceNoReleaseRepacks() throws {
        let unlisted = Qwen4ContainerSource(
            repository: Qwen4Publication.sourceRepository,
            revision: String(repeating: "e", count: 40))
        XCTAssertFalse(Qwen4ProductArtifact.acceptsProductCopy(try index(unlisted)))
        let otherRepository = Qwen4ContainerSource(
            repository: "someone/Qwen4-35B-A3B", revision: Qwen4Publication.sourceRevision)
        XCTAssertFalse(Qwen4ProductArtifact.acceptsProductCopy(try index(otherRepository)))
    }

    /// Every copy the structural gate admits, verified against its own
    /// release's commit, passes the run's gate: the App never offers a copy
    /// a run then refuses, and never withholds one a run would read.
    func testEveryCopyTheGateAdmitsRunsAgainstItsOwnCommit() throws {
        XCTAssertNoThrow(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                try authority(source: .artifactA, publication: pinnedPublication)))
        XCTAssertNoThrow(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                try authority(source: earlierSource, publication: earlier.reference)))
        let v1SameSource = Qwen4Publication.earlierReleases[0]
        XCTAssertNoThrow(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                try authority(source: .artifactA, publication: v1SameSource.reference)))
        XCTAssertEqual(
            Qwen4ProductArtifact.resolved(
                try authority(source: earlierSource, publication: earlier.reference).evidence,
                source: .artifactA, publication: pinnedPublication
            ).source, earlierSource)
    }

    /// The release a copy states and the commit its evidence names must be
    /// one pair: an earlier copy's files are never run as the pinned
    /// publication, nor the pinned source's as an earlier release.
    func testAnEarlierCopyIsHeldToItsOwnCommit() throws {
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                try authority(source: earlierSource, publication: pinnedPublication)))
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                try authority(source: .artifactA, publication: earlier.reference)))
        let unlisted = HuggingFaceRepoRef(
            repoID: Qwen4Publication.repository, revision: String(repeating: "d", count: 40))
        XCTAssertThrowsError(
            try Qwen4ProductArtifact.validateExecutionEvidence(
                try authority(source: earlierSource, publication: unlisted)))
    }
}

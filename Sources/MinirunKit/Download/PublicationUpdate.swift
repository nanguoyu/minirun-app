import Foundation

/// What it takes to move a copy of one publication from the pinned commit it
/// holds to a later pinned commit of the same repository.
///
/// The two commits publish digest tables. A file whose published path, size,
/// digest and payload flag are equal at both is the same content by the
/// meaning of a content digest, so a copy that holds it at that size keeps it:
/// its verification evidence is carried forward by the verifier (ADR 0014)
/// and its bytes are neither fetched nor read. Everything else the new commit
/// publishes is fetched; everything the old commit published and the new one
/// does not is removed once the fetched files are in place.
///
/// The plan is made from the old commit's table (the copy's verification
/// record, or that commit's tree), the new commit's complete tree, and the
/// sizes on disk now. Sizes only: nothing is read to make it.
public struct PublicationUpdatePlan: Sendable, Equatable {
    public let model: ModelID
    /// The commit the copy holds.
    public let from: HuggingFaceRepoRef
    /// The commit it moves to.
    public let to: HuggingFaceRepoRef
    /// The complete tree at ``to``.
    public let target: [RepoFile]
    /// Files of ``to`` to fetch: changed or new since ``from``, or not on disk
    /// at their published size.
    public let fetch: [RepoFile]
    /// Files of ``to`` the copy keeps: published identically at both commits
    /// and on disk at that size.
    public let kept: [RepoFile]
    /// Of ``fetch``, the paths whose file on disk now, or whose part file, is
    /// not this commit's: its bytes are replaced, never adopted or resumed.
    public let replacing: [String]
    /// Paths ``from`` published and ``to`` does not, present on disk now.
    public let removing: [String]

    /// Bytes to fetch.
    public var fetchBytes: UInt64 {
        fetch.reduce(UInt64(0)) { total, file in
            let (sum, overflow) = total.addingReportingOverflow(file.sizeBytes)
            return overflow ? .max : sum
        }
    }

    /// Nothing to fetch and nothing to remove: the copy already holds ``to``'s
    /// files, and only its verification has to move.
    public var isEmpty: Bool { fetch.isEmpty && removing.isEmpty }

    /// The transfer that carries the plan out: ``to``, with ``fetch`` as its
    /// files. The rest of the tree is the copy's own.
    public var downloadPlan: DownloadPlan {
        DownloadPlan(
            model: model, repo: to, files: fetch, index: nil,
            reconciliation: IndexReconciliation.between(files: fetch, claim: nil))
    }

    /// What ``DownloadManager`` records with the transfer, so an interrupted
    /// update resumes as an update.
    public var intent: DownloadUpdateIntent {
        DownloadUpdateIntent(
            fromRevision: from.revision, replacing: replacing, removing: removing,
            leading: fetch.map(\.path).filter(DownloadUpdateIntent.isIdentityPath))
    }

    public init(
        model: ModelID, from: HuggingFaceRepoRef, to: HuggingFaceRepoRef, target: [RepoFile],
        fetch: [RepoFile], kept: [RepoFile], replacing: [String], removing: [String]
    ) {
        self.model = model
        self.from = from
        self.to = to
        self.target = target
        self.fetch = fetch
        self.kept = kept
        self.replacing = replacing
        self.removing = removing
    }

    /// The plan between two commits of one repository.
    ///
    /// - Parameters:
    ///   - installed: the files ``from`` published, as the copy's record or
    ///     that commit's tree states them.
    ///   - target: the complete tree at ``to``.
    ///   - sizeOnDisk: the size of the regular file at a repository path in the
    ///     copy now, nil when there is none.
    public static func between(
        model: ModelID, from: HuggingFaceRepoRef, installed: [RepoFile],
        to: HuggingFaceRepoRef, target: [RepoFile],
        sizeOnDisk: (String) -> UInt64?
    ) throws -> PublicationUpdatePlan {
        guard HuggingFaceRepoRef.isCanonicalRepositoryID(to.repoID),
            from.repoID.caseInsensitiveCompare(to.repoID) == .orderedSame
        else {
            throw PublicationUpdateError.otherRepository(from: from.repoID, to: to.repoID)
        }
        guard from.isPinnedCommit, to.isPinnedCommit else {
            throw PublicationUpdateError.unpinned(from.isPinnedCommit ? to.revision : from.revision)
        }
        guard !target.isEmpty else { throw PublicationUpdateError.emptyTree(to.revision) }
        for file in installed + target where !HuggingFaceTreeClient.isSafeRepositoryPath(file.path) {
            throw PublicationUpdateError.unsafePath(file.path)
        }
        let before = Dictionary(installed.map { ($0.path, $0) }, uniquingKeysWith: { a, _ in a })
        let targetPaths = Set(target.map(\.path))
        var fetch: [RepoFile] = []
        var kept: [RepoFile] = []
        var replacing: [String] = []
        for file in target.sorted(by: { $0.path < $1.path }) {
            let present = sizeOnDisk(file.path)
            if let earlier = before[file.path], earlier == file, present == file.sizeBytes {
                kept.append(file)
                continue
            }
            fetch.append(file)
            // A file on disk under a path whose content moved is the earlier
            // commit's, whatever its size; one at a path whose content did
            // not move but whose size is wrong is not this commit's either.
            // A path whose content moved is replaced even when only a part
            // file is there: that part is a prefix of the earlier file.
            let moved = before[file.path].map { $0 != file } ?? false
            if present != nil || moved { replacing.append(file.path) }
        }
        let removing = installed.map(\.path)
            .filter { !targetPaths.contains($0) && sizeOnDisk($0) != nil }
            .sorted()
        return PublicationUpdatePlan(
            model: model, from: from, to: to, target: target, fetch: fetch, kept: kept,
            replacing: replacing, removing: removing)
    }
}

/// What a transfer that updates a copy in place records beside its plan.
public struct DownloadUpdateIntent: Codable, Sendable, Equatable {
    /// The commit the copy held when the update started.
    public let fromRevision: String
    /// Planned paths whose file on disk, when the update started, was the
    /// earlier commit's: neither adopted as fetched nor resumed from a part
    /// file this transfer did not write.
    public let replacing: [String]
    /// Paths removed once every planned file is verified.
    public let removing: [String]
    /// Planned paths fetched and put in place before any other: the copy's
    /// own statement of which release it holds (`index.json`, or a
    /// container's root `manifest.json`). Until it moves, nothing else in the
    /// copy has; once it has, the copy no longer claims the earlier release,
    /// so the earlier release's record is never held to the changed files.
    public let leading: [String]

    public init(fromRevision: String, replacing: [String], removing: [String], leading: [String]) {
        self.fromRevision = fromRevision
        self.replacing = replacing
        self.removing = removing
        self.leading = leading
    }

    /// The files a copy states its release in.
    public static func isIdentityPath(_ path: String) -> Bool {
        path == "index.json" || path == "manifest.json"
    }
}

/// An update job as ``DownloadManaging/updateJobs()`` reports it.
public struct DownloadUpdateJob: Sendable, Equatable {
    public let job: DownloadJobID
    public let model: ModelID
    /// The commit the job moves the copy to.
    public let repository: HuggingFaceRepoRef
    /// The copy's folder.
    public let destinationPath: String
    public let intent: DownloadUpdateIntent
    public let state: DownloadJobSummary.JobState
    public let progress: DownloadProgress

    public init(
        job: DownloadJobID, model: ModelID, repository: HuggingFaceRepoRef,
        destinationPath: String, intent: DownloadUpdateIntent,
        state: DownloadJobSummary.JobState, progress: DownloadProgress
    ) {
        self.job = job
        self.model = model
        self.repository = repository
        self.destinationPath = destinationPath
        self.intent = intent
        self.state = state
        self.progress = progress
    }
}

public enum PublicationUpdateError: Error, Equatable, Sendable, CustomStringConvertible {
    case otherRepository(from: String, to: String)
    case unpinned(String)
    case emptyTree(String)
    case unsafePath(String)

    public var description: String {
        switch self {
        case .otherRepository(let from, let to):
            return "an update stays in one repository; \(from) is not \(to)"
        case .unpinned(let revision):
            return "\(revision) is not a pinned commit"
        case .emptyTree(let revision):
            return "the tree at \(revision) lists no files"
        case .unsafePath(let path):
            return "\(path) is not a repository-relative path"
        }
    }
}

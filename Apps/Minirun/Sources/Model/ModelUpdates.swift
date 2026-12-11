import Foundation
import MinirunKit

/// Whether an installed copy can move in place to the commit its publication
/// is pinned at now, and how far a move has got.
///
/// The model page shows one action for ``available``: "Update", with the
/// bytes to fetch. ``updating`` is a progress of those bytes, ``verifying``
/// the verification moving to the new commit (it reads only the fetched
/// files), and the copy is ``current`` once it is verified there.
enum ModelUpdateState: Equatable, Sendable {
    /// The copy holds the pinned commit, or is no copy of an earlier one.
    case current
    /// A later commit is pinned: fetching `bytes`, in `files` files, moves
    /// the copy there.
    case available(bytes: UInt64, files: Int)
    /// The copy no longer states the release it held (its identity file is
    /// the new commit's) and was not verified at the new one: an update
    /// stopped part way, by a Cancel, a failure or a lost transfer record.
    /// Fetching `bytes`, in `files` files, finishes it.
    case unfinished(bytes: UInt64, files: Int)
    /// Fetching: `bytes` of `total` are in place.
    case updating(bytes: UInt64, total: UInt64)
    /// The update's transfer is paused with `bytes` of `total` in place: the
    /// App left the screen, or was stopped and launched again. Continuing
    /// resumes it and verifies the copy at the new commit.
    case paused(bytes: UInt64, total: UInt64)
    /// Fetched; the copy is being verified at the new commit.
    case verifying
    /// The last move stopped. `details` is the description that stopped it,
    /// for Copy Details; `reason` is what the page says, when the engine
    /// knows. Try Again resumes what was fetched.
    case failed(String, reason: TransferFailureReason? = nil)
    /// Asking the Hub what the pinned commit publishes did not answer: no
    /// network, or the Hub refused. "Check again" asks again.
    case checkFailed
}

extension DownloadProgress {
    /// The job's bytes on the drive: checked, landed, and those of the files
    /// on their way. The update's figure, as ``ProgressSnapshot/bytesOnDisk``
    /// is a download's; without the files on their way it stood still while
    /// a file of hundreds of megabytes came in, then jumped by its size.
    var bytesOnDisk: UInt64 {
        let (landed, first) = verifiedBytes.addingReportingOverflow(fetchedUnverifiedBytes)
        let (all, second) = landed.addingReportingOverflow(inFlightBytes)
        return first || second ? .max : all
    }
}

extension AppModel {
    /// The update state of `artifact`, nil until ``checkForUpdate(of:)`` has
    /// looked.
    func updateState(of artifact: DiscoveredArtifact) -> ModelUpdateState? {
        installed.updates[artifact.rootPath]
    }

    /// Ask the Hub whether `artifact` holds an earlier commit than the one
    /// its publication is pinned at, and how much an update would fetch; or
    /// find the update of it that a relaunch or leaving the screen paused.
    /// A copy verified at the pinned commit retires what is left of its
    /// update's transfer records.
    func checkForUpdate(of artifact: DiscoveredArtifact) async {
        await installed.checkForUpdate(artifact, updateJobs: await downloadManager.updateJobs())
        if case .current? = updateState(of: artifact) {
            await retireUpdateJobs(of: artifact.rootPath)
        }
    }

    /// Update `artifact` in place: fetch only the files whose published size
    /// or digest changed, remove what is no longer published, and verify at
    /// the pinned commit without reading the files kept. An interrupted
    /// update resumes; one refused for space says how much it needs.
    func update(installedModel artifact: DiscoveredArtifact) async {
        await installed.update(artifact, using: downloadManager)
        if case .current? = installed.updates[artifact.rootPath] {
            await retireUpdateJobs(of: artifact.rootPath)
        }
    }

    /// What the model page's update check depends on beyond the copy's
    /// folder: the commit the catalogue lists, the copy's verification,
    /// whether saved transfers are back, and the state of any update transfer
    /// of it. A change to one asks again.
    func updateCheckKey(of artifact: DiscoveredArtifact) -> String {
        let jobs = downloadJobs.values
            .filter { $0.isUpdate && Self.isSameFolder($0.destinationPath, artifact.rootPath) }
            .map { "\($0.jobID?.rawValue.uuidString ?? ""):\($0.state.phrase)" }
            .sorted()
        return ([
            artifact.rootPath, installed.listedRevision(of: artifact.model) ?? "",
            "\(artifact.verification)", "\(isRecoveringDownloads)",
        ] + jobs).joined(separator: "|")
    }

    /// Drop the update transfers of the copy in `root` once it is verified
    /// at the pinned commit: a paused one is cancelled (nothing is deleted),
    /// and each one's saved record and row go, so neither the Downloads list
    /// nor a later launch offers to continue an update that is done.
    func retireUpdateJobs(of root: String) async {
        let jobs = await downloadManager.updateJobs().filter {
            Self.isSameFolder($0.destinationPath, root)
                && $0.state != .running && $0.state != .verifying
        }
        for job in jobs {
            if job.state == .paused {
                try? await downloadManager.cancel(job.job, keepPartialFiles: true)
            }
            forgetUpdateJobRecord(job.job)
        }
    }

    /// ``retireUpdateJobs(of:)`` for the copy in `destination`, once it is
    /// verified at the pinned commit.
    func retireUpdateJobsIfCurrent(at destination: URL) async {
        guard
            let row = installed.report.locations.flatMap(\.artifacts).first(where: {
                Self.isSameFolder($0.rootPath, destination.path)
            }),
            case .current? = updateState(of: row)
        else { return }
        await retireUpdateJobs(of: row.rootPath)
    }

    static func isSameFolder(_ lhs: String?, _ rhs: String) -> Bool {
        guard let lhs else { return false }
        return URL(fileURLWithPath: lhs).standardizedFileURL.path
            == URL(fileURLWithPath: rhs).standardizedFileURL.path
    }

    /// Pause the update of `artifact` that is fetching. The update reads as
    /// paused (``ModelUpdateState/paused(bytes:total:)``), and the next
    /// ``update(installedModel:)`` resumes it.
    func pauseUpdate(of artifact: DiscoveredArtifact) async {
        let standardized = URL(fileURLWithPath: artifact.rootPath).standardizedFileURL.path
        let jobs = await downloadManager.updateJobs()
        guard
            let running = jobs.first(where: {
                $0.state == .running
                    && URL(fileURLWithPath: $0.destinationPath).standardizedFileURL.path
                        == standardized
            })
        else { return }
        try? await downloadManager.pause(running.job)
    }
}

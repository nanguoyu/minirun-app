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

extension Error {
    /// Whether this error represents task or HTTP request cancellation,
    /// including ``HTTPTransportError/cancelled`` thrown by
    /// ``URLSessionTransport`` when an in-flight Swift task is cancelled.
    var isRequestCancellation: Bool {
        self is CancellationError
            || (self as? HTTPTransportError) == .cancelled
            || (self as? URLError)?.code == .cancelled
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
        let updateJobs = await downloadManager.updateJobs()
        let hasPendingUpdate = updateJobs.contains {
            Self.isSameFolder($0.destinationPath, artifact.rootPath)
                && ($0.state == .paused || $0.state == .running || $0.state == .verifying)
        }
        if !hasPendingUpdate {
            switch await resolveNewerListedRevisionIfNeeded(for: artifact) {
            case .proceed:
                break
            case .cancelled:
                return
            case .failed:
                installed.noteUpdateCheckFailed(for: artifact)
                return
            }
        }
        await installed.checkForUpdate(artifact, updateJobs: updateJobs)
        if case .current? = updateState(of: artifact) {
            await retireUpdateJobs(of: artifact.rootPath)
        }
    }

    /// Wait for any in-flight published-model listing or fetch it now so
    /// ``checkForUpdate(of:)`` sees the Hub's current pinned commit.
    private func ensureLivePublishedModelsForUpdateCheck() async {
        guard allowsLiveCatalogRefresh else { return }
        if publishedModelsOrigin == .live { return }
        if isRefreshingPublishedModels {
            while isRefreshingPublishedModels {
                if Task.isCancelled { return }
                try? await Task.sleep(for: .milliseconds(25))
            }
            if publishedModelsOrigin == .live { return }
        }
        await refreshPublishedModels()
    }

    private enum RevisionResolutionOutcome {
        case proceed
        case cancelled
        case failed
    }

    /// Before comparing `artifact` against `snapshot`, check whether a newer
    /// pinned commit of the same repository is published and safe to adopt.
    ///
    /// Adopting a newer commit is safe when `snapshot.retained` carries a
    /// matching earlier-commit entry (so the verified local copy keeps its
    /// identity until it updates) or when this build's runtime cannot accept
    /// the copy as it stands (`.runtimeFilesUnavailable`). Already-runnable
    /// copies without an earlier-commit retention keep their cached descriptor
    /// so an unrelated commit never turns an offline copy unverified.
    ///
    /// Returns `.failed` when a required live check failed (e.g. offline), so
    /// the caller surfaces `.checkFailed` ("Try Again") instead of falsely
    /// declaring an out-of-date copy `.current`, and `.cancelled` when the task
    /// or underlying HTTP request was cancelled so no failure state is written.
    private func resolveNewerListedRevisionIfNeeded(
        for artifact: DiscoveredArtifact
    ) async -> RevisionResolutionOutcome {
        guard allowsLiveCatalogRefresh,
            let modelID = artifact.model,
            let listed = snapshot.descriptor(modelID)?.source.repo
        else { return .proceed }

        let matchingEarlierCommit = snapshot.retained.first {
            $0.model == modelID && $0.isEarlierCommitOfListing
                && $0.isRepository(listed.repoID) && $0.holds(artifact.index)
        }
        let runtimeRejectsCopy = runtimeRejects(artifact)
        guard matchingEarlierCommit != nil || runtimeRejectsCopy else { return .proceed }

        let listedStillAtEarlierCommit = matchingEarlierCommit?.pinnedRevision == listed.revision
        let bundledRepo = ModelCatalog.bundled.descriptor(modelID)?.source.repo
        let bundledHasNewerCommit =
            bundledRepo.map {
                $0.repoID.caseInsensitiveCompare(listed.repoID) == .orderedSame
                    && $0.revision != listed.revision && $0.isPinnedCommit
            } ?? false

        if publishedModelsOrigin != .live
            && (listedStillAtEarlierCommit || bundledHasNewerCommit || runtimeRejectsCopy)
        {
            await ensureLivePublishedModelsForUpdateCheck()
            if Task.isCancelled { return .cancelled }
            if publishedModelsOrigin != .live && catalogError == nil {
                return .cancelled
            }
        }

        guard publishedModelsOrigin == .live else {
            if listedStillAtEarlierCommit || (runtimeRejectsCopy && bundledHasNewerCommit) {
                return .failed
            }
            return .proceed
        }
        guard
            let liveReference = publishedModels.first(where: {
                $0.id == modelID
                    && $0.repository.repoID.caseInsensitiveCompare(listed.repoID) == .orderedSame
            })
        else {
            return .proceed
        }

        guard liveReference.repository.revision != listed.revision,
            liveReference.repository.isPinnedCommit
        else {
            return .proceed
        }

        do {
            _ = try await resolvePublishedModel(liveReference)
            return .proceed
        } catch {
            if error.isRequestCancellation { return .cancelled }
            return .failed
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

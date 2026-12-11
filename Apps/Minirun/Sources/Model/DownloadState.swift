import Foundation
import MinirunKit
import StorageCore

/// A download here can run for days across 470 files and 1.56 TB. Resumability
/// is not an error path; it is the normal shape of the feature, and the state
/// machine says so — `paused` and `interrupted` are ordinary states with the
/// same visual weight as `active`. Only `failed` is red.
enum DownloadState: Equatable, Sendable {
    case notStarted
    case resolvingIndex
    case awaitingDestination
    case active(ProgressSnapshot)
    /// The operator asked.
    case paused(ProgressSnapshot)
    /// The world intervened.
    case interrupted(ProgressSnapshot, reason: InterruptionReason)
    case verifying(VerificationPhase, ProgressSnapshot)
    case cancelled(ProgressSnapshot)
    case ready(measuredBytes: UInt64, fileCount: Int)
    case incomplete(missingFiles: Int, missingBytes: UInt64)
    case failed(StorageCoreError)

    var progress: ProgressSnapshot? {
        switch self {
        case .active(let snapshot), .paused(let snapshot), .verifying(_, let snapshot),
            .cancelled(let snapshot):
            return snapshot
        case .interrupted(let snapshot, _):
            return snapshot
        default:
            return nil
        }
    }

    /// A model whose bytes are on disk and checked. The only state a run may
    /// start from.
    var isReady: Bool {
        if case .ready = self { return true }
        return false
    }

    /// A transfer that has stopped and will not move again on its own.
    ///
    /// These are exactly the states whose "kept on disk" numbers must come from
    /// the drive rather than from the last event the job emitted: hours can
    /// pass in one of them, and the operator can delete every byte in that time.
    /// Whether the card shows a button that would begin a transfer: the
    /// states a start refusal is about. Running, paused and verifying jobs
    /// show pause/cancel instead, and a refusal under them is noise.
    var offersStart: Bool {
        switch self {
        case .notStarted, .awaitingDestination, .interrupted, .cancelled, .failed:
            return true
        case .resolvingIndex, .active, .paused, .verifying, .ready, .incomplete:
            return false
        }
    }

    var hasStopped: Bool {
        switch self {
        case .cancelled, .interrupted, .failed: return true
        default: return false
        }
    }

    var isBusy: Bool {
        switch self {
        case .resolvingIndex, .active, .verifying: return true
        default: return false
        }
    }

    /// The state as one word group, for a place that has room for a value.
    /// A stopped download with files kept is Paused, whatever stopped it; the
    /// reason is its ``InterruptionReason/notice(drive:device:)``.
    var phrase: String {
        switch self {
        case .notStarted, .awaitingDestination: return "Not downloaded"
        case .resolvingIndex: return "Starting"
        case .active: return "Downloading"
        case .paused, .interrupted, .cancelled: return "Paused"
        case .verifying: return "Checking files"
        case .ready: return "Ready"
        case .incomplete: return "Incomplete"
        case .failed: return "Download failed"
        }
    }

    /// The state with its reason, for logs, run records and Copy Details.
    var diagnostic: String {
        switch self {
        case .notStarted: return "not started"
        case .resolvingIndex: return "resolving the index"
        case .awaitingDestination: return "awaiting a destination"
        case .active: return "active"
        case .paused: return "paused"
        case .interrupted(_, let reason): return "interrupted: \(reason.diagnostic)"
        case .verifying: return "checking files"
        case .cancelled: return "cancelled"
        case .ready: return "ready"
        case .incomplete(let files, _): return "incomplete: \(files) files missing"
        case .failed(let error): return "failed: \(error.description)"
        }
    }

    /// The catalog row's leading glyph.
    var glyphName: String {
        switch self {
        case .notStarted, .awaitingDestination: return "cloud"
        case .resolvingIndex, .active: return "arrow.down.circle"
        case .paused, .interrupted: return "pause.circle"
        case .verifying: return "checkmark.shield"
        case .cancelled: return "xmark.circle"
        case .ready: return "checkmark.seal"
        case .incomplete, .failed: return "exclamationmark.triangle"
        }
    }

    /// The status on a model's row. Nil when the row needs none: nothing
    /// downloaded yet, or downloaded and ready.
    var compactTransferStatus: String? {
        switch self {
        case .notStarted, .awaitingDestination, .ready:
            return nil
        case .resolvingIndex:
            return "Starting…"
        case .active(let progress):
            return "Downloading, \(Int((progress.fraction * 100).rounded(.down))) percent"
        case .paused, .interrupted, .cancelled:
            return "Paused"
        case .verifying:
            return "Checking files…"
        case .incomplete:
            return "Incomplete"
        case .failed:
            return "Download failed"
        }
    }

    /// The notice under a download's figure, or nil when its state needs
    /// none. `model` names the model, `drive` the drive it is going to and
    /// `device` this device's word.
    func notice(model: String, drive: String?, device: String) -> UserNotice? {
        switch self {
        case .interrupted(_, let reason):
            return reason.notice(drive: drive, device: device)
        case .incomplete:
            return UserNotice("Some files are missing.")
        case .failed(let error):
            return UserNotice(
                "Download failed.", kind: .failure, action: .tryAgain,
                details: error.description)
        case .notStarted, .resolvingIndex, .awaitingDestination, .active, .paused,
            .verifying, .cancelled, .ready:
            return nil
        }
    }
}

enum InterruptionReason: Equatable, Sendable {
    case volumeDisappeared(String)
    case network
    /// A read or transport ended, but its concrete cause was not proved to be
    /// the network. Preserve the manager's named reason instead of turning
    /// every unknown interruption into a connectivity claim.
    case transfer(String)
    case spaceExhausted(deficit: UInt64)
    case thermal

    /// The notice for a download that stopped for this reason. Resume
    /// continues from the files already fetched; for a disconnected drive
    /// the view enables it when the drive is back.
    ///
    /// `drive` names the drive the download is going to, when known, and
    /// `device` is this device's word ("iPhone", "iPad", "Mac").
    func notice(drive: String?, device: String) -> UserNotice {
        switch self {
        case .volumeDisappeared(let name):
            // The download's own drive name when known: the reason carries
            // the last component of the path that went away.
            return UserNotice(
                "\(drive ?? name) was disconnected. Reconnect it to continue.",
                action: .resume, details: diagnostic)
        case .network:
            return UserNotice("No internet connection.", action: .resume)
        case .transfer(let reason):
            return UserNotice("The download stopped.", action: .resume, details: reason)
        case .spaceExhausted(let deficit):
            let name = drive ?? "The drive"
            return UserNotice(
                "\(name) is full. Free up \(MRFormat.size(deficit)) to continue.",
                action: .resume)
        case .thermal:
            return UserNotice(
                "This \(device) is too hot. Let it cool, then resume.", action: .resume)
        }
    }

    /// What happened, without a device or drive name. Prefer
    /// ``notice(drive:device:)``.
    var sentence: String {
        switch self {
        case .volumeDisappeared(let name):
            return "\(name) was disconnected."
        case .network:
            return "No internet connection."
        case .transfer:
            return "The download stopped."
        case .spaceExhausted:
            return "The drive is full."
        case .thermal:
            return "This device is too hot."
        }
    }

    /// What to do. Resume says the rest.
    var recoverySentence: String {
        switch self {
        case .volumeDisappeared:
            return "Reconnect it to continue."
        case .network:
            return "Resume when you're online."
        case .transfer:
            return "Resume to try again."
        case .spaceExhausted(let deficit):
            return "Free up \(MRFormat.size(deficit)) to continue."
        case .thermal:
            return "Let it cool, then resume."
        }
    }

    /// The reason with its detail, for logs and Copy Details.
    var diagnostic: String {
        switch self {
        case .volumeDisappeared(let name): return "\(name) disconnected"
        case .network: return "network unavailable"
        case .transfer(let reason): return reason
        case .spaceExhausted(let deficit): return "out of space, short by \(deficit) bytes"
        case .thermal: return "thermal state too high"
        }
    }
}

enum VerificationPhase: Equatable, Sendable {
    /// A pass whose progress the manager has not reported yet: the request
    /// went out and no file has come back. Indeterminate, and honest about it.
    case fileDigests
    /// A pass under way, as the manager reports it file by file.
    case checking(filesChecked: Int, filesTotal: Int, bytesChecked: UInt64, bytesTotal: UInt64)

    var sentence: String {
        switch self {
        case .fileDigests:
            return "Checking files…"
        case .checking(let checked, let total, _, _):
            return "Checking files, \(MRFormat.grouped(checked)) of \(MRFormat.grouped(total))"
        }
    }

    /// Fraction of the pass done by bytes, or nil before the first file.
    var fraction: Double? {
        guard case .checking(_, _, let bytes, let total) = self, total > 0 else { return nil }
        return min(1, Double(bytes) / Double(total))
    }

    var bytesChecked: UInt64? {
        guard case .checking(_, _, let bytes, _) = self else { return nil }
        return bytes
    }

    /// Nothing: the file a check is on belongs in Show Files, and
    /// ``sentence`` already counts the files.
    @available(*, deprecated, message: "The count is in sentence")
    var filesLine: String? { nil }
}

/// What the download card renders. A projection of `DownloadProgress` plus the
/// per-file position a resumable transfer has to show.
struct ProgressSnapshot: Equatable, Sendable {
    var totalBytes: UInt64
    var verifiedBytes: UInt64
    var fetchedUnverifiedBytes: UInt64
    var inFlightBytes: UInt64
    var filesTotal: Int
    var filesDone: Int
    var currentFilePath: String?
    var currentFileBytes: UInt64
    var currentFileOffset: UInt64
    var bytesPerSecond: Double
    var estimatedTimeRemaining: TimeInterval?
    var networkBytes: UInt64
    var wastedBytes: UInt64

    var remainingBytes: UInt64 {
        let done = completed
        return totalBytes > done.value ? totalBytes - done.value : 0
    }

    /// Every byte in exactly one bucket. The balance dot reads this.
    var accountsForEveryByte: Bool {
        let done = completed
        guard !done.didOverflow else { return false }
        let (all, overflowed) = done.value.addingReportingOverflow(remainingBytes)
        return !overflowed && all == totalBytes
    }

    var fraction: Double {
        guard totalBytes > 0 else { return accountsForEveryByte ? 1 : 0 }
        let done = completed
        guard !done.didOverflow else { return 0 }
        return min(1, Double(done.value) / Double(totalBytes))
    }

    /// Bytes on the drive for this job — verified, carried in, and in flight.
    /// The page's big number: a resume that shows only this session's bytes
    /// reads as starting from zero under a bar that is nearly half full.
    var bytesOnDisk: UInt64 { completed.value }

    private var completed: (value: UInt64, didOverflow: Bool) {
        let (first, firstOverflow) = verifiedBytes.addingReportingOverflow(
            fetchedUnverifiedBytes)
        let (second, secondOverflow) = first.addingReportingOverflow(inFlightBytes)
        return (
            firstOverflow || secondOverflow ? UInt64.max : second,
            firstOverflow || secondOverflow)
    }

    static func empty(totalBytes: UInt64, filesTotal: Int) -> ProgressSnapshot {
        ProgressSnapshot(
            totalBytes: totalBytes, verifiedBytes: 0, fetchedUnverifiedBytes: 0,
            inFlightBytes: 0, filesTotal: filesTotal, filesDone: 0, currentFilePath: nil,
            currentFileBytes: 0, currentFileOffset: 0, bytesPerSecond: 0,
            estimatedTimeRemaining: nil, networkBytes: 0, wastedBytes: 0)
    }
}

/// What the app knows about one model's bytes on this machine.
struct InstalledArtifact: Equatable, Sendable, Identifiable {
    var id: ModelID { model }
    let model: ModelID
    var state: DownloadState
    var destinationPath: String?
    var volumeName: String?
    /// Bytes counted on disk after verification. Nil until then — before
    /// verification the catalog's number is *declared*, and this app does not
    /// present a declared number as a fact.
    var measuredBytes: UInt64?
    var verifiedAt: Date?
    var lastVerification: VerificationReport?
}

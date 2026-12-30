import Foundation

#if os(iOS)
    import BackgroundTasks
#endif

/// Keeping a model's download running after the person leaves the App.
///
/// Leaving the active scene pauses every transfer and resumes it on return,
/// because iOS suspends a backgrounded App within seconds and a transfer frozen
/// mid-file loses its connections. `BGContinuedProcessingTaskRequest` (iOS 26)
/// is the system's way to keep work the person started running behind them,
/// with its own progress on the Lock Screen and the Dynamic Island. It must be
/// submitted from the foreground as the result of a person's action, so it is
/// submitted when Download, Resume or Download Again is accepted, not when the
/// App leaves the screen.
///
/// One continuation holds every download running at once, and a download's
/// closing check of its files belongs to it. Its expiration, the person's
/// cancel in the system's indicator, or the system's refusal all lead back to
/// the pause on leaving, which keeps every fetched file and resumes on return.
@MainActor
protocol DownloadBackgroundContinuation: AnyObject {
    /// Ask the system to keep the running downloads going in the background.
    /// Returns whether it accepted.
    @discardableResult
    func begin(
        _ progress: DownloadContinuationProgress,
        onExpiration: @escaping @MainActor () -> Void
    ) -> Bool
    func update(_ progress: DownloadContinuationProgress)
    func end(success: Bool)
    /// True between an accepted `begin` and its `end` or expiration.
    var isRunning: Bool { get }
}

/// The decisions `AppModel` makes about downloads and the continuation,
/// stated once.
enum DownloadBackgroundPolicy {
    /// A download the continuation keeps running: one that moves bytes or
    /// checks them, or one whose start, resume or Download Again the manager
    /// accepted and no event has yet shown running or stopped.
    static func holds(_ state: DownloadState, awaitingTransfer: Bool) -> Bool {
        awaitingTransfer || state.isBusy
    }

    /// Leaving the active scene pauses the downloads unless the system has
    /// accepted a continuation that keeps them running.
    static func pausesDownloadsOnLeavingForeground(continuationIsRunning: Bool) -> Bool {
        !continuationIsRunning
    }
}

/// What the system's indicator shows for the downloads a continuation holds.
///
/// Progress tracks the active phase so the ring matches the subtitle:
/// `fetched / toFetch` while downloads are fetching, `checked / total` while
/// checking files, and `ready / ready` once done.
struct DownloadContinuationProgress: Equatable, Sendable {
    /// Fixed unit count reported to `BGContinuedProcessingTask.progress`
    /// (0.01% resolution) so 30 GB to 1.56 TB byte totals never risk 32-bit
    /// truncation in system Live Activity widgets.
    static let progressUnitScale: Int64 = 10_000

    /// One download, as the indicator counts it.
    struct Download: Equatable, Sendable {
        let name: String
        let state: DownloadState
        /// The plan's bytes, for a download no event has measured yet.
        let planBytes: UInt64?

        init(name: String, state: DownloadState, planBytes: UInt64?) {
            self.name = name
            self.state = state
            self.planBytes = planBytes
        }
    }

    /// What the downloads are doing, the subtitle's state word.
    enum Phase: Equatable, Sendable {
        case fetching, checking, done
    }

    let title: String
    let subtitle: String
    let phase: Phase
    let completedBytes: Int64
    let totalBytes: Int64

    init(
        title: String, subtitle: String, phase: Phase, completedBytes: Int64, totalBytes: Int64
    ) {
        self.title = title
        self.subtitle = subtitle
        self.phase = phase
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
    }

    init(_ downloads: [Download]) {
        var fetched: UInt64 = 0
        var toFetch: UInt64 = 0
        var checkedBytes: UInt64 = 0
        var checkingTotal: UInt64 = 0
        var readyBytes: UInt64 = 0
        var fetching = false
        var checking = false
        var names: [String] = []
        for download in downloads {
            if !names.contains(download.name) { names.append(download.name) }
            switch download.state {
            case .ready(let measured, _):
                readyBytes = Self.sum(readyBytes, measured)
            case .verifying(let phase, let snapshot):
                checking = true
                let bytes: UInt64
                let checked: UInt64
                switch phase {
                case .fileDigests:
                    bytes = snapshot.totalBytes > 0 ? snapshot.totalBytes : (download.planBytes ?? 0)
                    checked = 0
                case .checking(_, _, let done, let bytesTotal):
                    bytes =
                        snapshot.totalBytes > 0
                        ? snapshot.totalBytes
                        : (bytesTotal > 0 ? bytesTotal : (download.planBytes ?? 0))
                    checked = min(done, bytes)
                }
                checkedBytes = Self.sum(checkedBytes, checked)
                checkingTotal = Self.sum(checkingTotal, bytes)
            default:
                fetching = true
                let snapshot = download.state.progress
                let bytes = snapshot?.totalBytes ?? download.planBytes ?? 0
                let done = min(snapshot?.bytesOnDisk ?? 0, bytes)
                fetched = Self.sum(fetched, done)
                toFetch = Self.sum(toFetch, bytes)
            }
        }

        switch names.count {
        case 0: title = "Downloading"
        case 1: title = "Downloading \(names[0])"
        default: title = "Downloading \(names.count) models"
        }
        if fetching {
            let figure = DownloadWords.runningFigure(fetched, of: toFetch)
            phase = .fetching
            subtitle = figure.value + " " + figure.detail
            completedBytes = Int64(clamping: fetched)
            totalBytes = Int64(clamping: toFetch)
        } else if checking {
            phase = .checking
            subtitle = "Checking files…"
            completedBytes = Int64(clamping: checkedBytes)
            totalBytes = Int64(clamping: checkingTotal)
        } else {
            phase = .done
            subtitle = "Ready"
            completedBytes = Int64(clamping: readyBytes)
            totalBytes = Int64(clamping: readyBytes)
        }
    }

    /// Completed units out of ``progressUnitScale`` for `NSProgress`.
    var scaledCompletedUnitCount: Int64 {
        guard totalBytes > 0 else { return phase == .done ? Self.progressUnitScale : 0 }
        if completedBytes <= 0 { return 0 }
        if completedBytes >= totalBytes { return Self.progressUnitScale }
        let fraction = Double(completedBytes) / Double(totalBytes)
        let scaled = Int64((fraction * Double(Self.progressUnitScale)).rounded(.down))
        return min(Self.progressUnitScale, max(0, scaled))
    }

    /// The share of the work done, for deciding when the indicator's words
    /// are worth changing.
    var wholePercent: Int {
        guard totalBytes > 0 else { return phase == .done ? 100 : 0 }
        let fraction = min(1, max(0, Double(completedBytes) / Double(totalBytes)))
        return Int(fraction * 100)
    }

    private static func sum(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let (value, overflow) = a.addingReportingOverflow(b)
        return overflow ? .max : value
    }
}

/// macOS, and any platform that does not suspend a backgrounded App.
/// `begin` always declines, so leaving the screen keeps its old pause.
@MainActor
final class UnavailableDownloadContinuation: DownloadBackgroundContinuation {
    nonisolated init() {}

    var isRunning: Bool { false }

    @discardableResult
    func begin(
        _ progress: DownloadContinuationProgress,
        onExpiration: @escaping @MainActor () -> Void
    ) -> Bool { false }

    func update(_ progress: DownloadContinuationProgress) {}

    func end(success: Bool) {}
}

#if os(iOS)

    /// iOS 26+ continued processing for downloads.
    ///
    /// Shaped like `ContinuedProcessingVerificationWork`, including the rule
    /// learned on the iOS 27 seed: each submitted identifier gets a launch
    /// handler registered under its exact name immediately before `submit`,
    /// because `submit` raises an Objective-C exception, which ends the
    /// process, when no handler covers the identifier, and a wildcard
    /// registration was missed there. It is its own class because each owns a
    /// static "current" owner, and a download, a check of an installed model
    /// and a reply may all be running.
    @available(iOS 26.0, *)
    @MainActor
    final class ContinuedProcessingDownloadWork: DownloadBackgroundContinuation {
        /// Must remain the bundle id plus semantic context. The submitted
        /// identifier appends one unique component below it.
        static let identifierPrefix = "wang.wangdongdong.minirun.download"
        static var permittedIdentifier: String { identifierPrefix + ".*" }

        private static weak var current: ContinuedProcessingDownloadWork?

        private var task: BGContinuedProcessingTask?
        private var submittedIdentifier: String?
        private var onExpiration: (@MainActor () -> Void)?
        private var latest = DownloadContinuationProgress(
            title: "", subtitle: "", phase: .fetching, completedBytes: 0, totalBytes: 1)
        private var announced:
            (title: String, phase: DownloadContinuationProgress.Phase, percent: Int)?
        private(set) var isRunning = false

        init() {}

        @discardableResult
        func begin(
            _ progress: DownloadContinuationProgress,
            onExpiration: @escaping @MainActor () -> Void
        ) -> Bool {
            guard !isRunning else { return true }

            let identifier =
                Self.identifierPrefix + "." + UUID().uuidString.prefix(8).lowercased()
            guard Self.registerLaunchHandler(for: identifier) else { return false }
            Self.current = self
            let request = BGContinuedProcessingTaskRequest(
                identifier: identifier, title: progress.title, subtitle: progress.subtitle)
            // `.fail`: a download the system cannot continue now pauses on
            // leaving the App, as it always did. A queued request that started
            // after the transfer had already paused would hold nothing.
            request.strategy = .fail
            request.requiredResources = []
            latest = progress
            announced = nil
            do {
                try BGTaskScheduler.shared.submit(request)
            } catch {
                Self.current = nil
                return false
            }
            submittedIdentifier = identifier
            self.onExpiration = onExpiration
            isRunning = true
            return true
        }

        func update(_ progress: DownloadContinuationProgress) {
            latest = progress
            guard let task else { return }
            task.progress.totalUnitCount = DownloadContinuationProgress.progressUnitScale
            task.progress.completedUnitCount = progress.scaledCompletedUnitCount
            // The system panel is not a log. Its words change with the title,
            // the phase, or a whole percentage point, not with every second.
            let now = (
                title: progress.title, phase: progress.phase, percent: progress.wholePercent
            )
            if let announced, announced == now { return }
            announced = now
            task.updateTitle(progress.title, subtitle: progress.subtitle)
        }

        func end(success: Bool) {
            guard isRunning else { return }
            if let task {
                task.setTaskCompleted(success: success)
            } else if let submittedIdentifier {
                BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: submittedIdentifier)
            }
            clear()
        }

        private static func registerLaunchHandler(for identifier: String) -> Bool {
            BGTaskScheduler.shared.register(
                forTaskWithIdentifier: identifier, using: .main
            ) { task in
                MainActor.assumeIsolated {
                    guard let continuation = task as? BGContinuedProcessingTask else {
                        task.setTaskCompleted(success: false)
                        return
                    }
                    guard let owner = Self.current, owner.isRunning else {
                        continuation.setTaskCompleted(success: true)
                        return
                    }
                    owner.adopt(continuation)
                }
            }
        }

        private func adopt(_ task: BGContinuedProcessingTask) {
            self.task = task
            task.progress.totalUnitCount = DownloadContinuationProgress.progressUnitScale
            task.progress.completedUnitCount = latest.scaledCompletedUnitCount
            task.expirationHandler = { [weak self] in
                Task { @MainActor in self?.expire() }
            }
        }

        /// The system's time is up, or the person cancelled from its
        /// indicator. The downloads pause as leaving the App pauses them.
        private func expire() {
            guard isRunning else { return }
            let handler = onExpiration
            onExpiration = nil
            handler?()
            task?.setTaskCompleted(success: false)
            clear()
        }

        private func clear() {
            task = nil
            submittedIdentifier = nil
            onExpiration = nil
            announced = nil
            isRunning = false
            if Self.current === self { Self.current = nil }
        }
    }

#endif

enum DownloadBackgroundContinuationFactory {
    /// The continuation this platform offers. Never nil.
    @MainActor
    static func make() -> any DownloadBackgroundContinuation {
        #if os(iOS)
            if #available(iOS 26.0, *) {
                return ContinuedProcessingDownloadWork()
            }
        #endif
        return UnavailableDownloadContinuation()
    }
}

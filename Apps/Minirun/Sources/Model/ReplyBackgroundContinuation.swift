import Foundation

#if os(iOS)
    import BackgroundTasks
#endif
#if canImport(UIKit)
    import UIKit
#endif

/// Keeping a reply running after the operator leaves the app.
///
/// Leaving the active scene stops a turn at its safe cancellation boundary,
/// because a suspended app may not use the GPU and a reply is GPU work from its
/// first layer to its last. iPadOS 26 added one exception:
/// `BGContinuedProcessingTaskRequest` with `requiredResources = .gpu`, on a
/// device whose `BGTaskScheduler.supportedResources` contains `.gpu`, with the
/// "Background GPU Access" entitlement. The request must be submitted from the
/// foreground as the result of a person's action, so it is submitted when Send
/// (or Regenerate) starts the turn, not when the app goes to the background.
///
/// Where the system does not offer background GPU time — every iPhone so far,
/// and any iPad whose system says no — nothing is submitted and the reply
/// stops on leaving the app exactly as it always has.
@MainActor
protocol ReplyBackgroundContinuation: AnyObject {
    /// Ask the system to keep the reply that just started running in the
    /// background. Returns whether it accepted.
    @discardableResult
    func begin(
        title: String, progress: ReplyContinuationProgress,
        onExpiration: @escaping @MainActor () -> Void
    ) -> Bool
    func update(_ progress: ReplyContinuationProgress)
    func end(success: Bool)
    /// True between an accepted `begin` and its `end` or expiration.
    var isRunning: Bool { get }
}

/// The decision `AppModel.transitionScene` makes, stated once.
enum ReplyBackgroundPolicy {
    /// A running reply is stopped on leaving the active scene unless the system
    /// has accepted a continuation that keeps it running.
    static func stopsReplyOnLeavingForeground(
        replyIsRunning: Bool, continuationIsRunning: Bool
    ) -> Bool {
        replyIsRunning && !continuationIsRunning
    }
}

/// What the system's continued-processing panel shows for a reply.
///
/// The system may end a task that looks stuck, and a person can cancel one
/// whose progress does not move. A reply's first token can take minutes while
/// the prompt is read layer by layer, so token count alone would sit at zero
/// for exactly the stretch most likely to look stuck. The unit is therefore
/// one layer of one token's pass: `maximumNewTokens x layers` in all.
struct ReplyContinuationProgress: Equatable, Sendable {
    let completedUnits: Int64
    let totalUnits: Int64
    let subtitle: String

    init(completedUnits: Int64, totalUnits: Int64, subtitle: String) {
        self.completedUnits = completedUnits
        self.totalUnits = totalUnits
        self.subtitle = subtitle
    }

    init(
        maximumNewTokens: Int, tokensCompleted: Int,
        passLayers: (completed: Int, total: Int)?
    ) {
        let tokens = max(1, maximumNewTokens)
        let layers = max(1, passLayers?.total ?? 1)
        let finishedTokens = min(max(0, tokensCompleted), tokens)
        let layersInPass =
            finishedTokens < tokens ? min(max(0, passLayers?.completed ?? 0), layers) : 0
        let total = Int64(tokens) * Int64(layers)
        completedUnits = min(total, Int64(finishedTokens) * Int64(layers) + Int64(layersInPass))
        totalUnits = total
        subtitle = finishedTokens == 0 ? "Reading" : "Writing"
    }
}

/// Every platform and device that cannot keep GPU work running in the
/// background. `begin` always declines, so the caller keeps one code path.
@MainActor
final class UnavailableReplyContinuation: ReplyBackgroundContinuation {
    nonisolated init() {}

    var isRunning: Bool { false }

    @discardableResult
    func begin(
        title: String, progress: ReplyContinuationProgress,
        onExpiration: @escaping @MainActor () -> Void
    ) -> Bool { false }

    func update(_ progress: ReplyContinuationProgress) {}

    func end(success: Bool) {}
}

#if os(iOS)

    /// iPadOS 26+ continued processing with background GPU access.
    ///
    /// Shaped like `ContinuedProcessingVerificationWork`, including the rule
    /// learned on the iOS 27 seed: each submitted identifier gets a launch
    /// handler registered under its exact name immediately before `submit`.
    /// It is a separate class rather than a mode of that one because each owns
    /// a static "current" owner, and a verification and a reply may both be
    /// running.
    @available(iOS 26.0, *)
    @MainActor
    final class ContinuedProcessingReplyWork: ReplyBackgroundContinuation {
        static let identifierPrefix = "wang.wangdongdong.minirun.reply"
        static var permittedIdentifier: String { identifierPrefix + ".*" }

        /// Whether this device's system offers background GPU time at all.
        static var isSupported: Bool {
            BGTaskScheduler.supportedResources.contains(.gpu)
        }

        private static weak var current: ContinuedProcessingReplyWork?

        private var task: BGContinuedProcessingTask?
        private var submittedIdentifier: String?
        private var onExpiration: (@MainActor () -> Void)?
        private var latest = ReplyContinuationProgress(
            completedUnits: 0, totalUnits: 1, subtitle: "")
        private(set) var isRunning = false

        init() {}

        @discardableResult
        func begin(
            title: String, progress: ReplyContinuationProgress,
            onExpiration: @escaping @MainActor () -> Void
        ) -> Bool {
            guard !isRunning else { return true }
            guard Self.isSupported else { return false }

            let identifier =
                Self.identifierPrefix + "." + UUID().uuidString.prefix(8).lowercased()
            guard Self.registerLaunchHandler(for: identifier) else { return false }
            Self.current = self
            let request = BGContinuedProcessingTaskRequest(
                identifier: identifier, title: title, subtitle: progress.subtitle)
            // `.fail`: a reply that cannot be continued now is stopped on
            // leaving the app, as it always was. A queued request that started
            // after the reply had already been stopped would buy nothing.
            request.strategy = .fail
            request.requiredResources = .gpu
            latest = progress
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

        func update(_ progress: ReplyContinuationProgress) {
            let changedSubtitle = progress.subtitle != latest.subtitle
            latest = progress
            guard let task else { return }
            task.progress.totalUnitCount = max(progress.totalUnits, 1)
            task.progress.completedUnitCount = progress.completedUnits
            if changedSubtitle { task.updateTitle(task.title, subtitle: progress.subtitle) }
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
            task.progress.totalUnitCount = max(latest.totalUnits, 1)
            task.progress.completedUnitCount = latest.completedUnits
            task.expirationHandler = { [weak self] in
                Task { @MainActor in self?.expire() }
            }
        }

        /// The system's time is up, or the person cancelled from its panel.
        /// The reply is asked to stop at its next safe boundary, which is the
        /// same stop leaving the app has always requested.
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
            isRunning = false
            if Self.current === self { Self.current = nil }
        }
    }

#endif

enum ReplyBackgroundContinuationFactory {
    /// The continuation this device offers, behind the availability check the
    /// framework documents. Never nil.
    @MainActor
    static func make() -> any ReplyBackgroundContinuation {
        #if os(iOS)
            if #available(iOS 26.0, *), ContinuedProcessingReplyWork.isSupported {
                return ContinuedProcessingReplyWork()
            }
        #endif
        return UnavailableReplyContinuation()
    }
}

/// Process-level OS lifecycle hooks owned by `AppModel`:
/// - macOS App Nap and idle-sleep prevention during active inference, download,
///   or verification (`ProcessInfo.beginActivity`).
/// - iOS idle-timer suppression during active foreground inference.
/// - iOS `beginBackgroundTask` grace window so an in-flight Metal turn can
///   drain to its safe layer-boundary cancellation point when backgrounded.
@MainActor
protocol AppProcessLifecycle: AnyObject {
    func setWorkActivityActive(_ active: Bool)
    func setIdleTimerDisabled(_ disabled: Bool)
    func beginBackgroundDrainTask(
        name: String,
        onExpiration: @escaping @MainActor () -> Void
    ) -> (@MainActor () -> Void)?
}

@MainActor
final class SystemAppProcessLifecycle: AppProcessLifecycle {
    #if os(macOS)
        nonisolated(unsafe) private var activityToken: (any NSObjectProtocol)?
    #endif
    #if os(iOS)
        private var idleTimerDisabled = false
    #endif

    nonisolated init() {}

    deinit {
        #if os(macOS)
            if let token = activityToken {
                ProcessInfo.processInfo.endActivity(token)
            }
        #endif
    }

    func setWorkActivityActive(_ active: Bool) {
        #if os(macOS)
            if active {
                guard activityToken == nil else { return }
                activityToken = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled],
                    reason: "Active model inference, download, or verification")
            } else if let token = activityToken {
                activityToken = nil
                ProcessInfo.processInfo.endActivity(token)
            }
        #endif
    }

    func setIdleTimerDisabled(_ disabled: Bool) {
        #if os(iOS)
            guard idleTimerDisabled != disabled else { return }
            idleTimerDisabled = disabled
            UIApplication.shared.isIdleTimerDisabled = disabled
        #endif
    }

    func beginBackgroundDrainTask(
        name: String,
        onExpiration: @escaping @MainActor () -> Void
    ) -> (@MainActor () -> Void)? {
        #if os(iOS)
            final class Box {
                var id: UIBackgroundTaskIdentifier = .invalid
                var expired = false
            }
            let box = Box()
            let end: @MainActor () -> Void = {
                guard box.id != .invalid else { return }
                let identifier = box.id
                box.id = .invalid
                UIApplication.shared.endBackgroundTask(identifier)
            }
            box.id = UIApplication.shared.beginBackgroundTask(withName: name) {
                MainActor.assumeIsolated {
                    guard !box.expired else { return }
                    box.expired = true
                    onExpiration()
                    end()
                }
            }
            guard box.id != .invalid else { return nil }
            return end
        #else
            return nil
        #endif
    }
}

/// Cancels a `DispatchSourceMemoryPressure` cleanly on deallocation so
/// `@MainActor` owners do not have to touch nonisolated sources in `deinit`.
final class MemoryPressureObserver: @unchecked Sendable {
    private let source: any DispatchSourceMemoryPressure

    init(
        mask: DispatchSource.MemoryPressureEvent = [.warning, .critical],
        handler: @escaping @Sendable () -> Void
    ) {
        let source = DispatchSource.makeMemoryPressureSource(eventMask: mask, queue: .main)
        source.setEventHandler(handler: handler)
        source.resume()
        self.source = source
    }

    deinit {
        source.cancel()
    }
}

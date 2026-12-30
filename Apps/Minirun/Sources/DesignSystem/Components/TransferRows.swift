import MinirunKit
import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif

// MARK: - What is on the drive

/// What a stopped download left on the drive, from a look at the drive.
///
/// Every case comes from a reconciliation that happened, or says that one has
/// not happened yet. The progress snapshot a stopped job holds is a memory of
/// its last event, and the person can have deleted the folder since; the
/// figure of a stopped download is drawn from this, never from that.
enum TransferRemains: Equatable, Sendable {
    /// The drive has not been looked at yet.
    case checking
    /// Nothing was ever written anywhere: there is no folder to examine.
    case noDestination
    case driveNotConnected(volume: String)
    case unreadable(reason: String)
    case nothingKept
    case kept(completeFiles: Int, partialFiles: Int, bytes: UInt64)

    static func resolve(_ kept: KeptFiles?, destinationPath: String?) -> TransferRemains {
        guard let kept else {
            return destinationPath == nil ? .noDestination : .checking
        }
        switch kept.destination {
        case .volumeNotMounted(let volume):
            return .driveNotConnected(volume: volume)
        case .unreadable(let reason):
            return .unreadable(reason: reason)
        case .missing:
            return .nothingKept
        case .present:
            guard !kept.isEmpty else { return .nothingKept }
            return .kept(
                completeFiles: kept.completeFileCount,
                partialFiles: kept.partialFileCount, bytes: kept.bytes)
        }
    }

    /// The bytes on the drive, when a look found some.
    var keptBytes: UInt64? {
        guard case .kept(_, _, let bytes) = self else { return nil }
        return bytes
    }

    /// Whether the files are where the download left them, so it can go on.
    var allowsResume: Bool {
        switch self {
        case .kept, .nothingKept, .noDestination: return true
        case .checking, .driveNotConnected, .unreadable: return false
        }
    }
}

// MARK: - The state, in the words the row and the page use

/// One download's state, resolved once for the Models row and the model page,
/// so the two can never disagree.
enum DownloadPhase: Equatable {
    case starting
    case downloading(bytes: UInt64, total: UInt64, secondsLeft: TimeInterval?)
    /// Paused by the person, or stopped with its files kept.
    case paused(bytes: UInt64?, total: UInt64)
    case interrupted(bytes: UInt64?, total: UInt64, cause: DownloadStopCause)
    case checking(checked: Int?, total: Int?, fraction: Double?)
    case needsDownloadAgain(files: Int)
    /// Failed, for `reason` when the engine said why.
    case failed(bytes: UInt64?, total: UInt64, reason: TransferFailureReason? = nil)
    case removing

    /// The state of `state` as the row and the page show it, or nil when there
    /// is no download to show: not started, finished, or stopped with nothing
    /// left on the drive.
    static func resolve(
        _ state: DownloadState, remains: TransferRemains, driveName: String?,
        isRemoving: Bool = false, failureReason: TransferFailureReason? = nil
    ) -> DownloadPhase? {
        if isRemoving { return .removing }
        switch state {
        case .notStarted, .awaitingDestination, .ready:
            return nil
        case .resolvingIndex:
            return .starting
        case .active(let progress):
            guard progress.bytesOnDisk > 0 || progress.networkBytes > 0 else { return .starting }
            return .downloading(
                bytes: progress.bytesOnDisk, total: progress.totalBytes,
                secondsLeft: progress.estimatedTimeRemaining)
        case .paused(let progress):
            return .paused(bytes: progress.bytesOnDisk, total: progress.totalBytes)
        case .cancelled(let progress):
            if remains == .nothingKept { return nil }
            return .paused(bytes: remains.keptBytes, total: progress.totalBytes)
        case .interrupted(let progress, let reason):
            let cause = DownloadStopCause.resolve(reason, remains: remains, driveName: driveName)
            return .interrupted(bytes: remains.keptBytes, total: progress.totalBytes, cause: cause)
        case .verifying(let phase, _):
            switch phase {
            case .fileDigests:
                return .checking(checked: nil, total: nil, fraction: nil)
            case .checking(let checked, let total, _, _):
                return .checking(checked: checked, total: total, fraction: phase.fraction)
            }
        case .incomplete(let files, _):
            return .needsDownloadAgain(files: files)
        case .failed:
            if case .unreadable = remains {
                return .interrupted(bytes: nil, total: 0, cause: .folderUnreadable)
            }
            return .failed(bytes: remains.keptBytes, total: 0, reason: failureReason)
        }
    }

    var fraction: Double? {
        switch self {
        case .downloading(let bytes, let total, _):
            return Self.fraction(bytes, of: total)
        case .paused(let bytes, let total), .interrupted(let bytes, let total, _),
            .failed(let bytes, let total, _):
            guard let bytes, total > 0 else { return nil }
            return Self.fraction(bytes, of: total)
        case .checking(_, _, let fraction):
            return fraction
        case .starting, .needsDownloadAgain, .removing:
            return nil
        }
    }

    /// Whether the download has files a person can look at or remove.
    var hasFiles: Bool {
        switch self {
        case .downloading, .paused, .interrupted, .needsDownloadAgain, .failed: return true
        case .starting, .checking, .removing: return false
        }
    }

    private static func fraction(_ bytes: UInt64, of total: UInt64) -> Double {
        guard total > 0 else { return 0 }
        return min(1, Double(bytes) / Double(total))
    }
}

/// Why a download stopped without being asked to.
enum DownloadStopCause: Equatable {
    case driveDisconnected(drive: String, isBack: Bool)
    case noInternet
    case driveFull(drive: String, short: UInt64)
    case tooHot
    case folderUnreadable
    case other

    static func resolve(
        _ reason: InterruptionReason, remains: TransferRemains, driveName: String?
    ) -> DownloadStopCause {
        if case .unreadable = remains { return .folderUnreadable }
        switch reason {
        case .volumeDisappeared(let name):
            let back: Bool
            if case .driveNotConnected = remains { back = false } else { back = remains.allowsResume }
            return .driveDisconnected(drive: name.isEmpty ? (driveName ?? "The drive") : name, isBack: back)
        case .network:
            return .noInternet
        case .spaceExhausted(let deficit):
            return .driveFull(drive: driveName ?? "The drive", short: deficit)
        case .thermal:
            return .tooHot
        case .transfer:
            return .other
        }
    }
}

/// The one button a download's state allows.
enum DownloadAction: Equatable {
    case download
    case cancel
    case pause
    case resume(isEnabled: Bool)
    case stopChecking
    case downloadAgain
    case tryAgain
    case chooseFolder

    var title: String {
        switch self {
        case .download: return "Download"
        case .cancel: return "Cancel"
        case .pause: return "Pause"
        case .resume: return "Resume"
        case .stopChecking: return "Stop Checking"
        case .downloadAgain: return "Download Again"
        case .tryAgain: return "Try Again"
        case .chooseFolder: return "Choose Folder…"
        }
    }

    var isEnabled: Bool {
        if case .resume(let enabled) = self { return enabled }
        return true
    }
}

/// The words of every download state. One place, so the row, the page and
/// VoiceOver say the same thing.
enum DownloadWords {
    /// The device as the product names it ("iPhone", "iPad", "Mac"). Views
    /// pass it; a caller off the main actor gets the platform's usual word.
    @MainActor static var device: String { MinirunDeviceClass.current.displayName }

    static var platformDevice: String {
        #if os(macOS)
            "Mac"
        #else
            "iPhone"
        #endif
    }

    /// The row's one line under the model's name, and whether it needs the
    /// person (orange).
    static func rowLine(_ phase: DownloadPhase, device: String = DownloadWords.platformDevice)
        -> (text: String, needsPerson: Bool)
    {
        switch phase {
        case .starting:
            return ("Starting…", false)
        case .downloading(_, _, let secondsLeft):
            guard let secondsLeft, secondsLeft > 0 else { return ("Downloading", false) }
            return ("Downloading, \(lowercasedFirst(MRFormat.timeLeft(secondsLeft)))", false)
        case .paused(let bytes, let total):
            guard let bytes, total > 0 else { return ("Paused", false) }
            let figure = runningFigure(bytes, of: total)
            return ("Paused, \(figure.value) \(figure.detail)", false)
        case .interrupted(_, _, let cause):
            return (shortCause(cause, device: device), true)
        case .checking:
            return ("Checking files…", false)
        case .needsDownloadAgain(let files):
            return (files == 1 ? "1 file needs downloading again" : "\(MRFormat.grouped(files)) files need downloading again", true)
        case .failed:
            return ("Download failed", true)
        case .removing:
            return ("Removing…", false)
        }
    }

    /// What VoiceOver says for the row's state.
    static func spokenRowLine(_ phase: DownloadPhase, device: String = DownloadWords.platformDevice) -> String {
        switch phase {
        case .downloading:
            let percent = Int(((phase.fraction ?? 0) * 100).rounded(.down))
            return "Downloading, \(percent) percent"
        case .paused:
            return "Paused"
        default:
            return rowLine(phase, device: device).text
        }
    }

    /// A transfer's running figure, the bytes done of the whole, as a
    /// download and an update show it: the bytes in their unit with two
    /// decimals ("12.43 GB"), so the figure moves in steps of 10 MB, and the
    /// whole to three significant digits ("of 18.6 GB"). `DESIGN.md`
    /// section 2.
    static func runningFigure(_ bytes: UInt64, of total: UInt64)
        -> (value: String, detail: String, spoken: String)
    {
        let decimals = 2
        return (
            MRFormat.size(bytes, precision: decimals), "of \(MRFormat.size(total))",
            "\(MRFormat.spokenSize(bytes, precision: decimals)) of \(MRFormat.spokenSize(total))"
        )
    }

    /// The figure on the page: what is on the drive, of the whole.
    static func figure(_ phase: DownloadPhase)
        -> (value: String, detail: String, spoken: String, bytes: UInt64, total: UInt64)?
    {
        switch phase {
        case .downloading(let bytes, let total, _):
            let figure = runningFigure(bytes, of: total)
            return (figure.value, figure.detail, figure.spoken, bytes, total)
        case .paused(let bytes?, let total), .interrupted(let bytes?, let total, _),
            .failed(let bytes?, let total, _):
            guard total > 0 else { return nil }
            let figure = runningFigure(bytes, of: total)
            return (figure.value, figure.detail, figure.spoken, bytes, total)
        default:
            return nil
        }
    }

    /// A line on the page where there is no figure, or under the bar.
    static func caption(_ phase: DownloadPhase) -> String? {
        switch phase {
        case .starting:
            return "Starting…"
        case .downloading(_, _, let secondsLeft):
            guard let secondsLeft, secondsLeft > 0 else { return nil }
            return MRFormat.timeLeft(secondsLeft)
        case .checking(let checked?, let total?, _):
            return "Checking files, \(MRFormat.grouped(min(checked, total))) of \(MRFormat.grouped(total))"
        case .checking:
            return "Checking files…"
        case .removing:
            return "Removing…"
        case .paused, .interrupted, .needsDownloadAgain, .failed:
            return nil
        }
    }

    /// The notice on the page, for a state that needs the person.
    static func notice(_ phase: DownloadPhase, device: String = DownloadWords.platformDevice)
        -> (text: String, kind: MRNotice.Kind)?
    {
        switch phase {
        case .interrupted(_, _, let cause):
            return (causeNotice(cause, device: device), .attention)
        case .needsDownloadAgain(let files):
            return (files == 1 ? "1 file didn't download correctly." : "\(MRFormat.grouped(files)) files didn't download correctly.", .attention)
        case .failed(_, _, let reason):
            return (TransferFailureReason.sentence("Download", reason: reason), .failure)
        default:
            return nil
        }
    }

    /// The one button. Nil when the state has none.
    static func action(_ phase: DownloadPhase?) -> DownloadAction? {
        guard let phase else { return .download }
        switch phase {
        case .starting: return .cancel
        case .downloading: return .pause
        case .paused: return .resume(isEnabled: true)
        case .interrupted(_, _, let cause):
            switch cause {
            case .folderUnreadable: return .chooseFolder
            case .driveDisconnected(_, let isBack): return .resume(isEnabled: isBack)
            default: return .resume(isEnabled: true)
            }
        case .checking: return .stopChecking
        case .needsDownloadAgain: return .downloadAgain
        case .failed: return .tryAgain
        case .removing: return nil
        }
    }

    /// Whether the More menu offers Show Files.
    static func offersShowFiles(_ phase: DownloadPhase?) -> Bool {
        switch phase {
        case .downloading, .paused, .interrupted, .failed: return true
        default: return false
        }
    }

    static func causeNotice(_ cause: DownloadStopCause, device: String = DownloadWords.platformDevice) -> String {
        switch cause {
        case .driveDisconnected(let drive, _):
            return "\(drive) was disconnected. Reconnect it to continue."
        case .noInternet:
            return "No internet connection."
        case .driveFull(let drive, let short):
            return "\(drive) is full. Free up \(MRFormat.size(short)) to continue."
        case .tooHot:
            return "This \(device) is too hot. Let it cool, then resume."
        case .folderUnreadable:
            return "Minirun can't open the download folder."
        case .other:
            return "The download stopped."
        }
    }

    /// The first sentence of the notice, for a row.
    static func shortCause(_ cause: DownloadStopCause, device: String = DownloadWords.platformDevice) -> String {
        switch cause {
        case .driveDisconnected(let drive, _): return "\(drive) not connected"
        case .noInternet: return "No internet connection"
        case .driveFull(let drive, _): return "\(drive) is full"
        case .tooHot: return "This \(device) is too hot"
        case .folderUnreadable: return "Can't open the download folder"
        case .other: return "Download stopped"
        }
    }

    /// Notices that belong to the download service rather than one state.
    static let unavailable = "Downloads aren't available right now."
    static let restoreFailed = "Couldn't resume this download."

    static func registrationFailed(model: String) -> String {
        "\(model) finished downloading, but Minirun can't open its folder."
    }

    private static func lowercasedFirst(_ text: String) -> String {
        guard let first = text.first else { return text }
        return first.lowercased() + text.dropFirst()
    }
}

// MARK: - Remove Download

/// What Remove Download… deletes: a download's own files through its job, or
/// the finished model's folder the scan found.
enum DownloadRemovalTarget: Equatable {
    case job(DownloadJobID)
    case installation(DiscoveredArtifact)
}

/// The confirmation's words: the copy, the size and the drive, once.
enum RemoveDownloadConfirmation {
    static let actionTitle = "Remove"
    static let menuTitle = "Remove Download…"

    static func title(model: String) -> String { "Remove \(model)?" }

    static func message(bytes: UInt64?, drive: String?) -> String {
        let place = drive.map { " from \($0)" } ?? ""
        guard let bytes, bytes > 0 else { return "This deletes the download\(place). It can't be undone." }
        return "This deletes \(MRFormat.size(bytes))\(place). It can't be undone."
    }
}

extension AppModel {
    /// The drive a download is on, as the person knows it: a drive's name, or
    /// "On My iPhone" (iPad, Mac).
    func downloadDriveName(for id: ModelID) -> String? {
        if !activeDownloadDiffersFromDescribedCopy(of: id),
            case .installation(let artifact)? = downloadRemovalTarget(for: id)
        {
            return installed.report.locations.first { $0.rootPath == artifact.locationPath }?
                .displayName
        }
        guard let controller = download(id) else { return nil }
        if let path = controller.destinationPath {
            return DownloadPlace.name(
                for: URL(fileURLWithPath: path).deletingLastPathComponent(),
                device: MinirunDeviceClass.current.displayName)
        }
        return controller.volumeName.flatMap { $0.isEmpty ? nil : $0 }
    }

    /// The copy Remove Download… names: a model can have copies of several
    /// releases, and the question says which one goes. Nil for a download of
    /// the listed release, which the model's own name says.
    func downloadRemovalName(_ target: DownloadRemovalTarget) -> String? {
        switch target {
        case .installation(let artifact):
            return artifact.displayName
        case .job(let job):
            return controller(forJob: job)?.plan
                .flatMap(retainedPublication)?.descriptor.compactName
        }
    }

    /// The size Remove Download… names: what was measured on the drive.
    func downloadRemovalBytes(_ target: DownloadRemovalTarget) -> UInt64? {
        switch target {
        case .installation(let artifact):
            return artifact.bytesOnDisk
        case .job(let job):
            guard let controller = controller(forJob: job) else {
                return unlistedDownloads.first { $0.job == job }?.bytesOnDisk
            }
            if let kept = controller.keptFiles, kept.wasExamined { return kept.bytes }
            if case .ready(let measured, _) = controller.state { return measured }
            return controller.state.progress?.bytesOnDisk
        }
    }

    /// The drive Remove Download… names.
    func downloadRemovalDrive(_ target: DownloadRemovalTarget) -> String? {
        switch target {
        case .installation(let artifact):
            return installed.report.locations
                .first { $0.rootPath == artifact.locationPath }?.displayName
        case .job(let job):
            if let controller = controller(forJob: job) {
                return downloadDriveName(for: controller.model)
            }
            return unlistedDownloads.first { $0.job == job }?.destinationPath.map {
                DownloadPlace.name(
                    for: URL(fileURLWithPath: $0).deletingLastPathComponent(),
                    device: MinirunDeviceClass.current.displayName)
            }
        }
    }
}

/// Where a folder is, named the way Files and Finder name the place: "On My
/// iPhone", a drive's name, or the folder's own name on a Mac.
enum DownloadPlace {
    static func name(for folder: URL, device: String) -> String {
        let shown = FolderLocationPresentation.displayPath(for: folder, device: device)
        if shown.hasPrefix("On My \(device)") { return "On My \(device)" }
        if shown.hasPrefix("/Volumes/") {
            let parts = shown.split(separator: "/")
            if parts.count >= 2 { return String(parts[1]) }
        }
        if !shown.hasPrefix("/") {
            return String(shown.split(separator: "/").first ?? Substring(shown))
        }
        #if os(macOS)
            return "On My Mac"
        #else
            return "On My \(device)"
        #endif
    }
}

extension View {
    /// The system confirmation before a download's files are deleted: "Remove
    /// {model}?", "This deletes {size} from {drive}. It can't be undone.", and
    /// Remove. Destructive, so it asks every time.
    func removeDownloadConfirmation(
        _ target: Binding<DownloadRemovalTarget?>, modelName: String
    ) -> some View {
        modifier(RemoveDownloadConfirmationModifier(target: target, modelName: modelName))
    }
}

private struct RemoveDownloadConfirmationModifier: ViewModifier {
    @Binding var target: DownloadRemovalTarget?
    let modelName: String

    @Environment(AppModel.self) private var model

    private var isPresented: Binding<Bool> {
        Binding(get: { target != nil }, set: { if !$0 { target = nil } })
    }

    private var title: String {
        RemoveDownloadConfirmation.title(
            model: target.flatMap(model.downloadRemovalName) ?? modelName)
    }

    private var message: String {
        guard let target else { return "" }
        return RemoveDownloadConfirmation.message(
            bytes: model.downloadRemovalBytes(target), drive: model.downloadRemovalDrive(target))
    }

    func body(content: Content) -> some View {
        #if os(macOS)
            content.confirmationDialog(
                title,
                isPresented: isPresented, titleVisibility: .visible
            ) {
                actions
            } message: {
                Text(message)
            }
        #else
            content.alert(
                title, isPresented: isPresented
            ) {
                actions
            } message: {
                Text(message)
            }
        #endif
    }

    @ViewBuilder private var actions: some View {
        Button(RemoveDownloadConfirmation.actionTitle, role: .destructive) {
            guard let pending = target else { return }
            target = nil
            Task { await model.removeDownload(pending) }
        }
        Button("Cancel", role: .cancel) { target = nil }
    }
}

// MARK: - The download on the model page

/// The download block the model page shows under its header: the figure, the
/// bar, the time left, and a notice when the person has to act. The button
/// and the More menu items are separate (`DownloadPrimaryButton`,
/// `DownloadMenuItems`) so the page places them where its layout wants.
///
/// It draws nothing when there is no download to show.
struct ModelDownloadBlock: View {
    let modelID: ModelID

    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var controller: DownloadController? { model.download(modelID) }

    private var phase: DownloadPhase? { model.downloadPhase(of: modelID) }

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s2) {
            if let phase {
                if let figure = DownloadWords.figure(phase) {
                    MRDisplayFigure(
                        label: "Downloaded", value: figure.value,
                        numericValue: Double(figure.bytes), detail: figure.detail,
                        spokenValue: figure.spoken)
                }
                if let fraction = phase.fraction {
                    MRLinearProgress("Download", fraction: fraction)
                        .accessibilityIdentifier("download-progress")
                }
                if let caption = DownloadWords.caption(phase) {
                    Text(caption)
                        .mrTextStyle(.secondary)
                        .monospacedDigit()
                        .accessibilityIdentifier("download-caption")
                }
            }
            if let notice {
                MRNotice(notice.text, kind: notice.kind, action: notice.action, details: notice.details)
                    .transition(MRMotion.noticeTransition(reduceMotion: reduceMotion))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .animation(MRMotion.animation(.layout, reduceMotion: reduceMotion), value: phase)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("download-block")
        .task(id: reconciliationKey) {
            await controller?.reconcileKeptFiles()
            dropEmptyStoppedRecord()
        }
        #if DEBUG
            .onAppear { DownloadReviewOverride.apply(to: model) }
        #endif
    }

    private struct BlockNotice {
        let text: String
        let kind: MRNotice.Kind
        var action: MRNotice.Action?
        var details: String?
    }

    /// One notice at a time: the download service's, which outranks the
    /// state's own, then the state's.
    private var notice: BlockNotice? {
        if let error = model.downloadSetupError {
            return BlockNotice(text: DownloadWords.unavailable, kind: .attention, details: error)
        }
        if let issue = model.downloadRecoveryIssues.first(where: { $0.model == modelID }) {
            return BlockNotice(
                text: DownloadWords.restoreFailed, kind: .attention,
                action: MRNotice.Action("Try Again", isEnabled: !model.isRecoveringDownloads) {
                    Task { await model.retryDownloadRecovery() }
                },
                details: issue.reason)
        }
        guard let phase, let words = DownloadWords.notice(phase, device: DownloadWords.device)
        else { return nil }
        return BlockNotice(text: words.text, kind: words.kind, details: controller?.operationError)
    }

    private var reconciliationKey: String {
        [
            model.state(of: modelID).diagnostic, controller?.destinationPath ?? "",
            "\(model.installed.report.scannedAt.timeIntervalSince1970)",
        ].joined(separator: "|")
    }

    /// A stopped download that left nothing on the drive is not a download any
    /// more. Its record goes without a prompt, and the model is simply not
    /// downloaded.
    private func dropEmptyStoppedRecord() {
        guard let controller, controller.state.hasStopped, let job = controller.jobID,
            TransferRemains.resolve(
                controller.keptFiles, destinationPath: controller.destinationPath) == .nothingKept
        else { return }
        model.forgetDownloadJob(job)
    }
}

extension AppModel {
    /// The state of this model's download as the row and the page show it.
    func downloadPhase(of id: ModelID) -> DownloadPhase? {
        let controller = download(id)
        return DownloadPhase.resolve(
            state(of: id),
            remains: TransferRemains.resolve(
                controller?.keptFiles, destinationPath: controller?.destinationPath),
            driveName: downloadDriveName(for: id),
            isRemoving: isRemovingDownload(of: id) || controller?.isRemovingFiles == true,
            failureReason: controller?.failureReason)
    }
}

/// The one button a download's state allows, drawn as the page's primary
/// action. Nil phases (no download) offer Download.
struct DownloadPrimaryButton: View {
    let modelID: ModelID
    /// Opens the destination sheet: for Download, and for a stopped download
    /// that cannot continue in the folder it used.
    let chooseDestination: () -> Void
    var prominence: MRButtonProminence = .primary

    @Environment(AppModel.self) private var model

    var body: some View {
        if let action = DownloadWords.action(model.downloadPhase(of: modelID)) {
            MRActionButton(action.title, prominence: prominence) {
                perform(action)
            }
            .disabled(!isEnabled(action))
            .accessibilityIdentifier(identifier(action))
            .animation(MRMotion.quick, value: action)
        }
    }

    private func identifier(_ action: DownloadAction) -> String {
        action == .download ? "model-page-download" : "download-action"
    }

    private func isEnabled(_ action: DownloadAction) -> Bool {
        guard action.isEnabled else { return false }
        switch action {
        case .download, .tryAgain:
            return model.downloadStartRefusal(for: modelID) == nil
        default:
            return true
        }
    }

    private func perform(_ action: DownloadAction) {
        let controller = model.download(modelID)
        switch action {
        case .download, .chooseFolder:
            chooseDestination()
        case .cancel:
            Task { await controller?.cancel() }
        case .pause:
            Task { await controller?.pause() }
        case .stopChecking:
            controller?.cancelVerification()
        case .downloadAgain:
            Task { await controller?.repair() }
        case .resume, .tryAgain:
            Task {
                if await !DownloadResumption.resume(modelID, in: model) {
                    chooseDestination()
                }
            }
        }
    }
}

/// Resume, in one tap wherever the folder allows it.
enum DownloadResumption {
    /// A paused job resumes where it is. A download that stopped some other
    /// way starts again in the folder it used, keeping every file already
    /// there, when that folder sits in a folder added in Storage. Returns
    /// false when the person has to choose the folder again.
    @MainActor
    static func resume(_ id: ModelID, in model: AppModel) async -> Bool {
        guard let controller = model.download(id) else { return false }
        if case .paused = controller.state {
            await controller.resume()
            return controller.operationError == nil
        }
        guard let path = controller.destinationPath else { return false }
        let target = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL.path
        let parent = URL(fileURLWithPath: path, isDirectory: true)
            .deletingLastPathComponent().standardizedFileURL.path
        let parentCandidates = RegisteredDestinationCandidate.mounted(installed: model.installed)
        let allCandidates = RegisteredDestinationCandidate.mounted(
            installed: model.installed, includingArtifactRoots: true)
        // A copy of an earlier release was completed where it was found, which
        // can be deeper in the added folder than a new download goes.
        let continuation = model.downloadContinuation(for: id)
        guard
            let candidate = parentCandidates.first(where: { $0.url.standardizedFileURL.path == parent })
                ?? allCandidates.first(where: { $0.url.standardizedFileURL.path == target })
                ?? allCandidates.first(where: { continuation?.isInside($0.url) == true }),
            let destination = try? DownloadDestinationAuthorization.authorize(
                registered: candidate.key, storage: model.storage)
        else { return false }
        let stopped = controller.jobID
        guard let draft = model.prepareDownload(for: id) else {
            destination.scope.release()
            return false
        }
        let started = await draft.start(
            destination: destination.directory, scope: destination.scope,
            options: DownloadSettings.options())
        if started, let stopped { model.forgetDownloadJob(stopped) }
        return started
    }
}

/// The More menu's download items: Show Files and Remove Download….
struct DownloadMenuItems: View {
    let modelID: ModelID
    let showFiles: () -> Void
    @Binding var pendingRemoval: DownloadRemovalTarget?

    @Environment(AppModel.self) private var model

    var body: some View {
        if DownloadWords.offersShowFiles(model.downloadPhase(of: modelID)) {
            Button("Show Files", systemImage: "doc.text.magnifyingglass", action: showFiles)
        }
        if let target = model.downloadRemovalTarget(for: modelID) {
            Button(RemoveDownloadConfirmation.menuTitle, systemImage: "trash", role: .destructive) {
                pendingRemoval = target
            }
            .disabled(!model.canRemoveDownload(target) || model.isRemovingDownload(of: modelID))
        }
    }
}

// MARK: - The download on the Models row

/// The trailing control of a Models row while its model downloads or is
/// checked: a small ring with the percentage, the App Store's download
/// control without the stop square. Nothing for any other state.
struct DownloadRowProgress: View {
    let phase: DownloadPhase?

    var body: some View {
        if let phase, let fraction = ringFraction(phase) {
            HStack(spacing: MRSpace.s1) {
                MRProgressRing(fraction: fraction, diameter: 20, lineWidth: 2.5)
                Text("\(Int((fraction * 100).rounded(.down)))%")
                    .font(MRTextStyle.footnote.font.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Progress")
            .accessibilityValue("\(Int((fraction * 100).rounded(.down))) percent")
        }
    }

    private func ringFraction(_ phase: DownloadPhase) -> Double? {
        switch phase {
        case .downloading: return phase.fraction ?? 0
        case .checking(_, _, let fraction): return fraction
        default: return nil
        }
    }
}

// MARK: - Review seam

#if DEBUG
    /// Puts one model's download in a named state for a screenshot, without a
    /// transfer: `-MinirunReviewDownload <model id>=<state>`, where the state
    /// is starting, downloading, paused, disconnected, offline, full, hot,
    /// unreadable, checking, damaged or failed. Review builds only.
    enum DownloadReviewOverride {
        private static var applied = false

        static var request: (model: ModelID, state: String)? {
            guard
                let value = MinirunLaunchArguments.value(
                    for: "-MinirunReviewDownload", in: ProcessInfo.processInfo.arguments),
                let separator = value.firstIndex(of: "=")
            else { return nil }
            return (ModelID(String(value[..<separator])), String(value[value.index(after: separator)...]))
        }

        @MainActor
        static func apply(to model: AppModel) {
            guard !applied, let request, let entry = model.entry(request.model),
                let controller = model.download(request.model),
                let plan = PlanBuilder.plan(for: entry)
            else { return }
            applied = true
            let total = plan.totalBytes
            let files = max(1, plan.files.count)
            func snapshot(_ fraction: Double, rate: Double = 0, eta: TimeInterval? = nil) -> ProgressSnapshot {
                var progress = ProgressSnapshot.empty(totalBytes: total, filesTotal: files)
                progress.verifiedBytes = UInt64(Double(total) * fraction)
                progress.filesDone = Int(Double(files) * fraction)
                progress.bytesPerSecond = rate
                progress.estimatedTimeRemaining = eta
                progress.networkBytes = progress.verifiedBytes
                return progress
            }
            let kept = KeptFiles(
                destination: .present, plannedFileCount: files, plannedBytes: total,
                completeFileCount: files / 2, completeBytes: UInt64(Double(total) * 0.5),
                partialFileCount: 1, partialBytes: 0)
            let drive = "K3NVME"
            let path = "/Volumes/\(drive)/\(entry.descriptor.id.rawValue)"
            let state: DownloadState
            var keptFiles: KeptFiles? = nil
            switch request.state {
            case "starting": state = .resolvingIndex
            case "downloading": state = .active(snapshot(0.092, rate: 35e6, eta: 4 * 3600))
            case "paused": state = .paused(snapshot(0.5))
            case "disconnected":
                state = .interrupted(snapshot(0.5), reason: .volumeDisappeared(drive))
                keptFiles = KeptFiles.nothing(destination: .volumeNotMounted(volume: drive), of: plan)
            case "offline": state = .interrupted(snapshot(0.5), reason: .network); keptFiles = kept
            case "full": state = .interrupted(snapshot(0.5), reason: .spaceExhausted(deficit: 6_200_000_000)); keptFiles = kept
            case "hot": state = .interrupted(snapshot(0.5), reason: .thermal); keptFiles = kept
            case "unreadable":
                state = .interrupted(snapshot(0.5), reason: .transfer("unreadable"))
                keptFiles = KeptFiles.nothing(destination: .unreadable(reason: "permission"), of: plan)
            case "checking":
                state = .verifying(
                    .checking(filesChecked: files / 3, filesTotal: files, bytesChecked: total / 3, bytesTotal: total),
                    snapshot(1))
            case "damaged": state = .incomplete(missingFiles: 3, missingBytes: 3_200_000_000)
            case "failed": state = .failed(.environmentUnavailable("review")); keptFiles = kept
            default: return
            }
            let job = DownloadJobID()
            controller.markStateForPreview(
                state, destinationPath: path, volumeName: drive, keptFiles: keptFiles,
                job: job)
            model.registerDownloadJobForPreview(job, controller: controller)
        }
    }
#endif

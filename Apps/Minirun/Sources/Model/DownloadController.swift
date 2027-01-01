import Foundation
import MinirunKit
import Observation

/// Owns one model's transfer and turns `DownloadEvent`s into the state machine
/// the download card renders.
///
/// `paused` and `interrupted` are ordinary states here, not error paths: a
/// drive unplugged at 900 GB is a Tuesday.
@Observable
@MainActor
final class DownloadController {

    let model: ModelID
    private(set) var state: DownloadState = .notStarted {
        didSet {
            if case .failed = state {
                onStateChanged?(state)
                return
            }
            failureReason = nil
            onStateChanged?(state)
        }
    }
    /// Why the download failed, when the engine said, while ``state`` is
    /// failed. The page's notice says it in the failure's sentence.
    private(set) var failureReason: TransferFailureReason?
    private(set) var plan: DownloadPlan?
    /// The files of an earlier release this download completes, or nil for a
    /// download of the listed one.
    @ObservationIgnored private var continuation: DownloadContinuation?
    /// Whether the damaged files the closing check names are fetched again
    /// without asking, once: the person already asked with Download Again.
    @ObservationIgnored private var fetchesDamagedFiles = false
    private(set) var report: VerificationReport?
    private(set) var lastError: DownloadError?
    /// The raw description of the last failure, for Copy Details and logs.
    /// The person sees ``actionNotice`` or the state's notice instead.
    private(set) var operationError: String?
    /// The notice for an action that did not work (start, pause, resume,
    /// cancel, download again), with ``operationError`` as its detail. Nil
    /// when the last action worked, or when the failure is the state's own
    /// (an interruption has its reason's notice).
    private(set) var actionNotice: UserNotice?
    /// The measured size, once verification has made the files authoritative
    /// over the manifests. Nil before that — and the UI renders the declared
    /// number in italic until it is not nil.
    private(set) var measuredBytes: UInt64?
    private(set) var destinationPath: String?
    private(set) var volumeName: String?
    private(set) var jobID: DownloadJobID?
    private(set) var createdAt = Date()
    private(set) var updatedAt = Date()
    /// True when the catalog moved or removed this descriptor after a plan was
    /// already resolved. The job is preserved; the UI labels that its immutable
    /// plan belongs to the earlier snapshot.
    private(set) var catalogEntryIsStale = false
    /// Whether this job updates a copy in place (``DownloadUpdateIntent``)
    /// rather than downloading a model. Such a job is restored with the
    /// others, so the Downloads list can show and resume it, but the model
    /// page speaks of it through the copy's update (``ModelUpdateState``):
    /// it is not the model's download, and its plan is a few changed files,
    /// not the model.
    private(set) var isUpdate = false
    /// What the destination directory holds *now*, for a job that has stopped.
    ///
    /// Nil means nobody has looked since the state last changed, and the UI
    /// says so rather than reprinting the last progress event as if it were a
    /// fact about the drive. A cancelled job whose files were deleted by hand
    /// is the case this exists for.
    private(set) var keptFiles: KeptFiles?

    private let manager: any DownloadManaging
    private var entry: CatalogEntry
    private var eventTask: Task<Void, Never>?
    private var reconciliationTask: Task<Void, Never>?
    private var verificationTask: Task<Void, Never>?
    private var verificationToken: UUID?
    private var stateBeforeVerification: DownloadState?
    private(set) var isRepairing = false
    /// Between Remove Download's confirmation and the manager's answer.
    private(set) var isRemovingFiles = false
    /// What the transfer has said about single files since this controller
    /// subscribed, by planned path. Show Files lays it over the job's saved
    /// record.
    private(set) var fileActivity: [String: DownloadFileActivity] = [:]

    /// True from the person's Download, Resume or Download Again until an
    /// event sets the job's state: a transfer the manager accepted and has
    /// not yet reported running or stopped. The background continuation
    /// holds it meanwhile.
    private(set) var isAwaitingTransfer = false

    var onJobRegistered: ((DownloadJobID) -> Void)?
    var onStateChanged: ((DownloadState) -> Void)?
    /// The person's Download, Resume or Download Again was accepted. The App
    /// asks the system to continue the download in the background here,
    /// because the system takes that request only from a person's action.
    var onTransferRequested: (() -> Void)?
    /// A transfer whose closing verification passed, the folder it wrote into,
    /// and — when the transfer can prove it file by file — the evidence the
    /// verification ledger can record without reading the artifact again
    /// (ADR 0019). Nil where this job cannot prove every published file, which
    /// is exactly when the copy must keep offering a full pass.
    var onArtifactVerified: ((DownloadJobID, URL, DownloadVerificationProof?) -> Void)?

    /// Whether removing this catalog row would discard user-visible work or a
    /// plan already resolved against an earlier descriptor.
    var hasCatalogBoundState: Bool {
        state != .notStarted || plan != nil || jobID != nil
    }

    var blocksNewTransfer: Bool {
        switch state {
        case .resolvingIndex, .awaitingDestination, .active, .paused, .verifying:
            return true
        case .notStarted, .interrupted, .cancelled, .ready, .incomplete, .failed:
            return false
        }
    }

    /// Whether this controller may still read or mutate files belonging to its
    /// artifact. A stopped terminal job does not; a paused/interrupted job does
    /// because it remains resumable, and repair gets its own explicit latch for
    /// the await before its replacement job begins emitting events.
    var protectsLocalCopyRemoval: Bool {
        if isRepairing { return true }
        switch state {
        case .resolvingIndex, .awaitingDestination, .active, .paused, .interrupted,
            .verifying:
            return true
        case .notStarted, .cancelled, .ready, .incomplete, .failed:
            return false
        }
    }

    init(entry: CatalogEntry, manager: any DownloadManaging) {
        self.entry = entry
        self.model = entry.id
        self.manager = manager
    }

    /// A download that completes files of an earlier release where they are,
    /// whatever the catalogue lists now.
    init(
        entry: CatalogEntry, manager: any DownloadManaging,
        continuing continuation: DownloadContinuation, fetchesDamagedFiles: Bool = false
    ) {
        self.entry = entry
        self.model = entry.id
        self.manager = manager
        self.continuation = continuation
        self.fetchesDamagedFiles = fetchesDamagedFiles
        self.plan = continuation.plan
        self.state = continuation.plan == nil ? .notStarted : .awaitingDestination
    }

    init(
        entry: CatalogEntry, manager: any DownloadManaging,
        restoredState: DownloadJobState, summary: DownloadJobSummary
    ) {
        self.entry = entry
        self.model = entry.id
        self.manager = manager
        self.plan = restoredState.plan
        self.jobID = restoredState.job
        self.destinationPath = restoredState.destinationPath
        self.volumeName = StorageManager().describe(
            URL(fileURLWithPath: restoredState.destinationPath, isDirectory: true)
        ).volumeName
        self.createdAt = restoredState.createdAt
        self.updatedAt = restoredState.updatedAt
        self.state = Self.stoppedState(from: summary, plan: restoredState.plan)
        self.isUpdate = restoredState.update != nil
        // Restoration is deliberately zero-I/O and manager summaries are not
        // trusted to imply a running subscription. Attach to the event stream
        // only after the operator explicitly resumes; otherwise a stale or
        // malicious replay could overwrite this stopped state with `active`.
    }

    /// Adopt a refreshed descriptor only before a plan exists. Once a transfer
    /// has a plan, changing it underneath the job would be worse than retaining
    /// the old one, so the controller stays intact and marks the difference.
    func updateCatalogEntry(_ fresh: CatalogEntry?) {
        guard let fresh else {
            catalogEntryIsStale = true
            return
        }
        guard plan == nil, jobID == nil else {
            catalogEntryIsStale = fresh.descriptor != entry.descriptor
            return
        }
        entry = fresh
        catalogEntryIsStale = false
    }

    // MARK: Driving

    func resolvePlan() async {
        guard plan == nil else { return }
        operationError = nil
        actionNotice = nil
        state = .resolvingIndex
        do {
            plan = try await manager.plan(for: continuation?.publication ?? entry.descriptor)
            state = .awaitingDestination
        } catch {
            operationError = String(describing: error)
            actionNotice = .downloadsUnavailable(details: operationError)
            state = .failed(.environmentUnavailable("\(error)"))
            failureReason = TransferFailureReason(error: error)
        }
    }

    /// Start writing into the artifact folder implied by `destination`.
    ///
    /// `destination` is the folder the operator confirmed — a volume, or any
    /// folder — and it is the **parent**. The repository files go into
    /// `<destination>/<repositoryName>`, created here, because the shipped
    /// behaviour wrote them straight into the confirmed folder and a picked
    /// volume therefore received `index.json`, `LICENSE` and `layer00/` in its
    /// root. The one exception is a destination that already *is* that folder,
    /// which *Continue with kept files* passes back verbatim; nesting a second
    /// one inside it would strand the files it was meant to reuse.
    ///
    /// The decision lives here rather than in the sheet so that every entry
    /// point — first start, continue, download again — obeys it.
    @discardableResult
    func start(
        destination: URL, scope: StorageScope?, options: DownloadOptions
    ) async -> Bool {
        await resolvePlan()
        guard let plan else {
            // The manager takes ownership only when `start` is actually
            // called. A planning refusal happens before that boundary, so the
            // UI layer must close the picker grant itself.
            scope?.release()
            return false
        }
        let resolved =
            continuation.map { $0.with(plan: plan).layout(picked: destination) }
            ?? ArtifactFolderPolicy.resolve(picked: destination, plan: plan)
        guard let layout = resolved else {
            scope?.release()
            operationError =
                "\(plan.repo.repoID) is not a repository name Minirun can turn into a folder."
            actionNotice = DestinationRefusal.noFolderName.notice.with(details: operationError)
            return false
        }
        if let refusal = layout.state.refusal {
            // Never beside it, never over it. The grant is closed and the sheet
            // says which folder and why.
            scope?.release()
            operationError = refusal
            actionNotice = DestinationRefusal.occupied(detail: refusal).notice
            return false
        }
        if let copy = continuation?.copy, layout.state != .reusable {
            // The copy left since the scan. Completing it would now be the
            // whole earlier release again.
            scope?.release()
            operationError = "\(copy.rootPath) no longer holds the copy to complete"
            actionNotice = DestinationRefusal.startFailed(detail: operationError ?? "").notice
            return false
        }
        if layout.state == .absent {
            do {
                // Created through the parent's live grant, before the grant is
                // handed on, so the manager's own bookmark of the child is
                // minted inside the authority the operator gave.
                try FileManager.default.createDirectory(
                    at: layout.directory, withIntermediateDirectories: true,
                    attributes: [.posixPermissions: NSNumber(value: Int16(0o755))])
            } catch {
                scope?.release()
                operationError =
                    "\(layout.directory.path) could not be created: "
                    + (error as NSError).localizedDescription
                actionNotice = DestinationRefusal.cannotSave(detail: operationError ?? "")
                    .notice
                return false
            }
        }
        let picked = destination.standardizedFileURL
        let destination = layout.directory
        let parentDirectory =
            continuation == nil && destination.standardizedFileURL != picked
            ? layout.parent : nil
        Self.excludeFromBackup(destination)
        destinationPath = destination.path
        volumeName = StorageManager().describe(destination).volumeName
        operationError = nil
        actionNotice = nil

        isAwaitingTransfer = true
        do {
            // Ownership of the live grant transfers to the manager with this
            // call. A paused or restored job re-resolves its persisted per-job
            // bookmark instead of retaining a stale scope in the UI layer.
            let id = try await manager.start(
                plan,
                into: DownloadDestination(
                    directory: destination, scope: scope, parentDirectory: parentDirectory),
                options: options)
            jobID = id
            createdAt = Date()
            updatedAt = createdAt
            onJobRegistered?(id)
            subscribe(to: id, plan: plan)
            onTransferRequested?()
            return true
        } catch let error as DownloadError {
            isAwaitingTransfer = false
            // `DownloadManaging` owns the grant after the call begins, but a
            // fail-closed or test conformer may reject before retaining it.
            // Release is idempotent, so this closes both implementations.
            scope?.release()
            lastError = error
            operationError = error.description
            actionNotice = DestinationRefusal(startError: error).notice
            state = .failed(.invalidArgument(error.description))
            failureReason = TransferFailureReason(error)
            return false
        } catch {
            isAwaitingTransfer = false
            scope?.release()
            operationError = String(describing: error)
            actionNotice = DestinationRefusal.startFailed(detail: operationError ?? "").notice
            state = .failed(.environmentUnavailable("\(error)"))
            failureReason = TransferFailureReason(error: error)
            return false
        }
    }

    /// A copy of a publication is fetched again from the Hub, never restored
    /// from a backup. On an iPhone or iPad a folder in the App's own
    /// container ("On My iPhone, Minirun") is part of the device's iCloud
    /// and computer backups unless it says otherwise, and Qwen4's 34.4 GB
    /// would go into every one of them. The flag on the folder covers what
    /// it holds. A volume that keeps no such flag (an external drive) is
    /// left as it is.
    static func excludeFromBackup(_ folder: URL) {
        #if os(iOS)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var folder = folder
            try? folder.setResourceValues(values)
        #endif
    }

    func pause() async {
        guard let jobID else { return }
        operationError = nil
        actionNotice = nil
        do {
            try await manager.pause(jobID)
        } catch {
            operationError = String(describing: error)
            actionNotice = .actionFailed(details: operationError)
        }
    }

    /// `askedByPerson` is false only for the App's own resume when it is back
    /// on screen, which asks the system for nothing.
    func resume(askedByPerson: Bool = true) async {
        guard let jobID else { return }
        operationError = nil
        actionNotice = nil
        isAwaitingTransfer = true
        do {
            // Restored jobs re-resolve their durable per-job bookmark. No
            // plain path or stale UI scope is offered as a fallback.
            try await manager.resume(jobID, scope: nil)
            if let plan { subscribe(to: jobID, plan: plan) }
            if askedByPerson { onTransferRequested?() }
        } catch let error as DownloadError {
            isAwaitingTransfer = false
            lastError = error
            operationError = error.description
            actionNotice = .actionFailed(details: operationError)
        } catch {
            isAwaitingTransfer = false
            operationError = String(describing: error)
            actionNotice = .actionFailed(details: operationError)
        }
    }

    func cancel() async {
        guard let jobID, let plan else { return }
        operationError = nil
        actionNotice = nil
        do {
            try await manager.cancel(jobID, keepPartialFiles: true)
            // The event stream normally supplies this state. Set it here too
            // because cancellation is already durable when the await returns.
            isAwaitingTransfer = false
            state = .cancelled(
                state.progress
                    ?? ProgressSnapshot.empty(
                        totalBytes: plan.totalBytes, filesTotal: plan.files.count))
            updatedAt = Date()
            keptFiles = nil
            scheduleKeptFilesReconciliation()
        } catch let error as DownloadError {
            lastError = error
            operationError = error.description
            actionNotice = .actionFailed(details: operationError)
        } catch {
            operationError = String(describing: error)
            actionNotice = .actionFailed(details: operationError)
        }
    }

    // MARK: Removing the files

    /// Delete this job's files through the manager and forget the job.
    ///
    /// A running transfer is paused first. The manager refuses removal until
    /// the transfer has actually stopped writing, so the request is repeated
    /// for a bounded time while the pause lands.
    func removeFiles() async -> Bool {
        guard let jobID else { return false }
        isRemovingFiles = true
        defer { isRemovingFiles = false }
        operationError = nil
        if case .active = state {
            do {
                try await manager.pause(jobID)
            } catch {
                operationError = String(describing: error)
                return false
            }
        }
        let deadline = Date().addingTimeInterval(30)
        while true {
            do {
                try await manager.removeFiles(of: jobID)
                break
            } catch DownloadError.jobAlreadyRunning(_) where Date() < deadline {
                try? await Task.sleep(for: .milliseconds(100))
            } catch let error as DownloadError {
                lastError = error
                operationError = error.description
                return false
            } catch {
                operationError = String(describing: error)
                return false
            }
        }
        reset()
        destinationPath = nil
        volumeName = nil
        return true
    }

    // MARK: What is still on the drive

    /// Re-measure the destination for a stopped job.
    ///
    /// Size only, off this actor, and cheap enough to run on every appearance
    /// of the model screen and after every storage scan: two `lstat` calls per
    /// planned file, no digest and no file body. Nothing else in this class may
    /// state what is on disk — the progress snapshot a cancelled job carries is
    /// a memory of the last event, and the drive has been reachable, and
    /// editable, ever since.
    func reconcileKeptFiles() async {
        guard state.hasStopped, let plan, let destinationPath else {
            keptFiles = nil
            return
        }
        let directory = URL(fileURLWithPath: destinationPath, isDirectory: true)
        // Through the job's own persisted grant when there is a job: inside
        // the sandbox the bare path is not readable, the bookmark is.
        let measured: KeptFiles
        if let jobID, let scoped = await manager.keptFiles(ofJob: jobID) {
            measured = scoped
        } else {
            measured = await manager.keptFiles(of: plan, in: directory)
        }
        // The state may have moved on while the directory was being read; a
        // late answer about a job that has resumed is not evidence about it.
        guard state.hasStopped, self.plan == plan, self.destinationPath == destinationPath
        else { return }
        keptFiles = measured
    }

    private func scheduleKeptFilesReconciliation() {
        reconciliationTask?.cancel()
        reconciliationTask = Task { [weak self] in await self?.reconcileKeptFiles() }
    }

    /// The manager currently reports a final file report but no intermediate
    /// count. Show an honest indeterminate state rather than animating invented
    /// geometry or tile totals.
    func verify(depth: VerificationDepth = .digestPayload) {
        guard let jobID, let plan else { return }
        guard verificationTask == nil else { return }
        let snapshot = state.progress ?? ProgressSnapshot.empty(
            totalBytes: plan.totalBytes, filesTotal: plan.files.count)
        let previousState = state
        let token = UUID()
        verificationToken = token
        stateBeforeVerification = previousState
        operationError = nil
        actionNotice = nil
        state = .verifying(.fileDigests, snapshot)

        verificationTask = Task { [weak self] in
            guard let self else { return }
            do {
                try Task.checkCancellation()
                let outcome = try await self.manager.verify(jobID, depth: depth)
                // Once the manager returns a report, that report is newer disk
                // truth than the state captured before verification. A cancel
                // racing with this return must not resurrect an old `.ready`
                // state after the manager has just proved a mismatch.
                guard self.verificationToken == token else { return }
                try self.apply(
                    verification: outcome, plan: plan, job: jobID, expectedDepth: depth)
                self.verificationTask = nil
                self.verificationToken = nil
                self.stateBeforeVerification = nil
                if outcome.isComplete, let destinationPath = self.destinationPath {
                    // A manual re-check produces a report, not a per-file proof:
                    // the manager's own evidence is assembled once, when a job
                    // finishes. So this hands over the folder and nothing else,
                    // and the ledger is left to the artifact verifier.
                    self.onArtifactVerified?(
                        jobID, URL(fileURLWithPath: destinationPath, isDirectory: true), nil)
                }
            } catch is CancellationError {
                guard self.verificationToken == token else { return }
                let restore = self.stateBeforeVerification ?? previousState
                self.verificationTask = nil
                self.verificationToken = nil
                self.stateBeforeVerification = nil
                // Cancellation does not change what was on disk before the
                // pass began. Restore that exact ready/incomplete/paused truth
                // instead of leaving a permanent synthetic "verifying" state.
                if case .verifying = self.state { self.state = restore }
            } catch let error as DownloadError where error == .cancelled {
                guard self.verificationToken == token else { return }
                let restore = self.stateBeforeVerification ?? previousState
                self.verificationTask = nil
                self.verificationToken = nil
                self.stateBeforeVerification = nil
                if case .verifying = self.state { self.state = restore }
            } catch let error as DownloadError {
                guard self.verificationToken == token else { return }
                self.verificationTask = nil
                self.verificationToken = nil
                self.stateBeforeVerification = nil
                self.lastError = error
                self.operationError = error.description
                self.state = .failed(.environmentUnavailable(error.description))
                self.failureReason = TransferFailureReason(error)
            } catch {
                guard self.verificationToken == token else { return }
                self.verificationTask = nil
                self.verificationToken = nil
                self.stateBeforeVerification = nil
                self.operationError = String(describing: error)
                self.state = .failed(.environmentUnavailable("\(error)"))
                self.failureReason = TransferFailureReason(error: error)
            }
        }
    }

    func cancelVerification() {
        verificationTask?.cancel()
    }

    func repair() async {
        guard let jobID, let report, let plan else { return }
        guard !isRepairing else { return }
        isRepairing = true
        defer { isRepairing = false }
        operationError = nil
        actionNotice = nil
        isAwaitingTransfer = true
        do {
            let repaired = try await manager.repair(jobID, from: report)
            self.jobID = repaired
            subscribe(to: repaired, plan: plan)
            onTransferRequested?()
        } catch let error as DownloadError {
            isAwaitingTransfer = false
            lastError = error
            operationError = error.description
            actionNotice = .actionFailed(details: operationError)
        } catch {
            isAwaitingTransfer = false
            operationError = String(describing: error)
            actionNotice = .actionFailed(details: operationError)
        }
    }

    #if DEBUG
        /// Marks the artifact as present and verified without moving bytes, so
        /// the Run screen is reachable only in a Debug review session. No
        /// equivalent fake-ready transition is compiled into Release.
        func markReadyForPreview() {
            guard let plan = self.plan ?? PlanBuilder.plan(for: entry) else {
                state = .failed(
                    .invalidArgument(
                        "No preview download plan exists for an unrecognized artifact layout."))
                return
            }
            self.plan = plan
            measuredBytes = plan.totalBytes
            destinationPath =
                destinationPath ?? "/Volumes/MINIRUN-NVME/\(entry.descriptor.id.rawValue)"
            volumeName = volumeName ?? "MINIRUN-NVME"
            state = .ready(measuredBytes: plan.totalBytes, fileCount: plan.files.count)
        }

        /// Place this controller in one exact state, for a preview or for a
        /// screenshot test, without a manager and without moving a byte.
        ///
        /// The alternative is driving `MockDownloadManager` until it happens to
        /// be 47.6 GB into a 517 GB transfer, which is a race dressed up as a
        /// fixture. Nothing here is compiled into Release, and the states it
        /// can set are exactly the states the real event stream produces.
        /// `job` gives the controller the durable identity the transfer lists
        /// are lists *of*: Downloads and Download details both key on it, and
        /// Forget is offered only for a record that has one.
        func markStateForPreview(
            _ state: DownloadState, plan: DownloadPlan? = nil, destinationPath: String? = nil,
            volumeName: String? = nil, keptFiles: KeptFiles? = nil,
            job: DownloadJobID? = nil, failureReason: TransferFailureReason? = nil
        ) {
            if let plan {
                self.plan = plan
            } else {
                self.plan = self.plan ?? PlanBuilder.plan(for: entry)
            }
            if let destinationPath { self.destinationPath = destinationPath }
            if let volumeName { self.volumeName = volumeName }
            if let keptFiles { self.keptFiles = keptFiles }
            if let job { self.jobID = job }
            self.state = state
            self.failureReason = failureReason
        }
    #endif

    func reset() {
        eventTask?.cancel()
        reconciliationTask?.cancel()
        reconciliationTask = nil
        keptFiles = nil
        verificationTask?.cancel()
        verificationTask = nil
        verificationToken = nil
        stateBeforeVerification = nil
        isAwaitingTransfer = false
        jobID = nil
        plan = nil
        report = nil
        fileActivity = [:]
        measuredBytes = nil
        operationError = nil
        actionNotice = nil
        state = .notStarted
    }

    // MARK: Events

    private func subscribe(to id: DownloadJobID, plan: DownloadPlan) {
        eventTask?.cancel()
        let stream = manager.events(for: id)
        eventTask = Task { [weak self] in
            for await event in stream {
                self?.apply(event, plan: plan)
            }
        }
    }

    private func apply(_ event: DownloadEvent, plan: DownloadPlan) {
        updatedAt = Date()
        // Only an event that sets the job's state answers the request. Download
        // Again restarts with a file starting while the state still reads
        // incomplete, and the download must stay held until it runs or stops.
        if Self.setsState(event) { isAwaitingTransfer = false }
        // Any event invalidates the last look at the drive. A job that stops
        // schedules a new one below; a job that keeps running has no business
        // showing kept-file counts at all.
        keptFiles = nil
        defer { if state.hasStopped { scheduleKeptFilesReconciliation() } }
        switch event {
        case .planned:
            state = .active(
                ProgressSnapshot.empty(
                    totalBytes: plan.totalBytes, filesTotal: plan.files.count))

        case .progress(let progress):
            state = .active(Self.snapshot(from: progress, plan: plan))

        case .paused(let progress):
            state = .paused(Self.snapshot(from: progress, plan: plan))

        case .resumed(let progress):
            state = .active(Self.snapshot(from: progress, plan: plan))

        case .cancelled(let progress):
            state = .cancelled(Self.snapshot(from: progress, plan: plan))

        case .failed(let error, let progress):
            lastError = error
            if case .incomplete = state, let report, report.damage == error,
                report.unreadable.isEmpty
            {
                // The closing check's own ending. Its report names the files to
                // fetch again, and a new start would take them up by their size
                // and fail the same way. With a file it could not read, the
                // drive may be at fault, and nothing is offered for deletion.
                if fetchesDamagedFiles {
                    fetchesDamagedFiles = false
                    isAwaitingTransfer = true
                    Task { await repair() }
                }
                return
            }
            operationError = error.description
            switch error {
            case .transport, .interrupted, .scopeLost, .insufficientFreeSpace:
                state = .interrupted(
                    Self.snapshot(from: progress, plan: plan), reason: reason(for: error))
            case .cancelled:
                state = .cancelled(Self.snapshot(from: progress, plan: plan))
            case .invalidOption, .destinationNotWritable, .destinationIsReadOnlyVolume,
                .persistentFileIDsUnavailable,
                .revisionMoved, .rangeNotSupported, .sizeMismatch, .digestMismatch,
                .digestUnavailable, .unknownJob, .jobNotPaused, .jobAlreadyRunning,
                .statePersistenceFailed, .spaceUnknown:
                state = .failed(.environmentUnavailable(error.description))
                failureReason = TransferFailureReason(error)
            }

        case .finished(let summary):
            // `DownloadManager` has already completed its closing verification
            // before emitting this summary. Applying the included report is
            // idempotent; calling verify again would read the entire artifact a
            // second time and was the source of the old fake two-pass UI.
            guard summary.job == jobID, summary.model == plan.model,
                summary.repo == plan.repo,
                summary.verification.job == summary.job,
                summary.verification.model == summary.model,
                URL(fileURLWithPath: summary.destinationPath, isDirectory: true)
                    .standardizedFileURL.path
                    == URL(fileURLWithPath: destinationPath ?? "", isDirectory: true)
                    .standardizedFileURL.path,
                summary.wastedBytes <= summary.networkBytes,
                summary.wallSeconds.isFinite, summary.wallSeconds >= 0,
                summary.meanBytesPerSecond.isFinite, summary.meanBytesPerSecond >= 0
            else {
                let error = DownloadError.invalidOption(
                    name: "downloadSummary", value: "inconsistent terminal authority",
                    allowed: "the current immutable job, plan and destination")
                operationError = error.description
                state = .failed(.environmentUnavailable(error.description))
                return
            }
            do {
                try apply(
                    verification: summary.verification, plan: plan, job: summary.job,
                    expectedDepth: .digestPayload)
            } catch {
                operationError = String(describing: error)
                state = .failed(.environmentUnavailable(String(describing: error)))
                return
            }
            if summary.verification.isComplete {
                // The proof is refused rather than approximated: a summary that
                // cannot account for every published file with a digest this
                // job read produces nothing, and the copy keeps offering the
                // full pass it would need.
                let proof = try? DownloadVerificationProof(plan: plan, summary: summary)
                onArtifactVerified?(
                    summary.job,
                    URL(fileURLWithPath: summary.destinationPath, isDirectory: true),
                    proof)
            }

        case .verificationStarted(_, let filesTotal, let bytesTotal):
            let snapshot = state.progress ?? ProgressSnapshot.empty(
                totalBytes: plan.totalBytes, filesTotal: plan.files.count)
            state = .verifying(
                .checking(filesChecked: 0, filesTotal: filesTotal, bytesChecked: 0, bytesTotal: bytesTotal),
                snapshot)

        case .verificationProgress(let filesChecked, let filesTotal, let bytesChecked, let bytesTotal):
            // A late count after the pass has ended is not evidence about the
            // job; only a pass still under way takes it.
            guard case .verifying(_, let snapshot) = state else { return }
            state = .verifying(
                .checking(
                    filesChecked: filesChecked, filesTotal: filesTotal,
                    bytesChecked: bytesChecked, bytesTotal: bytesTotal),
                snapshot)

        case .verificationFinished(let outcome):
            guard let jobID else {
                operationError = "verification report arrived before a job was registered"
                state = .failed(
                    .environmentUnavailable(
                        "verification report arrived before a job was registered"))
                return
            }
            do {
                try apply(
                    verification: outcome, plan: plan, job: jobID,
                    expectedDepth: .digestPayload)
            } catch {
                operationError = String(describing: error)
                state = .failed(.environmentUnavailable(String(describing: error)))
            }

        case .fileFailed(let path, let error):
            lastError = error
            operationError = error.description
            fileActivity[path] = .failed

        case .fileStarted(let path, _, _):
            fileActivity[path] = .downloading

        case .fileVerified(let path, _, _):
            fileActivity[path] = .done

        case .preflight:
            break
        }
    }

    /// Whether `apply` moves ``state`` for this event. File-level events and
    /// the preflight do not.
    private static func setsState(_ event: DownloadEvent) -> Bool {
        switch event {
        case .planned, .progress, .paused, .resumed, .cancelled, .failed, .finished,
            .verificationStarted, .verificationProgress, .verificationFinished:
            return true
        case .preflight, .fileStarted, .fileVerified, .fileFailed:
            return false
        }
    }

    private func apply(
        verification outcome: VerificationReport, plan: DownloadPlan,
        job: DownloadJobID, expectedDepth: VerificationDepth
    ) throws {
        try Self.validateVerificationReport(
            outcome, plan: plan, job: job, expectedDepth: expectedDepth)
        report = outcome
        if outcome.isComplete {
            // The flip from declared to measured. Files are now authoritative.
            measuredBytes = plan.totalBytes
            state = .ready(measuredBytes: plan.totalBytes, fileCount: plan.files.count)
        } else {
            let missingBytes = outcome.bytesToRefetch
            state = .incomplete(
                missingFiles: outcome.pathsToRefetch.count, missingBytes: missingBytes)
        }
    }

    private static func validateVerificationReport(
        _ report: VerificationReport, plan: DownloadPlan,
        job: DownloadJobID, expectedDepth: VerificationDepth
    ) throws {
        func refuse(_ field: String, _ reason: String) throws -> Never {
            throw DownloadError.invalidOption(
                name: "verificationReport.\(field)", value: reason,
                allowed: "the immutable download job and plan")
        }
        guard report.job == job else {
            try refuse("job", "another job identity")
        }
        guard report.model == plan.model else {
            try refuse("model", "another model identity")
        }
        guard report.depth == expectedDepth else {
            try refuse("depth", report.depth.rawValue)
        }

        let planByPath = Dictionary(
            plan.files.map { ($0.path, $0) }, uniquingKeysWith: { first, _ in first })
        guard planByPath.count == plan.files.count else {
            try refuse("plan", "duplicate planned paths")
        }
        let allReported = report.ok + report.missing + report.wrongSize.map(\.path)
            + report.wrongDigest.map(\.path) + report.unreadable.keys.sorted()
        var seen = Set<String>()
        for path in allReported {
            guard planByPath[path] != nil else {
                try refuse("path", path)
            }
            guard seen.insert(path).inserted else {
                try refuse("path", "duplicate result for \(path)")
            }
        }
        guard seen == Set(planByPath.keys) else {
            try refuse("coverage", "\(seen.count) of \(planByPath.count) planned files")
        }
        for mismatch in report.wrongSize {
            guard planByPath[mismatch.path]?.sizeBytes == mismatch.expected else {
                try refuse("expectedSize", mismatch.path)
            }
        }
        for mismatch in report.wrongDigest {
            guard let file = planByPath[mismatch.path],
                mismatch.algorithm == file.digest.algorithm,
                mismatch.expected.lowercased() == file.digest.hex
            else {
                try refuse("expectedDigest", mismatch.path)
            }
        }

        var expectedRefetchBytes: UInt64 = 0
        for path in report.pathsToRefetch {
            guard let size = planByPath[path]?.sizeBytes else {
                try refuse("path", path)
            }
            let (next, overflow) = expectedRefetchBytes.addingReportingOverflow(size)
            guard !overflow else { try refuse("bytesToRefetch", "overflow") }
            expectedRefetchBytes = next
        }
        guard report.bytesToRefetch == expectedRefetchBytes else {
            try refuse("bytesToRefetch", "\(report.bytesToRefetch)")
        }
    }

    /// The only product projection of a restored summary. Restoration never
    /// resumes work: active-looking persisted states are presented as paused,
    /// while terminal states remain terminal.
    static func stoppedState(
        from summary: DownloadJobSummary, plan: DownloadPlan
    ) -> DownloadState {
        let progress = snapshot(from: summary.progress, plan: plan)
        switch summary.state {
        case .planned, .running, .paused, .verifying, .finished:
            return .paused(progress)
        case .failed:
            return .failed(
                .environmentUnavailable(
                    "the saved transfer had already failed; continue with the files kept on disk"))
        case .cancelled:
            return .cancelled(progress)
        }
    }

    static func snapshot(from progress: DownloadProgress?, plan: DownloadPlan)
        -> ProgressSnapshot
    {
        guard let progress else {
            return ProgressSnapshot.empty(
                totalBytes: plan.totalBytes, filesTotal: plan.files.count)
        }
        // A resumed job carries its earlier files in as fetched-unverified;
        // they are on the drive and count as done for the position line. The
        // closing verification re-reads them before the job can finish.
        let filesDone = min(
            max(0, progress.filesVerified) + max(0, progress.filesFetchedUnverified),
            plan.files.count)
        let index = min(filesDone, max(0, plan.files.count - 1))
        let bytesPerSecond = progress.smoothedBytesPerSecond.isFinite
            && progress.smoothedBytesPerSecond >= 0
            ? progress.smoothedBytesPerSecond : 0
        let estimatedTimeRemaining = progress.estimatedTimeRemaining.flatMap {
            $0.isFinite && $0 >= 0 ? $0 : nil
        }
        return ProgressSnapshot(
            totalBytes: progress.planTotalBytes,
            verifiedBytes: progress.verifiedBytes,
            fetchedUnverifiedBytes: progress.fetchedUnverifiedBytes,
            inFlightBytes: progress.inFlightBytes,
            filesTotal: plan.files.count,
            filesDone: filesDone,
            currentFilePath: plan.files.isEmpty ? nil : plan.files[index].path,
            currentFileBytes: plan.files.isEmpty ? 0 : plan.files[index].sizeBytes,
            currentFileOffset: progress.inFlightBytes,
            bytesPerSecond: bytesPerSecond,
            estimatedTimeRemaining: estimatedTimeRemaining,
            networkBytes: progress.networkBytes,
            wastedBytes: progress.wastedBytes)
    }

    private func reason(for error: DownloadError) -> InterruptionReason {
        switch error {
        case .scopeLost(let path):
            return .volumeDisappeared(URL(fileURLWithPath: path).lastPathComponent)
        case .insufficientFreeSpace(let need, _, let available, _):
            let deficit = need > UInt64(max(0, available)) ? need - UInt64(max(0, available)) : 0
            return .spaceExhausted(deficit: deficit)
        case .transport:
            return .network
        case .interrupted(_, _, let underlying):
            return .transfer(underlying)
        default:
            return .transfer(error.description)
        }
    }
}

/// Why a place cannot take a download, or why a download could not start
/// there. Each case is one notice; the description that produced it is the
/// detail. The destination sheet shows one under the row it concerns and
/// keeps Download disabled; nothing is written before Download is pressed.
enum DestinationRefusal: Equatable, Sendable {
    /// The model publishes no folder name (no pinned repository).
    case noFolderName
    /// The folder already holds other files under the model's folder name.
    case occupied(detail: String)
    /// Too little space, counting the space the app keeps free.
    case insufficientSpace(neededBytes: UInt64, detail: String)
    case readOnly(detail: String)
    /// The drive lacks persistent file identifiers (such as exFAT or FAT32).
    case requiresAPFS(detail: String)
    /// The folder cannot be written or created.
    case cannotSave(detail: String)
    /// The drive does not report its free space.
    case freeSpaceUnknown(detail: String)
    /// The picked folder could not be used at all.
    case pickFailed(detail: String)
    /// The model left the published list.
    case modelUnavailable
    /// Any other reason the download did not start.
    case startFailed(detail: String)

    /// The refusal a capacity verdict states, or nil when the place fits.
    init?(verdict: SpaceVerdict) {
        switch verdict {
        case .fits:
            return nil
        case .refused(let error):
            self = DestinationRefusal(startError: error)
        case .unknown(let reason):
            self = .freeSpaceUnknown(detail: reason)
        }
    }

    /// The refusal a folder's contents state, or nil when it can be written.
    init?(folder: ArtifactFolderState) {
        guard let refusal = folder.refusal else { return nil }
        self = .occupied(detail: refusal)
    }

    init(startError error: DownloadError) {
        switch error {
        case .insufficientFreeSpace(let need, let headroom, _, _):
            let (total, overflowed) = need.addingReportingOverflow(headroom)
            self = .insufficientSpace(
                neededBytes: overflowed ? .max : total, detail: error.description)
        case .destinationIsReadOnlyVolume:
            self = .readOnly(detail: error.description)
        case .persistentFileIDsUnavailable:
            self = .requiresAPFS(detail: error.description)
        case .destinationNotWritable:
            self = .cannotSave(detail: error.description)
        case .spaceUnknown:
            self = .freeSpaceUnknown(detail: error.description)
        default:
            self = .startFailed(detail: error.description)
        }
    }

    var notice: UserNotice {
        switch self {
        case .noFolderName:
            return .cannotDownloadYet
        case .occupied(let detail):
            return UserNotice(
                "This folder already has other files under the model's name. Choose another.",
                details: detail)
        case .insufficientSpace(let needed, let detail):
            return UserNotice(
                "Not enough space. This download needs \(MRFormat.size(needed)).",
                details: detail)
        case .readOnly(let detail):
            return UserNotice("This drive is read-only.", details: detail)
        case .requiresAPFS(let detail):
            return UserNotice("This drive needs APFS format to store models.", details: detail)
        case .cannotSave(let detail):
            return UserNotice(
                "Minirun can't save to this folder. Choose another.", details: detail)
        case .freeSpaceUnknown(let detail):
            return UserNotice(
                "Minirun can't read the free space here. Choose another folder.",
                details: detail)
        case .pickFailed(let detail):
            return UserNotice("Minirun can't use that folder. Choose another.", details: detail)
        case .modelUnavailable:
            return .modelNoLongerAvailable
        case .startFailed(let detail):
            return UserNotice(
                "The download couldn't start. Try another folder.", details: detail)
        }
    }
}

/// Why a download or an update failed, when the engine knows. The notice
/// says it in the same sentence as the failure ("Download failed because the
/// server refused it."); without one it says only that it failed. The
/// description that produced it stays the notice's detail.
enum TransferFailureReason: Equatable, Sendable {
    /// The server has no such file at the pinned version.
    case fileNotOnServer
    /// The server refused the request.
    case refusedByServer
    /// The server answered with an error of its own.
    case serverUnavailable
    /// The connection ended before the file did.
    case connectionLost
    /// Too little space where the files go; `needed` when the engine said.
    case notEnoughSpace(needed: UInt64?)
    /// The folder the files go into was moved, deleted or disconnected.
    case folderGone

    init?(_ error: DownloadError) {
        switch error {
        case .transport(let status, _, _):
            switch status {
            case 404, 410: self = .fileNotOnServer
            case 400..<500: self = .refusedByServer
            case 500..<600: self = .serverUnavailable
            default: self = .connectionLost
            }
        case .interrupted:
            self = .connectionLost
        case .insufficientFreeSpace(let need, let headroom, let available, _):
            let (total, overflowed) = need.addingReportingOverflow(headroom)
            let free = UInt64(max(0, available))
            self = .notEnoughSpace(needed: overflowed || total <= free ? nil : total - free)
        case .scopeLost:
            self = .folderGone
        case .destinationNotWritable(_, let reason):
            guard Self.saysNoSuchFile(reason) else { return nil }
            self = .folderGone
        case .rangeNotSupported:
            self = .refusedByServer
        default:
            return nil
        }
    }

    /// The reason any error carries, when it is one this type names.
    init?(error: any Error) {
        if let download = error as? DownloadError {
            self.init(download)
            return
        }
        if case .responseRejected(let response, _)? = error as? HTTPTransportError {
            self.init(DownloadError.transport(status: response.statusCode, path: "", attempt: 1))
            return
        }
        let ns = error as NSError
        if ns.domain == NSPOSIXErrorDomain {
            switch Int32(ns.code) {
            case ENOENT, ENOTDIR: self = .folderGone
            case ENOSPC: self = .notEnoughSpace(needed: nil)
            default: return nil
            }
            return
        }
        if ns.domain == NSCocoaErrorDomain,
            ns.code == NSFileNoSuchFileError || ns.code == NSFileReadNoSuchFileError
        {
            self = .folderGone
            return
        }
        if ns.domain == NSCocoaErrorDomain, ns.code == NSFileWriteOutOfSpaceError {
            self = .notEnoughSpace(needed: nil)
            return
        }
        return nil
    }

    /// The end of the sentence after "failed because".
    var clause: String {
        switch self {
        case .fileNotOnServer: return "a file is missing from the server"
        case .refusedByServer: return "the server refused it"
        case .serverUnavailable: return "the server had a problem"
        case .connectionLost: return "the connection was lost"
        case .notEnoughSpace(let needed?): return "it needs \(MRFormat.size(needed)) more space"
        case .notEnoughSpace(nil): return "there isn't enough space"
        case .folderGone: return "its folder was moved or deleted"
        }
    }

    /// "Download failed because …", or "Download failed." without a reason.
    static func sentence(_ subject: String, reason: TransferFailureReason?) -> String {
        guard let reason else { return "\(subject) failed." }
        return "\(subject) failed because \(reason.clause)."
    }

    private static func saysNoSuchFile(_ text: String) -> Bool {
        text.localizedCaseInsensitiveContains("no such file")
    }
}

/// Files of an earlier release already on a drive, and what completes them:
/// the release they came from, never the one listed now, in the folder that
/// holds them.
struct DownloadContinuation: Equatable {
    /// The publication the files answer to.
    let publication: ModelDescriptor
    /// The folder the files are in, whatever its name.
    let folder: URL
    /// The publication's plan, once it is known.
    let plan: DownloadPlan?
    /// The copy to complete or mend, or nil for a stopped download, whose
    /// plan and folder its own record holds.
    let copy: DiscoveredArtifact?

    var repository: HuggingFaceRepoRef? { publication.source.repo }
    var totalBytes: UInt64 { plan?.totalBytes ?? publication.totalBytes }

    /// Whether `directory` is the folder or holds it.
    func isInside(_ directory: URL) -> Bool {
        let own = folder.standardizedFileURL.pathComponents
        let outer = directory.standardizedFileURL.pathComponents
        if own.starts(with: outer) { return true }
        let resolvedOwn = folder.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let resolvedOuter = directory.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        return resolvedOwn.starts(with: resolvedOuter)
    }

    /// The layout of a download confirmed at `directory`: the folder itself
    /// where `directory` reaches it, and otherwise as for any new download.
    func layout(picked directory: URL) -> DownloadDestinationLayout? {
        guard let repository else { return nil }
        let planned = plan?.files.map(\.path)
        guard isInside(directory) else {
            return ArtifactFolderPolicy.resolve(
                picked: directory, repository: repository, model: publication.id,
                plannedPaths: planned)
        }
        let own = folder.standardizedFileURL
        return DownloadDestinationLayout(
            parent: own.deletingLastPathComponent(), directory: own,
            subfolderName: own.lastPathComponent,
            state: ArtifactFolderPolicy.classify(
                own, repository: repository, model: publication.id, plannedPaths: planned))
    }

    func with(plan: DownloadPlan) -> DownloadContinuation {
        DownloadContinuation(
            publication: publication, folder: folder, plan: plan, copy: copy)
    }
}

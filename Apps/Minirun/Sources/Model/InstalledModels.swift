import Foundation
import MinirunKit
import Observation

typealias InstalledArtifactVerificationOperation = @Sendable (
    DiscoveredArtifact, ArtifactVerificationRequest, ArtifactVerificationRoot,
    ArtifactVerificationResumption,
    @escaping @Sendable (ArtifactVerificationProgress) -> Void
) async throws -> VerificationReport

typealias InstalledModelScanOperation = @Sendable (
    any StorageManaging, ModelCatalogSnapshot, any ArtifactVerificationLedger
) async -> DiscoveryReport

typealias InstalledArtifactRemovalOperation = @Sendable (
    ArtifactVerificationRoot
) async throws -> ArtifactRemovalReceipt

typealias InstalledDownloadEvidenceOperation = @Sendable (
    DownloadVerificationProof, ArtifactIndexIdentity, ArtifactVerificationRoot
) async throws -> ArtifactVerificationRecord

enum InstalledArtifactAccessError: Error, Equatable, CustomStringConvertible {
    case notInCurrentScan(path: String)
    case locationUnavailable(path: String)
    case missingStorageAuthority(path: String)
    case outsideRegisteredLocation(artifact: String, location: String)
    case verificationEvidenceUnavailable(path: String)
    case verificationEvidenceNotRecorded(path: String)

    var description: String {
        switch self {
        case .notInCurrentScan(let path):
            return "verification refused because '\(path)' is no longer in the current storage scan"
        case .locationUnavailable(let path):
            return "verification refused because the registered storage location '\(path)' is unavailable"
        case .missingStorageAuthority(let path):
            return "verification refused because no registered storage bookmark owns '\(path)'"
        case .outsideRegisteredLocation(let artifact, let location):
            return
                "verification refused because '\(artifact)' is outside its registered storage location '\(location)'"
        case .verificationEvidenceUnavailable(let path):
            return
                "running '\(path)' was refused because its complete verification evidence no longer matches the opened files"
        case .verificationEvidenceNotRecorded(let path):
            return
                "verification read every requested file, but durable evidence for '\(path)' could not be confirmed"
        }
    }
}

extension InstalledArtifactAccessError {
    /// The notice for a file check this refused or could not record.
    /// `drive` names the drive holding the files, when known.
    func notice(modelName: String, drive: String?) -> UserNotice {
        switch self {
        case .notInCurrentScan, .locationUnavailable:
            return UserNotice(
                "Connect \(drive ?? "the drive") to check these files.", details: description)
        case .verificationEvidenceUnavailable:
            return UserNotice(
                "\(modelName)'s files have changed.", action: .checkFiles,
                details: description)
        case .missingStorageAuthority, .outsideRegisteredLocation,
            .verificationEvidenceNotRecorded:
            return UserNotice(
                "The file check couldn't finish. Try again.", kind: .failure,
                action: .checkFiles, details: description)
        }
    }
}

enum InstalledArtifactRemovalError: Error, Equatable, CustomStringConvertible {
    case verificationInProgress(path: String)
    case removalInProgress(path: String)

    var description: String {
        switch self {
        case .verificationInProgress(let path):
            return "removal refused while '\(path)' is being verified"
        case .removalInProgress(let path):
            return "removal refused because '\(path)' is already being removed"
        }
    }

    var notice: UserNotice {
        switch self {
        case .verificationInProgress:
            return UserNotice("Stop the file check first.", details: description)
        case .removalInProgress:
            return UserNotice("Removing…", kind: .plain, details: description)
        }
    }
}

/// What is actually on the volumes the operator registered.
///
/// The app used to answer "is this model installed?" from a `DownloadState` —
/// which is a record of what *this app* fetched, and therefore says nothing
/// about an artifact copied on by hand, or one on a drive that is currently in a
/// drawer. Both are the normal case here. So the answer comes from a scan, and
/// the download state is left to describe transfers, which is what it is for.
///
/// Two rules this type exists to keep:
///
/// 1. **Scanning never verifies.** ``ArtifactLocator`` reads directory entries;
///    hashing 1.56 TB happens only through ``verify(_:_:)``, which is wired to a
///    button and to nothing else.
/// 2. **A scan never runs on the main actor.** Walking K3NVME is roughly half a
///    second of `stat` calls. Half a second of dropped frames every time a
///    volume mounts is a scan the operator would learn to dread.
@Observable
@MainActor
final class InstalledModels {

    private(set) var report: DiscoveryReport
    private(set) var isScanning = false
    /// Non-nil when remembering or forgetting a location failed. Shown, not
    /// logged.
    private(set) var locationError: String?
    private(set) var scanCount = 0

    /// How the last attempt to add a folder ended.
    ///
    /// This exists because of a specific failure: the owner's app had no
    /// storage location registered at all, so the scanner never ran and every
    /// model read as missing — and nothing on any screen said which of "you
    /// never added one", "you cancelled the picker" or "the bookmark could not
    /// be minted" had happened. Every one of those now has a sentence.
    enum AddOutcome: Equatable {
        case added(path: String)
        case alreadyRegistered(path: String)
        case cancelled
        case failed(String)

        var isFailure: Bool {
            switch self {
            case .added, .alreadyRegistered: return false
            case .cancelled, .failed: return true
            }
        }

        /// The notice after Add Folder, or nil when the row appearing says
        /// it (added) or the person cancelled the picker.
        var notice: UserNotice? {
            switch self {
            case .added, .cancelled:
                return nil
            case .alreadyRegistered:
                return UserNotice("That folder is already added.", kind: .plain)
            case .failed(let reason):
                return UserNotice("Minirun can't use that folder.", details: reason)
            }
        }
    }

    private(set) var lastAddOutcome: AddOutcome?

    /// Whether anything at all has been registered. When this is false the
    /// scanner has never had a folder to walk, and a model list showing
    /// "not installed" is describing the app's ignorance, not the disk.
    var hasLocation: Bool { !locationKeys.isEmpty }

    /// A verification the operator started, and how far it has got.
    private(set) var verificationInFlight: String? {
        didSet {
            let wasActive = oldValue != nil
            let isActive = verificationInFlight != nil
            if wasActive != isActive {
                onVerificationStateChanged?(isActive)
            }
        }
    }
    var onVerificationStateChanged: ((Bool) -> Void)?
    /// Fired when `hasPendingDownloadEvidence` flips so process lifecycle and
    /// background download continuation stay alive until the ledger write ends.
    @ObservationIgnored var onPendingDownloadEvidenceChanged: (@MainActor (Bool) -> Void)?
    /// Fired with the artifact's root path once a transfer's verification proof
    /// has either been durably recorded in the ledger or permanently refused.
    @ObservationIgnored var onDownloadEvidenceSettled: (@MainActor (String) -> Void)?
    private(set) var verificationProgress: ArtifactVerificationProgress?
    /// The last check's result per root path, as the verifier or the error
    /// stated it. A diagnostic: Copy Details and tests read it, and the
    /// person sees ``verificationNotices``.
    private(set) var verificationOutcome: [String: String] = [:]
    /// The notice a model's page shows after its last file check, per root
    /// path. Absent when the check passed: the page's New Chat says that.
    private(set) var verificationNotices: [String: UserNotice] = [:]
    /// A verification the system stopped before it finished.
    ///
    /// This is not a failure and not a cancellation. Every file it had already
    /// digested is in the kit's checkpoint, so the pass resumes rather than
    /// restarts — automatically, when the app is frontmost again, because the
    /// operator asked for this work and never asked for it to stop.
    private(set) var pausedVerification: PausedVerification?
    private(set) var removalInFlight: String?
    private(set) var removalOutcome: [String: String] = [:]
    @ObservationIgnored private var verificationTask: Task<Void, Never>?
    /// Whether the pass that just ended ended well. Read once, after the task
    /// has left the stack, to close the background continuation honestly.
    @ObservationIgnored private var verificationSucceeded = false
    /// Built while the pass's own task is still on the stack, posted after it
    /// has left. Not observable: it is a message, not screen state.
    @ObservationIgnored private var pendingAnnouncement: VerificationAnnouncement?
    /// Product coordination hook, deliberately not observable state. A scan
    /// can prove that a recent cached catalog predates newly published local
    /// files; AppModel owns the network decision that follows.
    @ObservationIgnored var onReportChanged: (@MainActor (DiscoveryReport) -> Void)?
    private var verificationToken: UUID?

    /// An interrupted verification, and why it stopped.
    struct PausedVerification: Equatable {
        let artifact: DiscoveredArtifact
        let request: ArtifactVerificationRequest
        let reason: String

        var rootPath: String { artifact.rootPath }
    }

    private let storage: any StorageManaging
    private var catalog: ModelCatalogSnapshot
    /// What verification fetches published trees through: in the product,
    /// the Hub.
    private let treeTransport: any HTTPTransport
    private let ledger: any ArtifactVerificationLedger
    private let checkpoints: (any ArtifactVerificationCheckpointStore)?
    private let backgroundWork: any VerificationBackgroundWork
    private let announcer: (any VerificationAnnouncing)?
    /// Whether the operator is looking at this app right now. A completion
    /// notification exists for the case where they are not; when they are, the
    /// row changing in front of them has already said it.
    private let applicationIsFrontmost: @MainActor () -> Bool
    private var verificationExpired = false
    private let verificationOperation: InstalledArtifactVerificationOperation?
    private let removalOperation: InstalledArtifactRemovalOperation?
    private let scanOperation: InstalledModelScanOperation?
    private let downloadEvidenceOperation: InstalledDownloadEvidenceOperation?
    /// Proofs handed over by finished transfers, keyed by the standardized
    /// artifact path, waiting for a scan to produce the row they describe.
    /// A proof stays here until the scanner has seen the directory, because the
    /// ledger record is written through that row's registered-location grant.
    private var pendingDownloadEvidence: [String: DownloadVerificationProof] = [:]
    private var isApplyingDownloadEvidence = false
    /// True from `recordDownloadVerification(_:)` until the next
    /// `applyPendingDownloadEvidence()` attempt completes, so background
    /// download continuation stays alive across the post-download scan and
    /// ledger write without hanging open indefinitely if a transient offline
    /// error defers retry to a later foreground refresh.
    private var downloadEvidenceAttemptPending = false
    /// Set when foreground return asked to resume a paused verification while
    /// teardown or a wake scan was still in flight.
    private var wantsResumePausedVerification = false
    private let monitor = VolumeChangeMonitor()
    /// `StorageManaging` owns the bookmark ledger, so Observation cannot see a
    /// bookmark appear or disappear by itself. Reading `locationKeys` also
    /// reads this token; replacing it makes an accepted picker grant visible in
    /// the same UI transaction instead of waiting for the asynchronous scan.
    private var locationObservationToken = UUID()
    /// Any scan request that arrived while a scan was in flight. Catalog,
    /// picker, mount and removal changes all use the same coalescing bit: the
    /// current result may already be stale, so exactly one follow-up pass is
    /// required.
    private var rescanPending = false

    init(
        storage: any StorageManaging,
        catalog: ModelCatalogSnapshot = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .bundled, models: []),
        ledger: any ArtifactVerificationLedger = UserDefaultsVerificationLedger(),
        checkpoints: (any ArtifactVerificationCheckpointStore)? = nil,
        backgroundWork: (any VerificationBackgroundWork)? = nil,
        announcer: (any VerificationAnnouncing)? = nil,
        applicationIsFrontmost: @escaping @MainActor () -> Bool = { true },
        initialReport: DiscoveryReport = .empty,
        verificationOperation: InstalledArtifactVerificationOperation? = nil,
        removalOperation: InstalledArtifactRemovalOperation? = nil,
        scanOperation: InstalledModelScanOperation? = nil,
        downloadEvidenceOperation: InstalledDownloadEvidenceOperation? = nil,
        treeTransport: any HTTPTransport = URLSessionTransport()
    ) {
        self.storage = storage
        self.catalog = catalog
        self.treeTransport = treeTransport
        self.ledger = ledger
        self.checkpoints = checkpoints
        self.backgroundWork = backgroundWork ?? UnsuspendedVerificationWork()
        self.announcer = announcer
        self.applicationIsFrontmost = applicationIsFrontmost
        self.report = initialReport
        self.verificationOperation = verificationOperation
        self.removalOperation = removalOperation
        self.scanOperation = scanOperation
        self.downloadEvidenceOperation = downloadEvidenceOperation
    }

    // MARK: - Locations

    /// The prefix every location this screen manages is filed under.
    ///
    /// The kit's two well-known keys name one slot each — where downloads land,
    /// where the artifact root is. An operator has as many drives as they have
    /// drives, so each gets its own key under this prefix and the ledger is the
    /// list.
    static let locationKeyPrefix = "artifact-location."

    var locationKeys: [StorageKey] {
        _ = locationObservationToken
        return storage.knownLocations()
            .filter { $0.rawValue.hasPrefix(Self.locationKeyPrefix) }
            .sorted { $0.rawValue < $1.rawValue }
    }

    /// Remember a folder the operator picked and scan it straight away.
    ///
    /// The bookmark is minted before the scan, so a location that cannot be
    /// remembered fails here rather than after showing a list of artifacts that
    /// will be unreachable on the next launch.
    func addLocation(_ url: URL) {
        for key in locationKeys where storage.bookmark(key)?.recordedPath == url.path {
            do {
                let replay = try storage.resolve(key)
                defer { replay.release() }
                let retired = retireCoveredChildArtifactRootBookmarks(
                    under: replay.url, excluding: key)
                lastAddOutcome = .alreadyRegistered(path: url.path)
                if retired { refresh() }
                return
            } catch {
                // A dead bookmark must not permanently block a fresh picker
                // grant for the same removable-drive path.
                storage.forget(key)
                locationObservationToken = UUID()
            }
        }
        let key = StorageKey(Self.locationKeyPrefix + UUID().uuidString)
        do {
            // Bookmarked inside an access bracket. On iOS, creating a bookmark
            // for a security-scoped URL outside one fails — the picker hands
            // back a URL whose grant has to be opened before it can be
            // recorded. On macOS the bracket is harmless, and one code path is
            // better than two that differ by a platform check.
            let scope = try storage.scope(for: url)
            defer { scope.release() }
            try storage.remember(url, as: key)
            // Prove the durable capability while the picker grant is still
            // live. A bookmark that serializes but cannot resolve is not a
            // successful add; discovering that only after relaunch produced
            // the old "sandbox refused" surprise.
            let replay = try storage.resolve(key)
            defer { replay.release() }
            retireCoveredChildArtifactRootBookmarks(under: replay.url, excluding: key)
            locationObservationToken = UUID()
            locationError = nil
            lastAddOutcome = .added(path: url.path)
            // Straight away, and not on the next `onAppear`: the folder was
            // just picked, so this is the moment the operator is owed an answer
            // about what is in it.
            refresh()
        } catch {
            storage.forget(key)
            locationObservationToken = UUID()
            locationError = "\(error)"
            lastAddOutcome = .failed("\(error)")
        }
    }

    private static func normalizedPathComponents(of url: URL) -> [String] {
        url.resolvingSymlinksInPath().standardizedFileURL.pathComponents
    }

    /// Retires strictly-nested child artifact-root bookmarks that
    /// `ArtifactLocator.scan(parentURL)` can actually discover under a newly
    /// registered non-artifact parent folder.
    ///
    /// Called while the parent folder's security scope is active so both the
    /// parent and any strictly-nested child directories can be inspected safely.
    @discardableResult
    private func retireCoveredChildArtifactRootBookmarks(
        under parentURL: URL, excluding keepingKey: StorageKey
    ) -> Bool {
        guard !ArtifactFolderPolicy.isArtifactRoot(parentURL),
            !FileManager.default.fileExists(
                atPath: parentURL.appendingPathComponent(ArtifactLocator.indexFilename).path)
        else { return false }
        let parentComponents = Self.normalizedPathComponents(of: parentURL)
        let maximumDepth = ArtifactLocator(catalog: catalog).maximumDepth
        var retiredAny = false
        for existingKey in locationKeys where existingKey != keepingKey {
            guard let bookmark = storage.bookmark(existingKey) else { continue }
            let currentPath = bookmark.lastResolvedPath ?? bookmark.recordedPath
            let childComponents = Self.normalizedPathComponents(
                of: URL(fileURLWithPath: currentPath, isDirectory: true))
            guard childComponents.count > parentComponents.count,
                Array(childComponents.prefix(parentComponents.count)) == parentComponents
            else { continue }
            let relative = Array(childComponents.dropFirst(parentComponents.count))
            guard let scopedChildURL = Self.reachableArtifactRoot(
                atRelativeComponents: relative, under: parentURL, maximumDepth: maximumDepth)
            else { continue }
            if ArtifactFolderPolicy.isArtifactRoot(scopedChildURL) {
                storage.forget(existingKey)
                retiredAny = true
            }
        }
        if retiredAny {
            locationObservationToken = UUID()
        }
        return retiredAny
    }

    /// Walks `relative` beneath `parentURL` using the same visibility, depth,
    /// directory, and leaf-stopping rules as `ArtifactLocator.collectArtifactRoots`,
    /// returning the target directory URL only when a scan of `parentURL` would
    /// actually reach it.
    private static func reachableArtifactRoot(
        atRelativeComponents relative: [String],
        under parentURL: URL,
        maximumDepth: Int
    ) -> URL? {
        guard !relative.isEmpty, relative.count <= maximumDepth else { return nil }
        var current = parentURL
        for (index, component) in relative.enumerated() {
            guard !component.hasPrefix("."),
                !ArtifactLocator.ignoredDirectories.contains(component)
            else { return nil }
            current = current.appendingPathComponent(component, isDirectory: true)
            var metadata = stat()
            guard lstat(current.path, &metadata) == 0,
                (metadata.st_mode & S_IFMT) == S_IFDIR
            else { return nil }
            if index < relative.count - 1 {
                // `ArtifactLocator` stops at depth-1 artifact roots as leaves
                // and will not descend into a child nested beneath one.
                if ArtifactFolderPolicy.isArtifactRoot(current)
                    || FileManager.default.fileExists(
                        atPath: current.appendingPathComponent(ArtifactLocator.indexFilename).path)
                {
                    return nil
                }
            }
        }
        return current
    }

    /// Remember a folder a finished transfer wrote into — but only if nothing
    /// already registered covers it.
    ///
    /// A download lands in `<picked folder>/<repository name>`, and the folder
    /// the operator picked is almost always a location they registered long ago.
    /// Registering the artifact directory as well gives the scanner two roots
    /// over one tree: the model page then lists the same 517 GB copy twice, and
    /// *Verify all files* on that page starts two passes over the same drive.
    ///
    /// So a destination inside a registered location is not a new location. It
    /// is a reason to rescan the one that already covers it, which is what this
    /// does.
    func registerDownloadDestination(_ url: URL) {
        if let covering = coveringLocationPath(of: url) {
            locationError = nil
            lastAddOutcome = .alreadyRegistered(path: covering)
            refresh()
            return
        }
        addLocation(url)
    }

    /// The registered location that is, or contains, this folder.
    ///
    /// Compared as whole path components after standardising, for the reason
    /// ``relativeComponents(of:from:)`` gives: `/Volumes/Model` is a string
    /// prefix of `/Volumes/Models` and is not a parent of it.
    ///
    /// A registered location whose root is itself an artifact root only covers
    /// that exact folder, never a strictly deeper child: ``ArtifactLocator``
    /// stops at depth 0 on an artifact root and would never discover a child
    /// underneath it.
    struct CoveringLocation {
        let key: StorageKey
        let recordedPath: String
        let isMounted: Bool?
    }

    func coveringLocation(of url: URL) -> CoveringLocation? {
        let target = URL(
            fileURLWithPath: Self.canonicalEvidenceKey(for: url.path), isDirectory: true
        ).pathComponents
        let scansByKey = Dictionary(
            report.locations.compactMap { scan in
                scan.storageKey.map { ($0, scan) }
            },
            uniquingKeysWith: { first, _ in first })
        for key in locationKeys {
            guard let recorded = storage.bookmark(key)?.recordedPath else { continue }
            let location = URL(
                fileURLWithPath: Self.canonicalEvidenceKey(for: recorded), isDirectory: true
            ).pathComponents
            guard target.count >= location.count,
                Array(target.prefix(location.count)) == location
            else { continue }
            let scan = scansByKey[key] ?? report.locations.first {
                URL(
                    fileURLWithPath: Self.canonicalEvidenceKey(for: $0.rootPath), isDirectory: true
                ).pathComponents == location
            }
            if target.count > location.count, scan?.isArtifactRoot == true {
                continue
            }
            return CoveringLocation(
                key: key, recordedPath: recorded, isMounted: scan?.isMounted)
        }
        return nil
    }

    func coveringLocationPath(of url: URL) -> String? {
        coveringLocation(of: url)?.recordedPath
    }

    /// The picker was dismissed without a folder. Recorded rather than ignored:
    /// a silent no-op is indistinguishable from a broken button.
    func noteAddCancelled() { lastAddOutcome = .cancelled }

    func noteAddFailed(_ reason: String) {
        locationError = reason
        lastAddOutcome = .failed(reason)
    }

    func clearAddOutcome() { lastAddOutcome = nil }

    func removeLocation(_ key: StorageKey) {
        storage.forget(key)
        locationObservationToken = UUID()
        locationError = nil
        lastAddOutcome = nil
        refresh()
    }

    func recordedPath(of key: StorageKey) -> String? {
        storage.bookmark(key)?.recordedPath
    }

    // MARK: - Scanning

    /// Apply the same snapshot the Models page is rendering, then rescan so an
    /// index is identified against that snapshot and no other. Catalog refresh
    /// is the only caller that changes it after initialisation.
    func updateCatalog(_ snapshot: ModelCatalogSnapshot, refresh shouldRefresh: Bool = true) {
        catalog = snapshot
        guard shouldRefresh else { return }
        refresh()
    }

    /// Rescan every registered location.
    ///
    /// Re-entrant calls coalesce into one follow-up pass. They cannot simply be
    /// dropped: adding/removing a location or receiving a mount event while an
    /// older scan is blocked changes the answer that scan is about to publish.
    func refresh() {
        guard !isScanning else {
            rescanPending = true
            return
        }
        isScanning = true
        let storage = self.storage
        let catalog = self.catalog
        let ledger = self.ledger
        let scanOperation = self.scanOperation
        Task {
            let fresh: DiscoveryReport
            if let scanOperation {
                fresh = await scanOperation(storage, catalog, ledger)
            } else {
                let locator = ArtifactLocator(catalog: catalog, verificationLedger: ledger)
                fresh = await Task.detached(priority: .utility) {
                    locator.scanRegisteredLocations(of: storage)
                }.value
            }
            self.report = fresh
            self.scanCount += 1
            self.isScanning = false
            self.onReportChanged?(fresh)
            if self.rescanPending {
                self.rescanPending = false
                self.refresh()
                return
            }
            if self.wantsResumePausedVerification, self.pausedVerification != nil,
                self.applicationIsFrontmost()
            {
                self.resumePausedVerification()
            }
            await self.applyPendingDownloadEvidence()
        }
    }

    // MARK: - Evidence a finished transfer hands over

    var hasPendingDownloadEvidence: Bool { !pendingDownloadEvidence.isEmpty }

    /// True while a newly handed-off download proof is waiting on its scan or
    /// actively writing to the verification ledger.
    var hasActiveDownloadEvidenceWork: Bool {
        isApplyingDownloadEvidence || (downloadEvidenceAttemptPending && !pendingDownloadEvidence.isEmpty)
    }

    static func canonicalEvidenceKey(for path: String) -> String {
        let resolved = URL(fileURLWithPath: path, isDirectory: true)
            .resolvingSymlinksInPath().standardizedFileURL.path
        // Under the App Sandbox, `resolvingSymlinksInPath()` fails on an
        // unscoped leaf and leaves `/var/...` unresolved while an active
        // security scope resolves it to `/private/var/...`. Normalize Darwin's
        // root symlinks lexically so scoped and unscoped paths agree.
        for prefix in ["/var", "/tmp", "/etc"] {
            if resolved == prefix || resolved.hasPrefix(prefix + "/") {
                return "/private" + resolved
            }
        }
        return resolved
    }

    /// Whether the verification ledger already holds a full positive record
    /// for the artifact at `rootPath`.
    func hasPositiveVerificationRecord(at rootPath: String) -> Bool {
        ledger.carryForwardCandidate(rootPath: rootPath)?.state == .fullyVerified
    }

    /// Take a finished transfer's own per-file digest proof and have the kit
    /// file it as artifact verification evidence (ADR 0019).
    ///
    /// The transfer already read every published file and matched it against the
    /// published digest; before this, that work was thrown away and the copy
    /// appeared as *Not verified*, so the page asked the operator for a third
    /// full read of the drive — half an hour, and 517 GB, to learn what the
    /// transfer had just proved.
    ///
    /// The proof is held until a scan has produced the row it describes, because
    /// the ledger write goes through that row's registered-location grant and
    /// through nothing else.
    func recordDownloadVerification(_ proof: DownloadVerificationProof) {
        let key = Self.canonicalEvidenceKey(for: proof.rootPath)
        let wasActive = hasActiveDownloadEvidenceWork
        pendingDownloadEvidence[key] = proof
        downloadEvidenceAttemptPending = true
        if !wasActive { onPendingDownloadEvidenceChanged?(true) }
        refresh()
    }

    private func applyPendingDownloadEvidence() async {
        guard !pendingDownloadEvidence.isEmpty, !isApplyingDownloadEvidence,
            verificationTask == nil, removalInFlight == nil
        else { return }
        let wasActive = hasActiveDownloadEvidenceWork
        isApplyingDownloadEvidence = true
        if !wasActive { onPendingDownloadEvidenceChanged?(true) }
        defer {
            isApplyingDownloadEvidence = false
            downloadEvidenceAttemptPending = false
            onPendingDownloadEvidenceChanged?(hasActiveDownloadEvidenceWork)
        }
        let operation: InstalledDownloadEvidenceOperation
        if let downloadEvidenceOperation {
            operation = downloadEvidenceOperation
        } else {
            let verifier = ArtifactVerifier(
                tree: HuggingFaceTreeClient(transport: treeTransport),
                catalog: catalog, ledger: ledger, checkpoints: checkpoints)
            operation = { proof, index, authority in
                try await verifier.recordEvidence(
                    fromDownload: proof, index: index, rootedAt: authority)
            }
        }

        var applied = false
        for (key, proof) in pendingDownloadEvidence.sorted(by: { $0.key < $1.key }) {
            guard let row = report.locations.flatMap(\.artifacts).first(where: { candidate in
                Self.canonicalEvidenceKey(for: candidate.rootPath) == key
            }) else {
                // The scan has not reached this directory yet. Keep the proof;
                // the next scan is what decides whether it can ever be spent.
                continue
            }
            do {
                let location = try owningLocation(of: row)
                guard let storageKey = location.storageKey else {
                    throw InstalledArtifactAccessError.missingStorageAuthority(
                        path: location.rootPath)
                }
                let scope = try storage.resolve(storageKey)
                defer { scope.release() }
                let remapped = try Self.remappedArtifactAndAuthority(
                    row, from: location, to: scope.url)
                // The record is filed under the path the held capability
                // actually opened, which is the path a later scan will look it
                // up under.
                let rebased = DownloadVerificationProof(
                    model: proof.model, repository: proof.repository,
                    rootPath: remapped.artifact.rootPath, files: proof.files,
                    checkedAt: proof.checkedAt)
                let record = try await operation(rebased, row.index, remapped.authority)
                guard record.state == .fullyVerified else {
                    throw InstalledArtifactAccessError.verificationEvidenceNotRecorded(
                        path: row.rootPath)
                }
                pendingDownloadEvidence.removeValue(forKey: key)
                report = Self.applyingVerification(
                    record.state, checkedAt: record.checkedAt, to: row, in: report)
                onReportChanged?(report)
                verificationOutcome[row.rootPath] = record.detail
                verificationNotices[row.rootPath] = nil
                onDownloadEvidenceSettled?(row.rootPath)
                applied = true
            } catch {
                let detail = "The transfer's own check could not be recorded: \(error)"
                verificationOutcome[row.rootPath] = detail
                if Self.isPermanentDownloadEvidenceRefusal(error) {
                    pendingDownloadEvidence.removeValue(forKey: key)
                    if case ArtifactVerificationError.persistentFileIDsUnavailable = error {
                        verificationNotices[row.rootPath] = checkFailureNotice(error, artifact: row)
                    } else {
                        verificationNotices[row.rootPath] = UserNotice(
                            "\(row.displayName) needs a file check.", action: .checkFiles,
                            details: detail)
                    }
                    onDownloadEvidenceSettled?(row.rootPath)
                } else {
                    // Transient error (offline, drive momentarily absent,
                    // busy verifier, cancellation): keep the proof queued so
                    // the next refresh or foreground return retries it without
                    // forcing a full re-hash of the downloaded model.
                    verificationNotices[row.rootPath] = UserNotice(
                        "\(row.displayName) needs a file check.", action: .checkFiles,
                        details: detail)
                }
            }
        }
        if applied { refresh() }
    }

    private static func isPermanentDownloadEvidenceRefusal(_ error: Error) -> Bool {
        if error is ArtifactDownloadEvidenceError { return true }
        if let verificationError = error as? ArtifactVerificationError {
            switch verificationError {
            case .persistentFileIDsUnavailable, .noPublishedDigests, .publishedTreeMismatch,
                .emptyPublishedTree, .unidentifiedArtifact, .filesystemChanged,
                .arithmeticOverflow, .budgetTooSmall:
                return true
            case .verificationAlreadyInProgress, .filesystemUnavailable, .cancelled:
                return false
            }
        }
        return false
    }

    /// Start listening for drives arriving and leaving.
    ///
    /// On iOS this observes nothing, by ``VolumeChangeMonitor``'s own admission,
    /// and the app refreshes on foreground instead.
    func startWatchingVolumes() {
        monitor.start { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
    }

    func stopWatchingVolumes() { monitor.stop() }

    // MARK: - The questions the screens ask

    func installations(of model: ModelID) -> [DiscoveredArtifact] {
        report.installations(of: model)
    }

    func isInstalled(_ model: ModelID) -> Bool { report.isInstalled(model) }

    /// Present **and** on a volume that is mounted right now. Deliberately not
    /// the same question as installed: a 1.56 TB artifact on an unplugged drive
    /// is installed and cannot be run.
    func isRunnableHere(_ model: ModelID) -> Bool { report.isRunnableHere(model) }

    var installedCount: Int {
        Set(report.locations.flatMap { $0.artifacts }.compactMap(\.model)).count
    }

    /// The best mounted copy of the model: the one a chat runs when any copy
    /// can run (``runnableArtifact(for:matching:)`` ranks the same way), and
    /// otherwise the one nearest to it.
    func preferredArtifact(for model: ModelID) -> DiscoveredArtifact? {
        report.mountedInstallations(of: model)
            .max { rank($0, model: model) < rank($1, model: model) }
    }

    /// The copy the model's row and page speak about: the best mounted one, or
    /// the best one anywhere when no drive that holds one is plugged in.
    func describedCopy(of model: ModelID) -> DiscoveredArtifact? {
        preferredArtifact(for: model)
            ?? installations(of: model)
            .max { rank($0, model: model) < rank($1, model: model) }
    }

    /// The copy Check Files reads: a complete, unchecked copy of a later
    /// release than the one that chats, so a new release put beside a checked
    /// one can take over, and otherwise the preferred copy.
    func copyToCheck(for model: ModelID) -> DiscoveredArtifact? {
        guard let preferred = preferredArtifact(for: model) else { return nil }
        return report.mountedInstallations(of: model)
            .filter {
                $0.isComplete != false && $0.verification != .fullyVerified
                    && releaseRank($0, model: model) > releaseRank(preferred, model: model)
            }
            .max { rank($0, model: model) < rank($1, model: model) } ?? preferred
    }

    /// The one order of a model's copies: complete before incomplete, fully
    /// checked before not, a later release before an earlier one, then larger.
    /// The release comes before the size because the original V4.1 container is
    /// almost two megabytes larger than 1017's and 1214's.
    private func rank(_ artifact: DiscoveredArtifact, model: ModelID) -> (Int, Int, Int, UInt64) {
        (
            artifact.isComplete == false ? 0 : 1,
            artifact.verification == .fullyVerified ? 1 : 0,
            releaseRank(artifact, model: model), artifact.bytesOnDisk
        )
    }

    /// How late the release is that this copy holds: the listed publication
    /// above every retained one, and retained releases with a repository of
    /// their own in the order they were retired (``RetainedPublications/all``).
    /// Earlier commits of the listed repository share the lowest rank.
    private func releaseRank(_ artifact: DiscoveredArtifact, model: ModelID) -> Int {
        guard let retained = catalog.retainedPublication(for: model, index: artifact.index)
        else { return .max }
        guard !retained.isEarlierCommitOfListing,
            let retired = catalog.retained.firstIndex(of: retained)
        else { return 0 }
        return retired + 1
    }

    /// The Hugging Face repository this copy came from: the listed
    /// publication's, or the retained one's whose release the copy holds, at
    /// the commit its record names. The model page links and names this one,
    /// so a 1017 copy of V4.1 is not shown as the 1214 repository.
    func repository(of artifact: DiscoveredArtifact) -> HuggingFaceRepoRef? {
        publication(of: artifact)?.source.repo
    }

    /// The publication this copy answers to, the listed one or a retained one.
    func publication(of artifact: DiscoveredArtifact) -> ModelDescriptor? {
        guard let model = artifact.model else { return nil }
        return catalog.publication(
            for: model, index: artifact.index, ledger: ledger, rootPath: artifact.rootPath)
    }

    /// Says on the copy why Download Again did not start, and offers it again.
    func downloadAgainFailed(_ artifact: DiscoveredArtifact, notice: UserNotice) {
        var notice = notice
        notice.action = .downloadAgain
        verificationNotices[artifact.rootPath] = notice
    }

    /// Clears a copy's check notice once a Download Again transfer starts.
    func clearVerificationNotice(for artifact: DiscoveredArtifact) {
        verificationNotices[artifact.rootPath] = nil
    }

    /// The earlier release this copy holds, at the commit its record names, or
    /// nil for a copy of the listed repository at whatever commit.
    func earlierRelease(of artifact: DiscoveredArtifact) -> ModelDescriptor? {
        guard let model = artifact.model,
            let retained = catalog.retainedPublication(for: model, index: artifact.index),
            !retained.isEarlierCommitOfListing
        else { return nil }
        return retained.descriptor(
            recordedBy: ledger.carryForwardCandidate(rootPath: artifact.rootPath))
    }

    /// The mounted artifact a run may actually open. A directory the scan
    /// already knows is short cannot become a request merely because a mock
    /// download controller once reached `ready`.
    func runnableArtifact(
        for model: ModelID,
        matching predicate: (DiscoveredArtifact) -> Bool = { _ in true }
    ) -> DiscoveredArtifact? {
        report.mountedInstallations(of: model)
            .filter { $0.isComplete != false && $0.verification == .fullyVerified }
            .filter(predicate)
            .max { rank($0, model: model) < rank($1, model: model) }
    }

    /// Build a run reference only when the consumer receives the same rooted
    /// filesystem objects the full verification pass authorized.
    func runnableArtifactReference(
        for model: ModelID,
        matching predicate: (DiscoveredArtifact) -> Bool = { _ in true }
    ) throws -> ArtifactReference? {
        guard let artifact = runnableArtifact(for: model, matching: predicate) else { return nil }
        let location = try owningLocation(of: artifact)
        guard location.storageKey != nil else {
            // DEBUG preview fixtures have no durable storage authority and the
            // preview runner reads no model bytes.
            return ArtifactReference(root: artifact.url)
        }
        guard let key = location.storageKey else {
            throw InstalledArtifactAccessError.missingStorageAuthority(path: location.rootPath)
        }
        let scope = try storage.resolve(key)
        do {
            let remapped = try Self.remappedArtifactAndAuthority(
                artifact, from: location, to: scope.url)
            // The publication this copy answers to: the listed one, or a
            // retained one whose release the copy's index states (a 1017 copy
            // of V4.1 after the listing moved to 1214). The same question the
            // scan and the verifier asked, so the evidence a run is built from
            // is the evidence the row showed.
            guard
                let descriptor = catalog.publication(
                    for: model, index: remapped.artifact.index, ledger: ledger,
                    rootPath: remapped.artifact.rootPath),
                let repository = descriptor.source.repo,
                let record = ledger.record(
                    matching: ArtifactVerificationLookup(
                        rootPath: remapped.artifact.rootPath,
                        model: model,
                        repository: repository,
                        index: remapped.artifact.index)),
                record.state == .fullyVerified,
                let evidence = record.evidence
            else {
                throw InstalledArtifactAccessError.verificationEvidenceUnavailable(
                    path: artifact.rootPath)
            }
            let runtimeAuthority = try ArtifactRuntimeAuthority(
                root: remapped.authority, evidence: evidence)
            return ArtifactReference(
                root: remapped.artifact.url, scope: scope,
                runtimeAuthority: runtimeAuthority)
        } catch {
            scope.release()
            throw error
        }
    }

    /// Locate the exact scan row that vended this value. An artifact URL on its
    /// own is not storage authority: callers may only replay a path which the
    /// current report still attributes to one registered location.
    /// Run `body` on a scanned artifact's directory, opened through its
    /// registered location's grant for exactly as long as `body` runs. For
    /// reading what a scan identified; nothing is written.
    func withGrantedRoot<T>(
        of artifact: DiscoveredArtifact, _ body: (URL) async throws -> T
    ) async throws -> T {
        let location = try owningLocation(of: artifact)
        guard let storageKey = location.storageKey else {
            throw InstalledArtifactAccessError.missingStorageAuthority(path: location.rootPath)
        }
        let scope = try storage.resolve(storageKey)
        defer { scope.release() }
        let remapped = try Self.remappedArtifactAndAuthority(
            artifact, from: location, to: scope.url)
        return try await body(remapped.artifact.url)
    }

    private func owningLocation(of artifact: DiscoveredArtifact) throws -> LocationScan {
        let artifactLocation = URL(fileURLWithPath: artifact.locationPath, isDirectory: true)
            .standardizedFileURL.path
        guard
            let location = report.locations.first(where: { scan in
                URL(fileURLWithPath: scan.rootPath, isDirectory: true)
                    .standardizedFileURL.path == artifactLocation
                    && scan.artifacts.contains(where: { candidate in
                        candidate == artifact
                    })
            })
        else {
            throw InstalledArtifactAccessError.notInCurrentScan(path: artifact.rootPath)
        }
        guard location.isMounted else {
            throw InstalledArtifactAccessError.locationUnavailable(path: location.rootPath)
        }
        return location
    }

    /// Replay only the path-component suffix below the scanned location onto a
    /// freshly resolved bookmark URL. String-prefix containment is not enough:
    /// `/Volumes/Model` is a prefix of `/Volumes/Models`, and a stale value may
    /// contain `..`. Standardising and comparing complete components makes
    /// both cases refusals rather than alternate verification targets.
    private static func relativeComponents(
        of artifact: DiscoveredArtifact, from location: LocationScan
    ) throws -> [String] {
        let scannedLocation = URL(
            fileURLWithPath: location.rootPath, isDirectory: true
        ).standardizedFileURL
        let scannedArtifact = URL(
            fileURLWithPath: artifact.rootPath, isDirectory: true
        ).standardizedFileURL
        let locationComponents = scannedLocation.pathComponents
        let artifactComponents = scannedArtifact.pathComponents
        guard artifactComponents.count >= locationComponents.count,
            Array(artifactComponents.prefix(locationComponents.count)) == locationComponents
        else {
            throw InstalledArtifactAccessError.outsideRegisteredLocation(
                artifact: artifact.rootPath, location: location.rootPath)
        }

        let relativeComponents = Array(artifactComponents.dropFirst(locationComponents.count))
        guard relativeComponents.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else {
            throw InstalledArtifactAccessError.outsideRegisteredLocation(
                artifact: artifact.rootPath, location: location.rootPath)
        }
        return relativeComponents
    }

    private static func remappedArtifactAndAuthority(
        _ artifact: DiscoveredArtifact, from location: LocationScan, to resolvedLocation: URL
    ) throws -> (artifact: DiscoveredArtifact, authority: ArtifactVerificationRoot) {
        let relativeComponents = try relativeComponents(of: artifact, from: location)
        let locationURL = resolvedLocation.standardizedFileURL
        let authority: ArtifactVerificationRoot
        do {
            authority = try ArtifactVerificationRoot.open(
                relativeComponents: relativeComponents, beneath: locationURL)
        } catch {
            throw InstalledArtifactAccessError.outsideRegisteredLocation(
                artifact: artifact.rootPath, location: location.rootPath)
        }
        let remapped = DiscoveredArtifact(
            rootPath: authority.rootURL.path,
            locationPath: locationURL.path,
            index: artifact.index,
            model: artifact.model,
            displayName: artifact.displayName,
            bytesOnDisk: artifact.bytesOnDisk,
            fileCount: artifact.fileCount,
            expectedFileCount: artifact.expectedFileCount,
            expectedBytes: artifact.expectedBytes,
            verification: artifact.verification,
            verifiedAt: artifact.verifiedAt,
            scannedAt: artifact.scannedAt,
            metadataOverflowed: artifact.metadataOverflowed)
        return (remapped, authority)
    }

    // MARK: - Verification, only ever by request

    /// The current scan's non-I/O answer about whether this exact row carries
    /// enough storage authority to offer a destructive action. The operation
    /// still resolves and revalidates the bookmark after confirmation.
    func removalAccessRefusal(for artifact: DiscoveredArtifact) -> String? {
        do {
            let location = try owningLocation(of: artifact)
            guard location.storageKey != nil else {
                throw InstalledArtifactAccessError.missingStorageAuthority(
                    path: location.rootPath)
            }
            return nil
        } catch {
            return String(describing: error)
        }
    }

    /// Permanently remove the exact scanned artifact through its freshly
    /// resolved registered-location capability.
    ///
    /// The package operation performs the destructive traversal off the main
    /// actor and is itself descriptor-bound. This layer owns the security scope
    /// for the entire operation and clears positive verification evidence only
    /// after the filesystem reports success.
    func remove(_ artifact: DiscoveredArtifact) async throws -> ArtifactRemovalReceipt {
        guard verificationTask == nil else {
            throw InstalledArtifactRemovalError.verificationInProgress(
                path: verificationInFlight ?? artifact.rootPath)
        }
        guard removalInFlight == nil else {
            throw InstalledArtifactRemovalError.removalInProgress(
                path: removalInFlight ?? artifact.rootPath)
        }

        removalInFlight = artifact.rootPath
        removalOutcome[artifact.rootPath] = nil
        defer {
            removalInFlight = nil
            if !pendingDownloadEvidence.isEmpty {
                Task { @MainActor [weak self] in
                    await self?.applyPendingDownloadEvidence()
                }
            }
        }

        do {
            let location = try owningLocation(of: artifact)
            guard let key = location.storageKey else {
                throw InstalledArtifactAccessError.missingStorageAuthority(
                    path: location.rootPath)
            }
            let scope = try storage.resolve(key)
            defer { scope.release() }
            let remappedRootURL: URL
            let isDirectlyRegisteredArtifactRoot: Bool
            let receipt: ArtifactRemovalReceipt
            do {
                let remapped = try Self.remappedArtifactAndAuthority(
                    artifact, from: location, to: scope.url)
                remappedRootURL = remapped.artifact.url
                isDirectlyRegisteredArtifactRoot =
                    location.isArtifactRoot && remapped.authority.isRegisteredRoot
                let operation: InstalledArtifactRemovalOperation = removalOperation ?? { authority in
                    try await Task.detached(priority: .utility) {
                        if isDirectlyRegisteredArtifactRoot {
                            return try authority.removeRegisteredArtifactRootContents()
                        }
                        return try authority.removeRecursively()
                    }.value
                }
                receipt = try await operation(remapped.authority)
            }
            if isDirectlyRegisteredArtifactRoot {
                // Best-effort cleanup of the now-empty root directory itself;
                // `rmdir` only succeeds if completely empty and is ignored if
                // the sandbox denies writing to the parent directory.
                _ = remappedRootURL.withUnsafeFileSystemRepresentation { path in
                    path.map { rmdir($0) }
                }
                storage.forget(key)
                locationObservationToken = UUID()
            }
            forgetBookmarksWithinDeletedArtifact(
                remappedRootURL: remappedRootURL,
                scannedRootPath: artifact.rootPath,
                excluding: isDirectlyRegisteredArtifactRoot ? nil : key)
            ledger.forget(rootPath: remappedRootURL.path)
            checkpoints?.discard(rootPath: remappedRootURL.path, kind: nil)
            if remappedRootURL.path != artifact.rootPath {
                ledger.forget(rootPath: artifact.rootPath)
                checkpoints?.discard(rootPath: artifact.rootPath, kind: nil)
            }
            if pausedVerification?.rootPath == artifact.rootPath {
                pausedVerification = nil
                wantsResumePausedVerification = false
            }
            removalOutcome[artifact.rootPath] =
                "Removed \(MRFormat.measuredBytes(receipt.removedRegularFileBytes)) from this device."
            removalInFlight = nil
            refresh()
            return receipt
        } catch {
            removalOutcome[artifact.rootPath] = String(describing: error)
            throw error
        }
    }

    /// Forgets any remaining registered location bookmarks pointing at or
    /// nested inside a just-deleted artifact root so Storage never retains an
    /// orphaned unopenable bookmark after removal through a covering parent.
    private func forgetBookmarksWithinDeletedArtifact(
        remappedRootURL: URL, scannedRootPath: String, excluding owningKey: StorageKey?
    ) {
        var targetComponentSets: [[String]] = [Self.normalizedPathComponents(of: remappedRootURL)]
        let scannedComponents = Self.normalizedPathComponents(
            of: URL(fileURLWithPath: scannedRootPath, isDirectory: true))
        if scannedComponents != targetComponentSets[0] {
            targetComponentSets.append(scannedComponents)
        }
        var forgotAny = false
        for candidateKey in locationKeys where candidateKey != owningKey {
            guard let bookmark = storage.bookmark(candidateKey) else { continue }
            let currentPath = bookmark.lastResolvedPath ?? bookmark.recordedPath
            let candidateComponents = Self.normalizedPathComponents(
                of: URL(fileURLWithPath: currentPath, isDirectory: true))
            let matchesDeleted = targetComponentSets.contains { target in
                candidateComponents.count >= target.count
                    && Array(candidateComponents.prefix(target.count)) == target
            }
            if matchesDeleted {
                storage.forget(candidateKey)
                forgotAny = true
            }
        }
        if forgotAny {
            locationObservationToken = UUID()
        }
    }

    /// Digest an artifact against the digests its repository publishes.
    ///
    /// Called from a button and from nothing else. A full pass on K3 reads
    /// 1.56 TB, so the spot check is the default the UI offers and the full pass
    /// says its own size out loud before it starts.
    func verify(
        _ artifact: DiscoveredArtifact, _ request: ArtifactVerificationRequest,
        resumption: ArtifactVerificationResumption = .resumeIfPossible
    ) async {
        guard verificationTask == nil, removalInFlight == nil else { return }
        let token = UUID()
        verificationToken = token
        verificationInFlight = artifact.rootPath
        verificationProgress = nil
        verificationExpired = false
        verificationNotices[artifact.rootPath] = nil
        if pausedVerification?.rootPath == artifact.rootPath {
            pausedVerification = nil
            wantsResumePausedVerification = false
        }
        // Asked here and nowhere else. A permission prompt at launch is a
        // question about something the operator has not done yet; this is the
        // moment they start work long enough to walk away from.
        announcer?.prepare()
        // The system panel names the model and the size, because that panel may
        // be the only place this work is visible for the next half hour.
        backgroundWork.begin(
            title: "Checking \(artifact.displayName)",
            subtitle: Self.backgroundSubtitle(for: request, artifact: artifact),
            totalBytes: artifact.bytesOnDisk
        ) { [weak self] in
            self?.expireVerification()
        }
        if let refusalNotice = backgroundWork.refusalNotice {
            verificationNotices[artifact.rootPath] = refusalNotice
        }
        let operation: InstalledArtifactVerificationOperation
        if let verificationOperation {
            operation = verificationOperation
        } else {
            let verifier = ArtifactVerifier(
                tree: HuggingFaceTreeClient(transport: treeTransport),
                catalog: catalog, ledger: ledger, checkpoints: checkpoints)
            operation = { artifact, request, authority, resumption, progress in
                try await verifier.verify(
                    artifact, request, rootedAt: authority, resumption: resumption,
                    onProgress: progress)
            }
        }

        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                // The scan may have refreshed since this pass was requested —
                // it always has, when a paused pass resumes on foreground.
                // Re-read the row the current report holds for this exact
                // location and root before asking which location owns it.
                let target = self.currentRow(matching: artifact) ?? artifact
                let location = try self.owningLocation(of: target)
                guard let key = location.storageKey else {
                    throw InstalledArtifactAccessError.missingStorageAuthority(
                        path: location.rootPath)
                }
                let scope = try self.storage.resolve(key)
                let remapped: (
                    artifact: DiscoveredArtifact, authority: ArtifactVerificationRoot
                )
                do {
                    remapped = try Self.remappedArtifactAndAuthority(
                        target, from: location, to: scope.url)
                } catch {
                    scope.release()
                    throw error
                }
                defer { scope.release() }

                let verificationReport = try await operation(
                    remapped.artifact, request, remapped.authority, resumption
                ) { [weak self] progress in
                    Task { @MainActor in
                        guard let self, self.verificationToken == token else { return }
                        self.verificationProgress = progress
                        // The system's own progress UI is driven from exactly
                        // the same samples as the row on screen.
                        self.backgroundWork.update(
                            subtitle: MRFormat.percent(progress.fraction, digits: 0)
                                + " of \(MRFormat.measuredBytes(progress.bytesToCheck))",
                            completedBytes: progress.bytesChecked,
                            totalBytes: progress.bytesToCheck)
                    }
                }
                guard self.verificationToken == token else { return }

                let resultingState: ArtifactVerification
                if verificationReport.isComplete {
                    switch request {
                    case .spotCheck: resultingState = .spotChecked
                    case .full: resultingState = .fullyVerified
                    }
                } else {
                    resultingState = .unverified
                }

                var checkedAt = verificationReport.checkedAt
                // The production verifier owns the durable ledger write. Do
                // not report success merely because it returned a complete
                // digest report: prove the exact record can already be read
                // back while the security scope and rooted fd are still live.
                //
                // Only for a complete report. A failed pass deliberately does
                // not overwrite a positive record about another published
                // revision (ADR 0014), so there may be nothing new to read
                // back — and there is no success being claimed to prove.
                if self.verificationOperation == nil, verificationReport.isComplete {
                    guard let model = remapped.artifact.model,
                        let repository = self.catalog.publication(
                            for: model, index: remapped.artifact.index, ledger: self.ledger,
                            rootPath: remapped.artifact.rootPath)?.source.repo,
                        let record = self.ledger.record(
                            matching: ArtifactVerificationLookup(
                                rootPath: remapped.artifact.rootPath,
                                model: model,
                                repository: repository,
                                index: remapped.artifact.index)),
                        record.state == resultingState
                    else {
                        throw InstalledArtifactAccessError.verificationEvidenceNotRecorded(
                            path: remapped.artifact.rootPath)
                    }
                    checkedAt = record.checkedAt
                }

                self.report = Self.applyingVerification(
                    resultingState, checkedAt: checkedAt,
                    to: target, in: self.report)
                self.onReportChanged?(self.report)
                let sentence = ArtifactVerifier.sentence(
                    verificationReport, request: request,
                    selected: verificationReport.ok.count
                        + verificationReport.missing.count)
                self.verificationOutcome[artifact.rootPath] = sentence
                if verificationReport.isComplete {
                    self.verificationNotices[artifact.rootPath] = nil
                    self.verificationSucceeded = true
                    self.pendingAnnouncement = VerificationAnnouncement(
                        rootPath: artifact.rootPath,
                        title: "\(target.displayName) is ready",
                        body: Self.verifiedSummary(
                            artifact: target, progress: self.verificationProgress),
                        isFailure: false)
                } else {
                    let result = Self.incompleteCheckPresentation(
                        verificationReport, modelName: target.displayName, sentence: sentence)
                    self.verificationNotices[artifact.rootPath] = result.notice
                    self.verificationSucceeded = false
                    self.pendingAnnouncement = VerificationAnnouncement(
                        rootPath: artifact.rootPath,
                        title: result.announcementTitle,
                        body: result.announcementBody,
                        isFailure: true)
                }
            } catch is CancellationError {
                guard self.verificationToken == token else { return }
                self.finishInterrupted(artifact, request)
            } catch ArtifactVerificationError.cancelled {
                guard self.verificationToken == token else { return }
                self.finishInterrupted(artifact, request)
            } catch {
                guard self.verificationToken == token else { return }
                // A refusal names its own reason — that is what these error
                // descriptions are for — so the notification carries it rather
                // than the word "failed".
                self.verificationOutcome[artifact.rootPath] = "\(error)"
                let notice = self.checkFailureNotice(error, artifact: artifact)
                self.verificationNotices[artifact.rootPath] = notice
                self.pendingAnnouncement = VerificationAnnouncement(
                    rootPath: artifact.rootPath,
                    title: "\(artifact.displayName)'s file check didn't finish",
                    body: notice.text, isFailure: true)
            }
        }
        verificationTask = task
        await task.value
        guard verificationToken == token else { return }
        verificationTask = nil
        verificationToken = nil
        verificationInFlight = nil
        verificationProgress = nil
        backgroundWork.end(success: verificationSucceeded)
        verificationSucceeded = false
        let announcement = pendingAnnouncement
        pendingAnnouncement = nil
        // Only when the operator is elsewhere. A banner over the screen that
        // already shows the answer is noise, and a paused pass says nothing at
        // all: it has not ended, and it will resume by itself.
        if let announcement, !applicationIsFrontmost() {
            announcer?.announce(announcement)
        }
        if wantsResumePausedVerification, pausedVerification != nil, applicationIsFrontmost() {
            resumePausedVerification()
        } else if !pendingDownloadEvidence.isEmpty {
            await applyPendingDownloadEvidence()
        }
        refresh()
    }

    /// The pass stopped before it finished. Whether the operator cancelled it
    /// or the system took its background time back decides whether this is an
    /// ending or a pause — and a pause keeps its checkpoint, so resuming reads
    /// only what is left.
    private func finishInterrupted(
        _ artifact: DiscoveredArtifact, _ request: ArtifactVerificationRequest
    ) {
        guard verificationExpired else {
            verificationOutcome[artifact.rootPath] = "Stopped"
            verificationNotices[artifact.rootPath] = UserNotice("Stopped", kind: .plain)
            return
        }
        verificationExpired = false
        // One sentence, shown on the row and held with the paused pass, because
        // two spellings of one state is one spelling too many.
        let reason = "Open Minirun to continue."
        pausedVerification = PausedVerification(
            artifact: artifact, request: request, reason: reason)
        verificationOutcome[artifact.rootPath] = reason
        verificationNotices[artifact.rootPath] = UserNotice(reason, kind: .plain)
    }

    /// The system is taking its background time back. Stop on the next chunk
    /// boundary; every file already digested stays in the kit's checkpoint.
    private func expireVerification() {
        guard verificationTask != nil else { return }
        wantsResumePausedVerification = false
        verificationExpired = true
        verificationTask?.cancel()
    }

    /// The app is no longer frontmost.
    ///
    /// A verification the system agreed to continue is left running — that is
    /// the whole point of the continued-processing task. Without that
    /// agreement the app is about to be suspended anyway, so the pass is
    /// stopped deliberately, on a file boundary, with its checkpoint intact,
    /// rather than frozen mid-read with a progress bar that never moves again.
    func applicationWillLeaveForeground() {
        wantsResumePausedVerification = false
        guard verificationTask != nil else { return }
        guard !backgroundWork.isRunning else { return }
        expireVerification()
    }

    /// The app is frontmost again. Resume what the system paused.
    ///
    /// Automatic, and deliberately not a prompt: the operator explicitly
    /// started a pass that reads a terabyte, and nothing about walking away
    /// from the phone withdraws that. The resumed pass re-reads only what the
    /// checkpoint does not already cover.
    func resumePausedVerification() {
        if verificationTask != nil {
            wantsResumePausedVerification = true
            return
        }
        guard let paused = pausedVerification else {
            wantsResumePausedVerification = false
            return
        }
        guard removalInFlight == nil, currentRow(matching: paused.artifact) != nil else {
            wantsResumePausedVerification = true
            return
        }
        wantsResumePausedVerification = false
        pausedVerification = nil
        Task { await self.verify(paused.artifact, paused.request) }
    }

    /// The row the current scan holds for this artifact, which is the value
    /// `owningLocation` will accept.
    ///
    /// A held artifact value goes stale for a reason that has nothing to do
    /// with the disk: a rescan gives the same directory a new `scannedAt`, and
    /// therefore a new value identity, while every fact about it is unchanged.
    /// Returning to the foreground rescans and resumes in the same breath, so
    /// without this the resumed pass raced the scan it triggered and lost.
    /// Identity here is the registered location plus the root path; the
    /// bookmark walk and the verifier's own dev/inode evidence remain what
    /// decides whether those bytes may be trusted.
    private func currentRow(matching artifact: DiscoveredArtifact) -> DiscoveredArtifact? {
        report.locations
            .filter(\.isMounted)
            .flatMap(\.artifacts)
            .first {
                $0.rootPath == artifact.rootPath
                    && $0.locationPath == artifact.locationPath
            }
    }

    private static func backgroundSubtitle(
        for request: ArtifactVerificationRequest, artifact: DiscoveredArtifact
    ) -> String {
        switch request {
        case .full:
            return "Checking \(MRFormat.size(artifact.bytesOnDisk))"
        case .spotCheck:
            return ""
        }
    }

    /// The model's size, "1.56 TB": the notification under "{model} is ready".
    private static func verifiedSummary(
        artifact: DiscoveredArtifact, progress: ArtifactVerificationProgress?
    ) -> String {
        // The scan's size of the model, never the pass's: a pass that carried
        // evidence forward read a few files, not the whole model.
        MRFormat.size(artifact.bytesOnDisk)
    }

    /// Notice and background notification for a check that finished with
    /// missing, damaged, or unreadable files. Symlinks, hard links, and other
    /// unreadable files are never reported as a failed download with
    /// `Download Again`.
    private static func incompleteCheckPresentation(
        _ report: VerificationReport, modelName: String, sentence: String
    ) -> (notice: UserNotice, announcementTitle: String, announcementBody: String) {
        if !report.unreadable.isEmpty {
            let unreadableDetails = report.unreadable
                .sorted { $0.key < $1.key }
                .map { "\($0.key): \($0.value)" }
                .joined(separator: "\n")
            let details = sentence + "\n" + unreadableDetails
            let notice: UserNotice
            if isLinkUnreadable(report.unreadable) {
                notice = UserNotice(
                    "This folder uses links instead of regular files. Copy the model as regular files.",
                    kind: .failure, action: nil, details: details)
            } else {
                let count = report.unreadable.count
                notice = UserNotice(
                    count == 1
                        ? "1 file couldn't be read."
                        : "\(MRFormat.grouped(count)) files couldn't be read.",
                    kind: .failure, action: .checkFiles, details: details)
            }
            return (
                notice: notice,
                announcementTitle: "\(modelName)'s file check didn't finish",
                announcementBody: notice.text
            )
        }
        let damaged = report.missing.count + report.wrongSize.count + report.wrongDigest.count
        let notice = UserNotice(
            damaged == 1
                ? "1 file didn't download correctly."
                : "\(MRFormat.grouped(damaged)) files didn't download correctly.",
            kind: .failure, action: .downloadAgain, details: sentence)
        return (
            notice: notice,
            announcementTitle: "\(modelName) has damaged files",
            announcementBody: "Open Minirun to download them again."
        )
    }

    private static func isLinkUnreadable(_ unreadable: [String: String]) -> Bool {
        unreadable.values.contains { reason in
            let lowered = reason.lowercased()
            return lowered.contains("symbolic link")
                || lowered.contains("hard link")
                || lowered.contains("multiple links")
                || lowered.contains("eloop")
        }
    }

    /// The drive name of the folder an artifact was found in.
    func driveName(of artifact: DiscoveredArtifact) -> String? {
        report.locations.first { $0.rootPath == artifact.locationPath }?.displayName
    }

    /// The notice for a file check that stopped on an error.
    private func checkFailureNotice(
        _ error: Error, artifact: DiscoveredArtifact
    ) -> UserNotice {
        if let access = error as? InstalledArtifactAccessError {
            return access.notice(modelName: artifact.displayName, drive: driveName(of: artifact))
        }
        if case ArtifactVerificationError.persistentFileIDsUnavailable = error {
            return UserNotice(
                "This drive needs APFS format to store models.", kind: .failure,
                action: nil, details: String(describing: error))
        }
        if let verificationError = error as? ArtifactVerificationError,
            verificationError.isDriveDisconnect
        {
            return UserNotice(
                "Connect \(driveName(of: artifact) ?? "the drive") to check these files.",
                kind: .attention, action: .checkFiles, details: String(describing: error))
        }
        return UserNotice(
            "The file check couldn't finish. Try again.", kind: .failure,
            action: .checkFiles, details: String(describing: error))
    }

    /// Publish the verifier's confirmed result immediately. The asynchronous
    /// follow-up scan remains the filesystem truth and may supersede this
    /// value, but the UI no longer falls back to a stale pre-verification row
    /// during that scan. Production callers reach this only after a durable
    /// ledger round-trip has succeeded.
    static func applyingVerification(
        _ state: ArtifactVerification, checkedAt: Date,
        to artifact: DiscoveredArtifact, in report: DiscoveryReport
    ) -> DiscoveryReport {
        let locations = report.locations.map { location in
            let artifacts = location.artifacts.map { candidate in
                // A long verification may overlap a metadata-only rescan. Its
                // scannedAt value can therefore differ even though it still
                // describes the same artifact row. Identity here is the
                // registered location + root + parsed index, not the stale
                // value object's full Equatable payload.
                guard location.rootPath == artifact.locationPath,
                    candidate.rootPath == artifact.rootPath,
                    candidate.model == artifact.model,
                    candidate.index == artifact.index
                else { return candidate }
                return DiscoveredArtifact(
                    rootPath: candidate.rootPath,
                    locationPath: candidate.locationPath,
                    index: candidate.index,
                    model: candidate.model,
                    displayName: candidate.displayName,
                    bytesOnDisk: candidate.bytesOnDisk,
                    fileCount: candidate.fileCount,
                    expectedFileCount: candidate.expectedFileCount,
                    expectedBytes: candidate.expectedBytes,
                    verification: state,
                    verifiedAt: state == .unverified ? nil : checkedAt,
                    scannedAt: candidate.scannedAt,
                    metadataOverflowed: candidate.metadataOverflowed)
            }
            return LocationScan(
                rootPath: location.rootPath,
                displayName: location.displayName,
                isMounted: location.isMounted,
                storageKey: location.storageKey,
                artifacts: artifacts,
                unreadable: location.unreadable,
                scannedAt: location.scannedAt)
        }
        return DiscoveryReport(locations: locations, scannedAt: report.scannedAt)
    }

    func cancelVerification() {
        verificationTask?.cancel()
    }

    // MARK: - Updating a copy in place

    /// Whether each copy, by its folder, can move to the commit the catalogue
    /// pins now, and how far a move has got (``ModelUpdateState``).
    private(set) var updates: [String: ModelUpdateState] = [:]
    /// The copies, by folder, whose update the person started this launch.
    /// A failed look for an update is not a failed update, and the page says
    /// "Update failed." only for these.
    private(set) var updatesStarted: Set<String> = []
    @ObservationIgnored private var updatePlans: [String: PublicationUpdatePlan] = [:]

    #if DEBUG
        /// Copies whose update state the review fixture set. A look for an
        /// update leaves them as they are.
        @ObservationIgnored private var reviewHeldUpdates: Set<String> = []

        /// Puts the update of the copy at `root` in `state` for a screenshot;
        /// `started` as if the person had pressed Update.
        func holdUpdateForReview(_ state: ModelUpdateState, at root: String, started: Bool = false) {
            updates[root] = state
            reviewHeldUpdates.insert(root)
            if started { updatesStarted.insert(root) }
        }

        /// Puts what the last check of the copy at `root` said, for a
        /// screenshot of where Copy Details carries it.
        func holdCheckDetailsForReview(_ details: String, at root: String) {
            verificationOutcome[root] = details
        }
    #endif

    /// The plan from the commit `artifact` holds to the one the catalogue
    /// pins, or nil when it holds the pinned one or is no copy of an earlier
    /// commit (``earlierCommit(of:listed:record:updateJobs:)``). Its table is
    /// the copy's full record at that commit, or that commit's tree. Reads
    /// the Hub and file sizes, no file body.
    func updatePlan(
        for artifact: DiscoveredArtifact, updateJobs: [DownloadUpdateJob] = []
    ) async throws -> PublicationUpdatePlan? {
        guard let model = artifact.model, let listed = catalog.descriptor(model)?.source.repo
        else { return nil }
        let record = ledger.carryForwardCandidate(rootPath: artifact.rootPath)
        guard !Self.isVerified(artifact, at: listed, record: record),
            let from = earlierCommit(
                of: artifact, listed: listed, record: record, updateJobs: updateJobs)
        else { return nil }
        let tree = HuggingFaceTreeClient(transport: treeTransport)
        let installed: [RepoFile]
        if let record, record.state == .fullyVerified, let evidence = record.evidence,
            evidence.repository == from
        {
            installed = evidence.files.map(\.repoFile)
        } else {
            installed = try await tree.files(in: from)
        }
        let target = try await tree.files(in: listed)
        return try await withGrantedRoot(of: currentRow(of: artifact)) { root in
            try PublicationUpdatePlan.between(
                model: model, from: from, installed: installed, to: listed, target: target,
                sizeOnDisk: { path in
                    var metadata = stat()
                    guard lstat(root.appendingPathComponent(path).path, &metadata) == 0,
                        metadata.st_mode & S_IFMT == S_IFREG, metadata.st_size >= 0
                    else { return nil }
                    return UInt64(metadata.st_size)
                })
        }
    }

    /// Whether `artifact` is fully verified at `listed`: nothing to update.
    private static func isVerified(
        _ artifact: DiscoveredArtifact, at listed: HuggingFaceRepoRef,
        record: ArtifactVerificationRecord?
    ) -> Bool {
        guard artifact.verification == .fullyVerified, let record,
            record.state == .fullyVerified, let repository = record.evidence?.repository
        else { return false }
        return repository.repoID.caseInsensitiveCompare(listed.repoID) == .orderedSame
            && repository.revision == listed.revision
    }

    /// The earlier commit of the listed repository that `artifact` holds, or
    /// held when an update of it began: the commit its record names, else
    /// the retained release its own manifest or index states, else the commit
    /// an update job of this folder started from. Nil for a copy of no
    /// earlier commit.
    ///
    /// The record is not taken when it names the listed commit itself: a
    /// pass at the new commit over a copy part way through an update fails
    /// and records that commit, and the copy still needs the update to
    /// finish. Taking it there read as nothing to update, and the page
    /// offered no way on.
    private func earlierCommit(
        of artifact: DiscoveredArtifact, listed: HuggingFaceRepoRef,
        record: ArtifactVerificationRecord?, updateJobs: [DownloadUpdateJob]
    ) -> HuggingFaceRepoRef? {
        func isEarlier(_ reference: HuggingFaceRepoRef) -> Bool {
            reference.repoID.caseInsensitiveCompare(listed.repoID) == .orderedSame
                && reference.revision != listed.revision && reference.isPinnedCommit
                && listed.isPinnedCommit
        }
        if let recorded = record?.evidence?.repository, isEarlier(recorded) { return recorded }
        if let model = artifact.model,
            let retained = catalog.retainedPublication(for: model, index: artifact.index),
            retained.isRepository(listed.repoID), let repository = retained.descriptor.source.repo,
            isEarlier(repository)
        {
            return repository
        }
        for job in updateJobs where Self.isSameFolder(job.destinationPath, artifact.rootPath) {
            let started = HuggingFaceRepoRef(repoID: listed.repoID, revision: job.intent.fromRevision)
            if job.repository.repoID.caseInsensitiveCompare(listed.repoID) == .orderedSame,
                isEarlier(started)
            {
                return started
            }
        }
        return nil
    }

    /// Whether `artifact` no longer states the release it held: its identity
    /// file is the new commit's while other files may still be the earlier
    /// one's, so neither commit's tree is whole and no chat can read it
    /// until the update finishes.
    func isPartWayThroughUpdate(_ artifact: DiscoveredArtifact) -> Bool {
        guard let model = artifact.model else { return false }
        return catalog.retainedPublication(for: model, index: artifact.index) == nil
    }

    /// The row the current scan holds for the folder of `artifact`, or
    /// `artifact` itself when the scan has none. A grant is given only for
    /// a row of the current scan, and an update outlives scans: the page's
    /// row, or the one a return to the screen captured, is replaced by the
    /// rescan that return starts, and the update was refused as "no longer
    /// in the current storage scan".
    private func currentRow(of artifact: DiscoveredArtifact) -> DiscoveredArtifact {
        report.locations.flatMap(\.artifacts).first {
            Self.isSameFolder($0.rootPath, artifact.rootPath)
        } ?? artifact
    }

    /// The commit `artifact` is verified at: the one its record names, or
    /// nil for a copy with no positive record.
    func verifiedRevision(of artifact: DiscoveredArtifact) -> String? {
        guard artifact.verification == .fullyVerified || artifact.verification == .spotChecked
        else { return nil }
        return ledger.carryForwardCandidate(rootPath: artifact.rootPath)?.evidence?.repository
            .revision
    }

    /// What the last check of `artifact` said, for Copy Details: this
    /// session's pass, or the record a checked copy stands on. It names the
    /// files recorded without a document ID (``VerificationReport/documentIDSentence``).
    func lastCheckDetails(of artifact: DiscoveredArtifact) -> String? {
        if let outcome = verificationOutcome[artifact.rootPath] { return outcome }
        guard artifact.verification == .fullyVerified || artifact.verification == .spotChecked
        else { return nil }
        return ledger.carryForwardCandidate(rootPath: artifact.rootPath)?.detail
    }

    /// The commit the catalogue lists `model` at, or nil while it lists none.
    func listedRevision(of model: ModelID?) -> String? {
        model.flatMap { catalog.descriptor($0)?.source.repo?.revision }
    }

    private static func isSameFolder(_ lhs: String, _ rhs: String) -> Bool {
        URL(fileURLWithPath: lhs).standardizedFileURL.path
            == URL(fileURLWithPath: rhs).standardizedFileURL.path
    }

    /// An update of `artifact` the manager holds and has not finished.
    private static func pendingUpdate(
        of artifact: DiscoveredArtifact, in updateJobs: [DownloadUpdateJob]
    ) -> DownloadUpdateJob? {
        updateJobs.first {
            isSameFolder($0.destinationPath, artifact.rootPath)
                && ($0.state == .paused || $0.state == .running || $0.state == .verifying)
        }
    }

    /// What `plan` offers for `artifact`: an update, or the end of one.
    private func offer(_ plan: PublicationUpdatePlan, for artifact: DiscoveredArtifact)
        -> ModelUpdateState
    {
        isPartWayThroughUpdate(artifact)
            ? .unfinished(bytes: plan.fetchBytes, files: plan.fetch.count)
            : .available(bytes: plan.fetchBytes, files: plan.fetch.count)
    }

    /// Records that asking the Hub for a newer commit or update plan for
    /// `artifact` failed (for example offline), unless an update or
    /// verification of it is already running.
    func noteUpdateCheckFailed(for artifact: DiscoveredArtifact) {
        let root = artifact.rootPath
        #if DEBUG
            if reviewHeldUpdates.contains(root) { return }
        #endif
        if case .updating? = updates[root] { return }
        if case .verifying? = updates[root] { return }
        updates[root] = .checkFailed
    }

    /// Look for an update of `artifact` and record what it would fetch.
    ///
    /// `updateJobs` are the manager's (``DownloadManaging/updateJobs()``): an
    /// update stopped by a relaunch or by leaving the screen is restored
    /// paused, and the copy offers to continue it rather than to start
    /// another.
    func checkForUpdate(_ artifact: DiscoveredArtifact, updateJobs: [DownloadUpdateJob] = [])
        async
    {
        let root = artifact.rootPath
        #if DEBUG
            if reviewHeldUpdates.contains(root) { return }
        #endif
        if case .updating? = updates[root] { return }
        if case .verifying? = updates[root] { return }
        // Before the catalogue lists the model there is nothing to compare
        // the copy with. Saying it is current here held until the page went
        // away, because nothing asked again once the listing arrived.
        guard let listed = artifact.model.flatMap({ catalog.descriptor($0)?.source.repo }) else {
            updates[root] = nil
            updatePlans[root] = nil
            return
        }
        if Self.isVerified(
            artifact, at: listed,
            record: ledger.carryForwardCandidate(rootPath: artifact.rootPath))
        {
            updates[root] = .current
            updatePlans[root] = nil
            return
        }
        if let pending = Self.pendingUpdate(of: artifact, in: updateJobs) {
            let progress = pending.progress
            updates[root] =
                pending.state == .paused
                ? .paused(bytes: progress.bytesOnDisk, total: progress.planTotalBytes)
                : .updating(bytes: progress.bytesOnDisk, total: progress.planTotalBytes)
            return
        }
        do {
            guard let plan = try await updatePlan(for: artifact, updateJobs: updateJobs) else {
                updates[root] = .current
                updatePlans[root] = nil
                return
            }
            updatePlans[root] = plan
            updates[root] = offer(plan, for: artifact)
        } catch {
            if error.isRequestCancellation { return }
            updates[root] = .checkFailed
        }
    }

    /// Move `artifact` to the commit the catalogue pins: resume an update of
    /// this copy the manager holds paused, or fetch what changed; then remove
    /// what is no longer published and verify at the new commit, which
    /// carries every kept file's evidence forward rather than reading it.
    func update(_ artifact: DiscoveredArtifact, using manager: any DownloadManaging) async {
        let root = artifact.rootPath
        #if DEBUG
            if reviewHeldUpdates.contains(root) { return }
        #endif
        if case .updating? = updates[root] { return }
        if case .verifying? = updates[root] { return }
        updatesStarted.insert(root)
        do {
            let updateJobs = await manager.updateJobs()
            let pending = Self.pendingUpdate(of: artifact, in: updateJobs)
            let job: DownloadJobID?
            if let pending {
                if pending.state == .paused {
                    // From the job's own record of the copy's folder, as a
                    // download resumes. The location's grant names the
                    // folder above the copy, and the manager refused it as a
                    // folder that had moved.
                    try await manager.resume(pending.job, scope: nil)
                }
                job = pending.job
                let progress = pending.progress
                updates[root] = .updating(
                    bytes: progress.bytesOnDisk, total: progress.planTotalBytes)
            } else {
                guard let plan = try await updatePlan(for: artifact, updateJobs: updateJobs)
                else {
                    updates[root] = .current
                    return
                }
                updatePlans[root] = plan
                if plan.fetch.isEmpty {
                    if !plan.removing.isEmpty {
                        try await withGrantedRoot(of: currentRow(of: artifact)) { url in
                            try await manager.removeUnpublished(
                                plan, in: DownloadDestination(directory: url))
                        }
                    }
                    job = nil
                } else {
                    let granted = try grantedRoot(of: currentRow(of: artifact))
                    job = try await manager.startUpdate(
                        plan,
                        into: DownloadDestination(directory: granted.url, scope: granted.scope),
                        options: DownloadOptions())
                    updates[root] = .updating(bytes: 0, total: plan.fetchBytes)
                }
            }
            if let job {
                eventLoop: for await event in manager.events(for: job) {
                    switch event {
                    case .progress(let progress):
                        updates[root] = .updating(
                            bytes: progress.bytesOnDisk, total: progress.planTotalBytes)
                    case .finished:
                        break eventLoop
                    case .failed(let error, _):
                        updates[root] = .failed(
                            error.description, reason: TransferFailureReason(error))
                        return
                    case .paused(let progress):
                        updates[root] = .paused(
                            bytes: progress.bytesOnDisk, total: progress.planTotalBytes)
                        return
                    case .cancelled:
                        // What the cancelled transfer left is kept; the copy
                        // offers the update again, or its end when the copy
                        // no longer states the release it held.
                        await checkAgainAfterStop(artifact, using: manager)
                        return
                    default:
                        break
                    }
                }
            }
            await verifyAfterUpdate(root: root)
        } catch DownloadError.insufficientFreeSpace(let need, let headroom, let available, _) {
            let (needed, overflow) = need.addingReportingOverflow(headroom)
            updates[root] = .failed(
                "Needs \(MRFormat.measuredBytes(overflow ? .max : needed)) free, "
                    + "\(MRFormat.measuredBytes(UInt64(max(0, available)))) available.",
                reason: TransferFailureReason(
                    DownloadError.insufficientFreeSpace(
                        needBytes: need, headroomBytes: headroom, availableBytes: available,
                        volume: nil)))
        } catch {
            updates[root] = .failed("\(error)", reason: TransferFailureReason(error: error))
        }
    }

    private func checkAgainAfterStop(
        _ artifact: DiscoveredArtifact, using manager: any DownloadManaging
    ) async {
        updates[artifact.rootPath] = nil
        await refreshAndWait()
        let row =
            report.locations.flatMap(\.artifacts).first {
                Self.isSameFolder($0.rootPath, artifact.rootPath)
            } ?? artifact
        await checkForUpdate(row, updateJobs: await manager.updateJobs())
    }

    /// An update job that finished without this page following it (resumed
    /// from the Downloads list after a relaunch): the copy ends where an
    /// update the page drove ends, verified at the new commit, with no step
    /// left for the person.
    func finishUpdate(at destination: URL) async {
        let standardized = destination.standardizedFileURL.path
        let root =
            report.locations.flatMap(\.artifacts).first {
                URL(fileURLWithPath: $0.rootPath).standardizedFileURL.path == standardized
            }?.rootPath ?? destination.path
        if case .updating? = updates[root] { return }
        if case .verifying? = updates[root] { return }
        await verifyAfterUpdate(root: root)
    }

    /// Scan again, so the copy's row states the new commit, and verify it
    /// there: the verifier carries the kept files' evidence forward.
    private func verifyAfterUpdate(root: String) async {
        let standardized = URL(fileURLWithPath: root).standardizedFileURL.path
        func isThisCopy(_ path: String) -> Bool {
            URL(fileURLWithPath: path).standardizedFileURL.path == standardized
        }
        updates[root] = .verifying
        await refreshAndWait()
        guard let row = report.locations.flatMap(\.artifacts).first(where: { isThisCopy($0.rootPath) })
        else {
            updates[root] = .failed("the updated copy was not found by the scan")
            return
        }
        await verify(row, .full)
        let verified = report.locations.flatMap(\.artifacts).first { isThisCopy($0.rootPath) }
        if verified?.verification == .fullyVerified {
            updates[root] = .current
            updatePlans[root] = nil
        } else {
            updates[root] = .failed(verificationOutcome[root] ?? "the copy did not verify")
        }
    }

    /// A security-scoped grant on the copy's folder that the caller owns,
    /// for a transfer that outlives this call.
    private func grantedRoot(of artifact: DiscoveredArtifact) throws -> (
        url: URL, scope: StorageScope
    ) {
        let location = try owningLocation(of: artifact)
        guard let storageKey = location.storageKey else {
            throw InstalledArtifactAccessError.missingStorageAuthority(path: location.rootPath)
        }
        let scope = try storage.resolve(storageKey)
        do {
            let remapped = try Self.remappedArtifactAndAuthority(
                artifact, from: location, to: scope.url)
            return (remapped.artifact.url, scope)
        } catch {
            scope.release()
            throw error
        }
    }

    /// A scan that starts after this call, finished.
    private func refreshAndWait() async {
        let target = scanCount + (isScanning ? 2 : 1)
        refresh()
        while scanCount < target {
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
    }
}

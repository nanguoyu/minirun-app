import Foundation
import MinirunKit
import MinirunRunners
import ModelAdapters
import Observation
import StorageCore
#if canImport(UIKit)
    import UIKit
#endif
#if os(macOS)
    import AppKit
    import MinirunServer
#endif

/// Read-only machine facts plus a closed bookmark surface for ephemeral app
/// states. It can
/// answer capacity questions without reading or writing the product's bookmark
/// defaults, and every operation that would mint a grant fails explicitly.
private struct EphemeralPreviewStorage: StorageManaging {
    private let readOnly = StorageManager(bookmarkLedger: InMemoryBookmarkLedger())

    func volumes() throws -> [VolumeDescriptor] { [] }
    func describe(_ url: URL) -> StorageInfo { readOnly.describe(url) }
    func freeSpace(at url: URL) -> FreeSpace { readOnly.freeSpace(at: url) }
    func canHold(bytes: UInt64, at url: URL, headroomBytes: UInt64) -> SpaceVerdict {
        readOnly.canHold(bytes: bytes, at: url, headroomBytes: headroomBytes)
    }
    func scope(for url: URL) throws -> StorageScope {
        throw StorageError.accessRefused(path: url.path)
    }
    func remember(_ url: URL, as key: StorageKey) throws -> StorageBookmark {
        throw StorageError.accessRefused(path: url.path)
    }
    func resolve(_ key: StorageKey) throws -> StorageScope {
        throw StorageError.noBookmark(key)
    }
    func bookmark(_ key: StorageKey) -> StorageBookmark? { nil }
    func forget(_ key: StorageKey) {}
    func knownLocations() -> [StorageKey] { [] }
    func bookmarkData(for url: URL) throws -> Data {
        throw StorageError.bookmarkCreationFailed(
            path: url.path, reason: "ephemeral storage is non-persistent")
    }
}

private struct DownloadServiceUnavailableError: Error, CustomStringConvertible, Sendable {
    let reason: String
    var description: String { "downloads are unavailable: \(reason)" }
}

/// A fail-closed backend used only when the product cannot establish its
/// durable job directory. It never substitutes an in-memory or temporary job:
/// every attempted operation returns the same visible setup failure.
private final class UnavailableDownloadManager: DownloadManaging, @unchecked Sendable {
    private let error: DownloadServiceUnavailableError

    init(reason: String) { error = DownloadServiceUnavailableError(reason: reason) }

    func plan(for model: ModelDescriptor) async throws -> DownloadPlan { throw error }
    func preflight(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadPreflight { throw error }
    func start(
        _ plan: DownloadPlan, into destination: DownloadDestination, options: DownloadOptions
    ) async throws -> DownloadJobID { throw error }
    func events(for job: DownloadJobID) -> AsyncStream<DownloadEvent> {
        AsyncStream { $0.finish() }
    }
    func pause(_ job: DownloadJobID) async throws { throw error }
    func resume(_ job: DownloadJobID, scope: StorageScope?) async throws { throw error }
    func cancel(_ job: DownloadJobID, keepPartialFiles: Bool) async throws { throw error }
    func verify(_ job: DownloadJobID, depth: VerificationDepth) async throws
        -> VerificationReport
    { throw error }
    func repair(_ job: DownloadJobID, from report: VerificationReport) async throws
        -> DownloadJobID
    { throw error }
    func jobs() async -> [DownloadJobSummary] { [] }
    func restorePersistedJobs() async throws -> DownloadRestoreReport { throw error }
}

/// The App's download dependency is explicit at every construction site.
/// Release uses `persistent`; previews and tests ask for `preview` by name.
struct AppDownloadServices {
    let manager: any DownloadManaging
    let stateStore: (any DownloadStateStore)?
    let restoresPersistedJobs: Bool
    let setupError: String?

    #if DEBUG
        static func preview(entries: [CatalogEntry]) -> AppDownloadServices {
            AppDownloadServices(
                manager: MockDownloadManager(entries: entries), stateStore: nil,
                restoresPersistedJobs: false, setupError: nil)
        }
    #endif

    static func persistent(
        storage: any StorageManaging,
        applicationSupportRoot: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> AppDownloadServices {
        let root: URL
        if let applicationSupportRoot {
            root = applicationSupportRoot
        } else {
            let base = try fileManager.url(
                for: .applicationSupportDirectory, in: .userDomainMask,
                appropriateFor: nil, create: true)
            root = base.appendingPathComponent(
                Bundle.main.bundleIdentifier ?? "wang.wangdongdong.minirun", isDirectory: true)
        }
        let directory = root.appendingPathComponent("DownloadJobs", isDirectory: true)
        try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
        let store = FileDownloadStateStore(directory: directory)
        return AppDownloadServices(
            manager: DownloadManager(storage: storage, stateStore: store),
            stateStore: store, restoresPersistedJobs: true, setupError: nil)
    }

    static func unavailable(_ reason: String) -> AppDownloadServices {
        AppDownloadServices(
            manager: UnavailableDownloadManager(reason: reason), stateStore: nil,
            restoresPersistedJobs: false, setupError: reason)
    }
}

struct DownloadRecoveryIssue: Equatable, Identifiable {
    var id: DownloadJobID { job }
    let job: DownloadJobID
    let model: ModelID?
    let destinationPath: String
    /// The restoration diagnostic. Never shown: it is the notice's detail.
    let reason: String

    var notice: UserNotice {
        .couldNotResumeDownload(details: "\(destinationPath): \(reason)")
    }
}

/// Removes a `NotificationCenter` observer token automatically when its owner
/// is released, keeping `@MainActor` deinit requirements clean.
private final class NotificationObserverToken: @unchecked Sendable {
    private let center: NotificationCenter
    private let token: any NSObjectProtocol

    init(
        center: NotificationCenter = .default,
        name: Notification.Name,
        object: Any?,
        handler: @escaping @Sendable () -> Void
    ) {
        self.center = center
        self.token = center.addObserver(forName: name, object: object, queue: .main) { _ in
            handler()
        }
    }

    deinit {
        center.removeObserver(token)
    }
}

/// One obsolete product-wide destination bookmark shipped before downloads
/// became job-local. It has no remaining reader and, unlike a per-job bookmark,
/// no UI through which the operator could revoke it. A formal launch removes it
/// idempotently before any download service is constructed.
enum AppStorageMigrations {
    static let legacyGlobalDownloadDestination = StorageKey("download-destination")

    static func removeLegacyGlobalDownloadDestination(from storage: any StorageManaging) {
        storage.forget(legacyGlobalDownloadDestination)
    }
}

/// A durable transfer is visible even when no storefront row currently exists
/// for its model. Catalog metadata may arrive later; it is not the authority
/// for whether a saved job exists on this machine.
struct SavedTransferPresentation: Equatable, Identifiable {
    var id: DownloadJobID { job }
    let job: DownloadJobID
    let model: ModelID
    let destinationPath: String
    let state: String
    let reason: String?
    let updatedAt: Date
}

/// One durable download job on this Mac, independent of whether its model is
/// still present in the current storefront response. The Downloads screen is
/// built from this projection so a catalog refresh can never hide local work.
struct TransferPresentation: Equatable, Identifiable {
    var id: DownloadJobID { job }
    let job: DownloadJobID
    let model: ModelID
    let displayName: String
    let destinationPath: String
    let declaredBytes: UInt64
    let state: DownloadState
    let updatedAt: Date
    let hasCatalogEntry: Bool
    let reason: String?
}

/// A download on this device whose model the catalog does not list.
struct UnlistedDownload: Equatable, Identifiable {
    var id: DownloadJobID { job }
    let job: DownloadJobID
    let model: ModelID
    let name: String
    let state: String
    let bytesOnDisk: UInt64?
    let destinationPath: String?
    let updatedAt: Date
}

private struct PendingRestoredDownload {
    let state: DownloadJobState
    let summary: DownloadJobSummary
}

enum ConversationPersistence {
    static func open(
        _ factory: () throws -> ConversationStore = { try .applicationSupport() }
    ) -> (store: ConversationStore, error: String?) {
        do {
            return (try factory(), nil)
        } catch {
            // Ephemeral means exactly what happened: the conversation remains
            // usable for this launch but is not presented as durable storage.
            return (
                .ephemeral(),
                "conversation storage could not be opened, so chats from this launch stay "
                    + "in memory: \(error)")
        }
    }
}

/// Turns a kit catalog snapshot into the richer rows the App currently needs.
///
/// The snapshot decides the set of rows and every descriptor field. The old
/// preview entries are consulted only for App-side geometry and workload terms
/// that MinirunKit does not vend yet; iterating the snapshot rather than the
/// fixtures is what lets a cached or live catalog grow without an App release.
enum AppCatalogAdapter {
    static func entries(from snapshot: ModelCatalogSnapshot) -> [CatalogEntry] {
        snapshot.models.map(entry(from:))
    }

    static func entry(from descriptor: ModelDescriptor) -> CatalogEntry {
        // The owner may update one repository without releasing a new App.
        // Supplemental model geometry follows that repository identity, while
        // the live descriptor still carries the newly pinned commit and the
        // runner rechecks the opened layer census before accepting a plan.
        let supplemental: CatalogEntry?
        // Every DeepSeek V4.1 publication shares it: 1017 and 1214 have the
        // original's configuration and tensor table (ADR 0024 decision 3), so
        // the block ladder measured on the original's container is theirs.
        if let candidate = CatalogFixtures.entry(descriptor.id),
            case .huggingFaceRepo(let current) = descriptor.source,
            case .huggingFaceRepo(let known) = candidate.descriptor.source,
            current.repoID == known.repoID
                || (descriptor.id == .deepseekV41Flash
                    && DeepSeekV41Release.known.contains {
                        $0.publicationRepository.caseInsensitiveCompare(current.repoID)
                            == .orderedSame
                    })
        {
            supplemental = candidate
        } else {
            supplemental = nil
        }
        let sourceRepo: String?
        let sourceRevision: String?
        switch descriptor.source {
        case .huggingFaceRepo(let repo):
            sourceRepo = repo.repoID
            sourceRevision = repo.revision
        case .locallyBuilt:
            sourceRepo = nil
            sourceRevision = nil
        }

        let baseMemory = supplemental?.memory
        return CatalogEntry(
            descriptor: descriptor,
            index: ArtifactIndexSummary(
                layers: supplemental?.index.layers,
                globals: supplemental?.index.globals,
                files: descriptor.payloadFileCount,
                bytes: descriptor.payloadBytes,
                sourceRepo: sourceRepo,
                sourceRevision: sourceRevision),
            memory: MemoryProfile(
                census: baseMemory?.census ?? CatalogFixtures.unknownGeometryCensus,
                expertPoolBytes: baseMemory?.expertPoolBytes ?? 0,
                workingSetReserveBytes: baseMemory?.workingSetReserveBytes ?? 0,
                requiredMinimumBudgetBytes: baseMemory?.requiredMinimumBudgetBytes,
                onRecordMinimumBudgetBytes: baseMemory?.onRecordMinimumBudgetBytes,
                provenance: baseMemory == nil ? .unknown : .declaredByIndex,
                deepSeekLadder: baseMemory?.deepSeekLadder),
            terms: supplemental?.terms
                ?? WorkloadTerms(
                    deterministicBytesPerToken: 0,
                    expertBytesPerToken: 0,
                    computeSecondsPerToken: 0,
                    isMeasuredHere: false),
            architectureSubtitle: architectureSubtitle(descriptor.architecture))
    }

    private static func architectureSubtitle(_ architecture: ModelArchitecture) -> String {
        switch architecture {
        case .kimiK3MoE: return "Kimi K3 MoE"
        case .deepseekV4FlashMoE: return "DeepSeek V4 Flash MoE"
        case .deepseekV41FlashMoE: return "DeepSeek V4.1 Flash MoE"
        case .qwen4MoE: return "Qwen4 MoE"
        case .minimaxH3Video: return "MiniMax H3 video DiT"
        // `qwen3MoE` survives in the kit only so a catalogue cached by an older
        // build still decodes. This build publishes no such model and must not
        // name one on a row it can never offer.
        case .qwen3MoE, .unrecognized: return "Architecture not recognized"
        }
    }
}

/// The product's storefront policy, kept separate from catalogue discovery.
///
/// MinirunKit deliberately discovers an open set of owned `*-minirun`
/// repositories. The App must not turn that discovery layer into a fixed list,
/// and the Models surface must keep that whole set visible. Runtime support is
/// a separate row-level fact: MiniMax H3 is a video DiT and this build cannot
/// chat with it, but hiding its published container would make the scan count,
/// storage state and catalog list disagree. A row becomes runnable only when
/// its own verified runtime provider is registered.
enum ProductCatalogPolicy {
    static func includes(_ descriptor: ModelDescriptor) -> Bool {
        if case .huggingFaceRepo = descriptor.source { return true }
        return false
    }

    static func applying(to snapshot: ModelCatalogSnapshot) -> ModelCatalogSnapshot {
        ModelCatalogSnapshot(
            schemaVersion: snapshot.schemaVersion,
            generatedAt: snapshot.generatedAt,
            origin: snapshot.origin,
            models: snapshot.models.filter(includes),
            retained: snapshot.retained
        ).reconcilingWithBundledRecognition()
    }
}

/// Whether a model found by discovery can back a run in this build.
///
/// This deliberately has no download-state case. A transfer is history; a
/// discovery report is the current answer about which bytes can be reached.
enum ModelRunAvailability: Equatable, Sendable {
    case available
    case missingFromCatalog
    case notFoundByScan
    case storageUnavailable
    case incompleteArtifact
    case unverifiedArtifact
    case runtimeUnavailable
    case runtimeFilesUnavailable
    case unrecognizedArtifact

    var isAvailable: Bool { self == .available }

    var reason: String {
        switch self {
        case .available: return "available from scanned storage"
        case .missingFromCatalog: return "not present in the current catalog"
        case .notFoundByScan: return "not found in scanned storage"
        case .storageUnavailable: return "its storage location is unavailable"
        case .incompleteArtifact: return "the scanned artifact is incomplete"
        case .unverifiedArtifact: return "the scanned artifact is not fully verified"
        case .runtimeUnavailable:
            return "no verified runner and tokenizer ship in this build"
        case .runtimeFilesUnavailable:
            return "the verified artifact is missing files required by its runtime"
        case .unrecognizedArtifact: return "model format not recognized"
        }
    }

    /// The reason as a status word group, for a model menu item's subtitle
    /// or a row. `reason` remains the diagnostic used by tests and Copy
    /// Details.
    var productReason: String {
        switch self {
        case .available: return "Ready"
        case .missingFromCatalog, .unrecognizedArtifact: return "Not supported"
        case .notFoundByScan: return "Not downloaded"
        case .storageUnavailable: return "Drive not connected"
        case .incompleteArtifact: return "Incomplete"
        case .unverifiedArtifact: return "Needs a file check"
        case .runtimeUnavailable: return "Not supported yet"
        case .runtimeFilesUnavailable: return "Needs an update"
        }
    }

    /// The notice above the composer of a chat whose model cannot answer.
    /// `drive` names the drive holding the model, when known. Nil when the
    /// model is available.
    func notice(model: String, drive: String?) -> UserNotice? {
        let notice: UserNotice
        switch self {
        case .available:
            return nil
        case .notFoundByScan:
            notice = UserNotice("\(model) isn't on this device.", action: .openModels)
        case .storageUnavailable:
            notice = UserNotice("Connect \(drive ?? "the drive with \(model)") to continue.")
        case .incompleteArtifact:
            notice = UserNotice("\(model) is missing files.", action: .openModel)
        case .unverifiedArtifact:
            notice = UserNotice("\(model) needs a file check.", action: .checkFiles)
        case .runtimeUnavailable:
            notice = .cannotChatYet(model: model)
        case .runtimeFilesUnavailable:
            notice = UserNotice("\(model) needs an update.", action: .openModel)
        case .missingFromCatalog, .unrecognizedArtifact:
            notice = .cannotUse(model: model)
        }
        return notice.with(details: "\(model): \(reason)")
    }

    /// Secondary copy for a compact status card. A successful state already
    /// says “Ready” in its headline, so repeating the same word underneath is
    /// noise; unavailable states still need the actionable reason.
    var productDetail: String? {
        isAvailable ? nil : productReason
    }
}

/// The next honest step in an empty chat workspace.
///
/// This is deliberately derived state rather than a persisted onboarding
/// cursor. A catalog refresh, a removed bookmark, a newly mounted drive, or a
/// completed verification can all change the correct next step between two
/// launches; replaying a saved wizard page would then be a lie.
enum ChatReadiness: Equatable, Sendable {
    case ready(model: ModelID)
    case loadingCatalog
    case catalogUnavailable
    case needsStorage
    case scanningStorage
    case needsVerification(model: ModelID)
    case needsModel
}

/// One row in either model picker. Identified scan results carry a ModelID;
/// unidentified artifacts stay visible but cannot become a selection.
struct ModelPickerChoice: Equatable, Identifiable, Sendable {
    let id: String
    let modelID: ModelID?
    /// Compact variant-aware name for single-line / closed picker labels.
    let displayName: String
    /// Clean base title for two-line open menu items.
    let baseName: String
    /// Uniform precision label for the subtitle of two-line open menu items.
    let precisionTag: String?
    let availability: ModelRunAvailability

    init(
        id: String, modelID: ModelID?, displayName: String,
        baseName: String? = nil, precisionTag: String? = nil,
        availability: ModelRunAvailability
    ) {
        self.id = id
        self.modelID = modelID
        self.displayName = displayName
        self.baseName = baseName ?? displayName
        self.precisionTag = precisionTag
        self.availability = availability
    }

    var isSelectable: Bool { modelID != nil && availability.isAvailable }
    /// The name, and for a model that cannot be chosen its reason:
    /// "Kimi K3, needs a file check".
    var label: String {
        guard !availability.isAvailable else { return displayName }
        let reason = availability.productReason
        return "\(displayName), \(reason.prefix(1).lowercased() + reason.dropFirst())"
    }
}

/// An appearance. Only `system` is used: the app follows the system (D7), and
/// `AppModel.appearance` always answers `system`.
enum AppAppearance: String, CaseIterable, Codable, Identifiable, Sendable {
    case system = "System"
    case light = "Light"
    case dark = "Dark"

    var id: String { rawValue }
}

/// Everything the app knows, in one observable.
///
/// It is the only place that holds a `StorageManaging`, a `DownloadManaging`, a
/// `RunnerFacade` or a `ConversationStore`; screens take what they need from
/// here and never construct one. That is what makes the swap to MinirunKit a
/// change to this file's initialiser rather than to every screen.
///
/// The spine is the **conversation**. A run belongs to a turn, a turn belongs to
/// a conversation, and everything that decides how a run behaves is stored on
/// the conversation — never here, and never in global settings. What global
/// settings holds is `NewChatDefaults`, which is copied at creation and never
/// consulted again.
enum AppSceneState: Equatable, Sendable {
    case active
    case inactive
    case background
}

@Observable
@MainActor
final class AppModel {

    // MARK: Navigation

    /// What the app shows: the chat list, or one chat. The list is the
    /// app's one place; Settings, with Models in it, opens over it as a sheet
    /// on iPhone and iPad and in the whole window on the Mac
    /// (`isSettingsPresented`).
    ///
    /// `chats` is the empty workspace used before a runnable model exists;
    /// it never creates a chat as a side effect.
    enum Destination: Hashable {
        case chats
        case conversation(UUID)
    }

    /// A launch refusal is a whole-app state. It exists when a review switch
    /// was present but malformed or unavailable, before the product opens any
    /// of the person's state.
    struct LaunchRefusal: Equatable, Sendable {
        let title = "Minirun can't open in review mode"
        let message = "Quit and open Minirun again without the review option."
    }

    let launchRefusal: LaunchRefusal?

    /// Non-nil only for the explicitly requested DEBUG review fixture: the
    /// label every screen shows so that sample data is never taken for the
    /// person's own.
    private(set) var visualReviewNotice: String?

    #if DEBUG
        /// Set only by a visual-review launch that names its model
        /// (`-MinirunReviewModel`). The review fixture's runtimes are preview
        /// stand-ins, so without this the model page offers no **New chat** and
        /// the route an operator takes first could not be walked in review.
        private(set) var reviewOffersChatOnPreviewRuntime = false
        /// Set only by the `-MinirunReviewState` fixtures that show the model
        /// list still loading; a review launch otherwise never waits for it.
        private(set) var reviewAwaitsCatalog = false
        /// Set by `-MinirunReviewBand NO`: the review fixture without the
        /// iPad's "Sample Data" band, laid out as a shipping build is.
        private(set) var reviewHidesBand = false
        /// Set by every review launch: Instruments does not open by itself
        /// when a reply ends, so a walk does not depend on when its reply
        /// ends. `-MinirunReviewInstrumentsAfterReply YES` lets it open as it
        /// does for a person.
        private(set) var reviewKeepsInstrumentsClosed = false

        /// The label every screen of a review launch carries.
        static let reviewNotice = "Sample Data"
    #endif

    /// One page of Settings. Models is one: every route that names it (a
    /// notice's button, the download notification, `-MinirunStart Models`)
    /// opens Settings there.
    enum SettingsSection: String, Hashable, CaseIterable, Identifiable, Sendable {
        case general = "General"
        case storage = "Storage"
        case models = "Models"
        case about = "About"
        case development = "Development"

        var id: String { rawValue }

        var systemImage: String {
            switch self {
            case .general: return "gearshape"
            case .storage: return "externaldrive"
            case .models: return "square.stack.3d.up"
            case .about: return "info.circle"
            case .development: return "hammer"
            }
        }
    }

    /// A passive, serializable projection for SwiftUI scene restoration. It is
    /// never bound as a second navigation state: the view restores it into the
    /// model once, then mirrors model changes back to SceneStorage.
    struct SceneNavigationMirror: Equatable, Sendable {
        enum Place: String, Sendable {
            case chats
            case conversation
        }

        let place: Place
        let conversationID: UUID?

        /// The record a scene stored, read back. An earlier build stored the
        /// tab in front as well ("settings" in 0.7, "models" in the redesign's
        /// builds): those come back as the chat they kept open, or the list.
        init?(storedPlace: String, storedConversation: String) {
            let conversationID = UUID(uuidString: storedConversation)
            if let place = Place(rawValue: storedPlace) {
                self.init(place: place, conversationID: conversationID)
            } else if storedPlace == "settings" || storedPlace == "models" {
                self.init(
                    place: conversationID == nil ? .chats : .conversation,
                    conversationID: conversationID)
            } else {
                return nil
            }
        }

        init(place: Place, conversationID: UUID?) {
            self.place = place
            self.conversationID = conversationID
        }
    }

    var destination: Destination = .chats
    /// The Settings page on screen: the Mac window's selected pane, the page
    /// a sheet opens on.
    var settingsSection: SettingsSection = .general
    /// Settings: a sheet on iPhone and iPad, the whole window on the Mac.
    var isSettingsPresented = false
    /// The Settings sheet's push path. Part of application navigation, not
    /// view-local state, so a programmatic route and the sheet describe the
    /// same page.
    private(set) var settingsNavigationPath: [SettingsSection] = []
    /// A direct route is written before SwiftUI has built the sheet's
    /// navigation stack, and SwiftUI builds that stack by writing an empty
    /// path through its binding. This short-lived intent stops that write
    /// from erasing the page the route named. The sheet acknowledges it after
    /// its first render.
    private var pendingSettingsNavigationSection: SettingsSection?
    /// A new task identity for every direct Settings route, so the sheet
    /// acknowledges the route even when SwiftUI keeps it alive.
    private(set) var settingsNavigationActivationID = UUID()
    /// The same defence, for a route to a chat.
    ///
    /// A chat route can be written while Settings is open, so the Chats
    /// `NavigationStack` that has to display it may not exist yet. SwiftUI
    /// creates that stack by writing its empty initial path back through the
    /// binding, and that write used to land on
    /// `setConversationNavigationPath([])`, which read it as a pop: a **New
    /// Chat** from a model page created the chat and left the screen where it
    /// was.
    private var pendingConversationNavigationID: UUID?
    /// New task identity for every programmatic chat route, so a retained
    /// Chats stack acknowledges the route.
    private(set) var conversationNavigationActivationID = UUID()

    /// What the inspector beside a chat shows, or nil for no inspector.
    ///
    /// The Mac and a wide iPad have one inspector with a two-segment control
    /// at its top. Where there is no room for one, the same two cases open as
    /// sheets.
    enum ConversationPanel: String, Hashable, CaseIterable, Identifiable {
        case instruments = "Instruments"
        case chatSettings = "Chat Settings"

        var id: String { rawValue }

        var systemImage: String {
            switch self {
            case .instruments: return "gauge.with.needle"
            case .chatSettings: return "memorychip"
            }
        }
    }

    /// Closed at launch. Opening the inspector divides the current window; it
    /// never changes the outer window's size.
    var conversationPanel: ConversationPanel?

    /// The earlier reply Instruments shows, chosen from that reply's own
    /// button in the transcript. Nil shows the reply being written, or the
    /// chat's last one.
    var instrumentsReplyID: UUID?

    /// Opens Instruments on one reply of the open chat.
    func showReplyInInstruments(_ id: UUID) {
        instrumentsReplyID = id
        conversationPanel = .instruments
    }

    /// A reply that has ended, in which chat and how. Each end is its own
    /// value, so two replies that end alike in one chat are two changes.
    struct EndedReply: Equatable, Sendable {
        let conversationID: UUID
        let ending: InstrumentsAutoOpen.Ending
        let id = UUID()
    }

    /// Opens Settings at a named page. The one entry point, so a notice that
    /// wants Storage cannot land on General, and one that wants Models lands
    /// on Models.
    func openSettings(_ section: SettingsSection = .general) {
        if isSettingsPresented {
            pendingSettingsNavigationSection = nil
        } else {
            pendingSettingsNavigationSection = section
            settingsNavigationActivationID = UUID()
        }
        settingsSection = section
        settingsNavigationPath = [section]
        isSettingsPresented = true
    }

    /// Opens Settings on its list of pages (iPhone and iPad).
    func openSettingsRoot() {
        pendingSettingsNavigationSection = nil
        settingsNavigationPath = []
        isSettingsPresented = true
    }

    /// Closes the Settings sheet. The place behind it is untouched.
    func closeSettings() {
        pendingSettingsNavigationSection = nil
        settingsNavigationPath = []
        isSettingsPresented = false
    }

    /// The previous name of `closeSettings()`.
    func backToApp() { closeSettings() }

    /// Called by the Settings sheet after its navigation stack exists.
    /// Reasserting the named page here makes a direct route deterministic,
    /// then returns ordinary pop gestures to the normal path setter.
    func activatePendingSettingsNavigation() {
        guard isSettingsPresented,
            let section = pendingSettingsNavigationSection
        else { return }
        settingsSection = section
        settingsNavigationPath = [section]
        pendingSettingsNavigationSection = nil
    }

    /// Applies a push or pop in the Settings sheet. Settings has one level at
    /// this boundary; a page's own pushes stay inside that page.
    func setSettingsNavigationPath(_ path: [SettingsSection]) {
        guard isSettingsPresented else { return }
        if path.isEmpty, pendingSettingsNavigationSection != nil {
            // The lazy stack's initialization write, not a pop.
            return
        }
        pendingSettingsNavigationSection = nil
        settingsNavigationPath = Array(path.suffix(1))
        if let section = settingsNavigationPath.last { settingsSection = section }
    }

    /// Applies a push or pop in the Chats stack.
    func setConversationNavigationPath(_ path: [UUID]) {
        guard let id = path.last, conversation(id) != nil else {
            // A lazily created stack writes its empty initial path before it
            // renders the chat this App has just routed to. That is the
            // framework introducing itself, not a person pressing Back.
            if pendingConversationNavigationID != nil { return }
            destination = .chats
            return
        }
        pendingConversationNavigationID = nil
        destination = .conversation(id)
    }

    func openConversation(_ id: UUID) {
        guard conversation(id) != nil else { return }
        presentConversation(id)
    }

    /// Routes to a chat and keeps that route authoritative until the Chats
    /// navigation stack has acknowledged it. Every programmatic route goes
    /// through here, so no call site has to know whether the stack that will
    /// show the chat exists yet. A chat the person opens comes to the front;
    /// a chat chosen to replace a deleted one does not move them.
    private func presentConversation(_ id: UUID, bringsChatsToFront: Bool = true) {
        pendingConversationNavigationID = id
        conversationNavigationActivationID = UUID()
        destination = .conversation(id)
        guard bringsChatsToFront else { return }
        chatBroughtToFrontID = UUID()
        if isSettingsPresented { closeSettings() }
    }

    /// A new identity each time a chat comes to the front because the person
    /// chose it, started it or followed a route to it; not when a chat takes
    /// the place of a deleted one. The iPad's list goes out of the way on it
    /// where the window has no room for both.
    private(set) var chatBroughtToFrontID = UUID()

    /// Called by the iOS Chats root once its navigation stack exists. It
    /// reasserts the route the App asked for, then hands ordinary pops back to
    /// `setConversationNavigationPath`.
    func activatePendingConversationNavigation() {
        guard let id = pendingConversationNavigationID else { return }
        pendingConversationNavigationID = nil
        // Acknowledging is usually all this does. The reassertion below repairs
        // only the erased state, and only that: if the person has gone
        // somewhere else in the meantime, where they went is the newer truth.
        guard destination == .chats, conversation(id) != nil else { return }
        destination = .conversation(id)
    }

    var sceneNavigationMirror: SceneNavigationMirror {
        let conversationID: UUID?
        if case .conversation(let id) = destination {
            conversationID = id
        } else {
            conversationID = nil
        }
        return SceneNavigationMirror(
            place: conversationID == nil ? .chats : .conversation,
            conversationID: conversationID)
    }

    func restoreNavigation(from mirror: SceneNavigationMirror) {
        // A restore states the whole navigation truth, so no intent from the
        // navigation it replaces may survive it.
        pendingConversationNavigationID = nil
        closeSettings()
        if mirror.place != .chats, let id = mirror.conversationID, conversation(id) != nil {
            presentConversation(id)
        } else {
            destination = .chats
        }
    }

    /// The scene phase is mirrored here so lifecycle work and navigation are
    /// driven by the same application state on every iOS layout. Views report
    /// platform events; they do not own a second active/inactive state machine.
    private(set) var sceneState: AppSceneState = .inactive

    /// Handles the foreground-only boundaries already exposed by the product.
    /// Leaving active generation requests the runner's safe layer-boundary
    /// stop. Active downloads keep running while the system continues them
    /// (``downloadContinuation``); otherwise they are paused through their
    /// durable manager, and resumed when the App is back on screen (a
    /// transfer the person paused stays paused). No transfer is converted
    /// into a terminal failure here.
    ///
    /// Verification is the exception, and deliberately so. It used to be
    /// cancelled here, which is what made pulling down Notification Center
    /// throw away half an hour of hashing. A pass the system agreed to continue
    /// now keeps running in the background; one it did not agree to continue
    /// stops on a file boundary with its checkpoint intact and resumes when the
    /// app is frontmost again.
    func transitionScene(to state: AppSceneState) {
        guard state != sceneState else { return }
        let wasActive = sceneState == .active
        sceneState = state

        if state == .active {
            device = deviceProfileProvider()
            endBackgroundStopDrain()
            refreshDevelopmentSettings()
            refreshVolumes()
            installed.refresh()
            installed.resumePausedVerification()
            resumeDownloadsPausedOnLeaving()
            resumeUpdatesPausedOnLeaving()
            updateProcessLifecycle()
            return
        }
        updateProcessLifecycle()
        guard wasActive else {
            // Leaving foreground can step active -> inactive -> background.
            // If the run is still draining on entering background without a
            // continued-processing grant, ensure a background drain task holds
            // the process until Metal finishes at its cancellation boundary.
            if state == .background,
                ReplyBackgroundPolicy.stopsReplyOnLeavingForeground(
                    replyIsRunning: run.isRunning,
                    continuationIsRunning: replyContinuation.isRunning)
            {
                beginBackgroundStopDrain()
                stopTurn()
            }
            return
        }

        // A reply the system has agreed to continue keeps running; its
        // expiration asks for the same safe stop this line has always made.
        if ReplyBackgroundPolicy.stopsReplyOnLeavingForeground(
            replyIsRunning: run.isRunning,
            continuationIsRunning: replyContinuation.isRunning)
        {
            beginBackgroundStopDrain()
            stopTurn()
        }
        // An app off screen holding a model it is not running is the first
        // the system ends: a Qwen4 conversation's held model and state go,
        // and its next turn prefills the conversation from its text.
        #if os(macOS)
            if !run.isRunning && !isLocalAPIServerGenerating { ActiveHeldModelStore.releaseAll() }
        #else
            if !run.isRunning { ActiveHeldModelStore.releaseAll() }
        #endif
        installed.applicationWillLeaveForeground()
        pauseUpdatesOnLeaving()
        // Downloads the system has agreed to continue keep running, their
        // closing check included. Its expiration makes the pause below.
        pauseDownloadsForLeaving(
            keepingContinued: !DownloadBackgroundPolicy.pausesDownloadsOnLeavingForeground(
                continuationIsRunning: downloadContinuation.isRunning))
    }

    var hasActiveDownload: Bool {
        let isActive: (DownloadController) -> Bool = { controller in
            switch controller.state {
            case .resolvingIndex, .active, .verifying:
                return true
            case .notStarted, .awaitingDestination, .paused, .interrupted, .cancelled, .ready,
                .incomplete, .failed:
                return false
            }
        }
        return downloadJobs.values.contains(where: isActive)
            || downloadDrafts.values.contains(where: isActive)
    }

    var hasActiveProcessWork: Bool {
        #if os(macOS)
            if localAPIServer.isRunning || isLocalAPIServerGenerating { return true }
        #endif
        return run.isRunning || hasActiveDownload || installed.verificationInFlight != nil
            || installed.hasActiveDownloadEvidenceWork
    }

    func updateProcessLifecycle() {
        processLifecycle.setWorkActivityActive(hasActiveProcessWork)
        processLifecycle.setIdleTimerDisabled(
            (run.isRunning || installed.verificationInFlight != nil) && sceneState == .active)
    }

    private func beginBackgroundStopDrain() {
        guard backgroundDrainEnd == nil else { return }
        backgroundDrainEnd = processLifecycle.beginBackgroundDrainTask(
            name: "Minirun Metal turn drain",
            onExpiration: { [weak self] in
                guard let self else { return }
                self.backgroundDrainEnd = nil
                if self.run.isRunning { self.stopTurn() }
            })
    }

    private func endBackgroundStopDrain() {
        guard let end = backgroundDrainEnd else { return }
        backgroundDrainEnd = nil
        end()
    }

    /// Releases idle held conversations and clears MLX's buffer cache when the
    /// OS signals memory pressure. Never touches state mid-turn.
    func handleMemoryPressure() {
        #if os(macOS)
            guard !run.isRunning, !isLocalAPIServerGenerating else { return }
        #else
            guard !run.isRunning else { return }
        #endif
        memoryPressureCleanup()
    }

    /// Pause the running transfers and stop a check of their files, so the
    /// App leaves the screen with every fetched file kept, and note them for
    /// ``resumeDownloadsPausedOnLeaving()``. `keepingContinued` leaves the
    /// model downloads alone because the system continues them; an update's
    /// transfer still pauses here, as ``pauseUpdatesOnLeaving()`` pauses it.
    private func pauseDownloadsForLeaving(keepingContinued: Bool) {
        var downloadsToPause: [DownloadController] = []
        for controller in downloadJobs.values where !keepingContinued || controller.isUpdate {
            switch controller.state {
            case .active:
                downloadsToPause.append(controller)
            case .verifying:
                controller.cancelVerification()
            case .notStarted, .resolvingIndex, .awaitingDestination, .paused,
                .interrupted, .cancelled, .ready, .incomplete, .failed:
                break
            }
        }
        guard !downloadsToPause.isEmpty else { return }
        downloadsPausedOnLeaving.formUnion(downloadsToPause.compactMap(\.jobID))
        let previous = downloadPauseOnLeaving
        downloadPauseOnLeaving = Task {
            await previous?.value
            for controller in downloadsToPause { await controller.pause() }
        }
    }

    /// The transfers this App paused because it left the screen. Until
    /// 2026-12-05 they stayed paused when it came back: a 34 GB download on a
    /// phone stopped at the first notification pulled down or the first lock
    /// of the screen, and waited for Resume.
    private var downloadsPausedOnLeaving: Set<DownloadJobID> = []
    private var downloadPauseOnLeaving: Task<Void, Never>?

    /// Resume what leaving the screen paused, once each pause has landed: the
    /// manager pauses a transfer when its files in flight have stopped, and
    /// only a paused job resumes. A transfer that stopped for another reason
    /// (a failure, the person's own Pause or Cancel after it) is left to its
    /// card.
    private func resumeDownloadsPausedOnLeaving() {
        let jobs = downloadsPausedOnLeaving
        downloadsPausedOnLeaving = []
        guard !jobs.isEmpty else { return }
        let pausing = downloadPauseOnLeaving
        Task { @MainActor [weak self] in
            await pausing?.value
            for job in jobs.sorted(by: { $0.rawValue.uuidString < $1.rawValue.uuidString }) {
                guard let controller = self?.downloadJobs[job] else { continue }
                for _ in 0..<600 {
                    guard case .active = controller.state else { break }
                    try? await Task.sleep(for: .milliseconds(500))
                }
                guard case .paused = controller.state, self?.sceneState == .active else {
                    continue
                }
                await controller.resume(askedByPerson: false)
            }
        }
    }

    // MARK: Downloads in the background

    /// Keeps the running downloads going after the App leaves the screen,
    /// where the system offers continued processing (iOS and iPadOS 26);
    /// declines on a Mac. `live()` installs the system's; the default declines,
    /// and a test stands in for the system by replacing it.
    @ObservationIgnored
    var downloadContinuation: any DownloadBackgroundContinuation =
        UnavailableDownloadContinuation()
    @ObservationIgnored
    private var downloadContinuationTask: Task<Void, Never>?
    /// Every download the running continuation has held, in the order it
    /// took them in. A finished one stays, counted as done, while the others
    /// go on.
    @ObservationIgnored
    private var continuedDownloads: [DownloadController] = []
    /// Whether a download it held stopped short: failed, interrupted, or
    /// found incomplete by its check.
    @ObservationIgnored
    private var continuedDownloadStoppedShort = false

    /// The person's Download, Resume or Download Again was accepted. While
    /// that action is still in hand, ask the system to keep every running
    /// download going in the background. A continuation already running takes
    /// the new download in.
    private func continueDownloadsInBackground() {
        if downloadContinuation.isRunning {
            refreshDownloadContinuation()
            return
        }
        continuedDownloads = []
        continuedDownloadStoppedShort = false
        guard let progress = heldDownloadProgress() else { return }
        let accepted = downloadContinuation.begin(progress) { [weak self] in
            self?.downloadContinuationExpired()
        }
        guard accepted else {
            continuedDownloads = []
            return
        }
        downloadContinuationTask?.cancel()
        downloadContinuationTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard let self, self.downloadContinuation.isRunning else { return }
                self.refreshDownloadContinuation()
            }
        }
    }

    /// Report the held downloads to the system, or end the continuation
    /// once it holds none.
    private func refreshDownloadContinuation() {
        guard downloadContinuation.isRunning else { return }
        if let progress = heldDownloadProgress() {
            downloadContinuation.update(progress)
            return
        }
        downloadContinuationTask?.cancel()
        downloadContinuationTask = nil
        let success = !continuedDownloadStoppedShort
        continuedDownloads = []
        continuedDownloadStoppedShort = false
        downloadContinuation.end(success: success)
    }

    /// The downloads the continuation holds now, with the ones it finished,
    /// as the system's indicator counts them. Nil when it holds none. A
    /// download that stopped (the person's Pause or Cancel, a failure) leaves
    /// the count. An update's transfer is not held: leaving the screen pauses
    /// it, as ``pauseUpdatesOnLeaving()`` says.
    private func heldDownloadProgress() -> DownloadContinuationProgress? {
        let held = downloadJobs.values
            .filter {
                !$0.isUpdate
                    && DownloadBackgroundPolicy.holds(
                        $0.state, awaitingTransfer: $0.isAwaitingTransfer)
            }
            .sorted { $0.createdAt < $1.createdAt }
        let left = continuedDownloads.filter { controller in
            !controller.state.isReady && !held.contains(where: { $0 === controller })
        }
        for controller in left {
            switch controller.state {
            case .failed, .interrupted, .incomplete: continuedDownloadStoppedShort = true
            default: break
            }
        }
        continuedDownloads.removeAll { controller in left.contains { $0 === controller } }
        guard !held.isEmpty || installed.hasActiveDownloadEvidenceWork else { return nil }
        for controller in held where !continuedDownloads.contains(where: { $0 === controller }) {
            continuedDownloads.append(controller)
        }
        return DownloadContinuationProgress(
            continuedDownloads.map {
                DownloadContinuationProgress.Download(
                    name: displayName(of: $0.model), state: $0.state,
                    planBytes: $0.plan?.totalBytes)
            })
    }

    /// The system took its time back, or the person cancelled from its
    /// indicator. With the App off screen the downloads pause as leaving
    /// pauses them, every fetched file kept, and resume on return. With the
    /// App on screen they go on, and leaving it pauses them as before.
    private func downloadContinuationExpired() {
        downloadContinuationTask?.cancel()
        downloadContinuationTask = nil
        continuedDownloads = []
        continuedDownloadStoppedShort = false
        guard sceneState != .active else { return }
        pauseDownloadsForLeaving(keepingContinued: false)
    }

    /// The copies whose update this App paused because it left the screen,
    /// by folder. An update's transfer has no row of its own on the model
    /// page, so it is paused and resumed here, as a download is above: left
    /// running, it lost its connections while the App was suspended and
    /// stopped with a transfer error.
    private var updatesPausedOnLeaving: Set<String> = []
    private var updatePauseOnLeaving: Task<Void, Never>?

    private func pauseUpdatesOnLeaving() {
        let roots = Set(
            installed.updates.compactMap { root, state -> String? in
                if case .updating = state { return root }
                return nil
            })
        guard !roots.isEmpty else { return }
        updatesPausedOnLeaving.formUnion(roots)
        let manager = downloadManager
        let previous = updatePauseOnLeaving
        updatePauseOnLeaving = Task {
            await previous?.value
            for job in await manager.updateJobs()
            where job.state == .running
                && roots.contains(where: { Self.isSameFolder(job.destinationPath, $0) })
            {
                try? await manager.pause(job.job)
            }
        }
    }

    /// Continue the updates leaving the screen paused, once each pause has
    /// reached the copy's update (``ModelUpdateState/paused(bytes:total:)``).
    /// One that finished its transfer meanwhile, or stopped for another
    /// reason, is left to the copy's page.
    private func resumeUpdatesPausedOnLeaving() {
        let roots = updatesPausedOnLeaving
        updatesPausedOnLeaving = []
        guard !roots.isEmpty else { return }
        let pausing = updatePauseOnLeaving
        Task { @MainActor [weak self] in
            await pausing?.value
            for root in roots.sorted() {
                guard let self, self.sceneState == .active else { return }
                for _ in 0..<600 {
                    guard case .updating? = self.installed.updates[root] else { break }
                    try? await Task.sleep(for: .milliseconds(500))
                }
                guard case .paused? = self.installed.updates[root],
                    let row = self.installed.report.locations.flatMap(\.artifacts).first(where: {
                        Self.isSameFolder($0.rootPath, root)
                    })
                else { continue }
                Task { await self.update(installedModel: row) }
            }
        }
    }

    // MARK: Conversations

    private(set) var conversations: [Conversation] = []
    /// Documents that would not decode. Reported in Settings rather than
    /// silently skipped.
    private(set) var conversationLoadFailures: [ConversationStore.LoadFailure] = []
    private(set) var conversationWriteError: String?
    private(set) var conversationStorageError: String?
    /// Composer text per conversation. Deliberately NOT persisted: an unsent
    /// draft is not a turn, and writing it to disk would make the transcript
    /// file disagree with what was actually run.
    var drafts: [UUID: String] = [:]

    let conversationStore: ConversationStore
    /// Each conversation's saved generation state, beside the conversations.
    /// See ``ConversationSessionStore/invalidates(before:after:)`` for when a
    /// file stops being its conversation's.
    let conversationSessions: ConversationSessionStore

    /// The conversation whose turn is in flight, if any.
    private(set) var runningConversationID: UUID?
    /// The reply that ended last, and how: the chat on screen answers it
    /// (``InstrumentsAutoOpen``). Set once a turn, after the turn is written
    /// into its chat.
    private(set) var endedReply: EndedReply?
    /// Which conversation owns the controller's current snapshot. Unlike
    /// `runningConversationID`, this remains set after a terminal event so the
    /// owner may inspect its final instruments. Every other conversation sees
    /// an idle snapshot, never this one.
    private(set) var runSnapshotConversationID: UUID?
    /// The message the in-flight turn is answering, so a stop or a fault can be
    /// recorded against the right turn.
    private var runningTurnStartedAt: Date?
    /// A failure while resolving a run's storage grant belongs to the chat that
    /// tried to run. It must not become a global banner in every conversation.
    private(set) var runPreparationErrors: [UUID: String] = [:]
    /// The conversations whose entry in ``runPreparationErrors`` is a
    /// ``ConversationLengthRefusal``.
    private var conversationLengthRefusals: [UUID: String] = [:]
    /// The notice for each entry of ``runPreparationErrors``.
    private var runPreparationNotices: [UUID: UserNotice] = [:]
    /// The named budget required by a prompt-specific preparation refusal.
    /// Kept separately from generic storage/runtime failures so the UI can
    /// offer Chat settings instead of sending the user to an unrelated page.
    private var runPreparationBudgetTargets: [UUID: UInt64] = [:]

    // MARK: Global defaults for NEW conversations

    /// The only run-shaped values global settings holds. Copied onto a
    /// conversation at creation; never read during a run.
    var defaults: NewChatDefaults {
        didSet { persistDefaults() }
    }

    /// The app follows the system appearance, as every Apple app does. The
    /// Theme setting is gone (decision D7); a value an earlier build stored
    /// under `retiredAppearanceKey` is removed at launch and never read.
    var appearance: AppAppearance { .system }

    private let defaultsKey = "minirun.newChatDefaults"
    static let retiredAppearanceKey = "minirun.appearance"
    private let userDefaults: UserDefaults
    /// Observed mirror of Qwen4's pool setting (``Qwen4MemorySettings``), so
    /// flipping the Mac's switch recomputes an open chat's memory dial at
    /// once. Always the default on an iPhone and an iPad.
    private(set) var holdsQwen4RoutedExperts: Bool
    /// The Development page's switches as they stand, by defaults key
    /// (``DevelopmentSwitches``).
    private(set) var developmentSwitchStates: [String: Bool]
    /// What a preview or test instance's switches were set to: such an
    /// instance never writes the product's defaults.
    @ObservationIgnored
    private var developmentSwitchOverrides: [String: Bool] = [:]
    /// Observed mirror of Qwen4's held width set by hand
    /// (``Qwen4MemorySettings``), nil for the rule's. Always nil on an iPhone
    /// and an iPad.
    private(set) var qwen4HeldExpertsByHand: Int?
    /// A preview or test instance's held width, set without writing defaults
    /// (`.some(nil)` is the rule's width set there).
    @ObservationIgnored
    private var heldWidthOverride: Int??

    #if os(macOS)
        /// Sets Qwen4's held width by hand, or back to the rule's with nil;
        /// the next message's plan and run take it. The Mac's page only.
        func setQwen4HeldExpertsByHand(_ width: Int?) {
            if persistsDefaults {
                Qwen4HeldWidthSetting.set(width, in: userDefaults)
            } else {
                heldWidthOverride = .some(width)
            }
            refreshDevelopmentSettings()
        }
    #endif
    @ObservationIgnored
    private var userDefaultsObserver: NotificationObserverToken?
    @ObservationIgnored
    private var memoryPressureObserver: MemoryPressureObserver?
    #if os(iOS)
        @ObservationIgnored
        private var memoryWarningObserver: NotificationObserverToken?
    #endif
    @ObservationIgnored
    var processLifecycle: any AppProcessLifecycle = SystemAppProcessLifecycle()
    @ObservationIgnored
    private var backgroundDrainEnd: (@MainActor () -> Void)?
    @ObservationIgnored
    var memoryPressureCleanup: () -> Void = {
        ActiveHeldModelStore.releaseAll()
        Qwen4HeldConversations.clearAcceleratorCache()
    }
    /// False only for explicit preview/test instances. It is part of the truth
    /// boundary: changing review controls must never rewrite product defaults.
    let persistsDefaults: Bool

    func isDevelopmentSwitchOn(_ item: DevelopmentSwitch) -> Bool {
        developmentSwitchStates[item.id] ?? item.defaultValue
    }

    /// Sets a Development switch. It is stored where the runners read it
    /// and applied at once: the next message's plan and run take it.
    func setDevelopmentSwitch(_ item: DevelopmentSwitch, isOn: Bool) {
        if persistsDefaults {
            userDefaults.set(isOn, forKey: item.id)
        } else {
            developmentSwitchOverrides[item.id] = isOn
        }
        refreshDevelopmentSettings()
    }

    /// Re-reads the Development switches so live `@Observable` screens
    /// recompute their dial and plans immediately.
    func refreshDevelopmentSettings() {
        let states = Self.developmentSwitchStates(
            in: userDefaults, overrides: developmentSwitchOverrides)
        if developmentSwitchStates != states {
            developmentSwitchStates = states
        }
        let qwen4 = Qwen4MemorySettings.read(
            from: userDefaults, switchOverrides: developmentSwitchOverrides,
            heldWidthOverride: heldWidthOverride)
        if holdsQwen4RoutedExperts != qwen4.holdsRoutedExperts {
            holdsQwen4RoutedExperts = qwen4.holdsRoutedExperts
        }
        if qwen4HeldExpertsByHand != qwen4.heldExpertsByHand {
            qwen4HeldExpertsByHand = qwen4.heldExpertsByHand
        }
        #if os(macOS)
            syncLocalAPIServerModels()
        #endif
    }

    /// Each switch's value: a test instance's own setting, else what
    /// `defaults` holds, else its default.
    static func developmentSwitchStates(
        in defaults: UserDefaults, overrides: [String: Bool] = [:]
    ) -> [String: Bool] {
        Dictionary(
            uniqueKeysWithValues: DevelopmentSwitches.all.map {
                ($0.id, overrides[$0.id] ?? $0.isOn(in: defaults))
            })
    }

    // MARK: Catalog

    private(set) var entries: [CatalogEntry]
    private(set) var snapshot: ModelCatalogSnapshot
    /// Model IDs whose descriptors in ``snapshot`` came from a live Hub
    /// resolution or a persisted live/cached snapshot rather than from the
    /// build's bundled recognition fallback.
    private var resolvedCatalogIDs: Set<ModelID>
    /// Bundled recognition descriptors merged back into partial live/cached
    /// snapshots so offline verified local models on disk never lose identity
    /// or chat availability when another repository is resolved individually.
    private let recognitionFallback: ModelCatalogSnapshot?
    /// Metadata derived from the exact rooted artifact most recently prepared
    /// for this model. It is deliberately launch-local: discovery and complete
    /// verification remain the authority for whether a copy may run, while
    /// this cache only keeps the visible dial identical to the request just
    /// constructed from that copy.
    private var preparedArtifactCensuses: [ModelID: ArtifactCensus] = [:]
    /// The same thing for the streamed DeepSeek models, whose ladder needs the
    /// kit's second census and a floor priced from the product plan's own terms.
    ///
    /// It is read the same way and cached the same way, with one difference
    /// that matters for the dial: these censuses come from unit manifests
    /// alone, so one can be taken as soon as a copy is verified rather than only
    /// from the run that consumes it. Without that, a new chat's default preset
    /// would have to be chosen against a ladder nobody had read yet.
    private var preparedDeepSeekLadders:
        [ModelID: DeepSeekV4MemoryDialInputs.ArtifactProfile] = [:]
    /// Prompt-length-aware reserve most recently prepared for each conversation.
    /// Unlike the model census, this cannot be keyed only by model: MLA state
    /// grows with the exact transcript sent to the runner.
    private var preparedWorkingSetReserves: [UUID: UInt64] = [:]
    /// The reply ceiling each prepared model computes from a budget, for the
    /// conversation settings' response field.
    private var preparedResponseCeilings:
        [ModelID: @Sendable (UInt64, Int) throws -> Int] = [:]
    /// Qwen4's rung ladder, read from the verified container once. Its policy
    /// is replaced by this device's when a dial is drawn.
    private var preparedQwen4Ladders: [ModelID: Qwen4DialLadder] = [:]
    /// GGML rung ladders, read from verified GSQ-RCO containers once.
    private var preparedGGMLLadders: [ModelID: GGMLDialLadder] = [:]
    /// The prompt each conversation's last preparation assembled, in ids: what
    /// Qwen4's dial and reply limit price the next turn at.
    private var preparedPromptTokenCounts: [UUID: Int] = [:]
    private(set) var divergences: [CatalogDivergence] = []
    private(set) var catalogError: CatalogError?
    /// A live list can succeed even when its offline snapshot cannot be
    /// replaced. Keep the current rows, and report that narrower durability
    /// failure independently from the network/catalog result.
    private(set) var catalogCacheWarning: String?
    /// The fast Hugging Face index used by Find Models. These references name
    /// repositories and immutable commits only; a row is not promoted into
    /// `entries` until its complete tree has been resolved.
    private(set) var publishedModels: [PublishedModelReference]
    private(set) var publishedModelsOrigin: ModelCatalogSnapshot.Origin
    private(set) var isRefreshingPublishedModels = false
    private var hasCompletedPublishedModelLoad: Bool
    /// Models whose entry a binding is fetching at launch while the list
    /// holds none for them: Qwen4's, from its publication's tree, when no
    /// earlier launch left its entry. Until the fetch ends their chats load.
    private var modelsAwaitingBinding: Set<ModelID> = []
    private var didAttemptPublishedModelLoadThisLaunch = false
    private var publishedResolutionsInFlight: Set<PublishedModelReference> = []
    private var publishedResolutionFailures: [PublishedModelReference: CatalogError] = [:]
    private var attemptedLocalPublishedResolutions: Set<PublishedModelReference> = []
    private(set) var isRefreshing = false
    /// At most one list refresh may be inferred from a locally newer artifact
    /// in one launch. The follow-up resolves only the matching repository, not
    /// every published model tree.
    private var didRequestPublishedRefreshForLocalDivergence = false
    private var isRefreshingPublishedForLocalDivergence = false
    /// False for every ephemeral review/refusal model. Such a model must not
    /// touch the network or the product catalog cache merely because a sample
    /// Models screen appeared.
    let allowsLiveCatalogRefresh: Bool
    private let catalogService: ModelCatalog
    /// A previous successful network snapshot is the product's only offline
    /// catalogue authority. Bundled descriptors remain recognition metadata;
    /// they are never promoted into product rows because the network failed.
    private let catalogCache: (any CatalogCache)?

    // MARK: Device and storage

    private(set) var device: DeviceProfile
    @ObservationIgnored
    private let deviceProfileProvider: () -> DeviceProfile
    let storage: any StorageManaging
    /// What is on the drives, read from the drives. The catalog says what a
    /// model *is*; this says whether one is here.
    let installed: InstalledModels
    /// What each registered location measured when somebody asked it to. Never
    /// populated by a screen appearing.
    let assessments: VolumeAssessments
    private(set) var volumes: [VolumeDescriptor] = []
    private(set) var volumeError: String?
    private(set) var calibrations: [String: VolumeCalibration]

    // MARK: Per-model state

    /// Durable transfers are keyed by their job identity, not by model. One
    /// model may have copies on several drives and restoring one must never
    /// overwrite another merely because their descriptors share a ModelID.
    private(set) var downloadJobs: [DownloadJobID: DownloadController] = [:]
    private var downloadDrafts: [ModelID: DownloadController] = [:]
    /// The file lists of earlier releases an incomplete copy is completed from.
    /// Each is of an immutable commit, so one never goes out of date.
    private var earlierReleasePlans: [HuggingFaceRepoRef: DownloadPlan] = [:]
    /// The folder of the copy Download Again is starting on.
    private(set) var copyDownloadingAgain: String?
    private var selectedDownloadJob: [ModelID: DownloadJobID] = [:]
    private var pendingRestoredDownloads: [DownloadJobID: PendingRestoredDownload] = [:]
    private(set) var downloadRecoveryIssues: [DownloadRecoveryIssue] = []
    /// Fatal construction failure: no durable manager/store exists. This alone
    /// disables every new transfer.
    private(set) var downloadSetupError: String?
    /// A retryable problem restoring old jobs. The manager and store remain
    /// usable, so unrelated new transfers stay available.
    private(set) var downloadServiceError: String?
    /// Why a finished download's folder could not be added, as a diagnostic.
    /// The person sees ``artifactRegistrationNotice``.
    private(set) var artifactRegistrationError: String?
    private var artifactRegistrationModel: ModelID?
    private(set) var localCopyRemovalInFlight: DiscoveredArtifact?
    /// The model whose download's files are being removed through its job.
    private(set) var downloadRemovalInFlight: ModelID?
    private(set) var localCopyRemovalOutcome: [String: String] = [:]
    private(set) var isRecoveringDownloads: Bool
    private var didCompleteDownloadRestore = false
    private var downloadRestoreTask: Task<Bool, Never>?
    var history: [RunRecord]
    #if DEBUG
        /// Where a launched review keeps its run records, in the app's
        /// temporary directory, so Share in Instruments has a record to share.
        /// Nil for every other store, and for a review a test builds.
        var reviewRunTraceDirectory: URL?
    #endif

    let run = RunController()
    #if os(macOS)
        @ObservationIgnored
        let singleRunArbiter: SingleRunArbiter
        @ObservationIgnored
        private var activeAppRunToken: UUID?
        @ObservationIgnored
        private var willTerminateObserver: NotificationObserverToken?
        private(set) var localAPIServer: LocalAPIServerController

        var isLocalAPIServerGenerating: Bool {
            localAPIServer.isGenerating || singleRunArbiter.isAPIActive
        }
    #endif
    /// Keeps a reply running after the app leaves the screen, where the device
    /// offers background GPU time; declines everywhere else. Replaceable so a
    /// test can stand in for the system.
    @ObservationIgnored
    var replyContinuation: any ReplyBackgroundContinuation = UnavailableReplyContinuation()
    @ObservationIgnored
    private var replyContinuationProgressTask: Task<Void, Never>?
    let downloadManager: any DownloadManaging
    private let downloadStateStore: (any DownloadStateStore)?
    private let restoresPersistedDownloads: Bool
    /// The only authority for executable model support. Catalogue metadata is
    /// intentionally not consulted as a substitute for a complete binding.
    private var runtimes: ModelRuntimeRegistry
    /// Qwen4's catalogue binding: the only path by which Qwen4 enters the
    /// catalogue. Every launch makes one; previews and tests that state their
    /// own catalogue leave it nil.
    let qwen4: Qwen4Binding?

    // MARK: Init

    init(
        /// Explicit preview/test entries. Nil in the product, whose rows come
        /// only from a successful live refresh or its successful cache.
        entries injectedEntries: [CatalogEntry]? = nil,
        catalogSnapshot injectedSnapshot: ModelCatalogSnapshot? = nil,
        initialPublishedModels: [PublishedModelReference]? = nil,
        initialResolvedCatalogIDs: Set<ModelID>? = nil,
        recognitionFallback: ModelCatalogSnapshot? = nil,
        catalogService injectedCatalogService: ModelCatalog? = nil,
        catalogCache injectedCatalogCache: (any CatalogCache)? = nil,
        allowsLiveCatalogRefresh: Bool = true,
        /// Complete runner + tokenizer bindings. Empty and verified-only by
        /// default; previews/tests inject their stand-ins explicitly.
        runtimes injectedRuntimes: ModelRuntimeRegistry = ModelRuntimeRegistry(),
        store: ConversationStore,
        conversationStorageError: String? = nil,
        userDefaults: UserDefaults = .standard,
        persistsDefaults: Bool = true,
        storage injectedStorage: (any StorageManaging)? = nil,
        /// Product persistence is explicit at `live()`. The initializer's
        /// default is process-local so a preview or unit-test model can never
        /// inspect or invalidate the operator's verification evidence.
        verificationLedger: any ArtifactVerificationLedger = InMemoryVerificationLedger(),
        downloadServices: AppDownloadServices,
        launchRefusal: LaunchRefusal? = nil,
        now: Date = Date(),
        /// Injectable so a test can point discovery at a fixture directory
        /// instead of at whatever happens to be plugged into the machine
        /// running the suite.
        installed injectedInstalled: InstalledModels? = nil,
        /// Injectable for the same reason: a test must not persist a report into
        /// the developer's own defaults.
        assessments injectedAssessments: VolumeAssessments? = nil,
        /// Whether to seed the archived device record — run history and a link
        /// calibration — into this instance.
        ///
        /// **False for the app the operator launches.** A seeded calibration is
        /// what let the Models list print "≈ 6:06/token here" for a model on no
        /// registered drive, beside a card saying no storage location had been
        /// added. Every claim about what is here has to come from a scan, and
        /// a fixture that survives into the shipping path is a claim that came
        /// from nowhere. Previews and tests still ask for it, by name.
        /// The device the plans are computed against. Nil means the machine the
        /// process runs on; hosted tests get a fixed reference Mac instead (see
        /// `testHostDeviceProfile`), so a plan asserted at 32 GB is not refused
        /// on a 7 GB CI runner.
        device injectedDevice: DeviceProfile? = nil,
        deviceProfileProvider injectedDeviceProfileProvider: (() -> DeviceProfile)? = nil,
        seedRecordedRuns: Bool = false,
        /// Whether this is an iPhone, an iPad or a Mac, for the defaults a
        /// launch moves once. Nil means the device the process runs on.
        deviceClass injectedDeviceClass: MinirunDeviceClass? = nil,
        /// Tests and previews can inject an already-scanned report and keep it
        /// stable. The product always watches and scans its registered folders.
        startDiscovery: Bool = true,
        qwen4: Qwen4Binding? = nil
    ) {
        let initialSnapshot = injectedSnapshot
            ?? injectedEntries.map {
                ModelCatalogSnapshot(
                    generatedAt: now, origin: .bundled, models: $0.map(\.descriptor))
            }
            ?? ModelCatalogSnapshot(generatedAt: now, origin: .bundled, models: [])
        let entries = injectedEntries ?? AppCatalogAdapter.entries(from: initialSnapshot)
        self.entries = entries
        self.snapshot = initialSnapshot
        self.recognitionFallback = recognitionFallback
        if let initialResolvedCatalogIDs {
            self.resolvedCatalogIDs = initialResolvedCatalogIDs
        } else if injectedEntries != nil || initialSnapshot.origin != .bundled {
            self.resolvedCatalogIDs = Set(entries.map(\.id))
        } else {
            self.resolvedCatalogIDs = []
        }
        self.publishedModels =
            initialPublishedModels ?? Self.publishedReferences(from: initialSnapshot)
        self.publishedModelsOrigin = initialSnapshot.origin
        self.hasCompletedPublishedModelLoad =
            injectedEntries != nil || initialSnapshot.origin != .bundled
        self.allowsLiveCatalogRefresh = allowsLiveCatalogRefresh
        if let injectedCatalogService {
            self.catalogService = injectedCatalogService
            self.catalogCache = injectedCatalogCache
        } else {
            let cache: any CatalogCache = injectedCatalogCache ?? FileCatalogCache.default
            self.catalogService = ModelCatalog(
                bundled: recognitionFallback ?? initialSnapshot, cache: cache)
            self.catalogCache = cache
        }
        self.runtimes = injectedRuntimes
        self.qwen4 = qwen4
        self.launchRefusal = launchRefusal
        // An iPhone or iPad plans against the ceiling its own process limit
        // states (`IOSMemoryPolicy`); a Mac against its memory.
        let resolvedDeviceProvider: () -> DeviceProfile
        if let injectedDeviceProfileProvider {
            resolvedDeviceProvider = injectedDeviceProfileProvider
        } else if let injectedDevice {
            resolvedDeviceProvider = { injectedDevice }
        } else {
            resolvedDeviceProvider = {
                AppModel.testHostDeviceProfile ?? MinirunDeviceProfile.current()
            }
        }
        let initialDevice = injectedDevice ?? resolvedDeviceProvider()
        self.deviceProfileProvider = resolvedDeviceProvider
        self.device = initialDevice
        self.replyContinuation = ReplyBackgroundContinuationFactory.make()
        let storage: any StorageManaging = injectedStorage ?? StorageManager()
        self.storage = storage
        self.installed = injectedInstalled
            ?? InstalledModels(
                storage: storage, catalog: initialSnapshot,
                ledger: verificationLedger,
                // Progress through a terabyte of hashing is durable for the
                // same reason the result is: the operator does not get to lose
                // half an hour because a notification banner arrived.
                checkpoints: UserDefaultsVerificationCheckpointStore(
                    defaults: userDefaults),
                backgroundWork: VerificationBackgroundWorkFactory.make())
        self.assessments = injectedAssessments
            ?? VolumeAssessments(storage: storage, catalog: initialSnapshot)
        #if DEBUG
            self.history = seedRecordedRuns ? CatalogFixtures.seededHistory(now: now) : []
        #else
            self.history = []
        #endif
        self.conversationStore = store
        self.conversationSessions = ConversationSessionStore(besideConversationsIn: store)
        self.conversationStorageError = conversationStorageError
        self.userDefaults = userDefaults
        self.developmentSwitchStates = Self.developmentSwitchStates(in: userDefaults)
        let qwen4Memory = Qwen4MemorySettings.read(from: userDefaults)
        self.holdsQwen4RoutedExperts = qwen4Memory.holdsRoutedExperts
        self.qwen4HeldExpertsByHand = qwen4Memory.heldExpertsByHand
        self.persistsDefaults = persistsDefaults
        #if os(macOS)
            let arbiter = SingleRunArbiter()
            self.singleRunArbiter = arbiter
            self.localAPIServer = LocalAPIServerController(
                userDefaults: userDefaults,
                persistsDefaults: persistsDefaults,
                arbiter: arbiter)
        #endif
        if persistsDefaults {
            userDefaults.removeObject(forKey: Self.retiredAppearanceKey)
        }
        self.downloadManager = downloadServices.manager
        self.downloadStateStore = downloadServices.stateStore
        self.restoresPersistedDownloads = downloadServices.restoresPersistedJobs
        self.downloadSetupError = downloadServices.setupError
        self.downloadServiceError = nil
        self.isRecoveringDownloads = downloadServices.restoresPersistedJobs
        #if DEBUG
            self.calibrations =
                seedRecordedRuns
                ? Dictionary(
                    uniqueKeysWithValues: CatalogFixtures.seededCalibrations(now: now).map {
                        ($0.volumeMountPath, $0)
                    })
                : [:]
        #else
            self.calibrations = [:]
        #endif

        var loaded = NewChatDefaults()
        var migratedDefaults = false
        var decodedStoredDefaults = false
        if persistsDefaults,
            let data = userDefaults.data(forKey: defaultsKey),
            let decoded = try? JSONDecoder().decode(NewChatDefaults.self, from: data)
        {
            loaded = decoded
            decodedStoredDefaults = true
        } else {
            // A default budget nobody has stated yet is the smallest budget the
            // model is on record under — the one number that is a measurement.
            //
            // Except where `defaultPreset` says a new chat starts somewhere
            // else. That default is a position on a ladder, and a ladder cannot
            // be read until a verified copy of the artifact is on disk, so
            // freezing a number here would freeze the wrong one. Those models
            // are left unset and derived on every read instead;
            // `setDefaultBudget` still stores an operator's own choice, and a
            // stored choice still wins.
            for entry in entries where Self.defaultPreset(for: entry.id) == .floor {
                loaded.setBudget(
                    entry.memory.requiredMinimumBudgetBytes
                        ?? entry.memory.onRecordMinimumBudgetBytes
                        ?? entry.memory.arithmeticFloorBytes,
                    for: entry.id)
            }
        }
        let storedBudgetSchema = loaded.budgetSchemaVersion ?? 0
        if storedBudgetSchema < 4 {
            // Migrate only exact automatic boundaries. An operator-stated
            // value is never silently rewritten. macOS keeps the supported
            // 8 GB product policy; iOS moves the old 8 GB default to its
            // 5.8 GB floor.
            let policy = K3ProductMemoryBudget.currentPolicy
            if policy.isExperimental,
                loaded.budget(for: .kimiK3)
                    == K3ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes
            {
                loaded.setBudget(policy.minimumBudgetBytes, for: .kimiK3)
            } else if !policy.isExperimental,
                loaded.budget(for: .kimiK3)
                    == K3ProductMemoryBudget.iOSExperimentalPolicy.minimumBudgetBytes
            {
                loaded.setBudget(policy.minimumBudgetBytes, for: .kimiK3)
            }
            // The same rule for the seed this launch no longer writes. A stored
            // budget that is exactly the model's own seeded floor — V4's old
            // automatic 2 GB, V4.1's floor of the day — carries no operator statement, so
            // it is dropped and re-derived, which on a Mac is what moves those
            // models off their floor and onto Balanced. Any other stored number
            // is a choice and stays. The loop asks `defaultPreset`, so a model
            // that joins that rule joins this migration with it.
            for entry in entries where Self.defaultPreset(for: entry.id) != .floor {
                let seeded = entry.memory.requiredMinimumBudgetBytes
                    ?? entry.memory.onRecordMinimumBudgetBytes
                    ?? entry.memory.arithmeticFloorBytes
                // V4.1's seed of the day was 3.4 GB, a floor it no longer has.
                let formerSeeds = entry.id == .deepseekV41Flash
                    ? DeepSeekV41ProductMemoryBudget.formerMacMinimumBudgetBytes : []
                if let stored = loaded.budget(for: entry.id),
                    stored == seeded || formerSeeds.contains(stored)
                {
                    loaded.clearBudget(for: entry.id)
                }
            }
        }
        if storedBudgetSchema < 5 {
            // K3's rule, for V4.1, and written five months late: a default
            // seeded by a build from before this platform had a V4.1 policy is
            // the *other* platform's floor. On the owner's iPhone that was
            // 3.4 GB — the Mac's — and every new chat inherited it after the
            // iOS floor had already shipped at 1.9 GB. Only the exact former
            // automatic floor moves; a number the operator stated is theirs.
            let policy = DeepSeekV41ProductMemoryBudget.currentPolicy
            let other = policy.isExperimental
                ? DeepSeekV41ProductMemoryBudget.macOSProductPolicy
                : DeepSeekV41ProductMemoryBudget.iOSProductPolicy
            if other.minimumBudgetBytes != policy.minimumBudgetBytes,
                loaded.budget(for: .deepseekV41Flash) == other.minimumBudgetBytes
            {
                loaded.setBudget(policy.minimumBudgetBytes, for: .deepseekV41Flash)
            }
        }
        if storedBudgetSchema < 6 {
            // The Mac floor moved from 3.4 GB to 3.41 GB on 2026-12-04, when
            // the plan began pricing the host buffers a run keeps between
            // reads. A stored default that is exactly the former floor was
            // written by an earlier build (or by choosing Floor in one), and
            // the Mac now refuses it below the floor; it moves to this
            // platform's floor. Any other number is a choice and stays.
            let policy = DeepSeekV41ProductMemoryBudget.currentPolicy
            if let stored = loaded.budget(for: .deepseekV41Flash),
                DeepSeekV41ProductMemoryBudget.formerMacMinimumBudgetBytes.contains(stored),
                stored != policy.minimumBudgetBytes
            {
                loaded.setBudget(policy.minimumBudgetBytes, for: .deepseekV41Flash)
            }
        }
        if storedBudgetSchema < 7, initialDevice.platform == .iOS {
            // Until 2026-12-05 an iPhone or iPad build started the streamed
            // models at Floor and seeded that floor as the stored default on
            // first launch. The seed carries no operator statement, so, as the
            // schema-4 step did on the Mac, it is dropped and the default is
            // derived again (`newChatPreset`): Balanced where it is a stop
            // inside Balanced's share, Floor where it is not. Any other number
            // stays.
            for entry in entries where Self.defaultPreset(for: entry.id) != .floor {
                let seeded = entry.memory.requiredMinimumBudgetBytes
                    ?? entry.memory.onRecordMinimumBudgetBytes
                    ?? entry.memory.arithmeticFloorBytes
                if let stored = loaded.budget(for: entry.id), stored == seeded {
                    loaded.clearBudget(for: entry.id)
                }
            }
        }
        if storedBudgetSchema < NewChatDefaults.currentBudgetSchemaVersion {
            loaded.budgetSchemaVersion = NewChatDefaults.currentBudgetSchemaVersion
            migratedDefaults = true
        }
        let deviceClass = injectedDeviceClass ?? MinirunDeviceClass.current
        let storedInstrumentSchema = loaded.instrumentPanelSchemaVersion ?? 0
        if !decodedStoredDefaults {
            loaded.telemetryDensity = Self.instrumentDensity(
                stored: nil, storedSchema: storedInstrumentSchema, on: deviceClass)
        } else if storedInstrumentSchema < NewChatDefaults.currentInstrumentPanelSchemaVersion {
            // Once per schema step; after the marker is written, the person's
            // own choice in General stays on every later launch.
            loaded.telemetryDensity = Self.instrumentDensity(
                stored: loaded.telemetryDensity, storedSchema: storedInstrumentSchema,
                on: deviceClass)
            loaded.instrumentPanelSchemaVersion =
                NewChatDefaults.currentInstrumentPanelSchemaVersion
            migratedDefaults = true
        }
        let turnsChatsInstrumentsOn = Self.turnsStoredChatsInstrumentsOn(
            decodedStoredDefaults: decodedStoredDefaults, storedSchema: storedInstrumentSchema,
            on: deviceClass)
        self.defaults = loaded

        for entry in entries { ensureDownloadDraft(for: entry) }
        refreshVolumes()
        installed.onReportChanged = { [weak self] report in self?.handleDiscoveryReport(report) }
        installed.updateCatalog(initialSnapshot, refresh: false)
        assessments.updateCatalog(initialSnapshot)
        // A snapshot with no models has a descriptor for nothing, so every
        // question such a scan puts to the verification ledger arrives with no
        // repository. That is not a cheap no-op: it is a lookup that cannot
        // match, made about artifacts that may hold a terabyte of checked bytes.
        // Discovery waits for a recognition table; `live()` always has at least
        // the bundled one.
        if startDiscovery, !initialSnapshot.models.isEmpty {
            installed.startWatchingVolumes()
            installed.refresh()
        }
        // Reports outlive a launch: a drive that measured 0.95 GB/s yesterday is
        // still worth showing today, labelled with the date it was taken.
        assessments.load(
            locationPaths: installed.locationKeys.compactMap { installed.recordedPath(of: $0) })
        loadConversations(recoveredAt: now, turnsInstrumentsOn: turnsChatsInstrumentsOn)
        // After the chats: the marker that ends a schema step is written once
        // the chats that step changes are saved.
        if persistsDefaults, migratedDefaults,
            let data = try? JSONEncoder().encode(loaded)
        {
            userDefaults.set(data, forKey: defaultsKey)
        }
        run.onTurnEnded = { [weak self] snapshot in
            self?.recordTurn(from: snapshot)
        }
        installed.onVerificationStateChanged = { [weak self] _ in
            self?.updateProcessLifecycle()
        }
        installed.onPendingDownloadEvidenceChanged = { [weak self] _ in
            self?.updateProcessLifecycle()
            self?.refreshDownloadContinuation()
        }
        installed.onDownloadEvidenceSettled = { [weak self] rootPath in
            self?.retireSettledFinishedDownloads(at: rootPath)
        }
        self.userDefaultsObserver = NotificationObserverToken(
            name: UserDefaults.didChangeNotification,
            object: userDefaults
        ) { [weak self] in
            Task { @MainActor [weak self] in
                self?.refreshDevelopmentSettings()
            }
        }
        self.memoryPressureObserver = MemoryPressureObserver { [weak self] in
            Task { @MainActor [weak self] in
                self?.handleMemoryPressure()
            }
        }
        #if os(iOS)
            self.memoryWarningObserver = NotificationObserverToken(
                name: UIApplication.didReceiveMemoryWarningNotification,
                object: nil
            ) { [weak self] in
                Task { @MainActor [weak self] in
                    self?.handleMemoryPressure()
                }
            }
        #endif
        #if os(macOS)
            wireLocalAPIServer()
            if persistsDefaults {
                self.willTerminateObserver = NotificationObserverToken(
                    name: NSApplication.willTerminateNotification,
                    object: nil
                ) { [weak self] in
                    MainActor.assumeIsolated {
                        self?.localAPIServer.stopForTermination()
                        self?.releaseAppRunArbiterIfNeeded()
                    }
                }
            }
        #endif
    }

    /// The app's own instance, over the real Application Support directory.
    /// Under XCTest on macOS, every hosted test sees the same reference Mac
    /// (32 GB, MLX GPU) rather than whichever machine happens to run the suite.
    /// The product never sets `XCTestConfigurationFilePath`, so a shipping
    /// launch always falls through to `DeviceProfile.current()`.
    static var testHostDeviceProfile: DeviceProfile? {
        #if os(macOS)
            let environment = ProcessInfo.processInfo.environment
            guard environment["XCTestConfigurationFilePath"] != nil
                || environment["XCTestBundlePath"] != nil
            else { return nil }
            return DeviceProfile(
                platform: .macOS,
                processMemoryBudgetBytes: 34_359_738_368,
                hasMLXGPU: true,
                hasIncreasedMemoryLimitEntitlement: false)
        #else
            return nil
        #endif
    }

    /// What this device's GPU keeps resident: the smaller of Metal's
    /// recommended working set and MLX's memory limit, read once on first
    /// use. The memory dial holds routed experts only under it. Hosted tests
    /// get the reference Mac's own reading instead, for the reason
    /// ``testHostDeviceProfile`` exists.
    static var residencyCeilingBytes: UInt64? { residencyLimits.residencyCeilingBytes }

    /// This device's GPU limits, read once on first use, and the reference
    /// Mac's in hosted tests on either platform, so a test never asks the
    /// device. A simulator
    /// and a process without a Metal device read ``GPUResidencyLimits/withoutResidency``,
    /// which holds no routed expert.
    nonisolated static let residencyLimits: GPUResidencyLimits = {
        let environment = ProcessInfo.processInfo.environment
        if environment["XCTestConfigurationFilePath"] != nil
            || environment["XCTestBundlePath"] != nil
        {
            return testHostResidencyLimits
        }
        return GPUResidencyLimits.current()
    }()

    /// ``residencyLimits``' largest buffer, which decides which routed-expert
    /// parts a ladder offers.
    nonisolated static var residencyMaximumBufferBytes: UInt64? { residencyLimits.maximumBufferBytes }

    /// The 32 GB reference Mac's limits (an M1 Pro, read 2026-12-05):
    /// `recommendedMaxWorkingSetSize` 26,800,603,136 B (its MLX limit is 1.5
    /// times that) and `maxBufferLength` 20,100,448,256 B.
    nonisolated static let testHostResidencyLimits = GPUResidencyLimits(
        recommendedWorkingSetBytes: testHostResidencyCeilingBytes,
        mlxMemoryLimitBytes: testHostResidencyCeilingBytes * 3 / 2,
        maximumBufferBytes: 20_100_448_256)

    /// `recommendedMaxWorkingSetSize` as the 32 GB reference Mac of
    /// ``testHostDeviceProfile`` reports it (an M1 Pro, read 2026-12-05);
    /// its MLX limit is 1.5 times that, so this is the smaller of the two.
    nonisolated static let testHostResidencyCeilingBytes: UInt64 = 26_800_603_136

    static func live(
        userDefaults: UserDefaults = .standard,
        catalogService: ModelCatalog? = nil,
        catalogCache: (any CatalogCache)? = nil,
        conversationFactory: () throws -> ConversationStore = {
            try .applicationSupport()
        },
        downloadServicesFactory: ((any StorageManaging) throws -> AppDownloadServices)? = nil,
        storageFactory: () -> any StorageManaging = { StorageManager() },
        startDiscovery: Bool = true,
        /// Where Hugging Face's metadata comes from: the Hub when nil. A
        /// Debug launch may serve recorded answers (`RecordedHubTransport`);
        /// downloads always go to the Hub.
        hubTransport: (any HTTPTransport)? = nil
    ) -> AppModel {
        _ = ProcessFileLimit.raiseIfNeeded()
        let effectiveCatalogCache: (any CatalogCache)? =
            catalogCache ?? (catalogService == nil ? FileCatalogCache.default : nil)
        let loadedCache = effectiveCatalogCache.flatMap {
            Self.loadProductCatalogCache($0, userDefaults: userDefaults)
        }
        let cachedSnapshot = loadedCache?.snapshot
        // With no saved catalogue this used to launch under a snapshot holding
        // no models at all, which is not the neutral starting point it looks
        // like: discovery still ran, and an empty snapshot has a descriptor for
        // nothing, so every question it put to the verification ledger arrived
        // with no repository at all. On 2026-08-15 that erased complete
        // evidence for 1.7 TB of artifacts whose files had not moved a byte.
        //
        // The bundled catalogue is the recognition table this build was
        // compiled with. It is deliberately not publication evidence — while it
        // is the snapshot in hand the Models storefront renders no rows
        // (`catalogEntriesForPresentation`) and the remote browser lists none
        // (`publishedModelsForPresentation`) — but it is enough to name what is
        // already on the disk, which is what a scan needs and what the ledger
        // is entitled to be asked with.
        let bundledRecognition = ProductCatalogPolicy.applying(to: ModelCatalog.bundled)
        let initialResolvedCatalogIDs: Set<ModelID> =
            cachedSnapshot.map { Set($0.models.map(\.id)) } ?? []
        let initialPublishedModels: [PublishedModelReference] =
            cachedSnapshot.map(Self.publishedReferences(from:)) ?? []
        let initialSnapshot =
            cachedSnapshot.map {
                Self.mergingBundledRecognition(into: $0, bundled: bundledRecognition)
            } ?? bundledRecognition
        let catalogService = catalogService
            ?? hubTransport.map {
                ModelCatalog(
                    live: HuggingFaceCatalogSource(transport: $0),
                    bundled: bundledRecognition, cache: effectiveCatalogCache)
            }
        let shouldLoadPublishedModels =
            cachedSnapshot == nil || loadedCache?.needsPublishedRefresh == true
        let storage = storageFactory()
        AppStorageMigrations.removeLegacyGlobalDownloadDestination(from: storage)
        let downloadServices: AppDownloadServices
        do {
            downloadServices = try downloadServicesFactory?(storage)
                ?? .persistent(storage: storage)
        } catch {
            // A resumable transfer without durable state is not resumable.
            // Keep the feature unavailable and name the setup error rather
            // than quietly substituting /tmp or an in-memory store.
            downloadServices = .unavailable(String(describing: error))
        }
        let conversations = ConversationPersistence.open(conversationFactory)
        // Built here rather than inside the initializer's default, because
        // this is the only launch that should ever touch the notification
        // centre: a hosted test bundle must not ask the operator for
        // permission to post about work it is not doing.
        let announcer = UserNotificationAnnouncer()
        let qwen4 = Qwen4Binding(
            transport: hubTransport ?? URLSessionTransport(), defaults: userDefaults)
        let installed = InstalledModels(
            storage: storage, catalog: initialSnapshot,
            ledger: UserDefaultsVerificationLedger(defaults: userDefaults),
            checkpoints: UserDefaultsVerificationCheckpointStore(defaults: userDefaults),
            backgroundWork: VerificationBackgroundWorkFactory.make(),
            announcer: announcer,
            applicationIsFrontmost: VerificationAnnouncementPolicy.applicationIsFrontmost,
            treeTransport: hubTransport ?? URLSessionTransport())
        // Nothing is pre-marked ready and nothing is seeded. The catalog and
        // discovery are MinirunKit's. Product runtimes are assembled from
        // independent verified providers. K3 and V4 are complete on arm64;
        // every provider still needs a scan-backed fully verified rooted
        // artifact before it can prepare.
        // A mock that hands the
        // launched app a verified 1.56 TB artifact it never looked for makes
        // the one screen that must not lie — is this model here — into a
        // fixture. What is on the disk comes from the scan or from nowhere.
        let model = AppModel(
            catalogSnapshot: initialSnapshot,
            initialPublishedModels: initialPublishedModels,
            initialResolvedCatalogIDs: initialResolvedCatalogIDs,
            recognitionFallback: bundledRecognition,
            catalogService: catalogService, catalogCache: effectiveCatalogCache,
            runtimes: .product,
            store: conversations.store,
            conversationStorageError: conversations.error, userDefaults: userDefaults,
            storage: storage,
            verificationLedger: UserDefaultsVerificationLedger(defaults: userDefaults),
            downloadServices: downloadServices,
            installed: installed,
            seedRecordedRuns: false, startDiscovery: startDiscovery,
            qwen4: qwen4)
        model.downloadContinuation = DownloadBackgroundContinuationFactory.make()
        model.bindQwen4Publication()
        // A tap on the completion notification lands on the page that shows
        // the copy it is about. Wired at launch, because a tap may be what
        // launched this process.
        announcer.onOpenModels = { [weak model] in model?.openSettings(.models) }
        announcer.activate()
        Task { await model.restoreDownloads() }
        // A previously resolved, fully verified local model remains usable
        // offline indefinitely. With no cache, launch asks only for the fast
        // repository index; complete trees are resolved lazily for local rows
        // or a model the operator opens. Opening an ordinary chat never starts
        // Hugging Face work, and cache age alone never starts a tree walk.
        if shouldLoadPublishedModels {
            Task { await model.refreshPublishedModels() }
        }
        if model.conversations.isEmpty { _ = model.newConversation() }
        model.destination = model.conversations.first.map { .conversation($0.id) } ?? .chats
        model.applyStartOverride()
        #if os(macOS)
            model.localAPIServer.startIfEnabled()
        #endif
        DeviceCapabilityProbe.recordAtLaunchIfNeeded()
        return model
    }

    private struct LoadedCatalogCache {
        let snapshot: ModelCatalogSnapshot
        let needsPublishedRefresh: Bool
    }

    private static let lastRefreshedBundledReposKey = "minirun.catalog.lastRefreshedBundledRepos"

    private static var bundledRecognizedReposFingerprint: String {
        HuggingFaceCatalogSource.recognizedRepos.keys
            .map { repoID -> String in
                let lowered = repoID.lowercased()
                let pinned = ModelCatalog.bundled.models.first {
                    $0.source.repo?.repoID.caseInsensitiveCompare(repoID) == .orderedSame
                }?.source.repo?.revision ?? ""
                return pinned.isEmpty ? lowered : "\(lowered)@\(pinned)"
            }
            .sorted()
            .joined(separator: "\n")
    }

    /// Whether a cached descriptor holds an earlier commit listed in
    /// ``RetainedPublications/earlierCommits`` while this build's bundled
    /// catalogue already pins a newer commit of the same repository.
    private static func isStaleEarlierCommitCacheEntry(_ descriptor: ModelDescriptor) -> Bool {
        guard let cachedRepo = descriptor.source.repo,
            let bundledRepo = ModelCatalog.bundled.descriptor(descriptor.id)?.source.repo,
            cachedRepo.repoID.caseInsensitiveCompare(bundledRepo.repoID) == .orderedSame,
            cachedRepo.revision != bundledRepo.revision
        else { return false }
        return RetainedPublications.earlierCommits.contains { retained in
            retained.model == descriptor.id
                && retained.isRepository(cachedRepo.repoID)
                && retained.pinnedRevision == cachedRepo.revision
        }
    }

    /// The product accepts only a previous successful Hugging Face response as
    /// launch authority. Older builds could write bundled fixtures into this
    /// slot, so loading the file is not by itself enough to make rows visible.
    private static func loadProductCatalogCache(
        _ cache: any CatalogCache, userDefaults: UserDefaults
    ) -> LoadedCatalogCache? {
        guard let cached = try? cache.load(),
            cached.origin == .live || cached.origin == .cached
        else { return nil }
        let reconciled = ProductCatalogPolicy.applying(to: cached).labelled(.cached)
        let promotedUnrecognized = cached.models.contains { raw in
            guard ProductCatalogPolicy.includes(raw) else { return false }
            let recognized = raw.carryingThisBuildsRecognition()
            return recognized.id != raw.id
                || recognized.architecture != raw.architecture
                || recognized.layout != raw.layout
        }
        let filteredModels = reconciled.models.filter { !Self.isStaleEarlierCommitCacheEntry($0) }
        let evictedEarlierCommit = filteredModels.count != reconciled.models.count
        let upgraded = evictedEarlierCommit
            ? ModelCatalogSnapshot(
                schemaVersion: reconciled.schemaVersion,
                generatedAt: reconciled.generatedAt,
                origin: reconciled.origin,
                models: filteredModels,
                retained: reconciled.retained)
            : reconciled
        if promotedUnrecognized || evictedEarlierCommit {
            // Persist the reconciled snapshot so subsequent launches read the
            // upgraded recognition directly from disk instead of staying stale
            // or repeating launch-time Hugging Face work.
            try? cache.save(upgraded)
        }
        let cachedRepos = Set(
            upgraded.models.compactMap { $0.source.repo?.repoID.lowercased() })
        let recognizedBundledRepos = Set(
            HuggingFaceCatalogSource.recognizedRepos.keys.map { $0.lowercased() })
        let missingBundledRepo = !recognizedBundledRepos.isSubset(of: cachedRepos)
        let containsRetiredRepo = upgraded.models.contains { descriptor in
            guard let repoID = descriptor.source.repo?.repoID else { return false }
            return Self.isRetiredPublicationRepository(repoID)
        }
        let missingBundledNeedsOneTimeRefresh =
            missingBundledRepo
            && userDefaults.string(forKey: Self.lastRefreshedBundledReposKey)
                != Self.bundledRecognizedReposFingerprint
        return LoadedCatalogCache(
            snapshot: upgraded,
            needsPublishedRefresh:
                promotedUnrecognized || evictedEarlierCommit
                || missingBundledNeedsOneTimeRefresh || containsRetiredRepo)
    }

    /// A recent saved catalog normally prevents launch-time network work. One
    /// exception is observable without guessing: a recognized local artifact
    /// contains more product files or bytes than that saved immutable tree.
    /// This happens when the owner updates the repository and then updates a
    /// local copy. Refresh metadata once so the copy can be verified against
    /// the new publication; opening an ordinary chat still performs no HF I/O.
    static func cachedCatalogNeedsRefresh(
        snapshot: ModelCatalogSnapshot, report: DiscoveryReport
    ) -> Bool {
        guard snapshot.origin == .cached else { return false }
        for location in report.locations where location.isMounted {
            for artifact in location.artifacts {
                // The publication this copy answers to: a 1017 copy of V4.1
                // is measured against its own tree, not against 1214's.
                guard !artifact.metadataOverflowed, let id = artifact.model,
                    let descriptor = snapshot.publication(for: id, index: artifact.index)
                else { continue }
                if artifact.fileCount > descriptor.totalFileCount
                    || artifact.bytesOnDisk > descriptor.totalBytes
                {
                    return true
                }
            }
        }
        return false
    }

    private func handleDiscoveryReport(_ report: DiscoveryReport) {
        refreshQwen4Ladder()
        refreshGGMLLadders()
        // A newly verified copy is the first moment its ladder can be read,
        // and the dial needs it before any run: the default preset for a new
        // chat is a position on that ladder.
        refreshDeepSeekLadders()
        #if os(macOS)
            syncLocalAPIServerModels()
        #endif
        schedulePublishedResolutionForLocalModels(in: report)
        guard !didRequestPublishedRefreshForLocalDivergence,
            !isRefreshingPublishedForLocalDivergence,
            !isRefreshingPublishedModels,
            Self.cachedCatalogNeedsRefresh(snapshot: snapshot, report: report)
        else { return }
        isRefreshingPublishedForLocalDivergence = true
        Task { @MainActor [weak self] in
            guard let self else { return }
            defer { self.isRefreshingPublishedForLocalDivergence = false }
            await self.refreshPublishedModels()
            if self.publishedModelsOrigin == .live, self.catalogError == nil {
                self.didRequestPublishedRefreshForLocalDivergence = true
            }
        }
    }

    /// Bind Qwen4's publication: fetch its tree and add its entry to the
    /// catalogue. An entry a previous launch built from that tree joins at
    /// once, as a saved catalogue does, and the fetch replaces it.
    func bindQwen4Publication() {
        guard let binding = qwen4, Qwen4Publication.published != nil,
            !binding.isPreparing
        else { return }
        if binding.descriptor != nil {
            applyCatalog(snapshot, replacingPublishedModels: false, updatingResolvedIDs: false)
        } else {
            modelsAwaitingBinding.insert(.qwen4_35BA3B)
        }
        binding.isPreparing = true
        Task { @MainActor [weak self] in
            defer {
                binding.isPreparing = false
                self?.modelsAwaitingBinding.remove(.qwen4_35BA3B)
            }
            do {
                try await binding.bindPublication()
                guard let self else { return }
                self.applyCatalog(
                    self.snapshot, replacingPublishedModels: false, updatingResolvedIDs: false)
            } catch {
                binding.noteRefusal(error)
            }
        }
    }

    /// Qwen4 container models (`oQ4e-mtp` and `oQ3e-mtp`) served by
    /// ``Qwen4DecodeRunner`` and ``Qwen4DialLadder``.
    static let qwen4ContainerModels: [ModelID] = [.qwen4_35BA3B, .qwen4_35BA3B_oQ3e]

    static func isQwen4ContainerModel(_ id: ModelID) -> Bool {
        id == .qwen4_35BA3B || id == .qwen4_35BA3B_oQ3e
    }

    /// Read each Qwen4 container model's ladder off its verified copy on disk,
    /// once: the container's configuration and manifest, which complete
    /// verification already covered, and no payload byte.
    private func refreshQwen4Ladder() {
        for id in Self.qwen4ContainerModels {
            guard preparedQwen4Ladders[id] == nil,
                let runtime = runtimes.runtime(for: id),
                let artifact = try? installed.runnableArtifactReference(
                    for: id, matching: runtime.accepts),
                let authority = artifact.runtimeAuthority,
                let container = try? Qwen4ProductArtifact.openContainer(
                    authority,
                    source: Qwen4ProductArtifact.defaultSource(for: id),
                    publication: Qwen4ProductArtifact.defaultPublication(for: id),
                    model: id),
                let ladder = try? Qwen4DialLadder(container: container)
            else { continue }
            preparedQwen4Ladders[id] = ladder
        }
    }

    /// Effective GPU residency ceiling for GGML ladders and runners. Treats a
    /// reported `0` (for example on iOS Simulator) as unbounded (`nil`),
    /// mirroring ``qwen4ResidencyCeilingBytes``.
    static var ggmlResidencyCeilingBytes: UInt64? {
        guard let ceiling = residencyCeilingBytes, ceiling > 0 else { return nil }
        return ceiling
    }

    /// Read each verified GGML GSQ-RCO container's ladder off disk once: only
    /// `config.json` and `manifest.json` beneath rooted verification authority.
    private func refreshGGMLLadders() {
        let ceiling = Self.ggmlResidencyCeilingBytes
        for id in [ModelID.qwen4_35BA3B_GSQRCO, ModelID.deepseekV41Flash_GSQRCO] {
            guard preparedGGMLLadders[id] == nil,
                let runtime = runtimes.runtime(for: id),
                let artifact = try? installed.runnableArtifactReference(
                    for: id, matching: runtime.accepts),
                let authority = artifact.runtimeAuthority
            else { continue }
            if id == .qwen4_35BA3B_GSQRCO,
                let container = try? Qwen4GGMLProductArtifact.openContainer(authority),
                let ladder = try? GGMLDialLadder(
                    container: container,
                    policy: Qwen4GGMLProductRuntimeProvider.policy(
                        residencyCeilingBytes: ceiling),
                    residencyCeilingBytes: ceiling)
            {
                preparedGGMLLadders[id] = ladder
            } else if id == .deepseekV41Flash_GSQRCO,
                let container = try? DeepSeekV41GGMLProductArtifact.openContainer(authority),
                let ladder = try? GGMLDialLadder(
                    container: container,
                    policy: DeepSeekV41GGMLProductRuntimeProvider.policy(
                        residencyCeilingBytes: ceiling),
                    residencyCeilingBytes: ceiling)
            {
                preparedGGMLLadders[id] = ladder
            }
        }
    }

    /// A fail-closed model for an unsafe visual-review request. It is capable
    /// only of backing the dedicated refusal screen: no persistent defaults,
    /// conversation directory, bookmark ledger, volume discovery or runtime is
    /// opened while this instance exists.
    static func refusingUnsafeReviewLaunch(
        userDefaults: UserDefaults = .standard
    ) -> AppModel {
        let storage = EphemeralPreviewStorage()
        let snapshot = ModelCatalogSnapshot(
            generatedAt: .distantPast, origin: .bundled, models: [])
        let report = DiscoveryReport(locations: [], scannedAt: Date())
        let installed = InstalledModels(
            storage: storage,
            catalog: snapshot,
            ledger: InMemoryVerificationLedger(),
            initialReport: report)
        let assessments = VolumeAssessments(
            storage: storage, ledger: InMemoryAssessmentLedger())
        return AppModel(
            catalogSnapshot: snapshot,
            catalogService: ModelCatalog(bundled: snapshot, cache: nil),
            allowsLiveCatalogRefresh: false,
            runtimes: ModelRuntimeRegistry(),
            store: .ephemeral(),
            userDefaults: userDefaults,
            persistsDefaults: false,
            storage: storage,
            downloadServices: .unavailable(
                "downloads are disabled while review mode cannot open"),
            launchRefusal: LaunchRefusal(),
            installed: installed,
            assessments: assessments,
            seedRecordedRuns: false,
            startDiscovery: false)
    }

    /// Where a launch may be told to start, for review.
    ///
    /// `-MinirunStart Settings` on the command line opens Settings on its
    /// list and a page's name (`Models`, `Storage`) opens that page; `-MinirunPanel none` opens a conversation with no side panel, and
    /// any other value names one. It exists because this project's rule is that
    /// a screen is verified
    /// by looking at it, and a reviewer capturing four sections should not have
    /// to click their way to each one. It reads directly from
    /// `ProcessInfo.arguments`, never from a defaults domain:
    /// nothing here can change where an ordinary double-click opens the app.
    private func applyStartOverride(
        arguments: [String] = ProcessInfo.processInfo.arguments,
        allowsStorageOverride: Bool = true
    ) {
        #if DEBUG
            // `-MinirunAddLocation /Volumes/K3NVME` registers a folder through
            // exactly the call the folder picker makes, so the add, the grant,
            // the immediate scan and the persistence of all three can be
            // exercised from a script. DEBUG only, and it cannot grant more
            // than the picker could: the sandbox decides whether the bookmark
            // mints, and a refusal shows up on screen like any other.
            if allowsStorageOverride,
                let path = MinirunLaunchArguments.value(
                    for: "-MinirunAddLocation", in: arguments)
            {
                installed.addLocation(URL(fileURLWithPath: path, isDirectory: true))
            }
        #endif
        if let raw = MinirunLaunchArguments.value(for: "-MinirunPanel", in: arguments) {
            conversationPanel = ConversationPanel.allCases.first {
                $0.rawValue.caseInsensitiveCompare(raw) == .orderedSame
            }
        }
        guard
            let raw = MinirunLaunchArguments.value(for: "-MinirunStart", in: arguments)
        else { return }
        if raw.caseInsensitiveCompare("Chats") == .orderedSame {
            destination = .chats
            return
        }
        if raw.caseInsensitiveCompare("Settings") == .orderedSame {
            openSettingsRoot()
            return
        }
        guard
            let section = SettingsSection.allCases.first(where: {
                $0.rawValue.caseInsensitiveCompare(raw) == .orderedSame
            })
        else { return }
        openSettings(section)
    }

    #if DEBUG
        /// The state a reviewer should land in: K3 present and verified, so a
        /// conversation and its instruments are one keystroke away, and the
        /// other published containers not yet downloaded, so the empty and
        /// download paths are too. The factory is absent from Release builds.
        static func preview(
            userDefaults: UserDefaults = .standard, model id: ModelID = .kimiK3,
            device: DeviceProfile? = nil, opensAChat: Bool = true
        ) -> AppModel {
            let storage = EphemeralPreviewStorage()
            let installed = previewInstalledModels(
                model: id, snapshot: CatalogFixtures.productPreviewSnapshot,
                storage: storage, preservesInitialReportOnScan: true)
            let assessments = VolumeAssessments(
                storage: storage, ledger: InMemoryAssessmentLedger())
            let entries = CatalogFixtures.productPreview
            let snapshot = CatalogFixtures.productPreviewSnapshot
            // `-MinirunReviewPace 1` writes the sample reply at the phone's
            // pace (half of it otherwise), for a test that watches a reply
            // it sent itself: the screen is not behind the runner, and the
            // faster reply is over before a test has opened a panel.
            var shape = Qwen4ReviewRun()
            if let pace = userDefaults.object(forKey: "MinirunReviewPace") as? String,
                let scale = Double(pace), scale > 0
            {
                shape.wallScale = scale
            }
            let model = AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                catalogService: ModelCatalog(
                    live: MockCatalogSource(latency: .zero),
                    bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                runtimes: .preview(entries: entries, qwen4Shape: shape),
                store: .ephemeral(),
                userDefaults: userDefaults,
                persistsDefaults: false,
                storage: storage,
                downloadServices: .preview(entries: entries),
                installed: installed,
                assessments: assessments,
                device: device,
                seedRecordedRuns: false,
                startDiscovery: false)
            model.download(id)?.markReadyForPreview()
            // The product reads Qwen4's ladder off the verified container; the
            // fixture has none, so it states the publication's.
            if id == .qwen4_35BA3B, let ladder = try? CatalogFixtures.qwen4PreviewLadder() {
                model.previewQwen4Ladder(ladder, for: .qwen4_35BA3B)
            } else if id == .qwen4_35BA3B_oQ3e,
                let ladder = try? CatalogFixtures.qwen4OQ3EPreviewLadder()
            {
                model.previewQwen4Ladder(ladder, for: .qwen4_35BA3B_oQ3e)
            }
            if opensAChat { _ = model.newConversation() }
            model.destination = model.conversations.first.map { .conversation($0.id) } ?? .chats
            return model
        }

        /// A launch-only review fixture. It uses the same explicit preview
        /// dependencies as SwiftUI previews, but its conversations and defaults
        /// are non-persistent and it never accepts the storage-location override.
        static func visualReviewPreview(
            arguments: [String], userDefaults: UserDefaults = .standard
        ) -> AppModel {
            if let raw = MinirunLaunchArguments.value(for: "-MinirunReviewState", in: arguments) {
                // A state the fixture does not know is a malformed review
                // request, refused like any other.
                guard let state = ReviewState(rawValue: raw) else {
                    return refusingUnsafeReviewLaunch(userDefaults: userDefaults)
                }
                let model = reviewFixture(
                    state, arguments: arguments, userDefaults: userDefaults, keepsRunRecords: true)
                model.reviewKeepsInstrumentsClosed = !Self.reviewOpensInstrumentsAfterReply(arguments)
                return model
            }
            // `-MinirunReviewModel deepseek-v41-flash` installs that model
            // instead of K3, starts with no chats (a first launch) and lets the
            // model page offer New chat; `-MinirunReviewProcessLimit 6442450944`
            // plans as a device whose system reports that per-process limit
            // (an 8 GB iPhone reports 6 GiB). Both exist to walk the first
            // minutes on a phone in a Simulator, which reports no limit.
            let reviewModel = MinirunLaunchArguments.value(
                for: "-MinirunReviewModel", in: arguments
            ).map(ModelID.init(rawValue:))
            let reviewDevice = MinirunLaunchArguments.value(
                for: "-MinirunReviewProcessLimit", in: arguments
            ).flatMap(UInt64.init).map(Self.reviewDevice(processLimitBytes:))
            let model = preview(
                userDefaults: userDefaults, model: reviewModel ?? .kimiK3,
                device: reviewDevice, opensAChat: reviewModel == nil)
            model.reviewOffersChatOnPreviewRuntime = reviewModel != nil
            model.visualReviewNotice = reviewNotice
            model.reviewHidesBand = Self.reviewHidesBand(arguments)
            model.reviewKeepsInstrumentsClosed = !Self.reviewOpensInstrumentsAfterReply(arguments)
            model.applyStartOverride(arguments: arguments, allowsStorageOverride: false)
            return model
        }

        static func reviewHidesBand(_ arguments: [String]) -> Bool {
            MinirunLaunchArguments.value(for: "-MinirunReviewBand", in: arguments)?
                .caseInsensitiveCompare("NO") == .orderedSame
        }

        /// `-MinirunReviewInstrumentsAfterReply YES`.
        static func reviewOpensInstrumentsAfterReply(_ arguments: [String]) -> Bool {
            MinirunLaunchArguments.value(for: "-MinirunReviewInstrumentsAfterReply", in: arguments)?
                .caseInsensitiveCompare("YES") == .orderedSame
        }

        /// The profile of an iPhone or iPad whose system reports
        /// `processLimitBytes`, planned through the same policy a device uses.
        static func reviewDevice(processLimitBytes: UInt64) -> DeviceProfile {
            MinirunDeviceProfile.resolve(
                base: DeviceProfile(
                    platform: .iOS, processMemoryBudgetBytes: processLimitBytes,
                    hasMLXGPU: true, hasIncreasedMemoryLimitEntitlement: true,
                    processLimitBytes: processLimitBytes))
        }

        /// An explicit fixture for previews and App tests. Production cannot
        /// call this because the helper is not compiled into Release.
        static func previewInstalledModels(
            model id: ModelID,
            snapshot: ModelCatalogSnapshot = ModelCatalog.bundled,
            verification: ArtifactVerification = .fullyVerified,
            storage: any StorageManaging = StorageManager(),
            preservesInitialReportOnScan: Bool = false
        ) -> InstalledModels {
            previewInstalledModels(
                models: [id], snapshot: snapshot, verification: verification, storage: storage,
                preservesInitialReportOnScan: preservesInitialReportOnScan)
        }

        static func previewInstalledModels(
            models ids: [ModelID],
            snapshot: ModelCatalogSnapshot = ModelCatalog.bundled,
            verification: ArtifactVerification = .fullyVerified,
            storage: any StorageManaging = StorageManager(),
            preservesInitialReportOnScan: Bool = false
        ) -> InstalledModels {
            let locationPath = "/Volumes/MINIRUN-PREVIEW"
            let now = Date()
            let artifacts = ids.compactMap { id -> DiscoveredArtifact? in
                guard
                    let descriptor = snapshot.descriptor(id)
                        ?? ModelCatalog.bundled.descriptor(id)
                else { return nil }
                return DiscoveredArtifact(
                    rootPath: "\(locationPath)/\(id.rawValue)",
                    locationPath: locationPath,
                    index: .unreadable,
                    model: id,
                    displayName: descriptor.compactName,
                    bytesOnDisk: descriptor.totalBytes,
                    fileCount: descriptor.totalFileCount,
                    expectedFileCount: descriptor.totalFileCount,
                    expectedBytes: descriptor.totalBytes,
                    verification: verification,
                    verifiedAt: verification == .unverified ? nil : now,
                    scannedAt: now)
            }
            let report = DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: locationPath,
                        displayName: "MINIRUN-PREVIEW",
                        isMounted: true,
                        storageKey: nil,
                        artifacts: artifacts,
                        unreadable: [:],
                        scannedAt: now)
                ],
                scannedAt: now)
            return InstalledModels(
                storage: storage,
                catalog: snapshot,
                ledger: InMemoryVerificationLedger(),
                initialReport: report,
                scanOperation: preservesInitialReportOnScan ? { _, _, _ in report } : nil)
        }
    #endif

    // MARK: - Conversations

    /// `turnsInstrumentsOn`: this launch takes the schema step that turns
    /// Show Instruments on in an iPhone's chats
    /// (``turnsStoredChatsInstrumentsOn(decodedStoredDefaults:storedSchema:on:)``).
    private func loadConversations(recoveredAt: Date, turnsInstrumentsOn: Bool) {
        let result = conversationStore.load()
        var restored = result.conversations
        let legacyDraftSwitch = Qwen4MTPSetting.isEnabled(in: userDefaults)
        for index in restored.indices {
            var recovered = restored[index]
            let migrated = Self.migrateK3Conversation(
                &recovered, to: K3ProductMemoryBudget.currentPolicy)
            let migratedV41 = Self.migrateDeepSeekV41Conversation(
                &recovered, to: DeepSeekV41ProductMemoryBudget.currentPolicy)
            let migratedDraft = Self.migrateDraftAhead(
                &recovered, legacySwitch: legacyDraftSwitch)
            let migratedInstruments =
                turnsInstrumentsOn && Self.migrateInstrumentsAfterReply(&recovered)
            let interrupted = recovered.recordInterruptedReplyIfNeeded(at: recoveredAt)
            guard migrated || migratedV41 || migratedDraft || migratedInstruments || interrupted
            else { continue }

            if conversationStore.isPersistent {
                do {
                    // ConversationStore writes one complete document with
                    // `.atomic`; publish the recovered value in memory only
                    // after that durable replacement succeeds.
                    try conversationStore.save(recovered)
                    restored[index] = recovered
                } catch {
                    conversationWriteError =
                        "The recovered chat could not be saved: \(error)"
                }
            } else {
                restored[index] = recovered
            }
        }
        conversations = restored.sorted { $0.updatedAt > $1.updatedAt }
        conversationLoadFailures = result.failures
        // A conversation that failed to decode is still somebody's: its file
        // is not an orphan until the document is gone.
        var kept = Set(conversations.map(\.id))
        for failure in result.failures {
            if let id = UUID(uuidString: String(failure.filename.dropLast(".json".count))) {
                kept.insert(id)
            }
        }
        conversationSessions.removeOrphans(keeping: kept)
        if let runTraceDirectory {
            RunTraceRecorder.removeOrphans(in: runTraceDirectory, keeping: kept)
            RunTraceRecorder.removeUnrequestedTokenIDs(in: runTraceDirectory)
        }
    }

    /// A chat stored before it kept its own Draft ahead ran under the
    /// Development page's switch (``Qwen4MTPSetting``, read for every turn:
    /// on unless it was turned off). It keeps what it had: the switch's value
    /// at this load is written into the chat, which owns it from then on.
    /// Returns whether the chat changed.
    @discardableResult
    static func migrateDraftAhead(
        _ conversation: inout Conversation, legacySwitch: Bool
    ) -> Bool {
        guard conversation.settings.draftsAhead == nil else { return false }
        conversation.settings.draftsAhead = legacySwitch
        return true
    }

    /// One-time compatibility for conversations created before the iOS K3
    /// policy existed. The exact former automatic budget is recognizable, and
    /// it moves to the iOS floor with the reply that floor is priced for;
    /// every other stated budget and reply remains the operator's, and a reply
    /// its budget does not hold is refused at preparation with the budget it
    /// needs. The token ceiling is a hard runtime capability and is therefore
    /// constrained for every K3 turn.
    @discardableResult
    static func migrateK3Conversation(
        _ conversation: inout Conversation, to policy: K3ProductMemoryBudget.Policy
    ) -> Bool {
        guard policy.isExperimental, conversation.settings.model == .kimiK3 else {
            return false
        }
        var changed = false
        if conversation.settings.memoryBudgetBytes
            == K3ProductMemoryBudget.macOSProductPolicy.minimumBudgetBytes
        {
            conversation.settings.memoryBudgetBytes = policy.minimumBudgetBytes
            conversation.settings.maximumNewTokens = min(
                conversation.settings.maximumNewTokens, policy.defaultNewTokens)
            changed = true
        }
        if conversation.settings.maximumNewTokens > policy.maximumNewTokens {
            conversation.settings.maximumNewTokens = policy.maximumNewTokens
            changed = true
        }
        return changed
    }

    /// The same one-time compatibility for DeepSeek V4.1, and for the same
    /// reason the K3 one exists: a conversation written before this platform
    /// had a policy carries the **other** platform's floor.
    ///
    /// It is not hypothetical. The owner's iPhone was killed by Jetsam in
    /// prefill carrying `memoryBudgetBytes = 3400000000` — the Mac floor —
    /// after the iOS floor had already shipped at 1.9 GB, because the number
    /// was seeded into that chat by an earlier build and nothing ever revisited
    /// it. A budget is a statement the operator can make, so only the **exact**
    /// former automatic floor is recognized and rewritten; any other number is
    /// a choice and is left alone, even when it is larger.
    ///
    /// The reply length is not touched: since 2026-12-05 V4.1's length is
    /// what a run's memory plan admits at its budget, not a platform constant,
    /// so a stored limit is the operator's choice like any other.
    @discardableResult
    static func migrateDeepSeekV41Conversation(
        _ conversation: inout Conversation,
        to policy: DeepSeekV41ProductMemoryBudget.Policy
    ) -> Bool {
        guard conversation.settings.model == .deepseekV41Flash else { return false }
        let other = policy.isExperimental
            ? DeepSeekV41ProductMemoryBudget.macOSProductPolicy
            : DeepSeekV41ProductMemoryBudget.iOSProductPolicy
        var changed = false
        // The other platform's floor, and the Mac floor before 2026-12-04
        // (3.4 GB), which the Mac now refuses below its 3.41 GB floor.
        let formerFloors = DeepSeekV41ProductMemoryBudget.formerMacMinimumBudgetBytes
            .union([other.minimumBudgetBytes])
        if formerFloors.contains(conversation.settings.memoryBudgetBytes),
            conversation.settings.memoryBudgetBytes != policy.minimumBudgetBytes
        {
            conversation.settings.memoryBudgetBytes = policy.minimumBudgetBytes
            changed = true
        }
        return changed
    }

    func conversation(_ id: UUID) -> Conversation? {
        conversations.first { $0.id == id }
    }

    var selectedConversation: Conversation? {
        guard case .conversation(let id) = destination else { return nil }
        return conversation(id)
    }

    /// The model a new chat starts with: the stated default when it can run,
    /// otherwise a model that can. Nil only when nothing on this device can
    /// run a chat.
    ///
    /// A default that cannot run is not a default. On 0.7 the catalogue's
    /// default stayed Kimi K3 on a phone that held only a verified DeepSeek
    /// V4.1: General said "Model unavailable", ⌘N on an iPad keyboard was
    /// disabled, and the Mac's New chat did nothing. The stated choice is kept
    /// (it comes back the moment its copy is verified); every New chat uses
    /// this, and General shows it.
    var newChatModel: ModelID? {
        if case .ready(let model) = chatReadiness { return model }
        return nil
    }

    /// Creates a conversation from the current defaults, with the model a new
    /// chat starts with (`newChatModel`). This copy is the whole of the
    /// inheritance — afterwards the conversation owns its settings.
    @discardableResult
    func newConversation() -> UUID? {
        newConversation(modelID: newChatModel ?? defaults.model)
    }

    /// The first-run and empty-state action. The same as `newConversation()`,
    /// kept by name for the surfaces that call it.
    @discardableResult
    func newReadyConversation() -> UUID? {
        guard let model = newChatModel else { return nil }
        return newConversation(modelID: model)
    }

    /// Creates a conversation for an explicit model while inheriting every
    /// other new-chat default. A model-detail CTA is a choice for this chat,
    /// not permission to rewrite the operator's global default model.
    @discardableResult
    func newConversation(modelID id: ModelID) -> UUID? {
        guard modelAvailability(for: id).isAvailable, let entry = entry(id),
            let capabilities = capabilities(for: id)
        else {
            return nil
        }
        var settings = defaults.settings(
            for: entry.id,
            // Only reached when nothing is stored for this model, which is the
            // case `defaultPreset` owns: the new chat starts where the dial
            // says a new chat starts.
            fallbackBudget: defaultBudgetPlan(for: entry.id)?.budgetBytes
                ?? entry.memory.requiredMinimumBudgetBytes
                ?? entry.memory.onRecordMinimumBudgetBytes
                ?? entry.memory.arithmeticFloorBytes,
            // A chat should complete a response, not stop after the first BPE
            // token. The runner states the default; where its real ceiling is
            // what the budget holds, the default is a modest reply and the
            // operator can raise it up to that ceiling.
            maximumNewTokens: capabilities.defaultNewTokens,
            draftsAhead: DraftAheadDefault.isOn(on: .current))
        Self.constrain(&settings, to: capabilities)
        // A second New chat lands in the first one rather than beside it.
        if let reusable = reusableEmptyConversationID {
            update(reusable) { $0.settings = settings }
            presentConversation(reusable)
            return reusable
        }
        let conversation = Conversation(settings: settings)
        conversations.insert(conversation, at: 0)
        persist(conversation)
        presentConversation(conversation.id)
        return conversation.id
    }

    /// The chat a second **New chat** lands in instead of creating another one.
    ///
    /// **The rule: reuse the newest empty chat.** A chat is empty when it holds
    /// no turns, carries no unsent draft, still has the name it was born with,
    /// and is not the one a turn is running in. Such a chat is indistinguishable
    /// from the one the action is about to make, so making a second is only a
    /// row in the list that says nothing — and a New chat tap that appeared to
    /// do nothing used to leave one behind every time it was pressed.
    ///
    /// It is the *newest* rather than any empty chat because `conversations` is
    /// ordered newest-updated first, so the newest is the one the person was
    /// just looking at. Reuse restates that chat's settings — a New chat from a
    /// model page is a choice of model, and the reused chat must answer with it
    /// — which is safe precisely because no turn has run under the old ones.
    /// Anything typed, renamed or answered is a used chat and is never touched.
    var reusableEmptyConversationID: UUID? {
        conversations.first(where: isUnusedNewConversation)?.id
    }

    private func isUnusedNewConversation(_ conversation: Conversation) -> Bool {
        guard conversation.messages.isEmpty, !conversation.titleIsCustom,
            Conversation.isUntitled(conversation.title),
            runningConversationID != conversation.id
        else {
            return false
        }
        let draft = drafts[conversation.id] ?? ""
        return draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Every mutation of a conversation goes through here, so persistence is not
    /// something a call site can forget.
    func update(_ id: UUID, _ mutate: (inout Conversation) -> Void) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        let before = conversations[index]
        mutate(&conversations[index])
        if ConversationSessionStore.invalidates(before: before, after: conversations[index]) {
            conversationSessions.delete(id)
        }
        conversations[index].updatedAt = Date()
        persist(conversations[index])
        sortConversations()
    }

    func rename(_ id: UUID, to title: String) {
        update(id) { $0.rename(to: title) }
    }

    func delete(_ id: UUID) {
        if runningConversationID == id { stopTurn() }
        if runningConversationID != id, runSnapshotConversationID == id {
            run.clear()
            runSnapshotConversationID = nil
        }
        conversations.removeAll { $0.id == id }
        if Qwen4HeldConversations.heldConversationID == id.uuidString {
            Qwen4HeldConversations.releaseAll()
        }
        if Qwen4GGMLHeldSessions.heldConversationID == id.uuidString {
            Qwen4GGMLHeldSessions.releaseAll()
        }
        if DeepSeekV41GGMLHeldSessions.heldConversationID == id.uuidString {
            DeepSeekV41GGMLHeldSessions.releaseAll()
        }
        // A turn still stopping may write once more at its release;
        // `recordTurn` removes that file when it lands for a chat that is gone.
        conversationSessions.delete(id)
        if let runTraceDirectory {
            RunTraceRecorder.deleteTraces(in: runTraceDirectory, conversationID: id)
        }
        drafts.removeValue(forKey: id)
        runPreparationErrors.removeValue(forKey: id)
        runPreparationBudgetTargets.removeValue(forKey: id)
        preparedWorkingSetReserves.removeValue(forKey: id)
        do {
            try conversationStore.delete(id)
        } catch {
            conversationWriteError = "\(error)"
        }
        if case .conversation(let selected) = destination, selected == id {
            if let next = conversations.first {
                presentConversation(next.id, bringsChatsToFront: false)
            } else {
                pendingConversationNavigationID = nil
                destination = .chats
            }
        }
    }

    private func persist(_ conversation: Conversation) {
        guard conversationStore.isPersistent else {
            conversationWriteError = conversationStorageError
            return
        }
        do {
            try conversationStore.save(conversation)
            conversationWriteError = nil
        } catch {
            // A transcript that could not be written is a fact the operator
            // needs, not a log line nobody reads.
            conversationWriteError = "\(error)"
        }
    }

    private func sortConversations() {
        conversations.sort { $0.updatedAt > $1.updatedAt }
    }

    // MARK: - Turns

    func isRunning(_ id: UUID) -> Bool {
        runningConversationID == id && run.isRunning
    }

    func isStopping(_ id: UUID) -> Bool {
        runningConversationID == id && run.isStopping
    }

    var hasActiveRun: Bool { run.isRunning }

    /// The controller is global because this build permits one decode at a
    /// time; what it publishes is not. A conversation may observe only the
    /// snapshot it owns.
    func runSnapshot(for id: UUID) -> RunSnapshot {
        runSnapshotConversationID == id ? run.snapshot : RunSnapshot()
    }

    func canStartTurn(in id: UUID) -> Bool {
        #if os(macOS)
            guard !isLocalAPIServerGenerating else { return false }
        #endif
        guard !run.isRunning, let conversation = conversation(id) else { return false }
        return canRun(conversation)
    }

    /// Why this idle conversation cannot start while another one owns the
    /// single runner. The owner's title is the only cross-chat fact exposed;
    /// no token, fault or telemetry crosses with it.
    func runBusyReason(for id: UUID) -> String? {
        runBusyNotice(for: id)?.text
    }

    /// Above the composer while another chat writes its reply. Show opens it.
    func runBusyNotice(for id: UUID) -> UserNotice? {
        #if os(macOS)
            if isLocalAPIServerGenerating {
                return UserNotice("Local server is busy.", action: .stop)
            }
        #endif
        guard run.isRunning, runningConversationID != id else { return nil }
        guard let title = runningConversation?.title else {
            return UserNotice("Another chat is still writing a reply.", action: .show)
        }
        return UserNotice("“\(title)” is still writing a reply.", action: .show)
    }

    func openRunningConversation() {
        guard let id = runningConversationID, conversation(id) != nil else { return }
        openConversation(id)
    }

    func runPreparationError(for id: UUID) -> String? {
        runPreparationErrors[id]
    }

    /// Above the composer after Send could not start a reply. The error is
    /// the detail.
    func runPreparationNotice(for id: UUID) -> UserNotice? {
        guard runPreparationErrors[id] != nil else { return nil }
        return runPreparationNotices[id]
    }

    /// Records why a reply could not start: the notice, and in
    /// ``runPreparationErrors`` its text, or the error itself when the notice
    /// is the generic one.
    private func noteRunPreparationFailure(_ error: Error, in conversation: Conversation) {
        let id = conversation.id
        let notice: UserNotice
        if let target = runPreparationBudgetTargets[id] {
            notice = UserNotice(
                "This message needs \(MRFormat.size(target)) of memory.",
                action: .useMemory(target),
                details: "needs \(MRFormat.exactBytes(target)); the chat has "
                    + "\(MRFormat.exactBytes(conversation.settings.memoryBudgetBytes)): \(error)")
            runPreparationErrors[id] = notice.text
        } else if let refusal = error as? ConversationLengthRefusal {
            notice = refusal.notice
            runPreparationErrors[id] = notice.text
            conversationLengthRefusals[id] = notice.text
        } else {
            notice = UserNotice(
                "The reply couldn't start.", kind: .failure, action: .tryAgain,
                details: "\(error)")
            runPreparationErrors[id] = "\(error)"
        }
        runPreparationNotices[id] = notice
    }

    func runPreparationBudgetTarget(for id: UUID) -> UInt64? {
        runPreparationBudgetTargets[id]
    }

    /// Whether this conversation's last refused turn was refused for its
    /// length, which a new chat answers and nothing in this one does.
    func runPreparationReachedLength(for id: UUID) -> Bool {
        runPreparationErrors[id] != nil && runPreparationErrors[id] == conversationLengthRefusals[id]
    }

    /// The ids of this chat's last prepared prompt: the whole conversation up
    /// to its latest message, as the model read it. Nil until a reply has
    /// been prepared in this launch. The chat's status line counts context
    /// from it.
    func preparedPromptTokenCount(for id: UUID) -> Int? {
        preparedPromptTokenCounts[id]
    }

    func setDraft(_ text: String, in id: UUID) {
        drafts[id] = text
        // A prompt-specific reserve belongs to the exact draft that produced
        // it. Editing that draft invalidates both the projection and its old
        // refusal; the next Send will prepare the new text from scratch.
        preparedWorkingSetReserves.removeValue(forKey: id)
        runPreparationBudgetTargets.removeValue(forKey: id)
        runPreparationErrors.removeValue(forKey: id)
    }

    var runningConversation: Conversation? {
        runningConversationID.flatMap { conversation($0) }
    }

    /// Appends the user's turn and starts the run that answers it.
    func send(_ text: String, in id: UUID) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !run.isRunning else { return }
        guard var prospective = conversation(id), canRun(prospective) else { return }
        #if os(macOS)
            guard acquireAppRunArbiter() else { return }
        #endif

        let message = Message(role: .user, text: trimmed)
        prospective.append(message)
        let prepared: PreparedTurn
        runPreparationBudgetTargets.removeValue(forKey: id)
        do {
            guard let value = try prepareTurn(for: prospective, previousDigest: nil) else {
                #if os(macOS)
                    releaseAppRunArbiterIfNeeded()
                #endif
                return
            }
            prepared = value
        } catch {
            #if os(macOS)
                releaseAppRunArbiterIfNeeded()
            #endif
            noteRunPreparationFailure(error, in: prospective)
            return
        }

        // Preparation — including resolving the live storage grant — completed
        // before the transcript or draft changes. A failed guard is a no-op on
        // the conversation the user owns.
        runPreparationErrors.removeValue(forKey: id)
        runPreparationBudgetTargets.removeValue(forKey: id)
        update(id) { $0.append(message) }
        drafts[id] = ""
        startPreparedTurn(prepared, in: id)
    }

    /// Drops the last assistant turn and runs it again, unchanged. The point is
    /// that the digest should match, and the turn's own footer says whether it
    /// did.
    func regenerateLastTurn(in id: UUID) {
        guard !run.isRunning else { return }
        guard var prospective = conversation(id), prospective.lastUserMessage != nil,
            canRun(prospective), let removed = prospective.removeLastAssistantTurn()
        else {
            return
        }
        #if os(macOS)
            guard acquireAppRunArbiter() else { return }
        #endif

        let prepared: PreparedTurn
        runPreparationBudgetTargets.removeValue(forKey: id)
        do {
            guard
                let value = try prepareTurn(
                    for: prospective, previousDigest: removed.telemetry?.logitsDigest)
            else {
                #if os(macOS)
                    releaseAppRunArbiterIfNeeded()
                #endif
                return
            }
            prepared = value
        } catch {
            #if os(macOS)
                releaseAppRunArbiterIfNeeded()
            #endif
            noteRunPreparationFailure(error, in: prospective)
            return
        }

        runPreparationErrors.removeValue(forKey: id)
        runPreparationBudgetTargets.removeValue(forKey: id)
        update(id) { _ = $0.removeLastAssistantTurn() }
        startPreparedTurn(prepared, in: id)
    }

    func stopTurn() {
        if run.isRunning {
            run.stop(clearSnapshot: false)
            return
        }
        #if os(macOS)
            if isLocalAPIServerGenerating {
                localAPIServer.cancelActiveRequest()
            }
        #endif
    }

    /// Builds the request from what the CONVERSATION states. Refusals happen in
    /// the runner, not here — this method never adjusts a budget to make one
    /// fit.
    func makeRequest(for conversation: Conversation) -> RunRequest? {
        try? makeResolvedRequest(for: conversation)
    }

    private func makeResolvedRequest(for conversation: Conversation) throws -> RunRequest? {
        guard localCopyRemovalInFlight?.model != conversation.settings.model,
            modelAvailability(for: conversation.settings.model).isAvailable,
            let entry = entry(conversation.settings.model),
            let runtime = runtimes.runtime(for: entry.id),
            let artifact = try installed.runnableArtifactReference(
                for: entry.id, matching: runtime.accepts)
        else { return nil }
        let prepared = try runtime.prepare(artifact: artifact, for: conversation)
        capture(prepared, for: entry.id)
        return try makeResolvedRequest(
            for: conversation, entry: entry, artifact: artifact,
            tokenizer: prepared.tokenizer, artifactCensus: prepared.artifactCensus,
            workingSetReserveBytes: prepared.workingSetReserveBytes,
            supportsPinPlan: prepared.runner.capabilities.supportsPinPlan)
    }

    private func makeResolvedRequest(
        for conversation: Conversation, entry: CatalogEntry,
        artifact: ArtifactReference, tokenizer: any PromptTokenizing,
        artifactCensus: ArtifactCensus?,
        workingSetReserveBytes: (@Sendable (Int, Int) throws -> UInt64)? = nil,
        supportsPinPlan: Bool
    ) throws -> RunRequest {
        if let artifactCensus {
            preparedArtifactCensuses[entry.id] = artifactCensus
        }
        let assembled = try PromptAssembler.assemble(
            conversation: conversation, tokenizer: tokenizer)
        preparedPromptTokenCounts[conversation.id] = assembled.tokenIDs.count
        let preparedReserve = try workingSetReserveBytes?(
            assembled.tokenIDs.count, conversation.settings.maximumNewTokens)
        if let preparedReserve {
            preparedWorkingSetReserves[conversation.id] = preparedReserve
        } else {
            preparedWorkingSetReserves.removeValue(forKey: conversation.id)
        }
        return RunRequest(
            model: entry.id,
            artifact: artifact,
            prompt: assembled.prompt,
            memoryBudgetBytes: conversation.settings.memoryBudgetBytes,
            pinPlan: supportsPinPlan
                ? budgetPlan(
                    for: conversation, artifactCensus: artifactCensus,
                    workingSetReserveBytes: preparedReserve)?.pinPlan
                : nil,
            maximumNewTokens: conversation.settings.maximumNewTokens,
            knobs: conversation.settings.knobs,
            workingDirectory: FileManager.default.urls(
                for: .documentDirectory, in: .userDomainMask)[0])
    }

    /// Keep whatever the rooted artifact just told us about its own geometry.
    ///
    /// Launch-local, like `preparedArtifactCensuses`: discovery and complete
    /// verification stay the authority on whether a copy may run, and this only
    /// keeps the dial identical to the request built from that copy.
    ///
    /// Keyed by the model the preparation was for and never by a model named
    /// here, so it took no change to cover V4.1: the runtime that fills the
    /// ladder decides which ladder it is.
    private func capture(_ prepared: PreparedModelRuntime, for id: ModelID) {
        if let ladder = prepared.deepSeekLadder {
            preparedDeepSeekLadders[id] = ladder
        }
        if let ceiling = prepared.responseTokenCeiling {
            preparedResponseCeilings[id] = ceiling
        }
        if let ladder = prepared.qwen4Ladder {
            preparedQwen4Ladders[id] = ladder
        }
        if let ladder = prepared.ggmlLadder {
            preparedGGMLLadders[id] = ladder
        }
    }

    /// The most new tokens this conversation's response field offers: what
    /// its declared budget holds for a one-id prompt, up to the runner's own
    /// maximum, once the model's copy has been prepared; the runner's maximum
    /// before that. A turn whose transcript leaves less room is refused at
    /// preparation with the budget it needs.
    func responseTokenCeiling(for conversation: Conversation) -> Int {
        let id = conversation.settings.model
        let stated = max(1, capabilities(for: id)?.maximumNewTokens ?? 1)
        // Qwen4 and GGML GSQ-RCO reply limits are what the budget leaves after
        // this chat's prompt so far, priced from the same ladder the run uses.
        let usesPromptCount = Self.isQwen4ContainerModel(id) || preparedGGMLLadders[id] != nil
        let prompt = usesPromptCount ? preparedPromptTokenCounts[conversation.id] ?? 1 : 1
        if Self.isQwen4ContainerModel(id),
            let ladder = qwen4DeviceLadder(
                for: id, kvQuantMode: conversation.settings.qwen4KVQuantMode)
        {
            let held = ladder.replyCeiling(
                budgetBytes: conversation.settings.memoryBudgetBytes, promptTokens: prompt)
            return max(1, min(stated, held))
        }
        if let ladder = preparedGGMLLadders[id] {
            let held = ladder.replyCeiling(
                budgetBytes: conversation.settings.memoryBudgetBytes, promptTokens: prompt)
            return max(1, min(stated, held))
        }
        guard let ceiling = preparedResponseCeilings[id],
            let held = try? ceiling(conversation.settings.memoryBudgetBytes, prompt)
        else { return stated }
        return max(1, min(stated, held))
    }

    func assembledPrompt(for conversation: Conversation) -> AssembledPrompt? {
        guard localCopyRemovalInFlight?.model != conversation.settings.model,
            let runtime = runtimes.runtime(for: conversation.settings.model),
            let artifact = try? installed.runnableArtifactReference(
                for: conversation.settings.model, matching: runtime.accepts),
            let prepared = try? runtime.prepare(artifact: artifact, for: conversation)
        else { return nil }
        return try? PromptAssembler.assemble(
            conversation: conversation, tokenizer: prepared.tokenizer)
    }

    private struct PreparedTurn {
        let entry: CatalogEntry
        let request: RunRequest
        let runner: any RunnerFacade
        let artifactCensus: ArtifactCensus?
        let progressLayerCount: Int?
        let decodeTokens: ([Int]) -> String
        let previousDigest: String?
    }

    private func prepareTurn(
        for conversation: Conversation, previousDigest: String?
    ) throws -> PreparedTurn? {
        guard canRun(conversation), let entry = entry(conversation.settings.model),
            let runtime = runtimes.runtime(for: conversation.settings.model),
            let artifact = try installed.runnableArtifactReference(
                for: entry.id, matching: runtime.accepts)
        else { return nil }
        let admitted = admittedConversation(conversation)
        let preparedRuntime = try runtime.prepare(
            artifact: artifact, for: admitted,
            sessionFile: conversationSessions.fileURL(
                for: conversation.id, model: conversation.settings.model))
        capture(preparedRuntime, for: entry.id)
        let request = try makeResolvedRequest(
            for: admitted, entry: entry, artifact: artifact,
            tokenizer: preparedRuntime.tokenizer,
            artifactCensus: preparedRuntime.artifactCensus,
            workingSetReserveBytes: preparedRuntime.workingSetReserveBytes,
            supportsPinPlan: preparedRuntime.runner.capabilities.supportsPinPlan)
        if let ceiling = preparedRuntime.promptTokenCeiling,
            case .tokenIDs(let ids) = request.prompt, ids.count > ceiling
        {
            throw ConversationLengthRefusal(
                modelName: entry.descriptor.compactName, promptTokens: ids.count,
                ceiling: ceiling)
        }
        if let refusal = budgetPlan(for: conversation)?.refusal {
            // A prompt can move the MLA floor after the static conversation
            // controls were drawn. Refuse during preparation, before the user
            // turn or draft is mutated. Keep that exact draft's reserve visible
            // so Chat settings can name and raise to the request-specific
            // requirement before retrying.
            if let target = refusal.suggestedBudgetBytes {
                runPreparationBudgetTargets[conversation.id] = target
            }
            throw refusal.runError(model: entry.id)
        }
        let tokenizer = preparedRuntime.tokenizer
        return PreparedTurn(
            entry: entry, request: request, runner: preparedRuntime.runner,
            artifactCensus: preparedRuntime.artifactCensus,
            progressLayerCount: preparedRuntime.progressLayerCount,
            decodeTokens: { tokenizer.decode(tokenIDs: $0) },
            previousDigest: previousDigest)
    }

    /// The conversation as this turn runs it: a DeepSeek V4.1 chat whose
    /// budget the device cannot give right now runs at the largest rung of its
    /// ladder that the device can, instead of dropping to the floor with
    /// nothing pinned (``DeepSeekV41ProductRuntimeProvider/admittedBudgetBytes(statedBudgetBytes:rungs:policy:availableMemoryBytes:smallestPinningBudgetBytes:)``).
    /// Every other chat, and every chat on a platform that reports no
    /// per-process limit, is returned as it is. Nothing is stored.
    func admittedConversation(
        _ conversation: Conversation,
        availableMemoryBytes: UInt64? = ProcessFootprint.availableMemory()
    ) -> Conversation {
        guard conversation.settings.model == .deepseekV41Flash,
            let rungs = budgetPlan(for: conversation)?.snapPoints
        else { return conversation }
        var admitted = conversation
        admitted.settings.memoryBudgetBytes = DeepSeekV41ProductRuntimeProvider
            .admittedBudgetBytes(
                statedBudgetBytes: conversation.settings.memoryBudgetBytes, rungs: rungs,
                availableMemoryBytes: availableMemoryBytes)
        return admitted
    }

    /// Where this build's flight recorder writes, beside `Conversations/` in
    /// the same container — which is what makes one `devicectl device copy
    /// from --domain-type appDataContainer` bring back both the chat and the
    /// trace of the run that killed it.
    ///
    /// Nil for a non-persistent store, so a visual review or a test host writes
    /// no files anywhere.
    private var runTraceDirectory: URL? {
        #if DEBUG
            if let reviewRunTraceDirectory { return reviewRunTraceDirectory }
        #endif
        guard conversationStore.isPersistent else { return nil }
        return conversationStore.directory
            .deletingLastPathComponent()
            .appendingPathComponent("RunTraces", isDirectory: true)
    }

    private func startPreparedTurn(_ prepared: PreparedTurn, in id: UUID) {
        // A conversation's held model and state stay warm between its turns
        // only while that same conversation continues; any other turn releases
        // every other held surface first so at most one GPU model stays resident.
        switch prepared.entry.id {
        case .qwen4_35BA3B, .qwen4_35BA3B_oQ3e:
            Qwen4HeldConversations.release(except: id.uuidString)
        case .qwen4_35BA3B_GSQRCO:
            Qwen4GGMLHeldSessions.release(except: id.uuidString)
        case .deepseekV41Flash_GSQRCO:
            DeepSeekV41GGMLHeldSessions.release(except: id.uuidString)
        default:
            ActiveHeldModelStore.releaseAll()
        }
        runningConversationID = id
        runSnapshotConversationID = id
        // Instruments follows the reply that starts now.
        instrumentsReplyID = nil
        let startedAt = Date()
        runningTurnStartedAt = startedAt
        let trace = runTraceDirectory.flatMap {
            RunTraceRecorder(
                directory: $0, conversationID: id, startedAt: startedAt,
                recordsTokenIDs: RunTraceRecorder.TokenIDsSetting.isEnabled(in: userDefaults))
        }
        run.start(
            runner: prepared.runner, request: prepared.request,
            linkCeiling: calibration(for: prepared.entry.id)?.bytesPerSecond,
            layerCount: prepared.progressLayerCount
                ?? prepared.artifactCensus?.layerStoredBytes.count
                ?? prepared.entry.memory.layerCount,
            storedBytesPerLayer: prepared.artifactCensus?.layerStoredBytes.max()
                ?? prepared.entry.memory.widestDeterministicLayerStoredBytes,
            widenedBytesPerLayer: prepared.artifactCensus?.layerResidentBytes.max()
                ?? prepared.entry.memory.widenedResidentBytes,
            decodeTokens: prepared.decodeTokens,
            previousDigest: prepared.previousDigest,
            trace: trace,
            traceStart: trace == nil
                ? nil
                : Self.traceStart(
                    conversationID: id, startedAt: startedAt, request: prepared.request,
                    runner: prepared.runner,
                    recordsTokenIDs: trace?.recordsTokenIDs ?? false,
                    pinPlan: prepared.request.pinPlan
                        ?? conversation(id).flatMap { budgetPlan(for: $0)?.pinPlan },
                    statedBudgetBytes: conversation(id)?.settings.memoryBudgetBytes,
                    deviceCeilingBytes: conversation(id).flatMap {
                        budgetPlan(for: $0)?.deviceCeilingBytes
                    }))
        // A refusal is synchronous and terminal; the controller has already
        // reported it by the time `start` returns.
        if case .refused = run.snapshot.state { recordTurn(from: run.snapshot) }
        if run.isRunning {
            beginReplyContinuation(
                in: id, maximumNewTokens: prepared.request.maximumNewTokens)
        } else {
            #if os(macOS)
                releaseAppRunArbiterIfNeeded()
            #endif
        }
        updateProcessLifecycle()
    }

    /// Submitted while Send is still the action in hand, because the system
    /// accepts a continued-processing request only from the foreground and
    /// only as the result of a person's action.
    private func beginReplyContinuation(in id: UUID, maximumNewTokens: Int) {
        replyContinuationProgressTask?.cancel()
        replyContinuationProgressTask = nil
        let progress = { [weak self] () -> ReplyContinuationProgress in
            let snapshot = self?.run.snapshot ?? RunSnapshot()
            return ReplyContinuationProgress(
                maximumNewTokens: maximumNewTokens,
                tokensCompleted: snapshot.tokensCompleted,
                passLayers: snapshot.passLayerProgress)
        }
        let accepted = replyContinuation.begin(
            title: conversation(id)?.title ?? Conversation.untitled, progress: progress(),
            onExpiration: { [weak self] in
                guard let self, self.run.isRunning else { return }
                self.stopTurn()
            })
        guard accepted else { return }
        replyContinuationProgressTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self, self.replyContinuation.isRunning else { return }
                self.replyContinuation.update(progress())
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private func endReplyContinuation(success: Bool) {
        replyContinuationProgressTask?.cancel()
        replyContinuationProgressTask = nil
        replyContinuation.end(success: success)
    }

    /// The trace's first line: what this run was admitted as, before it has
    /// allocated anything.
    ///
    /// The scale is read off the runner rather than recomputed, because the
    /// scale is the single decision that says whether the product memory policy
    /// is enforced at all, and a trace that reported the app's opinion of it
    /// instead of the runner's would be exactly no use on the day they differ.
    /// The V4.1 policy is written out in full for the same reason: a floor and
    /// an envelope that came from another platform is a thing a reader has to
    /// be able to see in the file.
    static func traceStart(
        conversationID: UUID, startedAt: Date, request: RunRequest,
        runner: any RunnerFacade, recordsTokenIDs: Bool = false, pinPlan: PinPlan?,
        statedBudgetBytes: UInt64? = nil, deviceCeilingBytes: UInt64? = nil
    ) -> RunTraceRecorder.Start {
        let footprint = ProcessFootprint.current()
        let scale: String
        if let v41 = runner as? DeepSeekV41DecodeRunner {
            switch v41.scale {
            case .product: scale = "product"
            case .stated(let minimum, let tokens):
                scale = "stated(\(minimum),\(tokens))"
            }
        } else {
            scale = "product"
        }
        var policy: RunTraceRecorder.PolicyLine?
        if request.model == .deepseekV41Flash {
            let current = DeepSeekV41ProductMemoryBudget.currentPolicy
            policy = RunTraceRecorder.PolicyLine(
                name: current.name,
                floorBytes: current.minimumBudgetBytes,
                transientExecutionBytes: current.transientExecutionBytes,
                pinnedTransientExecutionBytes: current.pinnedTransientExecutionBytes,
                budgetOvershootAllowanceBytes: current.budgetOvershootAllowanceBytes,
                envelopePassTokens: current.envelopePassTokens,
                maximumPassTokens: current.maximumPassTokens,
                floorPromptTokens: current.floorPromptTokens,
                floorNewTokens: current.floorNewTokens,
                expertPoolSlots: current.expertPoolSlots,
                headWindowRows: current.headWindowRows,
                boundsLiveOperands: current.boundsLiveOperands,
                isExperimental: current.isExperimental,
                pinnedTransientBytesPerBlock: current.pinnedTransientBytesPerBlock == 0
                    ? nil : current.pinnedTransientBytesPerBlock)
        }
        let promptTokenIDs: [Int]?
        if case .tokenIDs(let ids) = request.prompt {
            promptTokenIDs = ids
        } else {
            promptTokenIDs = nil
        }
        var start = RunTraceRecorder.Start(
            at: startedAt,
            conversation: conversationID.uuidString,
            model: request.model.rawValue,
            scale: scale,
            declaredBudgetBytes: request.memoryBudgetBytes,
            maximumNewTokens: request.maximumNewTokens,
            promptTokenCount: promptTokenIDs?.count,
            policy: policy,
            pinPlan: pinPlan.map {
                RunTraceRecorder.PinPlanLine(
                    pinnedBytes: $0.pinnedBytes,
                    pinnedLayerCount: $0.pinnedLayers.count,
                    pinsOutputHead: $0.pinnedGlobals?.unit == .outputHead,
                    workingFloorBytes: $0.workingFloorBytes,
                    budgetBytes: $0.budgetBytes)
            },
            footprintBytes: footprint?.footprintBytes ?? 0,
            residentBytes: MemoryUsage.current()?.residentBytes ?? 0,
            availableBytes: footprint?.availableBytes,
            gitRevision: BuildInfo.gitRevision)
        start.build = .current()
        start.device = .current()
        start.publication = request.artifact.runtimeAuthority.map {
            RunTraceRecorder.PublicationLine(
                repository: $0.evidence.repository.repoID,
                revision: $0.evidence.repository.revision)
        }
        start.statedBudgetBytes = statedBudgetBytes
        start.deviceCeilingBytes = deviceCeilingBytes
        start.containsTokenIDs = recordsTokenIDs
        start.promptTokenIDsSHA256 = promptTokenIDs.map(RunTraceRecorder.digest(of:))
        start.promptTokenIDs = recordsTokenIDs ? promptTokenIDs : nil
        start.gpuCapabilities = MetalCapabilities.current()
        return start
    }

    /// The trace of this conversation's latest run, for **Share run record**.
    ///
    /// Nil for a non-persistent store, as ``runTraceDirectory`` is, and while
    /// the conversation's turn is running: its latest trace is still being
    /// written.
    func latestRunRecord(for id: UUID) -> RunRecordFile? {
        guard !isRunning(id), let directory = runTraceDirectory,
            let url = RunTraceRecorder.latestTrace(in: directory, conversationID: id)
        else { return nil }
        return RunRecordFile(url: url, containsTokenIDs: RunTraceRecorder.containsTokenIDs(url))
    }

    /// The run record of one reply of a chat, while its file is still on the
    /// device (the recorder keeps the latest `Retention.keep`).
    func runRecord(forReply replyID: UUID, in id: UUID) -> RunRecordFile? {
        guard let directory = runTraceDirectory, let messages = conversation(id)?.messages,
            let url = RunTraceRecorder.trace(
                forReply: replyID, in: messages, directory: directory, conversationID: id)
        else { return nil }
        return RunRecordFile(url: url, containsTokenIDs: RunTraceRecorder.containsTokenIDs(url))
    }

    /// Writes the finished turn into the transcript.
    ///
    /// Every terminal state lands here, including the ones that produced no
    /// text: a refused, stopped or halted turn is kept, with its named error, so
    /// the conversation records what happened rather than what one wishes had.
    private func recordTurn(from snapshot: RunSnapshot) {
        endReplyContinuation(success: snapshot.state == .finished)
        endBackgroundStopDrain()
        guard let id = runningConversationID else {
            #if os(macOS)
                releaseAppRunArbiterIfNeeded()
            #endif
            updateProcessLifecycle()
            return
        }
        defer {
            runningConversationID = nil
            runningTurnStartedAt = nil
            endedReply = EndedReply(
                conversationID: id,
                ending: InstrumentsAutoOpen.Ending(
                    snapshot.state, wasAccepted: snapshot.acceptance != nil))
            #if os(macOS)
                releaseAppRunArbiterIfNeeded()
            #endif
            updateProcessLifecycle()
        }
        // Deleted while its turn was stopping: the runner wrote its state at
        // release, after the conversation and its file were removed.
        if conversation(id) == nil { conversationSessions.delete(id) }
        // Words only: a token with no text adds nothing to the transcript.
        let text = snapshot.generatedText ?? snapshot.tokens.compactMap(\.text).joined()
        var namedError: String?
        var failure: MessageFailure?
        var failureDrive: String?
        switch snapshot.state {
        case .refused(let error):
            namedError = error.description
            failure = error.messageFailure
        case .halted(let fault):
            namedError = fault.namedError
            failure = fault.messageFailure
            failureDrive = fault.disconnectedDrive
        case .cancelled:
            namedError = "cancelled: stopped at a layer boundary"
            failure = .stopped
        default: break
        }
        guard !text.isEmpty || namedError != nil else { return }

        var telemetry: MessageTelemetry?
        if let summary = snapshot.summary {
            telemetry = MessageTelemetry(
                model: summary.model,
                wallSeconds: summary.wallSeconds,
                tokensPerSecond: summary.tokensPerSecond,
                // Decode bytes over decode tokens, the panel's figure. Until
                // 2026-12-05 this was every byte over every id, prefill
                // included: 10.3 GB on an iPad run whose decode read 8.93.
                bytesPerToken: MessageTelemetry.decodeBytesPerToken(
                    summary.finalTelemetry, generatedTokens: summary.tokenIDs.count),
                peakFootprintBytes: summary.peakFootprintBytes,
                declaredBudgetBytes: summary.finalTelemetry.declaredBudgetBytes,
                budgetRespected: summary.budgetRespected,
                logitsDigest: snapshot.reproducibility?.logitsDigest,
                thermalState: summary.finalTelemetry.thermalState.rawValue,
                // What the run had attributed when it ended, which for a
                // stopped turn is the passes that completed before the Stop
                // and not a reconstruction of the one that did not.
                phases: snapshot.phaseSummaries.isEmpty ? nil : snapshot.phaseSummaries,
                prefillPhase: snapshot.prefillPhaseSummary,
                decodePhaseAggregate: snapshot.decodePhaseAggregate)
        }
        // The level cannot change while a reply is written, so the chat's
        // level now is the one this reply was written at.
        let thought = conversation(id).flatMap { thinkingLevel(in: $0) }?.thinks == true
        let message = Message(
            role: .assistant, text: text, telemetry: telemetry, namedError: namedError,
            failure: failure, failureDrive: failureDrive,
            tokenIDs: snapshot.tokens.map { $0.tokenID }, thought: thought ? true : nil)
        update(id) { $0.append(message) }
        if snapshot.summary != nil { recordFinishedRun(snapshot) }
    }

    // MARK: - Catalog

    func entry(_ id: ModelID) -> CatalogEntry? { entries.first { $0.id == id } }

    /// The model's download, as its page shows it. A job that updates a copy
    /// in place is not one: the page speaks of it through the copy's update
    /// (``ModelUpdateState``), and a restored update shown here read as the
    /// model's own paused download, with a Resume that never finished it.
    func download(_ id: ModelID) -> DownloadController? {
        if let selected = selectedDownloadJob[id], let controller = downloadJobs[selected],
            !controller.isUpdate
        {
            return controller
        }
        if let newest = downloadJobs(for: id).first(where: { !$0.isUpdate }) { return newest }
        return downloadDrafts[id]
    }

    func downloadJobs(for id: ModelID) -> [DownloadController] {
        downloadJobs.values
            .filter { $0.model == id }
            .sorted {
                if $0.updatedAt != $1.updatedAt { return $0.updatedAt > $1.updatedAt }
                return ($0.jobID?.rawValue.uuidString ?? "")
                    > ($1.jobID?.rawValue.uuidString ?? "")
            }
    }

    /// Every durable job, not only the jobs whose catalog row disappeared.
    /// Pending restored jobs are already reconciled against their persisted
    /// plan and summary, so their stopped state can be shown without attaching
    /// a controller or starting any I/O.
    var transfersForPresentation: [TransferPresentation] {
        var transfers: [DownloadJobID: TransferPresentation] = [:]
        for pending in pendingRestoredDownloads.values {
            let state = pending.state
            transfers[state.job] = TransferPresentation(
                job: state.job,
                model: state.plan.model,
                displayName: entry(state.plan.model)?.descriptor.compactName
                    ?? state.plan.model.rawValue,
                destinationPath: state.destinationPath,
                declaredBytes: state.plan.totalBytes,
                state: DownloadController.stoppedState(
                    from: pending.summary, plan: state.plan),
                updatedAt: state.updatedAt,
                hasCatalogEntry: entry(state.plan.model) != nil,
                reason: "Loading…")
        }
        for (job, controller) in downloadJobs {
            let currentEntry = entry(controller.model)
            transfers[job] = TransferPresentation(
                job: job,
                model: controller.model,
                displayName: currentEntry?.descriptor.compactName ?? controller.model.rawValue,
                destinationPath: controller.destinationPath ?? "Not connected",
                declaredBytes: controller.plan?.totalBytes
                    ?? currentEntry?.descriptor.totalBytes ?? 0,
                state: controller.state,
                updatedAt: controller.updatedAt,
                hasCatalogEntry: currentEntry != nil,
                reason: currentEntry == nil ? UserNotice.modelNoLongerAvailable.text : nil)
        }
        return transfers.values.sorted {
            if $0.updatedAt != $1.updatedAt { return $0.updatedAt > $1.updatedAt }
            return $0.job.rawValue.uuidString < $1.job.rawValue.uuidString
        }
    }

    func downloadController(for job: DownloadJobID) -> DownloadController? {
        downloadJobs[job]
    }

    /// Durable jobs whose model currently has no storefront row. This includes
    /// restored jobs awaiting catalog metadata and attached jobs whose row
    /// later disappeared; a catalog refresh cannot make local work invisible.
    var savedTransfersForPresentation: [SavedTransferPresentation] {
        var transfers: [DownloadJobID: SavedTransferPresentation] = [:]
        for pending in pendingRestoredDownloads.values {
            let state = pending.state
            transfers[state.job] = SavedTransferPresentation(
                job: state.job,
                model: state.plan.model,
                destinationPath: state.destinationPath,
                state: DownloadController.stoppedState(
                    from: pending.summary, plan: state.plan
                ).phrase,
                reason: "Loading…",
                updatedAt: state.updatedAt)
        }
        for (job, controller) in downloadJobs where entry(controller.model) == nil {
            transfers[job] = SavedTransferPresentation(
                job: job,
                model: controller.model,
                destinationPath: controller.destinationPath ?? "Not connected",
                state: controller.state.phrase,
                reason: UserNotice.modelNoLongerAvailable.text,
                updatedAt: controller.updatedAt)
        }
        return transfers.values
        .sorted {
            if $0.updatedAt != $1.updatedAt { return $0.updatedAt > $1.updatedAt }
            return $0.job.rawValue.uuidString < $1.job.rawValue.uuidString
        }
    }

    func selectDownloadJob(_ job: DownloadJobID) {
        guard let controller = downloadJobs[job] else { return }
        selectedDownloadJob[controller.model] = job
    }

    /// Whether this job's record may be dropped. Only a transfer that has
    /// stopped and will not move again on its own: a record that is still
    /// running, paused, verifying, ready or incomplete is bookkeeping the app
    /// is still using, and removing it would strand the work it describes.
    func canForgetDownloadJob(_ job: DownloadJobID) -> Bool {
        downloadJobs[job]?.state.hasStopped ?? false
    }

    /// Retire one stopped transfer's record, and nothing else.
    ///
    /// This does not delete a single byte. Whatever the job left in its
    /// destination stays exactly where it is, and the next storage scan finds
    /// it the same way it would have before. The record is the only thing that
    /// goes — which is the whole point: a first attempt that was cancelled and
    /// cleaned up by hand months ago has nothing left to describe, and until
    /// now it stayed in the transfer list forever.
    ///
    /// Returns a sentence when the request was refused, or when durable
    /// bookkeeping could not be fully retired. The in-memory controller is
    /// dropped either way once the durable record is gone, so this process
    /// never keeps presenting a row the operator asked to be rid of.
    @discardableResult
    func forgetDownloadJob(_ job: DownloadJobID) -> String? {
        guard let controller = downloadJobs[job] else {
            return UserNotice.modelNoLongerAvailable.text
        }
        guard controller.state.hasStopped else {
            return "Cancel the download first."
        }
        let id = controller.model

        var warning: String?
        if let downloadStateStore {
            do {
                try downloadStateStore.remove(job)
            } catch {
                warning = "job \(job.rawValue.uuidString): \(error)"
            }
        }

        downloadJobs.removeValue(forKey: job)
        pendingRestoredDownloads.removeValue(forKey: job)
        downloadRecoveryIssues.removeAll { $0.job == job }
        if selectedDownloadJob[id] == job {
            selectedDownloadJob[id] = downloadJobs(for: id).first?.jobID
        }
        if let entry = entry(id) { ensureDownloadDraft(for: entry) }
        return warning
    }

    // MARK: Remove Download

    /// The controller that owns `job`: a durable one, or a draft that a review
    /// fixture placed in a state.
    func controller(forJob job: DownloadJobID) -> DownloadController? {
        downloadJobs[job] ?? downloadDrafts.values.first { $0.jobID == job }
    }

    /// What Remove Download… deletes for this model, or nil when nothing of it
    /// is on a drive Minirun can reach.
    ///
    /// A download that has not finished is removed through its own job, which
    /// holds the grant for the folder it wrote; a finished, scanned model is
    /// removed as the exact folder the scan found. Either way only that
    /// model's files go (ADR 0008 for the folder, `removeFiles(of:)` for the
    /// job).
    func downloadRemovalTarget(for id: ModelID) -> DownloadRemovalTarget? {
        if let controller = download(id), let job = controller.jobID {
            switch controller.state {
            case .active, .paused, .interrupted, .cancelled, .failed, .incomplete:
                return .job(job)
            case .ready:
                if installed.installations(of: id).isEmpty { return .job(job) }
            case .notStarted, .resolvingIndex, .awaitingDestination, .verifying:
                break
            }
        }
        let installations = installed.installations(of: id)
        let mounted = installations.filter { artifact in
            installed.report.locations.first { $0.rootPath == artifact.locationPath }?
                .isMounted ?? false
        }
        guard let artifact = mounted.max(by: { $0.bytesOnDisk < $1.bytesOnDisk }) else {
            return nil
        }
        return .installation(artifact)
    }

    /// Whether Remove Download… can act now. While the files are being
    /// checked or read by a reply, or another removal runs, it cannot; the
    /// button is disabled and says nothing more.
    func canRemoveDownload(_ target: DownloadRemovalTarget) -> Bool {
        switch target {
        case .installation(let artifact):
            return localCopyRemovalRefusal(for: artifact) == nil
        case .job(let job):
            guard let controller = controller(forJob: job) else {
                // A restored job whose model has no catalog entry: no
                // controller, and nothing of it is moving.
                guard pendingRestoredDownloads[job] != nil else { return false }
                #if os(macOS)
                    if isLocalAPIServerGenerating { return false }
                #endif
                return localCopyRemovalInFlight == nil && downloadRemovalInFlight == nil
                    && installed.verificationInFlight == nil && !isRecoveringDownloads
            }
            if localCopyRemovalInFlight != nil || downloadRemovalInFlight != nil { return false }
            if installed.verificationInFlight != nil { return false }
            #if os(macOS)
                if isLocalAPIServerGenerating { return false }
            #endif
            if run.isRunning, runningConversation?.settings.model == controller.model {
                return false
            }
            if isRecoveringDownloads || controller.isRepairing { return false }
            switch controller.state {
            case .verifying, .resolvingIndex, .awaitingDestination, .notStarted: return false
            default: return true
            }
        }
    }

    /// Whether this model's files are being removed right now.
    func isRemovingDownload(of id: ModelID) -> Bool {
        downloadRemovalInFlight == id || localCopyRemovalInFlight?.model == id
    }

    /// Delete what Remove Download… names, after the person confirmed it.
    ///
    /// A running download is paused first, so nothing writes while its files
    /// go. On success the job's record goes with its files and the model is
    /// simply not downloaded.
    @discardableResult
    func removeDownload(_ target: DownloadRemovalTarget) async -> Bool {
        guard canRemoveDownload(target) else { return false }
        switch target {
        case .installation(let artifact):
            return await removeLocalCopy(artifact)
        case .job(let job):
            guard let controller = controller(forJob: job) else {
                return await removeUnlistedDownload(job)
            }
            let id = controller.model
            downloadRemovalInFlight = id
            defer {
                downloadRemovalInFlight = nil
                #if os(macOS)
                    syncLocalAPIServerModels()
                #endif
            }
            ActiveHeldModelStore.releaseAll()
            #if os(macOS)
                syncLocalAPIServerModels()
            #endif
            guard await controller.removeFiles() else { return false }
            downloadJobs.removeValue(forKey: job)
            pendingRestoredDownloads.removeValue(forKey: job)
            downloadRecoveryIssues.removeAll { $0.job == job }
            if selectedDownloadJob[id] == job {
                selectedDownloadJob[id] = downloadJobs(for: id).first { !$0.isUpdate }?.jobID
            }
            if let entry = entry(id) { ensureDownloadDraft(for: entry) }
            installed.refresh()
            return true
        }
    }

    /// Delete the files of a restored job whose model has no catalog entry,
    /// through the manager, which holds the job's grant. The job is stopped:
    /// restoration never resumes one.
    private func removeUnlistedDownload(_ job: DownloadJobID) async -> Bool {
        guard let pending = pendingRestoredDownloads[job] else { return false }
        downloadRemovalInFlight = pending.state.plan.model
        defer { downloadRemovalInFlight = nil }
        do {
            _ = try await downloadManager.removeFiles(of: job)
        } catch {
            downloadServiceError = "the download could not be removed: \(error)"
            return false
        }
        try? downloadStateStore?.remove(job)
        pendingRestoredDownloads.removeValue(forKey: job)
        downloadRecoveryIssues.removeAll { $0.job == job }
        installed.refresh()
        return true
    }

    /// Downloads on this device whose model the catalog does not list:
    /// shown under "On This …" with Remove Download…, so files a download
    /// left on a drive are never out of reach.
    var unlistedDownloads: [UnlistedDownload] {
        var rows: [DownloadJobID: UnlistedDownload] = [:]
        for pending in pendingRestoredDownloads.values {
            let state = pending.state
            let stopped = DownloadController.stoppedState(from: pending.summary, plan: state.plan)
            rows[state.job] = UnlistedDownload(
                job: state.job, model: state.plan.model,
                name: entry(state.plan.model)?.descriptor.compactName ?? state.plan.model.rawValue,
                state: stopped.phrase, bytesOnDisk: stopped.progress?.bytesOnDisk,
                destinationPath: state.destinationPath, updatedAt: state.updatedAt)
        }
        for (job, controller) in downloadJobs where entry(controller.model) == nil {
            rows[job] = UnlistedDownload(
                job: job, model: controller.model, name: controller.model.rawValue,
                state: controller.state.phrase,
                bytesOnDisk: controller.state.progress?.bytesOnDisk,
                destinationPath: controller.destinationPath, updatedAt: controller.updatedAt)
        }
        return rows.values.sorted {
            if $0.updatedAt != $1.updatedAt { return $0.updatedAt > $1.updatedAt }
            return $0.job.rawValue.uuidString < $1.job.rawValue.uuidString
        }
    }

    /// The per-file states a job last saved, for Show Files. Empty when the
    /// job has no saved record.
    func savedFileStates(for job: DownloadJobID) -> [String: FileState] {
        guard let downloadStateStore, let state = try? downloadStateStore.load(job) else {
            return [:]
        }
        return state.fileStates
    }

    /// Retire the record and row of an update transfer whose copy is
    /// verified at the commit it moved to (``retireUpdateJobs(of:)``). Like
    /// ``forgetDownloadJob(_:)``, nothing on the drive is touched.
    func forgetUpdateJobRecord(_ job: DownloadJobID) {
        try? downloadStateStore?.remove(job)
        let model = downloadJobs[job]?.model ?? pendingRestoredDownloads[job]?.state.plan.model
        downloadJobs.removeValue(forKey: job)
        pendingRestoredDownloads.removeValue(forKey: job)
        downloadRecoveryIssues.removeAll { $0.job == job }
        if let model, selectedDownloadJob[model] == job {
            selectedDownloadJob[model] = downloadJobs(for: model).first { !$0.isUpdate }?.jobID
        }
        if let model, let entry = entry(model) { ensureDownloadDraft(for: entry) }
    }

    /// Why no download can start now, or nil. Download is disabled while
    /// this is set; the text is for Copy Details and VoiceOver, and
    /// ``downloadStartNotice(for:)`` is the notice.
    var downloadStartRefusal: String? {
        if isRecoveringDownloads { return "Restoring downloads…" }
        if downloadSetupError != nil {
            return UserNotice.downloadsUnavailable(details: nil).text
        }
        return nil
    }

    func downloadStartRefusal(for id: ModelID) -> String? {
        if let downloadStartRefusal { return downloadStartRefusal }
        if localCopyRemovalInFlight?.model == id {
            return "Removing…"
        }
        if downloadRemovalInFlight == id {
            return "Removing…"
        }
        if downloadJobs.values.contains(where: { $0.model == id && $0.blocksNewTransfer }) {
            return "Cancel the download first."
        }
        return nil
    }

    /// The notice beside Download, or nil when nothing needs saying: while
    /// downloads restore or a removal runs, the disabled button and the row's
    /// progress say it. An unresumable saved download still surfaces its
    /// notice and Try Again without locking out a fresh Download.
    func downloadStartNotice(for id: ModelID) -> UserNotice? {
        if isRecoveringDownloads { return nil }
        if let downloadSetupError {
            return .downloadsUnavailable(details: downloadSetupError)
        }
        if localCopyRemovalInFlight?.model == id { return nil }
        if let issue = downloadRecoveryIssues.first(where: { $0.model == id }) {
            return issue.notice
        }
        if downloadJobs.values.contains(where: { $0.model == id && $0.blocksNewTransfer }) {
            return UserNotice("Cancel the download first.")
        }
        return nil
    }

    /// Why the exact scanned copy cannot be removed right now. This is checked
    /// once when drawing the destructive action and again immediately before
    /// the filesystem capability is opened.
    func localCopyRemovalRefusal(for artifact: DiscoveredArtifact) -> String? {
        guard let id = artifact.model else {
            return "Minirun can't remove this folder. Use Finder."
        }
        if let active = localCopyRemovalInFlight {
            return active.rootPath == artifact.rootPath
                ? "Removing…"
                : "Wait for the other removal to finish."
        }
        if let verification = installed.verificationInFlight {
            return verification == artifact.rootPath
                ? "Stop the file check first."
                : "Wait for the file check to finish."
        }
        if run.isRunning, runningConversation?.settings.model == id {
            return "Stop the reply first."
        }
        #if os(macOS)
            if isLocalAPIServerGenerating {
                return "Stop the reply first."
            }
        #endif
        if isRecoveringDownloads {
            return "Restoring downloads…"
        }
        if downloadRecoveryIssues.contains(where: { $0.model == id }) {
            return "Couldn't resume this download."
        }
        if downloadDrafts[id]?.protectsLocalCopyRemoval == true
            || downloadJobs.values.contains(where: {
                $0.model == id && $0.protectsLocalCopyRemoval
            })
            || pendingRestoredDownloads.values.contains(where: {
                $0.state.plan.model == id && Self.savedTransferProtectsLocalFiles($0.summary.state)
            })
        {
            return "Cancel the download first."
        }
        if installed.removalAccessRefusal(for: artifact) != nil {
            return "Connect \(installed.driveName(of: artifact) ?? "the drive") first."
        }
        return nil
    }

    func localCopyRemovalMessage(for artifact: DiscoveredArtifact) -> String? {
        localCopyRemovalOutcome[artifact.rootPath]
    }

    /// Remove one exact scanned copy, then retire only durable job records
    /// bound to that same destination. A cleanup failure cannot undo the
    /// filesystem result, so it is returned as an explicit warning rather than
    /// pretending the bytes remain recoverable.
    @discardableResult
    func removeLocalCopy(_ artifact: DiscoveredArtifact) async -> Bool {
        if let refusal = localCopyRemovalRefusal(for: artifact) {
            localCopyRemovalOutcome[artifact.rootPath] = refusal
            return false
        }
        localCopyRemovalInFlight = artifact
        localCopyRemovalOutcome[artifact.rootPath] = nil
        defer {
            localCopyRemovalInFlight = nil
            #if os(macOS)
                syncLocalAPIServerModels()
            #endif
        }
        ActiveHeldModelStore.releaseAll()
        if let model = artifact.model {
            preparedGGMLLadders.removeValue(forKey: model)
        }
        #if os(macOS)
            syncLocalAPIServerModels()
        #endif

        do {
            let receipt = try await installed.remove(artifact)
            let cleanupWarning = forgetDownloadRecords(boundTo: artifact)
            // The row leaves the list; that is the confirmation. What was
            // removed, and any record that could not be retired, stays as a
            // diagnostic.
            var record =
                "removed \(MRFormat.exactBytes(receipt.removedRegularFileBytes)) in "
                + "\(receipt.removedEntryCount) items"
            if let cleanupWarning { record += "; download records: \(cleanupWarning)" }
            localCopyRemovalOutcome[artifact.rootPath] = record
            return true
        } catch {
            localCopyRemovalOutcome[artifact.rootPath] = String(describing: error)
            return false
        }
    }

    /// Returns a draft that has no durable identity yet. As soon as manager
    /// `start` returns, its callback promotes the controller into
    /// `downloadJobs` under the real job id.
    ///
    /// Files of an earlier release are completed from that release, where they
    /// are (``downloadContinuation(for:)``). That controller is never kept as
    /// the model's draft: a later Download is the listed release.
    func prepareDownload(for id: ModelID, completingCopy: Bool = true) -> DownloadController? {
        guard downloadStartRefusal(for: id) == nil, let entry = entry(id) else { return nil }
        if let continuation = downloadContinuation(for: id, completingCopy: completingCopy) {
            return connected(
                DownloadController(
                    entry: entry, manager: downloadManager, continuing: continuation))
        }
        if let draft = downloadDrafts[id] { return draft }
        let controller = makeDownloadController(entry: entry)
        downloadDrafts[id] = controller
        return controller
    }

    /// The files the model's next download completes, or nil when it is a
    /// standard download of the listed release: a stopped download of an
    /// earlier release or a custom-named folder, or, with no download to show,
    /// an incomplete copy of an earlier release or a custom-named / nested
    /// incomplete copy of the listed release. `completingCopy` is false when
    /// the person chose the listed release over completing that copy.
    func downloadContinuation(
        for id: ModelID, completingCopy: Bool = true
    ) -> DownloadContinuation? {
        guard completingCopy else { return nil }
        if downloadPhase(of: id) != nil {
            guard let stopped = download(id), stopped.state.hasStopped,
                let plan = stopped.plan,
                let path = stopped.destinationPath
            else { return nil }
            let folder = URL(fileURLWithPath: path, isDirectory: true)
            if let earlier = retainedPublication(of: plan) {
                return DownloadContinuation(
                    publication: earlier.descriptor, folder: folder, plan: plan, copy: nil)
            }
            if let listed = entry(id)?.descriptor,
                let repo = listed.source.repo,
                let subfolder = ArtifactFolderPolicy.subfolderName(for: repo)
            {
                let resolvedFolder = folder.resolvingSymlinksInPath().standardizedFileURL
                let parentFolder = resolvedFolder.deletingLastPathComponent()
                let isDirectRegistered = installed.report.locations.contains { location in
                    let locURL = URL(fileURLWithPath: location.rootPath, isDirectory: true)
                        .resolvingSymlinksInPath().standardizedFileURL
                    return locURL == resolvedFolder || locURL == parentFolder
                }
                if resolvedFolder.lastPathComponent != subfolder || !isDirectRegistered {
                    return DownloadContinuation(
                        publication: listed, folder: folder, plan: plan, copy: nil)
                }
            }
            return nil
        }
        guard let copy = installed.preferredArtifact(for: id),
            copy.isComplete == false
        else { return nil }
        if let earlier = installed.earlierRelease(of: copy) {
            return DownloadContinuation(
                publication: earlier, folder: URL(fileURLWithPath: copy.rootPath, isDirectory: true),
                plan: earlier.source.repo.flatMap { earlierReleasePlans[$0] }, copy: copy)
        }
        if let publication = installed.publication(of: copy),
            Self.isCustomNamedLocation(of: copy, for: publication)
        {
            return DownloadContinuation(
                publication: publication,
                folder: URL(fileURLWithPath: copy.rootPath, isDirectory: true),
                plan: publication.source.repo.flatMap { earlierReleasePlans[$0] },
                copy: copy)
        }
        return nil
    }

    /// Whether `copy` lives under a custom-named, Finder-deduplicated, or
    /// nested folder rather than the canonical `<location>/<repoSubfolder>` or
    /// directly-registered `<repoSubfolder>` path.
    static func isCustomNamedLocation(
        of copy: DiscoveredArtifact, for publication: ModelDescriptor
    ) -> Bool {
        guard let repo = publication.source.repo,
            let subfolder = ArtifactFolderPolicy.subfolderName(for: repo)
        else { return false }
        let copyURL = URL(fileURLWithPath: copy.rootPath, isDirectory: true)
            .resolvingSymlinksInPath().standardizedFileURL
        let locationURL = URL(fileURLWithPath: copy.locationPath, isDirectory: true)
            .resolvingSymlinksInPath().standardizedFileURL
        let isCanonical =
            copyURL.lastPathComponent == subfolder
            && (locationURL == copyURL || copyURL.deletingLastPathComponent() == locationURL)
        return !isCanonical
    }

    /// The added folder a copy was found in, when a download can write there.
    func place(of copy: DiscoveredArtifact) -> RegisteredDestinationCandidate? {
        let key = installed.report.locations
            .first { $0.rootPath == copy.locationPath }?.storageKey
        return RegisteredDestinationCandidate.mounted(
            installed: installed, includingArtifactRoots: true
        )
        .first { $0.key == key }
    }

    /// Download Again on a copy whose check found damaged files: a download of
    /// the copy's own release in its own folder. Its closing check names the
    /// damaged files, and those are fetched again.
    func downloadAgain(_ copy: DiscoveredArtifact) async {
        guard copyDownloadingAgain == nil else { return }
        copyDownloadingAgain = copy.rootPath
        defer { copyDownloadingAgain = nil }
        guard let id = copy.model, let entry = entry(id), downloadStartRefusal(for: id) == nil,
            let publication = installed.publication(of: copy), let place = place(of: copy)
        else {
            installed.downloadAgainFailed(
                copy, notice: .actionFailed(details: copy.model.flatMap(downloadStartRefusal)))
            return
        }
        let controller = connected(
            DownloadController(
                entry: entry, manager: downloadManager,
                continuing: DownloadContinuation(
                    publication: publication,
                    folder: URL(fileURLWithPath: copy.rootPath, isDirectory: true), plan: nil,
                    copy: copy),
                fetchesDamagedFiles: true))
        do {
            let destination = try DownloadDestinationAuthorization.authorize(
                registered: place.key, storage: storage)
            let started = await controller.start(
                destination: destination.directory, scope: destination.scope,
                options: DownloadSettings.options())
            if started {
                installed.clearVerificationNotice(for: copy)
                return
            }
            installed.downloadAgainFailed(
                copy,
                notice: controller.actionNotice
                    ?? .actionFailed(details: controller.operationError))
        } catch {
            installed.downloadAgainFailed(
                copy, notice: .actionFailed(details: String(describing: error)))
        }
    }

    /// Fetches the file list an incomplete copy of an earlier release is
    /// completed from, so the destination sheet can say what is left. A failure
    /// says nothing here: Download asks again and reports it.
    func planMissingFiles(of id: ModelID) async {
        guard let continuation = downloadContinuation(for: id), continuation.plan == nil,
            let repository = continuation.repository,
            let plan = try? await downloadManager.plan(for: continuation.publication)
        else { return }
        earlierReleasePlans[repository] = plan
    }

    /// The earlier release `plan` fetches, or nil when it fetches the listed
    /// repository, at whatever commit.
    func retainedPublication(of plan: DownloadPlan) -> RetainedPublication? {
        let listed = snapshot.descriptor(plan.model)?.source.repo?.repoID
        return snapshot.retained.first {
            $0.model == plan.model && $0.isRepository(plan.repo.repoID)
                && !(listed.map($0.isRepository) ?? false)
        }
    }

    func state(of id: ModelID) -> DownloadState { download(id)?.state ?? .notStarted }

    func downloadPlanForPresentation(
        _ id: ModelID, completingCopy: Bool = true
    ) -> DownloadPlan? {
        if let continuation = downloadContinuation(for: id, completingCopy: completingCopy) {
            return continuation.plan
        }
        if let resolved = download(id)?.plan { return resolved }
        #if DEBUG
            guard visualReviewNotice != nil, let entry = entry(id) else { return nil }
            return PlanBuilder.plan(for: entry)
        #else
            return nil
        #endif
    }

    /// Reconstruct durable jobs without starting network work. The manager's
    /// contract returns every nonterminal record paused and this method never
    /// calls `resume`; restoration is a visibility operation, not consent to
    /// continue a terabyte transfer.
    func restoreDownloads() async {
        guard restoresPersistedDownloads else {
            isRecoveringDownloads = false
            return
        }
        guard !didCompleteDownloadRestore else { return }
        if let downloadRestoreTask {
            _ = await downloadRestoreTask.value
            return
        }
        isRecoveringDownloads = true
        let task = Task { @MainActor [weak self] in
            guard let self else { return false }
            return await self.performDownloadRestore()
        }
        downloadRestoreTask = task
        let completed = await task.value
        downloadRestoreTask = nil
        didCompleteDownloadRestore = completed
        isRecoveringDownloads = false
        // Whichever of restore and the lightweight Hugging Face listing
        // finishes second must get a chance to match saved jobs to published
        // metadata. Neither operation waits for or starts the other.
        schedulePublishedResolutionForSavedTransfers()
    }

    var canRetryDownloadRecovery: Bool {
        restoresPersistedDownloads && !isRecoveringDownloads && !didCompleteDownloadRestore
    }

    /// Retry is explicit and remains a zero-network reconstruction. It never
    /// calls resume; a successful report replaces the same DownloadJobID.
    func retryDownloadRecovery() async {
        guard restoresPersistedDownloads, !isRecoveringDownloads else { return }
        didCompleteDownloadRestore = false
        await restoreDownloads()
    }

    /// Drop the records of downloads that finished in an earlier launch.
    ///
    /// The manager restores every saved job paused, a finished one included,
    /// so that a Resume reads its files again before it claims them. A
    /// finished download has nothing left to resume: what it proved went to
    /// the verification ledger when it finished (ADR 0019), and the copy's
    /// row says what the drive holds now. Kept, it came back after every
    /// launch as the model's paused download, "34.4 GB of 34.4 GB" with
    /// Resume and Cancel, above a copy that was ready, and its Resume read the
    /// whole copy again to end where it started. No byte is touched here.
    ///
    /// An update that finished is kept: verifying the copy at the new commit
    /// may not have happened before the App stopped, and its record is how
    /// the copy's page finds the update to finish (``InstalledModels/checkForUpdate(_:updateJobs:)``).
    ///
    /// Returns what is left of `saved` for the restore to account for: a
    /// record that could not be removed stays, and is restored as before.
    static func retireFinishedDownloads(
        _ saved: [DownloadJobState], in store: any DownloadStateStore,
        canRetire: (DownloadJobState) -> Bool = { _ in true }
    ) -> [DownloadJobState] {
        saved.filter { state in
            guard state.update == nil,
                state.runState == .finished || state.verificationProof != nil,
                canRetire(state)
            else { return true }
            return (try? store.remove(state.job)) == nil
        }
    }

    private func retireSettledFinishedDownloads(at rootPath: String) {
        guard let downloadStateStore else { return }
        let target = InstalledModels.canonicalEvidenceKey(for: rootPath)
        guard let all = try? downloadStateStore.all() else { return }
        var removedController = false
        for state in all where state.update == nil
            && (state.runState == .finished || state.verificationProof != nil)
        {
            let path = InstalledModels.canonicalEvidenceKey(for: state.destinationPath)
            guard path == target else { continue }
            try? downloadStateStore.remove(state.job)
            pendingRestoredDownloads.removeValue(forKey: state.job)
            if let controller = downloadJobs.removeValue(forKey: state.job) {
                let id = controller.model
                if selectedDownloadJob[id] == state.job {
                    selectedDownloadJob[id] = downloadJobs(for: id).first?.jobID
                }
                if let entry = entry(id) { ensureDownloadDraft(for: entry) }
                removedController = true
            }
        }
        if removedController { updateProcessLifecycle() }
    }

    private func performDownloadRestore() async -> Bool {
        guard let downloadStateStore else {
            downloadServiceError = "the persistent download state store was not configured"
            return false
        }
        downloadServiceError = nil
        downloadRecoveryIssues = []

        let savedBefore: [DownloadJobState]
        do {
            savedBefore = Self.retireFinishedDownloads(
                try downloadStateStore.all(), in: downloadStateStore
            ) { state in
                if installed.hasPositiveVerificationRecord(at: state.destinationPath) {
                    return true
                }
                if state.verificationProof == nil {
                    return true
                }
                return false
            }
        } catch {
            downloadServiceError = "saved transfers could not be read: \(error)"
            return false
        }

        var savedBeforeByID: [DownloadJobID: DownloadJobState] = [:]
        var duplicateStateIDs = Set<DownloadJobID>()
        for state in savedBefore {
            if savedBeforeByID.updateValue(state, forKey: state.job) != nil {
                duplicateStateIDs.insert(state.job)
            }
        }
        let pendingProofFinishedJobs = savedBefore.filter {
            $0.update == nil && $0.runState == .finished && $0.verificationProof != nil
        }
        let pendingProofFinishedIDs = Set(pendingProofFinishedJobs.map(\.job))
        guard duplicateStateIDs.isEmpty else {
            downloadRecoveryIssues = duplicateStateIDs.sorted {
                $0.rawValue.uuidString < $1.rawValue.uuidString
            }.map { job in
                let state = savedBeforeByID[job]
                return DownloadRecoveryIssue(
                    job: job, model: state?.plan.model,
                    destinationPath: state?.destinationPath ?? "",
                    reason: "more than one durable record claims this job identity")
            }
            downloadServiceError =
                "saved transfer records contain duplicate job identities; no jobs were restored"
            return false
        }

        let report: DownloadRestoreReport
        do {
            report = try await downloadManager.restorePersistedJobs()
        } catch {
            downloadServiceError = "saved transfers could not be restored: \(error)"
            return false
        }

        let savedAfter: [DownloadJobState]
        do {
            savedAfter = try downloadStateStore.all()
        } catch {
            downloadServiceError = "restored transfer state could not be read back: \(error)"
            return false
        }
        var states: [DownloadJobID: DownloadJobState] = [:]
        for state in savedAfter {
            guard states.updateValue(state, forKey: state.job) == nil else {
                downloadRecoveryIssues.append(
                    DownloadRecoveryIssue(
                        job: state.job, model: state.plan.model,
                        destinationPath: state.destinationPath,
                        reason: "restoration produced duplicate durable records for this job"))
                downloadServiceError = "saved transfer state became ambiguous during restoration"
                return false
            }
        }
        var summaries: [DownloadJobID: DownloadJobSummary] = [:]
        for summary in await downloadManager.jobs() {
            guard summaries.updateValue(summary, forKey: summary.job) == nil else {
                downloadRecoveryIssues.append(
                    DownloadRecoveryIssue(
                        job: summary.job, model: summary.model, destinationPath: "",
                        reason: "the manager reported this job more than once"))
                downloadServiceError = "restored transfer state is ambiguous"
                return false
            }
        }

        // Treat the manager report as an exact reconciliation, not a hint. A
        // corrupt or hostile conformer must not be able to make a durable job
        // disappear, report it in two incompatible buckets, or advertise a
        // restored job without the post-restore evidence the UI will render.
        var structuralReasons: [DownloadJobID: [String]] = [:]
        func noteStructuralFailure(_ job: DownloadJobID, _ reason: String) {
            if !(structuralReasons[job]?.contains(reason) ?? false) {
                structuralReasons[job, default: []].append(reason)
            }
        }

        let savedIDs = Set(savedBeforeByID.keys)
        let postRestoreIDs = Set(states.keys)
        for job in postRestoreIDs.subtracting(savedIDs) {
            noteStructuralFailure(
                job, "restoration created durable state for a job that did not exist before")
        }
        for job in savedIDs.subtracting(postRestoreIDs) {
            noteStructuralFailure(
                job, "restoration removed this durable job instead of accounting for it")
        }
        for job in savedIDs.intersection(postRestoreIDs) {
            guard let saved = savedBeforeByID[job], let state = states[job] else { continue }
            if state.plan != saved.plan {
                noteStructuralFailure(job, "the manager changed this job's immutable download plan")
            }
            if URL(fileURLWithPath: state.destinationPath, isDirectory: true)
                .standardizedFileURL.path
                != URL(fileURLWithPath: saved.destinationPath, isDirectory: true)
                .standardizedFileURL.path
            {
                noteStructuralFailure(job, "the manager changed this job's destination path")
            }
            if state.artifactRootPath != saved.artifactRootPath
                || state.artifactRootDevice != saved.artifactRootDevice
                || state.artifactRootInode != saved.artifactRootInode
            {
                noteStructuralFailure(job, "the manager changed this job's physical artifact identity")
            }
            if state.options != saved.options {
                noteStructuralFailure(job, "the manager changed this job's transfer options")
            }
            if state.createdAt != saved.createdAt {
                noteStructuralFailure(job, "the manager changed this job's creation time")
            }
        }
        var restoredIDs = Set<DownloadJobID>()
        for job in report.restoredJobs where !restoredIDs.insert(job).inserted {
            noteStructuralFailure(job, "the manager reported this job restored more than once")
        }
        var failureIDs = Set<DownloadJobID>()
        var failureByID: [DownloadJobID: DownloadRestoreFailure] = [:]
        for failure in report.failures {
            if !failureIDs.insert(failure.job).inserted {
                noteStructuralFailure(
                    failure.job, "the manager reported more than one failure for this job")
            }
            if failureByID[failure.job] == nil { failureByID[failure.job] = failure }
            if let saved = savedBeforeByID[failure.job] {
                let reported = URL(fileURLWithPath: failure.destinationPath, isDirectory: true)
                    .standardizedFileURL.path
                let durable = URL(fileURLWithPath: saved.destinationPath, isDirectory: true)
                    .standardizedFileURL.path
                if reported != durable {
                    noteStructuralFailure(
                        failure.job, "the restore failure names a different destination path")
                }
            }
        }
        for job in failureIDs {
            if let before = savedBeforeByID[job], let after = states[job], before != after {
                noteStructuralFailure(
                    job, "the manager changed durable state while reporting restoration failure")
            }
        }
        for job in restoredIDs.intersection(failureIDs) {
            noteStructuralFailure(job, "the manager reported this job as both restored and failed")
        }

        for job in pendingProofFinishedIDs {
            if let before = savedBeforeByID[job], let after = states[job], before != after {
                noteStructuralFailure(
                    job, "the manager modified a finished job waiting for proof replay")
            }
        }

        let restorableSavedIDs = savedIDs.subtracting(pendingProofFinishedIDs)
        let accountedIDs = restoredIDs.union(failureIDs)
        for job in restorableSavedIDs.subtracting(accountedIDs) {
            noteStructuralFailure(job, "the manager omitted this saved job from its restore report")
        }
        for job in accountedIDs.subtracting(restorableSavedIDs) {
            if pendingProofFinishedIDs.contains(job) {
                noteStructuralFailure(
                    job, "the manager restored or failed a finished job waiting for proof replay")
            } else {
                noteStructuralFailure(
                    job, "the manager reported a job that was not in durable state")
            }
        }
        for job in restoredIDs.subtracting(Set(summaries.keys)) {
            noteStructuralFailure(job, "the manager restored this job without a summary")
        }
        for job in Set(summaries.keys).subtracting(restoredIDs) {
            noteStructuralFailure(
                job, "the manager exposed a summary for a job not reported restored")
        }
        for job in restoredIDs {
            guard let state = states[job] else {
                noteStructuralFailure(
                    job, "the manager restored this job without post-restore durable state")
                continue
            }
            guard let summary = summaries[job] else { continue }
            if summary.model != state.plan.model {
                noteStructuralFailure(job, "the restored summary names a different model")
            }
            if summary.progress.job != job {
                noteStructuralFailure(job, "the restored summary carries another job identity")
            }
            if summary.progress.planTotalBytes != state.plan.totalBytes {
                noteStructuralFailure(job, "the restored summary disagrees with the download plan")
            }
            if let reason = Self.invalidRestoredProgressReason(
                summary.progress, plan: state.plan)
            {
                noteStructuralFailure(job, reason)
            }
            if summary.state != state.runState {
                noteStructuralFailure(
                    job,
                    "the restored summary says \(summary.state.rawValue), but durable state says "
                        + (state.runState?.rawValue ?? "<missing>"))
            }
            if summary.state != .paused, summary.state != .failed,
                summary.state != .cancelled
            {
                noteStructuralFailure(
                    job,
                    "the manager returned an active or unverified lifecycle state after a "
                        + "zero-network restore")
            }
        }

        guard structuralReasons.isEmpty else {
            downloadRecoveryIssues = structuralReasons.keys.sorted {
                $0.rawValue.uuidString < $1.rawValue.uuidString
            }.map { job in
                let state = states[job] ?? savedBeforeByID[job]
                return DownloadRecoveryIssue(
                    job: job,
                    model: state?.plan.model,
                    destinationPath: failureByID[job]?.destinationPath
                        ?? state?.destinationPath ?? "",
                    reason: structuralReasons[job, default: []].joined(separator: "; "))
            }
            downloadServiceError =
                "saved transfer restoration did not account for every durable job"
            return false
        }

        downloadRecoveryIssues = report.failures.map { failure in
            DownloadRecoveryIssue(
                job: failure.job,
                model: states[failure.job]?.plan.model
                    ?? savedBeforeByID[failure.job]?.plan.model,
                destinationPath: failure.destinationPath,
                reason: failure.reason)
        }
        let restorationIncomplete = !report.failures.isEmpty
        if restorationIncomplete {
            downloadServiceError =
                "\(report.failures.count) saved transfer"
                + (report.failures.count == 1 ? "" : "s")
                + " could not be restored"
        }

        // A retry is a fresh exact reconciliation against durable state. Keep
        // only still-restored pending identities; failures remain visible in
        // downloadRecoveryIssues rather than masquerading as successful rows.
        pendingRestoredDownloads = [:]

        for job in report.restoredJobs {
            // Exact reconciliation above proves both values exist. Keeping the
            // unwrap guarded makes a future refactor fail visibly rather than
            // trapping or falling back to stale pre-restore state.
            guard let state = states[job], let summary = summaries[job] else {
                downloadServiceError = "saved transfer restoration lost validated state"
                return false
            }
            if let entry = entry(state.plan.model) {
                attachRestoredDownload(state: state, summary: summary, entry: entry)
                pendingRestoredDownloads.removeValue(forKey: state.job)
            } else {
                pendingRestoredDownloads[state.job] = PendingRestoredDownload(
                    state: state, summary: summary)
            }
        }
        for state in pendingProofFinishedJobs {
            guard let proof = state.verificationProof,
                !installed.hasPositiveVerificationRecord(at: state.destinationPath)
            else { continue }
            let destination = URL(fileURLWithPath: state.destinationPath, isDirectory: true)
            switch replayPendingDownloadProof(state: state, destination: destination, proof: proof) {
            case .replayed, .deferredForUnmountedVolume:
                break
            case .retire:
                try? downloadStateStore.remove(state.job)
            }
        }
        if restorationIncomplete, downloadServiceError == nil {
            downloadServiceError = "saved transfer restoration was incomplete"
        }
        return !restorationIncomplete
    }

    /// A restored manager summary crosses a public protocol boundary. Validate
    /// every value that the product will index, divide or present before a
    /// controller can consume it; durable state and the immutable plan remain
    /// the authority when a conformer returns malformed telemetry.
    private static func invalidRestoredProgressReason(
        _ progress: DownloadProgress, plan: DownloadPlan
    ) -> String? {
        guard progress.accountsForEveryByte else {
            return "the restored progress byte buckets do not account for the download plan"
        }
        guard progress.filesTotal == plan.files.count else {
            return "the restored progress file count disagrees with the download plan"
        }
        guard progress.filesVerified >= 0, progress.filesFailed >= 0,
            progress.filesVerified <= progress.filesTotal,
            progress.filesFailed <= progress.filesTotal - progress.filesVerified
        else {
            return "the restored progress carries impossible file counters"
        }
        guard progress.wastedBytes <= progress.networkBytes else {
            return "the restored progress reports more wasted bytes than network bytes"
        }
        guard progress.instantaneousBytesPerSecond.isFinite,
            progress.instantaneousBytesPerSecond >= 0,
            progress.smoothedBytesPerSecond.isFinite,
            progress.smoothedBytesPerSecond >= 0,
            progress.elapsed.isFinite, progress.elapsed >= 0
        else {
            return "the restored progress carries an invalid rate or elapsed time"
        }
        if let estimate = progress.estimatedTimeRemaining,
            !estimate.isFinite || estimate < 0
        {
            return "the restored progress carries an invalid time estimate"
        }
        return nil
    }

    private static func savedTransferProtectsLocalFiles(
        _ state: DownloadJobSummary.JobState
    ) -> Bool {
        switch state {
        case .planned, .running, .paused, .verifying:
            return true
        case .finished, .failed, .cancelled:
            return false
        }
    }

    private static func sameFilesystemPath(_ lhs: String?, _ rhs: String) -> Bool {
        guard let lhs else { return false }
        return URL(fileURLWithPath: lhs, isDirectory: true).standardizedFileURL.path
            == URL(fileURLWithPath: rhs, isDirectory: true).standardizedFileURL.path
    }

    private static func savedState(
        _ state: DownloadJobState, isBoundTo artifact: DiscoveredArtifact
    ) -> Bool {
        guard state.plan.model == artifact.model else { return false }
        return sameFilesystemPath(state.artifactRootPath, artifact.rootPath)
            || sameFilesystemPath(state.destinationPath, artifact.rootPath)
    }

    /// Returns a warning only when durable bookkeeping could not be fully
    /// retired. In-memory controllers are always removed after the bytes are
    /// gone so the current process never presents a stale Ready state.
    private func forgetDownloadRecords(boundTo artifact: DiscoveredArtifact) -> String? {
        var jobsToForget = Set<DownloadJobID>()
        var warnings: [String] = []

        if let downloadStateStore {
            do {
                for state in try downloadStateStore.all()
                where Self.savedState(state, isBoundTo: artifact) {
                    jobsToForget.insert(state.job)
                }
                for job in jobsToForget {
                    do {
                        try downloadStateStore.remove(job)
                    } catch {
                        warnings.append("job \(job.rawValue.uuidString): \(error)")
                    }
                }
            } catch {
                warnings.append("saved jobs could not be listed: \(error)")
            }
        }

        for (job, controller) in downloadJobs
        where controller.model == artifact.model
            && Self.sameFilesystemPath(controller.destinationPath, artifact.rootPath)
        {
            jobsToForget.insert(job)
        }
        for (job, pending) in pendingRestoredDownloads
        where Self.savedState(pending.state, isBoundTo: artifact) {
            jobsToForget.insert(job)
        }

        for job in jobsToForget {
            downloadJobs.removeValue(forKey: job)
            pendingRestoredDownloads.removeValue(forKey: job)
            downloadRecoveryIssues.removeAll { $0.job == job }
        }
        if let id = artifact.model, let selected = selectedDownloadJob[id],
            jobsToForget.contains(selected)
        {
            selectedDownloadJob[id] = downloadJobs(for: id).first?.jobID
        }
        if let id = artifact.model, let entry = entry(id) {
            ensureDownloadDraft(for: entry)
        }
        return warnings.isEmpty ? nil : warnings.joined(separator: "; ")
    }

    #if DEBUG
        /// Promote a prepared draft into the durable job table under a
        /// fabricated identity, without a manager and without moving a byte.
        ///
        /// `prepareDownload` returns a *draft* — a controller with no job id —
        /// and Downloads and Download details are lists of jobs, so a draft is
        /// invisible to both. This is the same bargain `markStateForPreview`
        /// makes one level down: nothing here is compiled into Release, and the
        /// table it writes is the one the manager's own callback writes.
        func registerDownloadJobForPreview(
            _ job: DownloadJobID, controller: DownloadController
        ) {
            downloadDrafts[controller.model] = nil
            downloadJobs[job] = controller
            selectedDownloadJob[controller.model] = job
            controller.onStateChanged = { [weak self] _ in self?.updateProcessLifecycle() }
            updateProcessLifecycle()
        }
    #endif

    private func retireDownloadRecoveryIssues(for model: ModelID) {
        let matching = downloadRecoveryIssues.filter { $0.model == model }
        guard !matching.isEmpty else { return }
        for issue in matching {
            try? downloadStateStore?.remove(issue.job)
        }
        downloadRecoveryIssues.removeAll { $0.model == model }
        if downloadRecoveryIssues.isEmpty {
            downloadServiceError = nil
            didCompleteDownloadRestore = true
        }
    }

    private func makeDownloadController(entry: CatalogEntry) -> DownloadController {
        connected(DownloadController(entry: entry, manager: downloadManager))
    }

    /// `controller` with the callbacks every new download reports through.
    private func connected(_ controller: DownloadController) -> DownloadController {
        controller.onJobRegistered = { [weak self, weak controller] job in
            guard let self, let controller else { return }
            self.downloadDrafts[controller.model] = nil
            self.downloadJobs[job] = controller
            self.selectedDownloadJob[controller.model] = job
            self.retireDownloadRecoveryIssues(for: controller.model)
            self.updateProcessLifecycle()
        }
        controller.onStateChanged = { [weak self] _ in self?.updateProcessLifecycle() }
        controller.onTransferRequested = { [weak self] in self?.continueDownloadsInBackground() }
        if downloadStateStore != nil {
            controller.onArtifactVerified = { [weak self] job, destination, proof in
                self?.registerDownloadedArtifact(job: job, at: destination, proof: proof)
            }
        }
        return controller
    }

    private func ensureDownloadDraft(for entry: CatalogEntry) {
        guard downloadDrafts[entry.id] == nil,
            !downloadJobs.values.contains(where: { $0.model == entry.id && !$0.isUpdate })
        else { return }
        downloadDrafts[entry.id] = makeDownloadController(entry: entry)
    }

    private func attachRestoredDownload(
        state: DownloadJobState, summary: DownloadJobSummary, entry: CatalogEntry
    ) {
        guard downloadJobs[state.job] == nil else { return }
        let controller = DownloadController(
            entry: entry, manager: downloadManager, restoredState: state, summary: summary)
        controller.onArtifactVerified = { [weak self] job, destination, proof in
            self?.registerDownloadedArtifact(job: job, at: destination, proof: proof)
        }
        controller.onStateChanged = { [weak self] _ in self?.updateProcessLifecycle() }
        controller.onTransferRequested = { [weak self] in self?.continueDownloadsInBackground() }
        downloadJobs[state.job] = controller
        updateProcessLifecycle()
        guard !controller.isUpdate else {
            ensureDownloadDraft(for: entry)
            return
        }
        downloadDrafts[entry.id] = nil
        if let selected = selectedDownloadJob[entry.id],
            let existing = downloadJobs[selected], existing.updatedAt >= controller.updatedAt
        {
            return
        }
        selectedDownloadJob[entry.id] = state.job
    }

    private func attachPendingRestoredDownloads() {
        var stillPending = pendingRestoredDownloads
        for pending in pendingRestoredDownloads.values {
            let state = pending.state
            guard let entry = entry(state.plan.model) else { continue }
            attachRestoredDownload(state: state, summary: pending.summary, entry: entry)
            stillPending.removeValue(forKey: state.job)
        }
        pendingRestoredDownloads = stillPending
    }

    private enum PendingProofReplayOutcome {
        case replayed
        case deferredForUnmountedVolume
        case retire
    }

    private static func directoryExistsUnderActiveScope(at url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory)
            && isDirectory.boolValue
    }

    private static func childURL(
        for destination: URL, underScopedParent scopedParent: URL, recordedParentPath: String
    ) -> URL? {
        let recordedParent = URL(
            fileURLWithPath: InstalledModels.canonicalEvidenceKey(for: recordedParentPath),
            isDirectory: true
        ).pathComponents
        let target = URL(
            fileURLWithPath: InstalledModels.canonicalEvidenceKey(for: destination.path),
            isDirectory: true
        ).pathComponents
        guard target.count >= recordedParent.count,
            Array(target.prefix(recordedParent.count)) == recordedParent
        else { return nil }
        var child = scopedParent.standardizedFileURL
        for component in target.dropFirst(recordedParent.count) {
            child.appendPathComponent(component, isDirectory: true)
        }
        return child
    }

    private func registerVerifiedDestination(
        state: DownloadJobState, destination: URL, proof: DownloadVerificationProof?
    ) -> String? {
        // Not `addLocation`. A download lands inside the folder the operator
        // picked, and that folder is usually a location they registered long
        // ago; adding the artifact directory as a second location gives the
        // scanner two roots over one tree, and the model page then lists the
        // same copy twice and verifies it twice.
        //
        // When the operator picked a fresh non-artifact parent folder that
        // nothing covers yet, register that parent folder through the
        // durable parent bookmark minted at start time so subsequent
        // downloads can save siblings beside this copy rather than seeing
        // an empty Save to list.
        var registeredParent = false
        if let parentPath = state.parentPath,
            let parentBookmark = state.parentBookmark,
            installed.coveringLocationPath(
                of: URL(fileURLWithPath: parentPath, isDirectory: true)) == nil,
            let parentResolved = try? storage.resolveBookmarkData(parentBookmark)
        {
            defer { parentResolved.scope.release() }
            let expectedParent = InstalledModels.canonicalEvidenceKey(for: parentPath)
            let parentCanonical = InstalledModels.canonicalEvidenceKey(
                for: parentResolved.scope.url.path)
            let destComponents = URL(
                fileURLWithPath: InstalledModels.canonicalEvidenceKey(for: destination.path),
                isDirectory: true
            ).pathComponents
            let parentComponents = URL(
                fileURLWithPath: parentCanonical, isDirectory: true
            ).pathComponents
            if parentCanonical == expectedParent,
                destComponents.count > parentComponents.count,
                Array(destComponents.prefix(parentComponents.count)) == parentComponents,
                !ArtifactFolderPolicy.isArtifactRoot(parentResolved.scope.url)
            {
                installed.registerDownloadDestination(parentResolved.scope.url)
                if case .added = installed.lastAddOutcome {
                    registeredParent = true
                } else if case .alreadyRegistered = installed.lastAddOutcome {
                    registeredParent = true
                }
            }
        }
        if !registeredParent {
            installed.registerDownloadDestination(destination)
        }
        switch installed.lastAddOutcome {
        case .added, .alreadyRegistered:
            // The transfer read every published file against the published
            // digests. Hand that over so the copy reads verified without a
            // third pass over the drive (ADR 0019).
            if state.update != nil {
                // An update's transfer holds only what changed; the copy
                // moves to the new commit by the verifier's carry-forward.
                let installed = self.installed
                Task { [weak self] in
                    await installed.finishUpdate(at: destination)
                    await self?.retireUpdateJobsIfCurrent(at: destination)
                }
            } else if let proof {
                installed.recordDownloadVerification(proof)
            }
            return nil
        case .failed(let reason):
            return "the finished download could not be registered as a folder: \(reason)"
        case .cancelled:
            return "the finished download could not be registered as a folder"
        case nil:
            return "the finished download produced no folder registration result"
        }
    }

    private func replayPendingDownloadProof(
        state: DownloadJobState, destination: URL, proof: DownloadVerificationProof
    ) -> PendingProofReplayOutcome {
        if let bookmark = state.destinationBookmark,
            let resolved = try? storage.resolveBookmarkData(bookmark)
        {
            defer { resolved.scope.release() }
            let destinationCanonical = InstalledModels.canonicalEvidenceKey(for: destination.path)
            let recordedCanonical = InstalledModels.canonicalEvidenceKey(
                for: state.destinationPath)
            let resolvedCanonical = InstalledModels.canonicalEvidenceKey(
                for: resolved.scope.url.path)
            if resolvedCanonical == destinationCanonical,
                recordedCanonical == destinationCanonical
            {
                guard Self.directoryExistsUnderActiveScope(at: resolved.scope.url) else {
                    return .retire
                }
                if registerVerifiedDestination(
                    state: state, destination: resolved.scope.url, proof: proof) == nil
                {
                    return .replayed
                }
            }
        }

        if let covering = installed.coveringLocation(of: destination) {
            if covering.isMounted == false {
                return .deferredForUnmountedVolume
            }
            if let scope = try? storage.resolve(covering.key) {
                defer { scope.release() }
                guard let child = Self.childURL(
                    for: destination, underScopedParent: scope.url,
                    recordedParentPath: covering.recordedPath),
                    Self.directoryExistsUnderActiveScope(at: child)
                else {
                    return .retire
                }
                installed.recordDownloadVerification(proof)
                return .replayed
            }
            return .deferredForUnmountedVolume
        }

        if let parentPath = state.parentPath,
            let parentBookmark = state.parentBookmark,
            let parentResolved = try? storage.resolveBookmarkData(parentBookmark)
        {
            defer { parentResolved.scope.release() }
            guard let child = Self.childURL(
                for: destination, underScopedParent: parentResolved.scope.url,
                recordedParentPath: parentPath),
                Self.directoryExistsUnderActiveScope(at: child)
            else {
                return .retire
            }
            if !ArtifactFolderPolicy.isArtifactRoot(parentResolved.scope.url) {
                installed.registerDownloadDestination(parentResolved.scope.url)
            } else {
                installed.registerDownloadDestination(child)
            }
            switch installed.lastAddOutcome {
            case .added, .alreadyRegistered:
                installed.recordDownloadVerification(proof)
                return .replayed
            default:
                return .retire
            }
        }

        return .retire
    }

    private func registerDownloadedArtifact(
        job: DownloadJobID, at destination: URL, proof: DownloadVerificationProof?
    ) {
        // Concurrent jobs may point at different drives, so the durable
        // per-job bookmark is the only authority for this callback. The picker
        // does not create a second global destination grant.
        do {
            guard let state = try downloadStateStore?.load(job),
                let bookmark = state.destinationBookmark
            else {
                throw StorageError.bookmarkDataUnresolvable(
                    reason: "job \(job.rawValue) has no durable destination bookmark")
            }
            let resolved = try storage.resolveBookmarkData(bookmark)
            defer { resolved.scope.release() }
            let recorded = URL(fileURLWithPath: state.destinationPath, isDirectory: true)
                .standardizedFileURL
            guard resolved.scope.url.standardizedFileURL == destination.standardizedFileURL,
                recorded == destination.standardizedFileURL
            else {
                throw StorageError.volumeUnavailable(path: destination.path)
            }
            artifactRegistrationError = registerVerifiedDestination(
                state: state, destination: destination, proof: proof)
        } catch {
            artifactRegistrationError =
                "the finished download could not be registered as a folder: \(error)"
        }
        artifactRegistrationModel =
            artifactRegistrationError == nil ? nil : downloadJobs[job]?.model
    }

    /// The runner's own capabilities, so a settings screen can offer exactly the
    /// knobs and the token ceiling this model honours instead of offering
    /// something that will be refused later.
    func capabilities(for id: ModelID) -> RunnerCapabilities? {
        guard entry(id) != nil else { return nil }
        return runtimes.runtime(for: id)?.capabilities
    }

    /// Runtime fitness is a property of what this binary actually linked, not
    /// of catalogue metadata. A descriptor may advertise `decodeRunner` as a
    /// known capability while the current App has no verified runner/tokenizer
    /// pair; product UI must follow the latter.
    func hasVerifiedRuntime(for id: ModelID) -> Bool {
        guard let runtime = runtimes.runtime(for: id) else { return false }
        if runtime.trust.isVerified { return true }
        #if DEBUG
            return reviewOffersChatOnPreviewRuntime
        #else
            return false
        #endif
    }

    func effectiveProductFitness(for entry: CatalogEntry) -> PlatformFitness {
        let descriptor = entry.descriptor
        // The same gate the model page's New chat uses, so the page cannot
        // offer a chat and say "not in this version" beside it.
        guard let runtime = runtimes.runtime(for: entry.id), hasVerifiedRuntime(for: entry.id)
        else {
            return PlatformFitness(
                verdict: .noRunner,
                reason: UserNotice.cannotChatYet(model: descriptor.compactName).text,
                requiredFreeBytes: descriptor.totalBytes,
                headroomBytes: nil)
        }
        guard runtime.capabilities.layout == descriptor.layout else {
            return PlatformFitness(
                verdict: .noRunner,
                reason: UserNotice.cannotUse(model: descriptor.compactName).text,
                requiredFreeBytes: descriptor.totalBytes,
                headroomBytes: nil)
        }

        let minimum = runtime.capabilities.minimumBudgetBytes
        let headroom = Self.saturatingSignedDifference(
            device.processMemoryBudgetBytes, minimum)
        guard device.processMemoryBudgetBytes >= minimum else {
            return PlatformFitness(
                verdict: .refused,
                reason: UserNotice.cannotRunHere(
                    model: descriptor.compactName, minimum: minimum,
                    available: device.processMemoryBudgetBytes,
                    device: MinirunDeviceClass.current.displayName
                ).text,
                requiredFreeBytes: descriptor.totalBytes,
                headroomBytes: headroom)
        }
        if device.platform == .iOS && !device.hasIncreasedMemoryLimitEntitlement {
            return PlatformFitness(
                verdict: .runnableWithCaveats,
                reason: "",
                requiredFreeBytes: descriptor.totalBytes,
                headroomBytes: headroom)
        }
        return PlatformFitness(
            verdict: .runnable,
            reason: "",
            requiredFreeBytes: descriptor.totalBytes,
            headroomBytes: headroom)
    }

    private static func saturatingSignedDifference(_ lhs: UInt64, _ rhs: UInt64) -> Int64 {
        if lhs >= rhs {
            let difference = lhs - rhs
            return difference > UInt64(Int64.max) ? .max : Int64(difference)
        }
        let difference = rhs - lhs
        return difference > UInt64(Int64.max) ? .min : -Int64(difference)
    }

    /// Whether the chat's next reply drafts ahead, where its model has a
    /// draft head (Draft ahead in Chat Settings).
    func draftsAhead(in conversation: Conversation) -> Bool {
        conversation.settings.resolvedDraftsAhead(
            legacySwitch: Qwen4MTPSetting.isEnabled(in: userDefaults))
    }

    /// Sets Draft ahead for one chat; its next reply takes it.
    func setDraftsAhead(_ isOn: Bool, in conversationID: UUID) {
        guard !isRunning(conversationID) else { return }
        update(conversationID) { $0.settings.draftsAhead = isOn }
    }

    /// The KV cache precision of `conversation` for a model that supports
    /// runtime KV cache quantization (`.bf16` when unset).
    func kvQuantMode(in conversation: Conversation) -> Qwen4KVQuantMode {
        conversation.settings.qwen4KVQuantMode
    }

    /// Sets the KV cache precision for one chat; its dial, reply limit and
    /// next reply take it. `.bf16` is stored as `nil`, the default.
    func setKVQuantMode(_ mode: Qwen4KVQuantMode, in conversationID: UUID) {
        guard !isRunning(conversationID) else { return }
        guard let current = conversation(conversationID),
            capabilities(for: current.settings.model)?.supportsKVQuantization == true
        else { return }
        update(conversationID) {
            $0.settings.kvQuantMode = mode == .bf16 ? nil : mode.rawValue
        }
        if let conversation = conversation(conversationID),
            budgetPlan(for: conversation)?.refusal == nil
        {
            runPreparationBudgetTargets.removeValue(forKey: conversationID)
            runPreparationErrors.removeValue(forKey: conversationID)
        }
    }

    /// Change the model for an existing chat as one state transition. Values
    /// the new runner cannot honour are removed in the same persisted edit, so
    /// no render or request can observe a V4-only knob attached to K3 (or the
    /// reverse).
    func selectModel(_ id: ModelID, in conversationID: UUID) {
        guard !isRunning(conversationID), modelAvailability(for: id).isAvailable,
            let capabilities = capabilities(for: id),
            let current = conversation(conversationID)
        else { return }
        let budget = Self.restatedBudget(
            current.settings.memoryBudgetBytes,
            wasDerived: budgetIsDerived(in: current),
            movingTo: defaultBudgetPlan(for: id))
        update(conversationID) { conversation in
            conversation.settings.model = id
            if let budget { conversation.settings.memoryBudgetBytes = budget }
            Self.constrain(&conversation.settings, to: capabilities)
        }
        preparedWorkingSetReserves.removeValue(forKey: conversationID)
    }

    /// **The rule for a budget when the chat's model changes.**
    ///
    /// A budget belongs to a model: 8.00 GB is K3's floor and more than three
    /// times V4's, so carrying one model's number onto another is carrying a
    /// statement about the wrong artifact. But the number may also be one the
    /// operator chose deliberately, and re-deriving that would be the settings
    /// panel overruling them.
    ///
    /// So the two cases are separated by where the current value came from:
    ///
    /// * **Derived** — it still equals the old model's new-chat default or one
    ///   of that model's own presets, so nobody has personally stated it. It is
    ///   re-derived to the new model's default, which is that model's own
    ///   preset.
    /// * **Customized** — anything else. It is kept, and moved only when the
    ///   new model's floor or this device's ceiling makes it impossible to
    ///   state; it is never silently jumped to a different preset.
    private static func restatedBudget(
        _ current: UInt64, wasDerived: Bool, movingTo target: BudgetPlan?
    ) -> UInt64? {
        guard let target else { return nil }
        if wasDerived { return target.budgetBytes }
        let ceiling = target.deviceCeilingBytes
        let floor = target.profile.refusalThresholdBytes
        guard floor <= ceiling else { return nil }
        return min(ceiling, max(floor, current))
    }

    /// Whether this chat's budget is still one the app derived — the model's
    /// new-chat default, or one of the presets the dial offers for it.
    private func budgetIsDerived(in conversation: Conversation) -> Bool {
        let stated = conversation.settings.memoryBudgetBytes
        if defaultBudgetPlan(for: conversation.settings.model)?.budgetBytes == stated {
            return true
        }
        guard let plan = budgetPlan(for: conversation) else { return false }
        return BudgetPlan.Preset.allCases.contains { plan.budget(for: $0) == stated }
    }

    /// The equivalent transition for the defaults copied into a new chat.
    func setDefaultModel(_ id: ModelID) {
        guard modelAvailability(for: id).isAvailable,
            let capabilities = capabilities(for: id)
        else { return }
        var updated = defaults
        updated.model = id
        if !capabilities.supportedKnobs.contains("deterministicReadAheadLayers") {
            updated.deterministicReadAheadLayers = nil
        }
        defaults = updated
    }

    private static func constrain(
        _ settings: inout ConversationSettings, to capabilities: RunnerCapabilities
    ) {
        settings.maximumNewTokens = min(
            max(1, settings.maximumNewTokens), max(1, capabilities.maximumNewTokens))
        if !capabilities.supportedKnobs.contains("deterministicReadAheadLayers") {
            settings.deterministicReadAheadLayers = nil
        }
        if !capabilities.supportedKnobs.contains("expertReadAhead") {
            settings.expertReadAhead = nil
        }
        if !capabilities.supportedKnobs.contains("expertPoolSlots") {
            settings.expertPoolSlots = nil
        }
        if !capabilities.supportsKVQuantization {
            settings.kvQuantMode = nil
        }
    }

    /// Discovery plus runner registration, in that order: the catalog may say a
    /// model exists without a single byte of it being reachable on this device.
    func modelAvailability(for id: ModelID) -> ModelRunAvailability {
        guard let entry = entry(id) else { return .missingFromCatalog }
        let installations = installed.installations(of: id)
        guard !installations.isEmpty else { return .notFoundByScan }

        let mounted = installed.report.locations
            .filter(\.isMounted)
            .flatMap { $0.artifacts(for: id) }
        guard !mounted.isEmpty else { return .storageUnavailable }
        let complete = mounted.filter { $0.isComplete != false }
        guard !complete.isEmpty else {
            return .incompleteArtifact
        }
        let verified = complete.filter { $0.verification == .fullyVerified }
        guard !verified.isEmpty else {
            return .unverifiedArtifact
        }
        guard let runtime = runtimes.runtime(for: entry.id) else {
            return .runtimeUnavailable
        }
        guard verified.contains(where: runtime.accepts) else {
            return .runtimeFilesUnavailable
        }
        return .available
    }

    func canRun(_ conversation: Conversation) -> Bool {
        localCopyRemovalInFlight?.model != conversation.settings.model
            && modelAvailability(for: conversation.settings.model).isAvailable
            && budgetPlan(for: conversation)?.isRunnable == true
    }

    var canCreateConversation: Bool { newChatModel != nil }

    var canCreateReadyConversation: Bool {
        if case .ready = chatReadiness { return true }
        return false
    }

    var newConversationUnavailableReason: String? {
        guard newChatModel == nil else { return nil }
        return modelAvailability(for: defaults.model).reason
    }

    /// A restart-safe first-run path, projected only from current authorities.
    /// Prefer the stated default when it is runnable; otherwise offer any
    /// runnable model without silently changing that default.
    var chatReadiness: ChatReadiness {
        if modelAvailability(for: defaults.model).isAvailable {
            return .ready(model: defaults.model)
        }
        if let available = entries.first(where: {
            modelAvailability(for: $0.id).isAvailable
        }) {
            return .ready(model: available.id)
        }

        if entries.isEmpty {
            if isRefreshing || isRefreshingPublishedModels || isAwaitingInitialCatalog {
                return .loadingCatalog
            }
            if catalogError != nil { return .catalogUnavailable }
            return .needsModel
        }

        if installed.isScanning { return .scanningStorage }

        let mountedArtifacts = installed.report.locations
            .filter(\.isMounted)
            .flatMap(\.artifacts)
        let verificationCandidate = mountedArtifacts.first { artifact in
            guard artifact.isComplete != false, artifact.verification != .fullyVerified,
                let id = artifact.model, let runtime = runtimes.runtime(for: id),
                runtime.accepts(artifact)
            else { return false }
            return entry(id) != nil
        }
        if let id = verificationCandidate?.model {
            return .needsVerification(model: id)
        }

        if !installed.hasLocation { return .needsStorage }
        return .needsModel
    }

    /// Both model pickers contain only chat runtimes backed by a completely
    /// verified artifact in the latest storage scan. Models may still appear in
    /// the Models manager when this build cannot chat with them; storage and
    /// runtime support are deliberately separate truths. An unavailable
    /// persisted value remains in the conversation document, but never leaks
    /// into a menu whose promise is "models this chat can run now".
    func modelPickerChoices(current _: ModelID) -> [ModelPickerChoice] {
        let catalogModels = Set(entries.map(\.id))
        var seen: Set<ModelID> = []
        var choices: [ModelPickerChoice] = []

        for artifact in installed.report.locations.flatMap(\.artifacts) {
            guard let id = artifact.model else { continue }
            guard catalogModels.contains(id) else { continue }
            guard let catalogEntry = entry(id) else { continue }
            let availability = modelAvailability(for: id)
            guard availability.isAvailable else { continue }
            guard seen.insert(id).inserted else { continue }
            let presented = installed.runnableArtifact(for: id).flatMap(installed.publication(of:))
                ?? catalogEntry.descriptor
            choices.append(
                ModelPickerChoice(
                    id: "model.\(id.rawValue)",
                    modelID: id,
                    displayName: presented.compactName,
                    baseName: presented.baseName,
                    precisionTag: presented.precisionTag,
                    availability: availability))
        }

        return choices.sorted { lhs, rhs in
            if lhs.modelID == nil, rhs.modelID != nil { return false }
            if lhs.modelID != nil, rhs.modelID == nil { return true }
            return ModelNameFormatting.areInCatalogOrder(
                lhsBaseName: lhs.baseName, lhsPrecisionTag: lhs.precisionTag,
                lhsID: lhs.modelID ?? ModelID(lhs.id),
                rhsBaseName: rhs.baseName, rhsPrecisionTag: rhs.precisionTag,
                rhsID: rhs.modelID ?? ModelID(rhs.id))
        }
    }

    /// Runnable models in catalog order, carrying each runnable copy's true
    /// publication name and precision tag (for New Chat menus across platforms).
    var readyModelChoices: [ModelPickerChoice] {
        modelPickerChoices(current: newChatModel ?? defaults.model)
            .filter { choice in
                choice.modelID.map { modelAvailability(for: $0).isAvailable } ?? false
            }
    }

    /// The published catalog, largest model first.
    private var entriesBySize: [CatalogEntry] {
        entries.sorted { $0.descriptor.totalBytes > $1.descriptor.totalBytes }
    }

    /// Whether `id` was resolved from a live Hub response, a persisted
    /// live/cached snapshot, or an active publication binding (as opposed to
    /// being present in `snapshot` solely as an unresolved bundled recognition
    /// fallback).
    private func isResolvedCatalogEntry(_ id: ModelID) -> Bool {
        if resolvedCatalogIDs.contains(id) { return true }
        if qwen4?.descriptor?.id == id { return true }
        return false
    }

    /// Merge unresolved bundled recognition descriptors into a partial live or
    /// cached snapshot so verified local models on disk retain their identity,
    /// verification authority, and chat availability while resolved descriptors
    /// always take precedence.
    static func mergingBundledRecognition(
        into resolved: ModelCatalogSnapshot,
        bundled: ModelCatalogSnapshot
    ) -> ModelCatalogSnapshot {
        let resolvedIDs = Set(resolved.models.map(\.id))
        let resolvedRepos = Set(
            resolved.models.compactMap { $0.source.repo?.repoID.lowercased() })
        let fallbacks = bundled.models.filter { descriptor in
            guard !resolvedIDs.contains(descriptor.id) else { return false }
            if let repo = descriptor.source.repo?.repoID.lowercased(),
                resolvedRepos.contains(repo)
            {
                return false
            }
            return true
        }
        guard !fallbacks.isEmpty else { return resolved }
        return ModelCatalogSnapshot(
            schemaVersion: resolved.schemaVersion,
            generatedAt: resolved.generatedAt,
            origin: resolved.origin,
            models: (resolved.models + fallbacks).sorted { $0.id.rawValue < $1.id.rawValue },
            retained: resolved.retained)
    }

    /// A bundled descriptor can recognize a scanned artifact, but cannot prove
    /// that a repository is currently published. Only the explicitly labelled
    /// DEBUG review fixture may render bundled sample rows.
    var catalogEntriesForPresentation: [CatalogEntry] {
        guard snapshot.origin != .bundled || visualReviewNotice != nil else { return [] }
        if visualReviewNotice != nil { return entriesBySize }
        return entriesBySize.filter { isResolvedCatalogEntry($0.id) }
    }

    /// Lightweight remote rows. Unlike `catalogEntriesForPresentation`, these
    /// never imply that file counts or sizes have been resolved.
    ///
    /// The bundled catalogue is a recognition table, not proof that a
    /// repository is published right now, and it is the table a launch without
    /// a saved catalogue starts from. Gate these rows on origin exactly as the
    /// storefront rows are gated, so seeding recognition never turns into a
    /// claim about what Hugging Face is currently serving.
    var publishedModelsForPresentation: [PublishedModelReference] {
        guard publishedModelsOrigin != .bundled || visualReviewNotice != nil else { return [] }
        return publishedModels.sorted(by: PublishedModelReference.areInCatalogOrder)
    }

    /// A fully resolved entry is reusable only at the exact listed commit and
    /// only after it has been resolved from the Hub (or its live cache), never
    /// from the bundled recognition table alone. An older cached descriptor
    /// remains valid for its verified local bytes, but it must not supply
    /// sizes for a newer remote row.
    func resolvedEntry(for published: PublishedModelReference) -> CatalogEntry? {
        if let binding = qwen4, Qwen4Binding.claims(published) {
            guard binding.descriptor?.source.repo == published.repository,
                let entry = entry(published.id),
                entry.descriptor.source.repo == published.repository
            else { return nil }
            return entry
        }
        guard snapshot.origin != .bundled || visualReviewNotice != nil,
            visualReviewNotice != nil || isResolvedCatalogEntry(published.id),
            let entry = entry(published.id),
            entry.descriptor.source.repo == published.repository
        else { return nil }
        return entry
    }

    /// Whether the registered runtime for `artifact`'s model rejects the
    /// copy's index (e.g. a verified pre-tokenizer DeepSeek V4 Flash copy
    /// whose `index.json` lacks `configuration` and `tokenizer`).
    func runtimeRejects(_ artifact: DiscoveredArtifact) -> Bool {
        guard let id = artifact.model, let runtime = runtimes.runtime(for: id) else { return false }
        return !runtime.accepts(artifact)
    }

    /// The models with files on this device: the first section of Models.
    /// Unverified and unsupported local containers stay visible: both are
    /// storage facts a person may need to inspect or repair.
    var localEntriesForPresentation: [CatalogEntry] {
        let localIDs = Set(
            installed.report.locations
                .flatMap(\.artifacts)
                .compactMap(\.model))
        // A remote listing requires live/cache publication evidence, but a
        // local row has stronger evidence of its own: discovery found bytes
        // whose index matches this descriptor. Keep that row available when
        // offline even if the only recognition table in memory is bundled.
        return entriesBySize.filter { localIDs.contains($0.id) }
    }

    /// Before the first live response there is no catalog evidence yet. That
    /// is a loading state, not proof that a persisted conversation's model has
    /// disappeared from Hugging Face.
    var isAwaitingInitialCatalog: Bool {
        #if DEBUG
            if reviewAwaitsCatalog { return true }
        #endif
        return visualReviewNotice == nil && !hasCompletedPublishedModelLoad
            && catalogError == nil
    }

    /// Whether a chat on `id` waits for the list: before its first answer,
    /// or while a binding fetches the entry the list does not hold yet. Once
    /// both have ended, a model the list does not hold is one this version
    /// cannot use.
    func isAwaitingCatalogEntry(for id: ModelID) -> Bool {
        if isAwaitingInitialCatalog { return true }
        return modelsAwaitingBinding.contains(id) && entry(id) == nil
    }

    /// Refresh the fast Hugging Face repository index. This operation never
    /// walks an artifact tree and therefore cannot itself update verification,
    /// byte counts or download plans.
    func refreshPublishedModels() async {
        guard allowsLiveCatalogRefresh else { return }
        guard !isRefreshingPublishedModels else { return }
        let wasPreviouslyAttempted = didAttemptPublishedModelLoadThisLaunch
        didAttemptPublishedModelLoadThisLaunch = true
        isRefreshingPublishedModels = true
        catalogError = nil
        var wasCancelled = false
        defer {
            isRefreshingPublishedModels = false
            if !wasCancelled {
                hasCompletedPublishedModelLoad = true
            }
        }
        do {
            publishedModels = ownedListing(try await catalogService.publishedModels())
            publishedModelsOrigin = .live
            if persistsDefaults {
                userDefaults.set(
                    Self.bundledRecognizedReposFingerprint,
                    forKey: Self.lastRefreshedBundledReposKey)
            }
            attemptedLocalPublishedResolutions.removeAll()
            schedulePublishedResolutionForLocalModels(in: installed.report)
            schedulePublishedResolutionForSavedTransfers()
        } catch let error as CatalogError {
            catalogError = error
        } catch {
            if error.isRequestCancellation {
                wasCancelled = true
                if publishedModelsOrigin != .live {
                    didAttemptPublishedModelLoadThisLaunch = wasPreviouslyAttempted
                }
                return
            }
            catalogError = .malformedResponse("\(error)")
        }
    }

    /// Cache-first, stale-while-revalidate entry for Find Models. Opening the
    /// browser updates its lightweight index once per launch; reopening the
    /// sheet never repeats the request. The explicit Refresh button remains
    /// available after that attempt.
    func refreshPublishedModelsIfNeeded() async {
        guard !didAttemptPublishedModelLoadThisLaunch else { return }
        await refreshPublishedModels()
    }

    /// Resolve one selected remote row into complete tree-derived metadata and
    /// merge it with the offline runtime cache. Multiple UI tasks asking for
    /// the same row coalesce at the MainActor boundary.
    @discardableResult
    func resolvePublishedModel(_ published: PublishedModelReference) async throws
        -> CatalogEntry
    {
        if let resolved = resolvedEntry(for: published) { return resolved }
        if publishedResolutionsInFlight.contains(published) {
            while publishedResolutionsInFlight.contains(published) {
                try Task.checkCancellation()
                try await Task.sleep(for: .milliseconds(25))
            }
            if let resolved = resolvedEntry(for: published) { return resolved }
            if let failure = publishedResolutionFailures[published] {
                throw failure
            }
            // The in-flight caller was cancelled without recording a failure;
            // let this still-active caller resolve (or coalesce onto a sibling).
            return try await resolvePublishedModel(published)
        }

        publishedResolutionFailures.removeValue(forKey: published)
        publishedResolutionsInFlight.insert(published)
        defer { publishedResolutionsInFlight.remove(published) }
        do {
            if let binding = qwen4, Qwen4Binding.claims(published) {
                // Qwen4's entry has one owner, its binding, which builds it
                // only from the pinned publication's tree. The generic
                // resolution would build an unrecognised entry for this
                // repository that the binding then replaces.
                guard published == Qwen4Binding.reference else {
                    throw CatalogError.malformedResponse(
                        "\(published.repository.repoID) is bound from its pinned publication only")
                }
                do {
                    try await binding.bindPublication()
                } catch {
                    if error.isRequestCancellation { throw CancellationError() }
                    binding.noteRefusal(error)
                    throw error
                }
                applyCatalog(
                    snapshot, replacingPublishedModels: false, updatingResolvedIDs: false)
            } else {
                let result = try await catalogService.resolvePublishedModel(published)
                applyCatalog(
                    result.snapshot, replacingPublishedModels: false,
                    preservingBundledRecognition: true)
                catalogCacheWarning = result.cacheWarning
            }
            guard let resolved = resolvedEntry(for: published) else {
                throw CatalogError.malformedResponse(
                    "resolved model \(published.repository.repoID) was not retained")
            }
            return resolved
        } catch let error as CatalogError {
            publishedResolutionFailures[published] = error
            throw error
        } catch {
            if error.isRequestCancellation {
                throw CancellationError()
            }
            let failure = CatalogError.malformedResponse("\(error)")
            publishedResolutionFailures[published] = failure
            throw failure
        }
    }

    /// Ask MinirunKit's real catalog service. The live snapshot becomes the
    /// visible catalog and the scanner's identity table in one operation; any
    /// disagreement with the build's bundled baseline remains visible.
    func refreshCatalog() async {
        guard allowsLiveCatalogRefresh else { return }
        guard !isRefreshing else { return }
        isRefreshing = true
        catalogError = nil
        catalogCacheWarning = nil
        defer { isRefreshing = false }
        do {
            let result = try await catalogService.refreshResult()
            applyCatalog(result.snapshot)
            catalogCacheWarning = result.cacheWarning
        } catch let error as CatalogError {
            catalogError = error
            recoverCachedCatalog(after: error)
        } catch {
            let failure = CatalogError.malformedResponse("\(error)")
            catalogError = failure
            recoverCachedCatalog(after: failure)
        }
    }

    private func applyCatalog(
        _ fresh: ModelCatalogSnapshot,
        replacingPublishedModels: Bool = true,
        preservingBundledRecognition: Bool = false,
        updatingResolvedIDs: Bool = true
    ) {
        // Models is the live Hugging Face catalogue. A locally built model
        // carried by a bundled snapshot was not discovered by this request and
        // must not survive into a previously written cache as a visible preset.
        let policed = ProductCatalogPolicy.applying(to: fresh)
        if updatingResolvedIDs {
            resolvedCatalogIDs = fresh.origin == .bundled ? [] : Set(policed.models.map(\.id))
        }
        let withRecognition =
            if preservingBundledRecognition, let recognitionFallback {
                Self.mergingBundledRecognition(into: policed, bundled: recognitionFallback)
            } else {
                policed
            }
        // Qwen4's bound entry is added after the policy.
        let fresh = qwen4?.applying(to: withRecognition) ?? withRecognition
        let publishedSource = qwen4?.applying(to: policed) ?? policed
        preparedArtifactCensuses = preparedArtifactCensuses.filter { id, _ in
            snapshot.descriptor(id) == fresh.descriptor(id)
        }
        preparedDeepSeekLadders = preparedDeepSeekLadders.filter { id, _ in
            snapshot.descriptor(id) == fresh.descriptor(id)
        }
        preparedGGMLLadders = preparedGGMLLadders.filter { id, _ in
            snapshot.descriptor(id) == fresh.descriptor(id)
        }
        let freshEntries = AppCatalogAdapter.entries(from: fresh)
        snapshot = fresh
        entries = freshEntries
        if replacingPublishedModels {
            publishedModels = ownedListing(Self.publishedReferences(from: publishedSource))
            publishedModelsOrigin = publishedSource.origin
            hasCompletedPublishedModelLoad = true
        }
        divergences = fresh.divergence(
            from: ProductCatalogPolicy.applying(to: ModelCatalog.bundled))

        // A catalog refresh must not erase a transfer that may have been in
        // progress for days. Existing controllers keep their jobs and immutable
        // plans; new rows get a controller, and a changed/removed descriptor is
        // marked stale on the existing controller rather than reset.
        // The simulated review backend has a local planning table. The real
        // manager plans directly from the live descriptor's pinned HF tree and
        // has no catalog table to mutate.
        #if DEBUG
            (downloadManager as? MockDownloadManager)?.updateEntries(freshEntries)
        #endif
        let freshByID = Dictionary(uniqueKeysWithValues: freshEntries.map { ($0.id, $0) })
        for controller in downloadJobs.values {
            controller.updateCatalogEntry(freshByID[controller.model])
        }
        for id in Array(downloadDrafts.keys) {
            guard let controller = downloadDrafts[id] else { continue }
            if let freshEntry = freshByID[id] {
                controller.updateCatalogEntry(freshEntry)
            } else if controller.hasCatalogBoundState {
                controller.updateCatalogEntry(nil)
            } else {
                downloadDrafts.removeValue(forKey: id)
            }
        }
        attachPendingRestoredDownloads()
        for entry in freshEntries { ensureDownloadDraft(for: entry) }

        // The floor is seeded only for a model whose new chats start there; a
        // model that starts at Balanced (V4, V4.1, Qwen4) derives its default
        // from its ladder on every read, as the initializer leaves it, so a
        // refresh must not freeze its floor in as the operator's choice.
        var updatedDefaults = defaults
        for entry in freshEntries
        where updatedDefaults.budget(for: entry.id) == nil
            && Self.defaultPreset(for: entry.id) == .floor
        {
            updatedDefaults.setBudget(
                entry.memory.requiredMinimumBudgetBytes
                    ?? entry.memory.onRecordMinimumBudgetBytes
                    ?? entry.memory.arithmeticFloorBytes,
                for: entry.id)
        }
        defaults = updatedDefaults
        installed.updateCatalog(fresh)
        assessments.updateCatalog(fresh)
        #if os(macOS)
            syncLocalAPIServerModels()
        #endif
    }

    /// A published listing with each row its owner's: where this launch binds
    /// Qwen4, the publication's repository is the binding's row
    /// (``Qwen4Binding/claiming(_:)``).
    private func ownedListing(_ listing: [PublishedModelReference]) -> [PublishedModelReference] {
        qwen4 == nil ? listing : Qwen4Binding.claiming(listing)
    }

    /// Whether `repoID` names a retired publication that this build retains for
    /// existing local copies only and never offers for fresh downloads.
    static func isRetiredPublicationRepository(_ repoID: String) -> Bool {
        RetainedPublications.all.contains {
            !$0.isEarlierCommitOfListing && $0.isRepository(repoID)
        }
    }

    static func publishedReferences(
        from snapshot: ModelCatalogSnapshot
    ) -> [PublishedModelReference] {
        snapshot.models.compactMap { descriptor in
            guard let repository = descriptor.source.repo,
                !isRetiredPublicationRepository(repository.repoID)
            else { return nil }
            return PublishedModelReference(
                id: descriptor.id, displayName: descriptor.displayName,
                precisionTag: descriptor.precisionTag,
                repository: repository)
        }
    }

    /// Whether the published release `published` is already on this device or
    /// transferring. Holding only an earlier retained release (such as 1017
    /// when 1214 is published) returns false so the newer release stays visible
    /// under Available.
    func hasInstalledOrTransferring(_ published: PublishedModelReference) -> Bool {
        if downloadPhase(of: published.id) != nil {
            if let plan = download(published.id)?.plan {
                if plan.repo.repoID.caseInsensitiveCompare(published.repository.repoID)
                    == .orderedSame
                {
                    return true
                }
            } else {
                return true
            }
        }
        let copies = installed.installations(of: published.id)
        if !copies.isEmpty {
            return copies.contains { copy in
                if installed.earlierRelease(of: copy) == nil { return true }
                return installed.repository(of: copy)?.repoID
                    .caseInsensitiveCompare(published.repository.repoID) == .orderedSame
            }
        }
        return localEntriesForPresentation.contains { $0.id == published.id }
    }

    private func schedulePublishedResolutionForLocalModels(in report: DiscoveryReport) {
        let localIDs = Set(report.locations.flatMap(\.artifacts).compactMap(\.model))
        schedulePublishedResolutions(for: localIDs, report: report)
    }

    private func schedulePublishedResolutionForSavedTransfers() {
        let transferIDs = Set(downloadJobs.values.map(\.model))
            .union(pendingRestoredDownloads.values.map { $0.state.plan.model })
        schedulePublishedResolutions(for: transferIDs, report: installed.report)
    }

    private func schedulePublishedResolutions(
        for modelIDs: Set<ModelID>, report: DiscoveryReport
    ) {
        let references = publishedModels.filter { reference in
            guard modelIDs.contains(reference.id),
                !attemptedLocalPublishedResolutions.contains(reference)
            else { return false }
            return Self.publishedReferenceNeedsResolution(
                reference, snapshot: snapshot, report: report)
        }
        guard !references.isEmpty else { return }
        attemptedLocalPublishedResolutions.formUnion(references)
        Task {
            for reference in references {
                _ = try? await resolvePublishedModel(reference)
            }
        }
    }

    /// Whether local filesystem evidence requires resolving the current
    /// published tree. A different remote commit of the same repository alone
    /// is not enough: the cached descriptor remains the authority for already
    /// verified offline bytes until the person explicitly opens the newer
    /// remote row. When the live listing moved to a different repository (for
    /// example from retired 1017 to 1214), resolution is required so the listed
    /// entry updates while local earlier copies answer to `RetainedPublications`.
    static func publishedReferenceNeedsResolution(
        _ reference: PublishedModelReference, snapshot: ModelCatalogSnapshot,
        report: DiscoveryReport
    ) -> Bool {
        guard let descriptor = snapshot.descriptor(reference.id) else { return true }
        guard let cachedRepoID = descriptor.source.repo?.repoID,
            cachedRepoID.caseInsensitiveCompare(reference.repository.repoID) == .orderedSame
        else { return true }
        let revisionMoved =
            descriptor.source.repo?.revision != reference.repository.revision
            && reference.repository.isPinnedCommit
        return report.locations.flatMap(\.artifacts).contains { artifact in
            guard artifact.model == reference.id else { return false }
            if revisionMoved,
                snapshot.retained.contains(where: {
                    $0.model == reference.id && $0.isEarlierCommitOfListing
                        && $0.isRepository(reference.repository.repoID)
                        && $0.pinnedRevision != reference.repository.revision
                        && $0.holds(artifact.index)
                })
            {
                return true
            }
            return !artifact.metadataOverflowed
                // A copy of a retained publication is not evidence about the
                // listed one, so it never asks for the listing to be resolved.
                && snapshot.retainedPublication(for: reference.id, index: artifact.index) == nil
                && (artifact.fileCount > descriptor.totalFileCount
                    || artifact.bytesOnDisk > descriptor.totalBytes)
        }
    }

    private func recoverCachedCatalog(after liveFailure: CatalogError) {
        guard let catalogCache else { return }
        do {
            guard let cached = try catalogCache.load() else { return }
            // Only a live fetch (or that same document already relabelled as a
            // cache) can populate the product catalog. Older builds could
            // write bundled snapshots here; accepting one would resurrect the
            // fixed four-row storefront after a network failure.
            guard cached.origin == .live || cached.origin == .cached else { return }
            applyCatalog(
                cached.labelled(.cached), replacingPublishedModels: true,
                preservingBundledRecognition: true)
            // A cache is useful continuity, not evidence that the requested
            // network refresh succeeded.
            catalogError = liveFailure
        } catch {
            catalogError = .malformedResponse(
                "live refresh failed (\(liveFailure.description)); cached catalog could not "
                    + "be read (\(String(describing: error)))")
        }
    }

    // MARK: - Budgets

    /// The memory profile as it should be drawn right now: declared until a
    /// mounted artifact is fully verified by discovery, measured afterwards.
    /// Mock transfer history is not evidence about bytes on disk.
    private func profile(
        for id: ModelID, artifactCensus: ArtifactCensus? = nil
    ) -> MemoryProfile? {
        guard let entry = entry(id) else { return nil }
        let memory = entry.memory
        guard memory.provenance != .unknown,
            installed.runnableArtifact(for: id) != nil
        else { return memory }
        return MemoryProfile(
            census: artifactCensus ?? memory.census,
            expertPoolBytes: memory.expertPoolBytes,
            workingSetReserveBytes: memory.workingSetReserveBytes,
            requiredMinimumBudgetBytes: memory.requiredMinimumBudgetBytes,
            onRecordMinimumBudgetBytes: memory.onRecordMinimumBudgetBytes,
            provenance: .measured,
            deepSeekLadder: preparedDeepSeekLadders[id] ?? memory.deepSeekLadder)
    }

    /// Read each streamed DeepSeek ladder off the verified copy on disk, once.
    ///
    /// The name used to say V4 and the body used to mean it, which is most of
    /// why the dial did nothing for V4.1: the one model whose ladder was ever
    /// read was the one named here. Both are read now, each by its own
    /// inspector, because the two censuses are arithmetic over two different
    /// published geometries even though the ranking rules are shared.
    ///
    /// A no-op for every other model, for a copy that is not runnable, and for
    /// one already read. The read itself is `index.json`, the verified
    /// configuration and one `manifest.json` per unit — metadata the complete
    /// verification pass already covered, and no payload byte.
    private func refreshDeepSeekLadders() {
        for (id, inspect) in Self.deepSeekLadderInspectors {
            guard preparedDeepSeekLadders[id] == nil,
                let runtime = runtimes.runtime(for: id),
                let artifact = try? installed.runnableArtifactReference(
                    for: id, matching: runtime.accepts),
                let ladder = try? inspect(artifact)
            else { continue }
            preparedDeepSeekLadders[id] = ladder
        }
    }

    /// Which inspector reads which model's ladder. A table rather than a switch
    /// so that adding a model to ``BudgetPlan/streamedModels`` and forgetting to
    /// read its ladder is one missing line in one place.
    private static let deepSeekLadderInspectors:
        [ModelID: (ArtifactReference) throws -> DeepSeekV4MemoryDialInputs.ArtifactProfile] = [
            .deepseekV4Flash: DeepSeekV4MemoryDialInputs.inspect,
            .deepseekV41Flash: DeepSeekV41MemoryDialInputs.inspect,
        ]

    /// The dial for THIS conversation's stated budget.
    func budgetPlan(for conversation: Conversation) -> BudgetPlan? {
        budgetPlan(
            for: conversation,
            artifactCensus: preparedArtifactCensuses[conversation.settings.model],
            workingSetReserveBytes: preparedWorkingSetReserves[conversation.id])
    }

    /// Execution supplies the census derived from the rooted artifact it is
    /// about to open. A product view may draw catalog geometry before the first
    /// preparation, but a request never sends that historical layer table to a
    /// newly published artifact.
    private func budgetPlan(
        for conversation: Conversation, artifactCensus: ArtifactCensus?,
        workingSetReserveBytes: UInt64? = nil
    ) -> BudgetPlan? {
        if Self.isQwen4ContainerModel(conversation.settings.model) {
            return qwen4BudgetPlan(
                for: conversation.settings.model,
                budgetBytes: conversation.settings.memoryBudgetBytes,
                maximumNewTokens: conversation.settings.maximumNewTokens,
                promptTokens: preparedPromptTokenCounts[conversation.id] ?? 0,
                kvQuantMode: conversation.settings.qwen4KVQuantMode)
        }
        if let ladder = preparedGGMLLadders[conversation.settings.model] {
            return ggmlBudgetPlan(
                for: conversation.settings.model,
                ladder: ladder,
                budgetBytes: conversation.settings.memoryBudgetBytes,
                maximumNewTokens: conversation.settings.maximumNewTokens,
                promptTokens: preparedPromptTokenCounts[conversation.id] ?? 0)
        }
        guard let entry = entry(conversation.settings.model),
            let memory = profile(
                for: conversation.settings.model, artifactCensus: artifactCensus)
        else { return nil }
        let preparedMemory = MemoryProfile(
            census: memory.census,
            expertPoolBytes: memory.expertPoolBytes,
            workingSetReserveBytes: workingSetReserveBytes ?? memory.workingSetReserveBytes,
            requiredMinimumBudgetBytes: memory.requiredMinimumBudgetBytes,
            onRecordMinimumBudgetBytes: memory.onRecordMinimumBudgetBytes,
            provenance: memory.provenance,
            deepSeekLadder: memory.deepSeekLadder)
        return BudgetPlan(
            model: entry.id, modelName: entry.descriptor.compactName, profile: preparedMemory,
            budgetBytes: conversation.settings.memoryBudgetBytes,
            maximumNewTokens: conversation.settings.maximumNewTokens,
            deviceCeilingBytes: device.processMemoryBudgetBytes,
            residencyCeilingBytes: Self.residencyCeilingBytes,
            // The dial draws what the run will do, and an unset knob means the
            // runner prefetches (spec v0.6.19). Drawing an empty staged tier
            // for that would show a serial run the operator is not going to get.
            readAheadDepth: ReadAheadSetting(conversation.settings.deterministicReadAheadLayers)
                .effectiveDepth)
    }

    /// **The preset a new chat starts from, per model, on every device.**
    ///
    /// The streamed DeepSeek pair starts at Balanced and every other model at
    /// its Floor. Balanced is the ladder point at which every deterministic
    /// unit and the output head are resident when three fifths of the device
    /// ceiling hold them: on the owner's 34.4 GB Mac that is 14.93 GB for V4.1
    /// and 9.73 GB for V4, and for V4.1 the difference the arms measured is
    /// 3.40–3.96 s a token against 7.49 and 4.51 GB a token against 11.72
    /// (`docs/experiments/2026-09-11-v41-phase3-runner.md` §3 and
    /// `2026-09-11-v41-app-dial.md`). Every byte below Balanced buys resident
    /// units, so starting at the floor would start every chat re-reading the
    /// whole model each token for no reason.
    ///
    /// On a smaller device Balanced is the largest pinning rung under three
    /// fifths of the ceiling, or the first pinning rung when none is. A new
    /// chat takes Balanced only in the first case and starts at Floor in the
    /// second (``newChatPreset(for:processLimitBytes:plan:)``). The
    /// stated-scale gates in `DeepSeekV41ProductRuntimeProvider` still check
    /// the device can give the budget and its overshoot before a pinned run
    /// starts.
    ///
    /// A default the operator has stated is stored in `NewChatDefaults` and
    /// wins over this; this is only the value they have not overruled.
    static func defaultPreset(for id: ModelID) -> BudgetPlan.Preset {
        BudgetPlan.streamedModels.contains(id)
            || isQwen4ContainerModel(id)
            || BudgetPlan.ggmlModels.contains(id)
            ? .balanced : .floor
    }

    /// Whether a pinning DeepSeek V4.1 run has been measured on a device that
    /// reports a per-process limit (an iPhone or iPad). While it had not, a
    /// new V4.1 chat on such a device started at Floor. V4 Flash keeps
    /// ``defaultPreset(for:)``.
    ///
    /// True since 2026-12-05: the owner's iPad mini (A20 Pro, 12.0 GiB process
    /// limit, 11.60 GB ceiling) ran the 1017 container at Balanced, 6.94 GB,
    /// on TestFlight 0.7 build 2026120501 from main `3ccaa0a2`: four blocks
    /// pinned, peak footprint added 1.86 GB of the 6.94 GB plan, no Jetsam,
    /// thermal nominal, the reference's answer, 21 s a token
    /// (`docs/design/ios-device-limits.md` section 7, item 3). So a new V4.1
    /// chat on such a device follows the rule a Mac does: Balanced where it
    /// is a stop inside Balanced's share.
    static let v41PinningRunMeasuredOnAProcessLimitedDevice = true

    /// The preset a new chat with this model starts from on a device that
    /// reports `processLimitBytes` (nil: no per-process limit, as on a Mac),
    /// given the dial `plan` prices on that device.
    ///
    /// **Balanced only where it is a stop inside Balanced's share** (owner's
    /// rule, 2026-12-05). Balanced is the largest deterministic stop under
    /// three fifths of the device ceiling; where no stop is under the share it
    /// is the first stop, shown above the share. A new chat starts at Balanced
    /// only in the first case and at Floor in the second, on every model and
    /// every device, with no device size in the rule. Balanced stays
    /// selectable on the dial in both.
    ///
    /// What it changed on 2026-12-05: a new V4.1 chat on the 8 GB iPhone
    /// (5.80 GB ceiling, 3.48 GB share) had started at Balanced, the first
    /// stop, 5.17 GB with one of forty blocks held, about 1.5 % fewer bytes
    /// read a token for 3.3 GB more than Floor, on a phone where no pinning
    /// run has completed. It starts at Floor, 1.90 GB, again. The iPad mini's
    /// Balanced (6.80 GB under its 6.96 GB share) and V4's 3.47 GB on the
    /// 8 GB iPhone (under 3.48 GB) are stops inside the share and stay.
    static func newChatPreset(
        for id: ModelID, processLimitBytes: UInt64?, plan: BudgetPlan
    ) -> BudgetPlan.Preset {
        if id == .deepseekV41Flash, processLimitBytes != nil,
            !v41PinningRunMeasuredOnAProcessLimitedDevice
        {
            return .floor
        }
        let preset = defaultPreset(for: id)
        guard preset == .balanced else { return preset }
        // Qwen4's Balanced above the share is the smallest budget that funds
        // the pool the device's rule allows (owner's decision, 2026-12-07).
        return plan.budget(for: .balanced) <= plan.balancedShareBytes
            || plan.balancedFundsTheRulesPool ? .balanced : .floor
    }

    /// The dial for the DEFAULT a new chat with this model would start from.
    /// Labelled as such everywhere it appears; never used to run anything.
    func defaultBudgetPlan(for id: ModelID) -> BudgetPlan? {
        if Self.isQwen4ContainerModel(id) {
            let maximumNewTokens = max(1, capabilities(for: id)?.defaultNewTokens ?? 1)
            guard
                let base = qwen4BudgetPlan(
                    for: id, budgetBytes: 0, maximumNewTokens: maximumNewTokens, promptTokens: 0)
            else { return nil }
            let floor = base.profile.refusalThresholdBytes
            guard let stated = defaults.budget(for: id) else {
                let preset = base.budget(
                    for: Self.newChatPreset(
                        for: id, processLimitBytes: device.processLimitBytes, plan: base))
                return base.with(budgetBytes: preset <= base.deviceCeilingBytes ? preset : floor)
            }
            return base.with(budgetBytes: stated)
        }
        if let ladder = preparedGGMLLadders[id] {
            let maximumNewTokens = max(1, capabilities(for: id)?.defaultNewTokens ?? 1)
            guard
                let base = ggmlBudgetPlan(
                    for: id, ladder: ladder, budgetBytes: 0,
                    maximumNewTokens: maximumNewTokens, promptTokens: 0)
            else { return nil }
            let floor = base.profile.refusalThresholdBytes
            guard let stated = defaults.budget(for: id) else {
                let preset = base.budget(
                    for: Self.newChatPreset(
                        for: id, processLimitBytes: device.processLimitBytes, plan: base))
                return base.with(budgetBytes: preset <= base.deviceCeilingBytes ? preset : floor)
            }
            return base.with(budgetBytes: stated)
        }
        guard let entry = entry(id),
            let memory = profile(for: id, artifactCensus: preparedArtifactCensuses[id])
        else { return nil }
        let base = BudgetPlan(
            model: id, modelName: entry.descriptor.compactName, profile: memory,
            budgetBytes: memory.refusalThresholdBytes,
            maximumNewTokens: max(1, capabilities(for: id)?.defaultNewTokens ?? 1),
            deviceCeilingBytes: device.processMemoryBudgetBytes,
            residencyCeilingBytes: Self.residencyCeilingBytes,
            readAheadDepth: ReadAheadSetting(defaults.deterministicReadAheadLayers)
                .effectiveDepth)
        guard let stated = defaults.budget(for: id) else {
            let preset = base.budget(
                for: Self.newChatPreset(
                    for: id, processLimitBytes: device.processLimitBytes, plan: base))
            // A preset that does not fit this device is not a default. It is
            // shown disabled with its deficit in the dial, and a new chat falls
            // back to the boundary that does run.
            return base.with(
                budgetBytes: preset <= base.deviceCeilingBytes
                    ? preset : memory.refusalThresholdBytes)
        }
        return base.with(budgetBytes: stated)
    }

    #if DEBUG
        /// Previews and tests state a Qwen4 container model's ladder instead of
        /// reading it from a verified container they do not have.
        func previewQwen4Ladder(_ ladder: Qwen4DialLadder, for id: ModelID = .qwen4_35BA3B) {
            preparedQwen4Ladders[id] = ladder
        }

        /// Previews and tests state a GGML ladder instead of reading it from
        /// a verified container they do not have.
        func previewGGMLLadder(_ ladder: GGMLDialLadder, for id: ModelID) {
            preparedGGMLLadders[id] = ladder
        }
    #endif

    /// GGML GSQ-RCO dial at `budgetBytes` for a turn after `promptTokens`
    /// requesting `maximumNewTokens`, priced directly by `GGMLDialLadder`.
    private func ggmlBudgetPlan(
        for id: ModelID,
        ladder: GGMLDialLadder,
        budgetBytes: UInt64,
        maximumNewTokens: Int,
        promptTokens: Int
    ) -> BudgetPlan? {
        guard let entry = entry(id) else { return nil }
        let plannedPositions = max(1, max(1, promptTokens) + max(1, maximumNewTokens) - 1)
        let profile = MemoryProfile.forGGML(
            GGMLDialProfile(ladder: ladder, plannedPositions: plannedPositions))
        return BudgetPlan(
            model: id,
            modelName: entry.descriptor.compactName,
            profile: profile,
            budgetBytes: budgetBytes,
            maximumNewTokens: maximumNewTokens,
            deviceCeilingBytes: device.processMemoryBudgetBytes,
            residencyCeilingBytes: Self.ggmlResidencyCeilingBytes,
            readAheadDepth: 0)
    }

    /// Qwen4's dial at `budgetBytes` for a turn after a prompt of
    /// `promptTokens` that asks for `maximumNewTokens`: the ladder read from
    /// the verified container, priced on this device. Nil until a copy is
    /// verified, because there is no ladder to draw before its census is read.
    private func qwen4BudgetPlan(
        for id: ModelID = .qwen4_35BA3B,
        budgetBytes: UInt64, maximumNewTokens: Int, promptTokens: Int,
        kvQuantMode: Qwen4KVQuantMode = .bf16
    ) -> BudgetPlan? {
        guard let entry = entry(id),
            let ladder = qwen4DeviceLadder(for: id, kvQuantMode: kvQuantMode)
        else {
            return nil
        }
        let profile = MemoryProfile.forQwen4(
            Qwen4DialProfile(
                ladder: ladder, positions: promptTokens + maximumNewTokens,
                holdsExperts: holdsQwen4RoutedExperts))
        return BudgetPlan(
            model: id, modelName: entry.descriptor.compactName, profile: profile,
            budgetBytes: budgetBytes, maximumNewTokens: maximumNewTokens,
            deviceCeilingBytes: device.processMemoryBudgetBytes,
            residencyCeilingBytes: Self.qwen4ResidencyCeilingBytes, readAheadDepth: 0)
    }

    /// Qwen4's ladder read off the verified copy, priced on this device; nil
    /// until a copy is verified.
    private func qwen4DeviceLadder(
        for id: ModelID = .qwen4_35BA3B,
        kvQuantMode: Qwen4KVQuantMode = .bf16
    ) -> Qwen4DialLadder? {
        guard let read = preparedQwen4Ladders[id] else { return nil }
        // The run's rule for how much the device may hold, a width set by
        // hand, and the native decode pass where the Development switch asks
        // for it, so the dial shows the plan the run will take.
        var policy = Self.qwen4Policy(for: device).withKVQuantMode(kvQuantMode)
        if isDevelopmentSwitchOn(DevelopmentSwitches.nativeQwen4Decode) {
            policy.nativeDecode = true
        }
        return Qwen4DialLadder(
            census: read.census, config: read.config,
            policy: policy,
            residencyCeilingBytes: Self.qwen4ResidencyCeilingBytes,
            heldExpertRule: .running(), heldExpertsByHand: qwen4HeldExpertsByHand)
    }

    private static var qwen4ResidencyCeilingBytes: UInt64? {
        #if targetEnvironment(simulator)
            return residencyCeilingBytes == 0 ? nil : residencyCeilingBytes
        #else
            return residencyCeilingBytes
        #endif
    }

    /// Qwen4's memory policy on `device`.
    ///
    /// The iOS Simulator reads no Metal device (`GPUResidencyLimits.current()`
    /// states a largest buffer of zero there), so every rung would fail the
    /// buffer check and the dial would show nothing held and nothing read at
    /// every budget. The Simulator runs no model; it plans as the device it
    /// stands for, with no Metal limit of its own.
    static func qwen4Policy(for device: DeviceProfile) -> Qwen4MemoryPolicy {
        var policy = Qwen4MemoryPolicy.forDevice(device)
        #if targetEnvironment(simulator)
            policy.maximumBufferBytes = .max
            policy.residencyCeilingBytes = .max
        #endif
        return policy
    }

    /// The stored default memory limit for `id`, or the current device plan's
    /// default when no explicit value is stored. Never mutates saved chats.
    func defaultBudget(for id: ModelID) -> UInt64? {
        if let stated = defaults.budget(for: id) { return stated }
        if let planned = defaultBudgetPlan(for: id)?.budgetBytes { return planned }
        guard let entry = entry(id) else { return nil }
        return entry.memory.requiredMinimumBudgetBytes
            ?? entry.memory.onRecordMinimumBudgetBytes
            ?? entry.memory.arithmeticFloorBytes
    }

    func setDefaultBudget(_ bytes: UInt64, for id: ModelID) {
        defaults.setBudget(bytes, for: id)
        #if os(macOS)
            syncLocalAPIServerModels()
        #endif
    }

    #if os(macOS)
        private func wireLocalAPIServer() {
            localAPIServer.modelProvider = { [weak self] in
                self?.buildRegisteredOpenAIModels() ?? []
            }
            localAPIServer.onLifecycleChanged = { [weak self] in
                self?.updateProcessLifecycle()
            }
        }

        /// Replaces the local API server controller with injected test doubles
        /// while keeping the same `SingleRunArbiter` and `AppModel` wiring.
        func replaceLocalAPIServerForTesting(
            keyStore: (any LocalAPIServerKeyStore)? = nil,
            backend: (any LocalAPIBackend)? = nil
        ) {
            localAPIServer = LocalAPIServerController(
                userDefaults: userDefaults,
                persistsDefaults: persistsDefaults,
                arbiter: singleRunArbiter,
                keyStore: keyStore,
                backend: backend)
            wireLocalAPIServer()
        }

        private func acquireAppRunArbiter() -> Bool {
            if activeAppRunToken != nil { return true }
            guard let token = singleRunArbiter.tryAcquireForApp() else { return false }
            activeAppRunToken = token
            return true
        }

        private func releaseAppRunArbiterIfNeeded() {
            guard let token = activeAppRunToken else { return }
            activeAppRunToken = nil
            singleRunArbiter.releaseForApp(token)
        }

        func syncLocalAPIServerModels() {
            localAPIServer.syncModels()
        }

        /// Builds the verified local model registry for `OpenAIRunnerCoordinator`
        /// using each model's stored default memory budget (`DESIGN.md` §12.1-12.3).
        /// Refuses models whose stored default budget violates the device ceiling
        /// or model minimum without silently clamping the stored value.
        func buildRegisteredOpenAIModels() -> [OpenAIRegisteredModel] {
            let supported: Set<ModelID> = [.qwen4_35BA3B, .qwen4_35BA3B_oQ3e, .deepseekV41Flash]
            var registered: [OpenAIRegisteredModel] = []
            for entry in entries where supported.contains(entry.id) {
                guard localCopyRemovalInFlight?.model != entry.id,
                    downloadRemovalInFlight != entry.id,
                    modelAvailability(for: entry.id).isAvailable,
                    let runtime = runtimes.runtime(for: entry.id),
                    let budget = defaultBudget(for: entry.id),
                    budget <= device.processMemoryBudgetBytes
                else { continue }
                if let plan = defaultBudgetPlan(for: entry.id), plan.refusal != nil {
                    continue
                }
                guard let artifact = try? installed.runnableArtifactReference(
                        for: entry.id, matching: runtime.accepts),
                    artifact.runtimeAuthority != nil
                else { continue }
                let maxTokens = max(1, capabilities(for: entry.id)?.defaultNewTokens ?? 512)
                registered.append(
                    OpenAIRegisteredModel(
                        id: entry.id.rawValue,
                        modelID: entry.id,
                        ownedBy: "minirun",
                        artifact: artifact,
                        memoryBudgetBytes: budget,
                        defaultMaxTokens: maxTokens,
                        qwen4Policy: Self.qwen4Policy(for: device),
                        residencyCeilingBytes: Self.qwen4ResidencyCeilingBytes))
            }
            return registered
        }
    #endif

    func setBudget(_ bytes: UInt64, in conversationID: UUID) {
        update(conversationID) { $0.settings.memoryBudgetBytes = bytes }
        if let conversation = conversation(conversationID),
            budgetPlan(for: conversation)?.refusal == nil
        {
            runPreparationBudgetTargets.removeValue(forKey: conversationID)
            runPreparationErrors.removeValue(forKey: conversationID)
        }
    }

    private func persistDefaults() {
        guard persistsDefaults else { return }
        guard let data = try? JSONEncoder().encode(defaults) else { return }
        userDefaults.set(data, forKey: defaultsKey)
    }

    // MARK: Show Instruments when a reply finishes (owner, 2026-12-10)

    /// Whether a new chat shows Instruments when a reply finishes, before
    /// the person has chosen: yes, on every device. It opens after the reply,
    /// so on an iPhone it covers nothing the person is waiting for.
    static func showsInstrumentsByDefault(on device: MinirunDeviceClass) -> Bool {
        true
    }

    /// Whether Instruments opens by itself after a reply, in every chat:
    /// General's switch as it stands now. A chat keeps the value it was made
    /// with (`ConversationSettings.telemetryDensity`), which no screen can
    /// change, so the rule does not read it: switching General off stops
    /// Instruments in the chats that exist too.
    var showsInstrumentsAfterReply: Bool {
        #if DEBUG
            if reviewKeepsInstrumentsClosed { return false }
        #endif
        return defaults.telemetryDensity == .cockpit
    }

    /// The setting a launch starts from. `stored` is nil when nothing is
    /// stored yet. Schema 0 is the old manual default, which recorded no
    /// choice, and becomes this device's default. Schemas 1 and 2 left an
    /// iPhone off by D8's default, not by the person's choice, so an iPhone
    /// is turned on once; on an iPad and a Mac D8's default was on, and a
    /// stored off is the person's. From schema 3 on, the stored value is the
    /// person's choice.
    static func instrumentDensity(
        stored: TelemetryDensity?, storedSchema: Int, on device: MinirunDeviceClass
    ) -> TelemetryDensity {
        let deviceDefault: TelemetryDensity =
            showsInstrumentsByDefault(on: device) ? .cockpit : .strip
        guard let stored else { return deviceDefault }
        switch storedSchema {
        case ..<1: return deviceDefault
        case 1, 2: return device == .phone ? deviceDefault : stored
        default: return stored
        }
    }

    /// Whether this launch turns Show Instruments on in the chats stored on
    /// this device: on an iPhone that has not yet taken schema 3, where D8
    /// made every chat off. An iPhone on which General was never changed
    /// stored no defaults, and its chats were made off all the same.
    static func turnsStoredChatsInstrumentsOn(
        decodedStoredDefaults: Bool, storedSchema: Int, on device: MinirunDeviceClass
    ) -> Bool {
        device == .phone && (!decodedStoredDefaults || storedSchema < 3)
    }

    /// A chat stored with Show Instruments off on an iPhone, before schema 3,
    /// is turned on (``turnsStoredChatsInstrumentsOn``). Returns whether the
    /// chat changed.
    @discardableResult
    static func migrateInstrumentsAfterReply(_ conversation: inout Conversation) -> Bool {
        guard conversation.settings.telemetryDensity == .strip else { return false }
        conversation.settings.telemetryDensity = .cockpit
        return true
    }

    // MARK: - Calibration

    func calibration(for id: ModelID) -> VolumeCalibration? {
        // A completed download is history, not proof that the same path is
        // mounted now. A calibration applies only to a model in the current
        // storage scan.
        guard let path = installed.preferredArtifact(for: id)?.rootPath else { return nil }
        return calibrations.values.first { path.hasPrefix($0.volumeMountPath) }
    }

    // MARK: - Assessment

    /// The per-token terms each model would run under, at the budget a new chat
    /// with it would start from.
    ///
    /// The budget is part of the answer and not a detail: the staged pair being
    /// funded is what decides whether the deterministic read hides behind
    /// compute, and that is the step in the curve. An assessment that assumed
    /// the serial shape would understate a well-funded rig and an assessment
    /// that assumed the staged one would flatter a poor drive.
    var assessmentWorkloads: [ModelID: TokenWorkload] {
        var workloads: [ModelID: TokenWorkload] = [:]
        for entry in entries where runtimes.runtime(for: entry.id) != nil {
            let plan = defaultBudgetPlan(for: entry.id)
            workloads[entry.id] = TokenWorkload(
                deterministicBytesPerToken: entry.terms.deterministicBytesPerToken,
                expertBytesPerToken: entry.terms.expertBytesPerToken,
                computeSecondsPerToken: entry.terms.computeSecondsPerToken,
                // The share of a pass's routed-expert reads the plan holds
                // whole: zero below the last deterministic rung, and what the
                // held projections save over the census's expert reads above
                // it. The OS page cache is not counted; it is memory the plan
                // does not state.
                expertCacheFraction: plan?.residentExpertReadFraction ?? 0,
                deterministicOverlapsCompute: plan?.stagedTierIsFunded ?? false)
        }
        return workloads
    }

    /// Assess one registered location. Called from a button and from nothing
    /// else — the reading is bounded, but it is still somebody's drive.
    func assess(_ key: StorageKey) async {
        let scan = installed.report.locations.first { $0.storageKey == key }
        await assessments.assess(key: key, scan: scan, workloads: assessmentWorkloads)
    }

    /// The assessment covering the artifact this model would actually be read
    /// from, when there is one.
    func assessment(for id: ModelID) -> VolumeAssessmentReport? {
        guard let artifact = installed.preferredArtifact(for: id) else { return nil }
        return assessments.report(covering: artifact.rootPath)
    }

    /// This model's projected token time on the volume it is installed on.
    /// Nil unless that volume has been measured — the app's standing rule.
    func assessedProjection(for id: ModelID) -> ModelVerdict? {
        assessment(for: id)?.verdicts.first { $0.fit.model == id && $0.projection != nil }
    }

    // MARK: - Volumes

    func refreshVolumes() {
        do {
            volumes = try storage.volumes()
            volumeError = nil
        } catch {
            volumes = []
            volumeError = "\(error)"
        }
    }

    // MARK: - History

    private func recordFinishedRun(_ snapshot: RunSnapshot) {
        guard let summary = snapshot.summary, let footer = snapshot.reproducibility else { return }
        history.insert(
            RunRecord(
                model: summary.model, at: Date(),
                declaredBudgetBytes: summary.finalTelemetry.declaredBudgetBytes,
                peakFootprintBytes: summary.peakFootprintBytes,
                // The rate the chat's status line shows for this reply.
                tokensPerSecond: summary.tokensPerSecond,
                thermalState: summary.finalTelemetry.thermalState,
                // The depth the run used, not the knob's spelling: a record that
                // said 0 for a run that prefetched would be a record of a
                // different run.
                readAheadDepth: ReadAheadSetting(
                    runningConversation?.settings.deterministicReadAheadLayers).effectiveDepth,
                tokenID: footer.tokenID,
                tokenText: summary.text, logitsDigest: footer.logitsDigest,
                budgetRespected: summary.budgetRespected),
            at: 0)
    }

    func history(for id: ModelID) -> [RunRecord] {
        history.filter { $0.model == id }
    }
}

// MARK: - Notices

extension AppModel {
    /// The notice for a chat that cannot be saved, the first that applies:
    /// chats cannot be saved at all this launch, or the last save failed.
    var conversationStorageNotice: UserNotice? {
        if let conversationStorageError {
            return .chatsCannotBeSaved(details: conversationStorageError)
        }
        if let conversationWriteError {
            return .chatCouldNotBeSaved(details: conversationWriteError)
        }
        return nil
    }

    /// The notice for the download service: it could not be opened, or saved
    /// downloads could not be restored.
    var downloadServiceNotice: UserNotice? {
        if let downloadSetupError {
            return .downloadsUnavailable(details: downloadSetupError)
        }
        if let downloadServiceError {
            return .couldNotResumeDownload(details: downloadServiceError)
        }
        return nil
    }

    /// A finished download whose folder Minirun could not add.
    var artifactRegistrationNotice: UserNotice? {
        guard let artifactRegistrationError else { return nil }
        let name = artifactRegistrationModel.flatMap { entry($0)?.descriptor.compactName }
        return UserNotice(
            "\(name ?? "The model") finished downloading, but Minirun can't open its folder.",
            action: .addFolder, details: artifactRegistrationError)
    }

    /// The folder-registration notice for `id`, when that model's finished
    /// download could not be registered.
    func artifactRegistrationNotice(for id: ModelID) -> UserNotice? {
        guard artifactRegistrationModel == id else { return nil }
        return artifactRegistrationNotice
    }

    /// The notice for the last removal of this folder, or nil when it
    /// worked: the row leaving the list says that.
    func localCopyRemovalNotice(for artifact: DiscoveredArtifact) -> UserNotice? {
        guard let outcome = localCopyRemovalOutcome[artifact.rootPath],
            !outcome.hasPrefix("removed ")
        else { return nil }
        return UserNotice("That didn't work. Try again.", details: outcome)
    }

    /// Whether `id` has a transfer currently shown by `downloadPhase(of:)`,
    /// checked without calling `downloadDriveName(for:)` so drive resolution
    /// and publication helpers never recurse into each other.
    private func hasShownDownload(of id: ModelID) -> Bool {
        let controller = download(id)
        return DownloadPhase.resolve(
            state(of: id),
            remains: TransferRemains.resolve(
                controller?.keptFiles, destinationPath: controller?.destinationPath),
            driveName: nil,
            isRemoving: isRemovingDownload(of: id) || controller?.isRemovingFiles == true,
            failureReason: controller?.failureReason) != nil
    }

    /// The publication descriptor of the active or stopped download for `id`,
    /// or nil when no transfer is shown for `id`.
    func downloadPublication(of id: ModelID) -> ModelDescriptor? {
        guard hasShownDownload(of: id) else { return nil }
        if let plan = download(id)?.plan {
            return retainedPublication(of: plan)?.descriptor ?? entry(id)?.descriptor
        }
        return entry(id)?.descriptor
    }

    /// Whether `id` currently has a transfer whose plan belongs to an earlier
    /// retained release rather than the listed release.
    func activeDownloadIsForEarlierRelease(of id: ModelID) -> Bool {
        guard hasShownDownload(of: id), let plan = download(id)?.plan else { return false }
        return retainedPublication(of: plan) != nil
    }

    /// Whether `id` currently has a transfer whose publication differs from the
    /// installed copy `describedCopy(of:)` (for example downloading 1214 while
    /// a retained 1017 copy sits on another drive).
    func activeDownloadDiffersFromDescribedCopy(of id: ModelID) -> Bool {
        guard let downloadPub = downloadPublication(of: id),
            let copy = installed.describedCopy(of: id),
            let copyPub = installed.publication(of: copy)
        else { return false }
        let downloadRepo = downloadPub.source.repo?.repoID ?? ""
        let copyRepo = copyPub.source.repo?.repoID ?? ""
        return downloadRepo.caseInsensitiveCompare(copyRepo) != .orderedSame
    }

    /// The publication descriptor representing `id` on the Models row and page:
    /// the active transfer's publication when downloading, else the described
    /// local copy's own publication (so a retained 1017 or original V4.1 copy
    /// keeps its own release name), else the listed catalog descriptor.
    func presentedDescriptor(for id: ModelID) -> ModelDescriptor? {
        if let downloadPub = downloadPublication(of: id) {
            return downloadPub
        }
        if let copy = installed.describedCopy(of: id),
            let publication = installed.publication(of: copy)
        {
            return publication
        }
        return entry(id)?.descriptor
    }

    /// The name a chat, its row and its notices give its model: the runnable or
    /// described local copy's own publication (so a retained 1017 copy is never
    /// mislabelled as 1214), else the active transfer's earlier publication,
    /// else the list's entry, else the name the model is published under where
    /// this build knows it before the list does, else its identifier.
    func displayName(of id: ModelID) -> String {
        if let copy = installed.runnableArtifact(for: id) ?? installed.describedCopy(of: id),
            let publication = installed.publication(of: copy)
        {
            return publication.compactName
        }
        if downloadPhase(of: id) != nil, let plan = download(id)?.plan,
            let earlier = retainedPublication(of: plan)
        {
            return earlier.descriptor.compactName
        }
        if let entry = entry(id) { return entry.descriptor.compactName }
        if let reference = Qwen4Binding.reference, reference.id == id {
            return reference.compactName
        }
        if let bundled = ModelCatalog.bundled.descriptor(id) { return bundled.compactName }
        if let published = publishedModels.first(where: { $0.id == id }) {
            return published.compactName
        }
        return id.rawValue
    }

    /// The notice above the composer of a chat whose model cannot answer.
    func modelAvailabilityNotice(for id: ModelID) -> UserNotice? {
        let name = displayName(of: id)
        let drive = installed.installations(of: id).first.flatMap(installed.driveName(of:))
        return modelAvailability(for: id).notice(model: name, drive: drive)
    }

    /// The one notice above the composer of this chat, the most blocking
    /// first: the model list loading, the model unavailable, another chat
    /// writing, Send refused, then saving. Nil when the chat can send.
    func blockingNotice(for id: UUID) -> UserNotice? {
        guard let conversation = conversation(id) else { return nil }
        if isAwaitingCatalogEntry(for: conversation.settings.model) { return .loadingModels }
        if let notice = modelAvailabilityNotice(for: conversation.settings.model) {
            return notice
        }
        if let plan = budgetPlan(for: conversation) {
            let device = MinirunDeviceClass.current.displayName
            if let refusal = plan.refusal { return refusal.chatNotice(device: device) }
            if let refusal = plan.readAheadRefusal { return refusal.notice }
        }
        if let notice = runBusyNotice(for: id) { return notice }
        if let notice = runPreparationNotice(for: id) { return notice }
        return conversationStorageNotice
    }
}

// MARK: - Review states for the screenshot walk

#if DEBUG
    extension AppModel {
        /// One named state of the review fixture, chosen at launch with
        /// `-MinirunReviewState <name>`. `ScreensWalkUITests` launches the app
        /// in each of them and photographs what it shows, so every screen the
        /// redesign changes can be looked at without driving the app into the
        /// state by hand, without the network and without a clock that moves.
        ///
        /// Qwen4 35B-A3B on a drive called K3NVME is the model of every chat
        /// state; DeepSeek V4.1 Flash is the one being downloaded. A run in a
        /// state that shows one in progress stops at a fixed layer of a fixed
        /// token (`Qwen4ReviewHold`) and waits there until Stop.
        enum ReviewState: String, CaseIterable, Sendable {
            // The library
            case emptyLibrary = "empty-library"
            case scanning
            case catalogLoading = "catalog-loading"
            case catalogFailed = "catalog-failed"
            // Qwen4's copy on the drive
            /// Checked, nothing in progress, with what its last check said
            /// behind Copy Details on Technical Details.
            case ready
            case needsCheck = "needs-check"
            case driveAway = "drive-away"
            case incomplete
            /// DeepSeek V4.1 Flash's listed release beside its 1017 release on
            /// the one drive, both checked.
            case severalReleases = "several-releases"
            // DeepSeek V4.1 Flash's download, with Qwen4 ready beside it
            case downloadStarting = "download-starting"
            case downloading
            case paused
            case interrupted
            case checking
            case downloadAgain = "download-again"
            case downloadFailed = "download-failed"
            case downloadCancelled = "download-cancelled"
            /// V4.1 Flash downloading, V4 Flash paused, K3 interrupted, H3
            /// being checked (`activeDownloads`).
            case downloadsActive = "downloads-active"
            /// Files to fetch again, a failure, a cancelled one and one starting
            /// (`stoppedDownloads`).
            case downloadsStopped = "downloads-stopped"
            /// Four failed downloads, each with the reason the engine gave
            /// (`failedDownloads`).
            case downloadsFailed = "downloads-failed"
            // Qwen4's copy moving to a newer version
            /// A newer version of Qwen4 is published and the copy needs a file
            /// check before a chat; its update fetches 0.5 GB.
            case updateAvailable = "update-available"
            /// A copy of the earlier version, checked and chatting, with the
            /// update offered under New Chat.
            case updateEarlierCopy = "update-earlier-copy"
            /// Qwen4's update, a fifth of the way through.
            case updating
            /// The update paused at a fifth, waiting to continue.
            case updatePaused = "update-paused"
            /// The update stopped part way: neither version is whole.
            case updateUnfinished = "update-unfinished"
            /// The update the person started failed: the server refused it.
            case updateFailed = "update-failed"
            /// Hugging Face did not answer the look for an update of the
            /// checked copy, which chats as it is.
            case updateCheckFailed = "update-check-failed"
            // Chats
            case chats
            /// A new chat with Qwen4, opened with nothing sent: its field takes
            /// focus, so on an iPhone the keyboard comes up under it.
            case chatNew = "chat-new"
            case chatFinished = "chat-finished"
            /// A finished chat with all three Qwen4 precision variants ready on
            /// the drive, for reviewing model picker and New Chat menus.
            case chatVariants = "chat-variants"
            /// A chat whose earlier reply has its figures and whose last
            /// reply has none, as a reply restored from an earlier build or
            /// stopped before its first sample is kept.
            case chatNoFigures = "chat-no-figures"
            case chatLong = "chat-long"
            /// A finished reply showcasing GFM tables and rich Markdown for visual review.
            case chatRichMarkdown = "chat-rich-markdown"
            case chatReading = "chat-reading"
            case chatWriting = "chat-writing"
            /// A chat with one earlier reply whose second reply is written at
            /// the iPhone's pace, about 30 seconds, and then finishes: the
            /// state to record Instruments in while a reply is written.
            case chatRunning = "chat-running"
            /// The same reply at an iPad's pace, 8 tokens a second.
            case chatRunningFast = "chat-running-fast"
            /// A new chat with DeepSeek V4.1 Flash while its download runs.
            case chatDownloading = "chat-downloading"
            /// One chat for each notice on a reply, titled as in `replyGallery`.
            case chatReplies = "chat-replies"
            /// A finished reply in a chat whose model does not think
            /// (DeepSeek V4.1 Flash): its composer has no thinking control.
            case chatNoThinking = "chat-no-thinking"
            /// A finished reply written at High: its reasoning in a closed
            /// thinking row above its answer.
            case chatThought = "chat-thought"
            /// A reply at High held inside its reasoning: the row says
            /// "Thinking".
            case chatThinking = "chat-thinking"
            /// A reply at High written at the review pace: "Thinking" until
            /// its answer starts.
            case chatThoughtStreaming = "chat-thought-streaming"
            /// A reply at High that reached its length inside its reasoning.
            case chatThoughtCut = "chat-thought-cut"
            /// One chat for each notice of `blockedGallery` that belongs to a
            /// single chat.
            case chatBlocked = "chat-blocked"
            // Notices that stop a message being sent
            case noticeLoading = "chat-notice-loading"
            case noticeNotOnDevice = "chat-notice-not-on-device"
            case noticeDriveAway = "chat-notice-drive-away"
            case noticeIncomplete = "chat-notice-incomplete"
            case noticeUnchecked = "chat-notice-unchecked"
            case noticeNoEngine = "chat-notice-no-engine"
            case noticeBusy = "chat-notice-busy"
            case noticeMinimum = "chat-notice-minimum"
            case noticeDeviceLimit = "chat-notice-device-limit"
            case noticePromptMemory = "chat-notice-prompt-memory"
            case noticeLength = "chat-notice-length"
            case noticeReadAhead = "chat-notice-read-ahead"
            case noticeStartFailed = "chat-notice-start-failed"
            case noticeChatsUnsaved = "chat-notice-chats-unsaved"
            case noticeChatUnsaved = "chat-notice-chat-unsaved"
            // Notices on a reply
            case noticeHot = "chat-notice-hot"
            case noticeStopped = "chat-notice-stopped"
            case noticeInterrupted = "chat-notice-interrupted"
            case noticeDrive = "chat-notice-drive"
            case noticeReadFailed = "chat-notice-read-failed"
            case noticeDamaged = "chat-notice-damaged"
            case noticeChanged = "chat-notice-changed"
            case noticeSettings = "chat-notice-settings"
            case noticeOverLimit = "chat-notice-over-limit"
            case noticeTooHot = "chat-notice-too-hot"
            case noticeFailed = "chat-notice-failed"
        }

        /// The fixed instant the fixture's absolute dates use: 2026-12-07,
        /// 08:41 UTC. Relative dates (a chat's "2 min ago") are offsets from
        /// the launch, so they read the same on every run.
        static let reviewClock = Date(timeIntervalSince1970: 1_796_632_860)

        /// The drive every review copy and download is on.
        private static let reviewDrive = "K3NVME"

        private struct ReviewCopy {
            var model: ModelID
            var verification: ArtifactVerification = .fullyVerified
            var mounted = true
            var missingFiles = 0
            /// The earlier release the copy holds, or nil for the listed one.
            var release: RetainedPublication?
        }

        /// `keepsRunRecords` is set by a launched review: it keeps run
        /// records in a temporary directory (each earlier reply of the state
        /// gets one, and the replies it writes record their own), and All
        /// Runs has Qwen4's past runs. A test's fixture writes no files.
        static func reviewFixture(
            _ state: ReviewState, arguments: [String], userDefaults: UserDefaults,
            keepsRunRecords: Bool = false
        ) -> AppModel {
            let entries = CatalogFixtures.productPreview
            let snapshot = CatalogFixtures.productPreviewSnapshot
            let storage = EphemeralPreviewStorage()
            let report = reviewReport(copies: reviewCopies(for: state), snapshot: snapshot)
            let scansForever = state == .scanning
            let installed = InstalledModels(
                storage: storage, catalog: snapshot, ledger: InMemoryVerificationLedger(),
                initialReport: report,
                scanOperation: { _, _, _ in
                    // The scanning state's scan never finishes, as a folder on
                    // a slow drive can take minutes.
                    if scansForever {
                        while !Task.isCancelled {
                            try? await Task.sleep(for: .seconds(3600))
                        }
                    }
                    return report
                })
            var shape = Qwen4ReviewRun()
            switch state {
            case .chatReading:
                shape.hold = Qwen4ReviewHold(tokens: 0, layer: 17)
            case .chatWriting, .noticeBusy:
                shape.hold = Qwen4ReviewHold(tokens: 6, layer: 17)
            case .chatThinking:
                shape.thinks = true
                shape.decodeTokens = PreviewReplies.thought.count - 1
                shape.hold = Qwen4ReviewHold(tokens: 12, layer: 17)
            case .chatThoughtStreaming:
                shape.thinks = true
                shape.decodeTokens = PreviewReplies.thought.count - 1
            case .chatThought:
                shape.thinks = true
                shape.wallScale = 0
                shape.decodeTokens = PreviewReplies.thought.count - 1
            case .noticeHot:
                shape.hold = Qwen4ReviewHold(tokens: 6, layer: 17, thermal: .serious)
            case .chatRunning:
                // The first iPhone 16 Pro run's pace, every layer published.
                shape.wallScale = 1
                shape.decodeTokens = 40
            case .chatRunningFast:
                shape.wallScale = 1
                shape.decodeSecondsPerToken = 0.125
                shape.decodeTokens = 120
            default:
                // A finished reply is the whole sample sentence, written
                // without waiting on a clock: each layer's sleep, however
                // short, cost a Mac tens of milliseconds and kept the reply
                // writing for about 20 s after launch.
                shape.wallScale = 0
                shape.decodeTokens = PreviewReplies.streamed.count - 1
            }
            let processLimit = MinirunLaunchArguments.value(
                for: "-MinirunReviewProcessLimit", in: arguments
            ).flatMap(UInt64.init) ?? 6_442_450_944
            let model = AppModel(
                entries: entries,
                catalogSnapshot: snapshot,
                catalogService: ModelCatalog(
                    live: MockCatalogSource(latency: .zero), bundled: snapshot, cache: nil),
                allowsLiveCatalogRefresh: false,
                runtimes: .preview(entries: entries, qwen4Shape: shape),
                store: .ephemeral(),
                userDefaults: userDefaults,
                persistsDefaults: false,
                storage: storage,
                downloadServices: .preview(entries: entries),
                installed: installed,
                assessments: VolumeAssessments(
                    storage: storage, ledger: InMemoryAssessmentLedger()),
                device: reviewDevice(processLimitBytes: processLimit),
                seedRecordedRuns: false,
                startDiscovery: false)
            if let ladder = try? CatalogFixtures.qwen4PreviewLadder() {
                model.previewQwen4Ladder(ladder, for: .qwen4_35BA3B)
            }
            if let oq3eLadder = try? CatalogFixtures.qwen4OQ3EPreviewLadder() {
                model.previewQwen4Ladder(oq3eLadder, for: .qwen4_35BA3B_oQ3e)
            }
            model.reviewOffersChatOnPreviewRuntime = true
            model.visualReviewNotice = reviewNotice
            model.reviewHidesBand = Self.reviewHidesBand(arguments)
            model.destination = .chats
            if keepsRunRecords {
                let directory = FileManager.default.temporaryDirectory
                    .appendingPathComponent("ReviewRunRecords-\(UUID().uuidString)", isDirectory: true)
                if (try? FileManager.default.createDirectory(
                    at: directory, withIntermediateDirectories: true)) != nil
                {
                    model.reviewRunTraceDirectory = directory
                }
                model.history = reviewHistory(now: Date())
            }
            model.applyReviewState(state)
            if keepsRunRecords { model.reviewRecordEarlierReplies() }
            // `-MinirunReviewDraft <text>` leaves that text in the open chat's
            // composer, after the state has sent what it sends.
            if let draft = UserDefaults.standard.string(forKey: "MinirunReviewDraft"),
                let id = model.conversations.first?.id
            {
                model.drafts[id] = draft
            }
            model.reviewCheckDetails()
            model.applyStartOverride(arguments: arguments, allowsStorageOverride: false)
            return model
        }

        private static func reviewCopies(for state: ReviewState) -> [ReviewCopy] {
            switch state {
            case .emptyLibrary, .catalogLoading, .catalogFailed, .scanning:
                return []
            case .needsCheck, .noticeUnchecked, .updateUnfinished:
                return [ReviewCopy(model: .qwen4_35BA3B, verification: .unverified)]
            case .updateAvailable:
                return [ReviewCopy(model: .qwen4_35BA3B, verification: .spotChecked)]
            case .driveAway, .noticeDriveAway:
                return [ReviewCopy(model: .qwen4_35BA3B, mounted: false)]
            case .incomplete, .noticeIncomplete:
                return [ReviewCopy(model: .qwen4_35BA3B, missingFiles: 3)]
            case .noticeNotOnDevice:
                return []
            case .severalReleases:
                return [
                    ReviewCopy(model: .deepseekV41Flash),
                    ReviewCopy(
                        model: .deepseekV41Flash,
                        release: RetainedPublications.deepseekV41Flash1017),
                ]
            case .chatNoThinking:
                return [ReviewCopy(model: .qwen4_35BA3B), ReviewCopy(model: .deepseekV41Flash)]
            case .chatVariants:
                return [
                    ReviewCopy(model: .qwen4_35BA3B),
                    ReviewCopy(model: .qwen4_35BA3B_oQ3e),
                    ReviewCopy(model: .qwen4_35BA3B_GSQRCO),
                ]
            case .noticeNoEngine:
                return [ReviewCopy(model: .qwen4_35BA3B), ReviewCopy(model: .minimaxH3)]
            case .noticeReadAhead:
                return [ReviewCopy(model: .qwen4_35BA3B), ReviewCopy(model: .kimiK3)]
            case .chatBlocked:
                return [
                    ReviewCopy(model: .qwen4_35BA3B), ReviewCopy(model: .minimaxH3),
                    ReviewCopy(model: .kimiK3),
                ]
            default:
                return [ReviewCopy(model: .qwen4_35BA3B)]
            }
        }

        /// The index of a container of `release`: the one source it names.
        private static func reviewIndex(_ release: RetainedPublication) -> ArtifactIndexIdentity {
            ArtifactIndexIdentity(
                shape: .unrecognized,
                repositories: [
                    ArtifactSourceRepo(
                        repoID: release.sourceRepository, revision: release.sourceRevision)
                ],
                format: nil, relationship: nil, declaredFileCount: nil, declaredBytes: nil,
                topLevelKeys: [])
        }

        private static func reviewReport(
            copies: [ReviewCopy], snapshot: ModelCatalogSnapshot
        ) -> DiscoveryReport {
            guard !copies.isEmpty else { return .empty }
            let volume = "/Volumes/\(reviewDrive)"
            let artifacts = copies.compactMap { copy -> DiscoveredArtifact? in
                guard let descriptor = copy.release?.descriptor ?? snapshot.descriptor(copy.model)
                else { return nil }
                let files = max(0, descriptor.totalFileCount - copy.missingFiles)
                let missingShare = copy.missingFiles == 0 ? 0 : descriptor.totalBytes / 40
                return DiscoveredArtifact(
                    rootPath: "\(volume)/"
                        + (copy.release.flatMap { $0.repositoryID.split(separator: "/").last }
                            .map(String.init) ?? copy.model.rawValue),
                    locationPath: volume,
                    index: copy.release.map(reviewIndex) ?? .unreadable,
                    model: copy.model,
                    displayName: descriptor.compactName,
                    bytesOnDisk: descriptor.totalBytes - missingShare,
                    fileCount: files,
                    expectedFileCount: descriptor.totalFileCount,
                    expectedBytes: descriptor.totalBytes,
                    verification: copy.verification,
                    verifiedAt: copy.verification == .unverified ? nil : reviewClock,
                    scannedAt: reviewClock)
            }
            let mounted = copies.allSatisfy(\.mounted)
            return DiscoveryReport(
                locations: [
                    LocationScan(
                        rootPath: volume, displayName: reviewDrive, isMounted: mounted,
                        storageKey: nil, artifacts: artifacts, unreadable: [:],
                        scannedAt: reviewClock)
                ],
                scannedAt: reviewClock)
        }

        /// What one state changes after the fixture exists: downloads,
        /// conversations, runs and errors.
        ///
        /// `title` and `opens` are for a gallery, which sets several chats up
        /// side by side: each gets its own title and none is opened.
        private func applyReviewState(
            _ state: ReviewState, title: String? = nil, opens: Bool = true
        ) {
            switch state {
            case .emptyLibrary, .ready, .needsCheck, .driveAway, .incomplete, .severalReleases:
                break
            case .scanning:
                installed.refresh()
            case .catalogLoading:
                entries = []
                reviewAwaitsCatalog = true
            case .catalogFailed:
                entries = []
                catalogError = .transport(status: 503, url: "https://huggingface.co/api/models")
            case .downloadStarting, .downloading, .paused, .interrupted, .checking,
                .downloadAgain, .downloadFailed, .downloadCancelled:
                reviewDownload(state, of: .deepseekV41Flash)
            case .downloadsActive:
                for (state, model) in Self.activeDownloads { reviewDownload(state, of: model) }
            case .downloadsStopped:
                for (state, model) in Self.stoppedDownloads { reviewDownload(state, of: model) }
            case .downloadsFailed:
                for (reason, model) in Self.failedDownloads {
                    reviewDownload(.downloadFailed, of: model, failure: reason)
                }
            case .updateAvailable, .updateEarlierCopy:
                reviewUpdate(.available(bytes: 512_000_000, files: 3))
            case .updating:
                reviewUpdate(.updating(bytes: 102_400_000, total: 512_000_000))
            case .updatePaused:
                reviewUpdate(.paused(bytes: 102_400_000, total: 512_000_000))
            case .updateUnfinished:
                reviewUpdate(.unfinished(bytes: 409_600_000, files: 2))
            case .updateCheckFailed:
                reviewUpdate(.checkFailed)
            case .updateFailed:
                reviewUpdate(
                    .failed(
                        "HTTP 403 for 'manifest.json' on attempt 3",
                        reason: .refusedByServer),
                    started: true)
            case .chats:
                reviewChats()
            case .chatReplies:
                reviewGallery(Self.replyGallery)
            case .chatBlocked:
                reviewGallery(Self.blockedGallery)
            case .chatFinished, .chatVariants:
                let id = reviewConversation(title: title, opens: opens)
                send("Why is the sky blue?", in: id)
            case .chatNoThinking:
                let id = reviewConversation(title: title, opens: opens, forcing: .deepseekV41Flash)
                send("Why is the sky blue?", in: id)
            case .chatThought, .chatThinking, .chatThoughtStreaming:
                let id = reviewConversation(title: title, opens: opens, level: "high")
                send("Why is the sky blue?", in: id)
            case .chatThoughtCut:
                let reasoning = PreviewReplies.thought
                    .prefix(PreviewReplies.thoughtAnswerStart - 1).map(\.text).joined()
                reviewConversation(
                    title: title ?? "Why is the sky blue?", opens: opens,
                    messages: [
                        Message(
                            role: .user, text: title ?? "Why is the sky blue?",
                            createdAt: Date().addingTimeInterval(-120)),
                        Message(
                            role: .assistant, text: reasoning,
                            createdAt: Date().addingTimeInterval(-100),
                            telemetry: reviewTelemetry(), thought: true),
                    ], level: "xhigh")
            case .chatNoFigures:
                reviewConversation(
                    title: title ?? Self.reviewQuestion, opens: opens,
                    messages: [
                        Message(
                            role: .user, text: title ?? Self.reviewQuestion,
                            createdAt: Date().addingTimeInterval(-300)),
                        Message(
                            role: .assistant, text: Self.reviewShortReply,
                            createdAt: Date().addingTimeInterval(-280),
                            telemetry: reviewTelemetry()),
                        Message(
                            role: .user, text: "And why is the sunset red?",
                            createdAt: Date().addingTimeInterval(-120)),
                        Message(
                            role: .assistant, text: Self.reviewSunsetReply,
                            createdAt: Date().addingTimeInterval(-100)),
                    ])
            case .chatLong:
                reviewConversation(
                    title: title ?? Self.reviewQuestion, opens: opens,
                    messages: [
                        Message(
                            role: .user, text: title ?? Self.reviewQuestion,
                            createdAt: Date().addingTimeInterval(-120)),
                        Message(
                            role: .assistant, text: Self.reviewLongReply,
                            createdAt: Date().addingTimeInterval(-100),
                            telemetry: reviewTelemetry()),
                    ])
            case .chatRichMarkdown:
                reviewConversation(
                    title: title ?? PreviewReplies.richMarkdownQuestion, opens: opens,
                    messages: [
                        Message(
                            role: .user, text: PreviewReplies.richMarkdownQuestion,
                            createdAt: Date().addingTimeInterval(-120)),
                        Message(
                            role: .assistant, text: PreviewReplies.richMarkdownReply,
                            createdAt: Date().addingTimeInterval(-100),
                            telemetry: reviewTelemetry()),
                    ])
            case .chatReading, .chatWriting, .noticeHot:
                let id = reviewConversation(title: title, opens: opens)
                send("Why is the sky blue?", in: id)
            case .chatNew:
                reviewConversation(title: title, opens: opens)
            case .chatRunning, .chatRunningFast:
                let id = reviewConversation(
                    title: title, opens: opens,
                    messages: [
                        Message(
                            role: .user, text: Self.reviewQuestion,
                            createdAt: Date().addingTimeInterval(-120)),
                        Message(
                            role: .assistant, text: Self.reviewShortReply,
                            createdAt: Date().addingTimeInterval(-100),
                            telemetry: reviewTelemetry()),
                    ])
                send("And why is the sunset red?", in: id)
            case .noticeBusy:
                reviewChats()
                let running = reviewConversation(title: title, opens: opens)
                send("Why is the sky blue?", in: running)
                if let other = conversations.first(where: { $0.id != running })?.id {
                    presentConversation(other)
                }
            case .noticeLoading:
                reviewConversation(title: title, opens: opens)
                reviewAwaitsCatalog = true
            case .noticeNotOnDevice:
                reviewConversation(title: title, opens: opens, forcing: .deepseekV4Flash)
            case .chatDownloading:
                reviewDownload(.downloading, of: .deepseekV41Flash)
                reviewConversation(title: title, opens: opens, forcing: .deepseekV41Flash)
            case .noticeDriveAway, .noticeIncomplete, .noticeUnchecked:
                reviewConversation(title: title, opens: opens, forcing: .qwen4_35BA3B)
            case .noticeNoEngine:
                reviewConversation(title: title, opens: opens, forcing: .minimaxH3)
            case .noticeMinimum, .noticeDeviceLimit:
                let id = reviewConversation(title: title, opens: opens)
                guard let conversation = conversation(id),
                    let plan = budgetPlan(for: conversation)
                else { break }
                let budget = state == .noticeMinimum
                    ? plan.profile.refusalThresholdBytes - 300_000_000
                    : plan.deviceCeilingBytes + 1_000_000_000
                update(id) { $0.settings.memoryBudgetBytes = budget }
            case .noticePromptMemory:
                let id = reviewConversation(title: title, opens: opens)
                guard let budget = conversation(id)?.settings.memoryBudgetBytes else { break }
                let target = budget + 420_000_000
                drafts[id] = Self.reviewQuestion
                runPreparationBudgetTargets[id] = target
                runPreparationErrors[id] =
                    "This prompt needs \(MRFormat.bytesDecimal(target)); this chat states "
                    + "\(MRFormat.bytesDecimal(budget))."
            case .noticeLength:
                let id = reviewConversation(title: title, opens: opens)
                let refusal = ConversationLengthRefusal(
                    modelName: "Qwen4 35B-A3B", promptTokens: 8_611, ceiling: 8_572)
                drafts[id] = Self.reviewQuestion
                runPreparationErrors[id] = refusal.description
                conversationLengthRefusals[id] = refusal.description
            case .noticeReadAhead:
                let id = reviewConversation(title: title, opens: opens, forcing: .kimiK3)
                update(id) { $0.settings.deterministicReadAheadLayers = 2 }
            case .noticeStartFailed:
                let id = reviewConversation(title: title, opens: opens)
                drafts[id] = Self.reviewQuestion
                runPreparationErrors[id] =
                    "storage grant for /Volumes/\(Self.reviewDrive) could not be resolved"
            case .noticeChatsUnsaved:
                reviewConversation(title: title, opens: opens)
                // The product's own sentence for a store that did not open.
                conversationStorageError =
                    ConversationPersistence.open { throw CocoaError(.fileNoSuchFile) }.error
            case .noticeChatUnsaved:
                reviewFailedReply(
                    title: title, opens: opens, text: Self.reviewShortReply, failure: nil,
                    namedError: nil)
                conversationWriteError = "The disk is full."
            case .noticeStopped:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "Sunlight is scattered by the air", failure: .stopped,
                    namedError: "cancelled: stopped at a layer boundary after 0:06")
            case .noticeInterrupted:
                // The reply the product records when the app ended mid-reply.
                var record = Conversation(
                    settings: ConversationSettings(model: .qwen4_35BA3B, memoryBudgetBytes: 0))
                record.append(
                    Message(
                        role: .user, text: title ?? Self.reviewQuestion,
                        createdAt: Date().addingTimeInterval(-120)))
                record.recordInterruptedReplyIfNeeded(at: Date().addingTimeInterval(-100))
                reviewConversation(
                    title: title ?? Self.reviewQuestion, opens: opens,
                    messages: record.messages)
            case .noticeDrive:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "", failure: .retryAfterStorageReturns,
                    namedError: StorageCoreError.posix(
                        operation: "pread",
                        path: "/Volumes/\(Self.reviewDrive)/qwen4-35b-a3b/layer17/experts.bin",
                        code: EIO
                    ).description)
            case .noticeReadFailed:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "", failure: .unknown,
                    namedError: StorageCoreError.posix(
                        operation: "pread",
                        path: "/Volumes/\(Self.reviewDrive)/qwen4-35b-a3b/layer17/experts.bin",
                        code: EACCES
                    ).description)
            case .noticeDamaged:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "", failure: .verifyModelFiles,
                    namedError: StorageCoreError.shortTransfer(
                        operation: "pread",
                        path: "/Volumes/\(Self.reviewDrive)/qwen4-35b-a3b/layer17/experts.bin",
                        offset: 1_073_741_824, expected: 4_194_304, actual: 2_097_152
                    ).description)
            case .noticeChanged:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "", failure: .verifyModelFiles,
                    namedError: "layer census changed since the files were checked")
            case .noticeSettings:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "", failure: .adjustChatSettings,
                    namedError: RunError.knobOutOfRange(
                        name: "expertPoolSlots", value: "512", allowed: "1...256"
                    ).description)
            case .noticeOverLimit:
                var telemetry = reviewTelemetry()
                telemetry.peakFootprintBytes = telemetry.declaredBudgetBytes + 180_000_000
                telemetry.budgetRespected = false
                reviewFailedReply(
                    title: title, opens: opens,
                    text: Self.reviewShortReply, failure: .informational,
                    namedError: "peak footprint exceeded the stated budget by 180 MB",
                    telemetry: telemetry)
            case .noticeTooHot:
                var telemetry = reviewTelemetry()
                telemetry.thermalState = "critical"
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "Sunlight is scattered", failure: .informational,
                    namedError: "thermal state critical at layer 23", telemetry: telemetry)
            case .noticeFailed:
                reviewFailedReply(
                    title: title, opens: opens,
                    text: "", failure: .unknown,
                    namedError: "the runner ended without a terminal result")
            }
        }

        // MARK: Pieces

        private static let reviewQuestion = "Why is the sky blue?"

        private static let reviewShortReply =
            "Sunlight is scattered by the molecules in the air, and blue light, with its "
            + "shorter wavelength, is scattered far more than red."

        private static let reviewSunsetReply =
            "At sunset the light crosses far more air, so most of the blue is scattered "
            + "away before it reaches you and the reds and oranges are left."

        private static let reviewLongReply = """
            Sunlight looks white, but it is a mix of every colour. When it reaches the \
            atmosphere it meets molecules of nitrogen and oxygen that are much smaller than \
            its wavelength.

            ## Why blue wins

            Small molecules scatter short wavelengths far more strongly than long ones. This \
            is Rayleigh scattering, and its strength grows with the inverse fourth power of \
            the wavelength:

            - Violet and blue light scatter the most.
            - Red and orange light pass through almost untouched.
            - Our eyes are more sensitive to blue than to violet, so the sky reads as blue.

            ## Sunsets

            At sunrise and sunset the light crosses far more air before it reaches you. Most \
            of the blue is scattered away along the path, and the reds and oranges that \
            remain colour the clouds.

            ```
            intensity(wavelength) = k / wavelength^4   // k: the molecule's polarisability, the path through the air, the angle to the Sun
            ```

            ## Why not violet

            Sunlight carries less violet than blue, and some of it is absorbed high in the \
            atmosphere. The eye's cones answer weakly to violet, so the mix that reaches you \
            reads as a pale blue rather than purple.

            ## Clouds and haze

            Water droplets and dust are far larger than the wavelength of light. They scatter \
            every colour about equally, which is why clouds look white and a hazy sky fades \
            towards grey near the horizon.

            ## Seeing it for yourself

            Look at the sky ninety degrees from the Sun through polarised sunglasses and tilt \
            your head: the blue darkens and brightens, because light scattered at a right \
            angle is strongly polarised.

            On the Moon there is no air to scatter anything, so the sky stays black even in \
            full daylight.
            """

        /// A new chat with the review model, opened. `forcing` gives it a
        /// model that cannot start a chat in this state, which New Chat would
        /// refuse to create.
        @discardableResult
        private func reviewConversation(
            title: String?, opens: Bool = true, messages: [Message] = [],
            forcing forced: ModelID? = nil, level: String? = nil
        ) -> UUID {
            let modelID = forced ?? .qwen4_35BA3B
            let budget = defaultBudgetPlan(for: modelID)?.budgetBytes ?? 3_480_000_000
            let tokens = capabilities(for: modelID)?.defaultNewTokens ?? 512
            // The chat takes General's Show Instruments, on; the review
            // launch keeps Instruments from opening by itself unless asked
            // (`reviewKeepsInstrumentsClosed`).
            var settings = defaults.settings(
                for: modelID, fallbackBudget: budget, maximumNewTokens: tokens,
                draftsAhead: DraftAheadDefault.isOn(on: .current))
            // `-MinirunReviewThinkingLevel high` starts the chat at that level.
            if let level = UserDefaults.standard.string(forKey: "MinirunReviewThinkingLevel") ?? level {
                settings.reasoningEffort = level
            }
            var conversation = Conversation(
                createdAt: Date().addingTimeInterval(-180), settings: settings)
            for message in messages { conversation.append(message) }
            if let title { conversation.title = title }
            conversations.insert(conversation, at: 0)
            if opens { presentConversation(conversation.id) }
            return conversation.id
        }

        private func reviewFailedReply(
            title: String?, opens: Bool, text: String, failure: MessageFailure?,
            namedError: String?, telemetry: MessageTelemetry? = nil
        ) {
            reviewConversation(
                title: title ?? Self.reviewQuestion, opens: opens,
                messages: [
                    Message(
                        role: .user, text: title ?? Self.reviewQuestion,
                        createdAt: Date().addingTimeInterval(-120)),
                    Message(
                        role: .assistant, text: text,
                        createdAt: Date().addingTimeInterval(-100),
                        telemetry: telemetry, namedError: namedError, failure: failure),
                ])
        }

        /// Four chats of different ages, none open.
        private func reviewChats() {
            let chats: [(String, String, TimeInterval)] = [
                ("Why is the sky blue?", Self.reviewShortReply, 120),
                (
                    "Plan a weekend in Vienna",
                    "Start on Saturday morning at the Naschmarkt, then walk to the "
                        + "Secession and the Karlskirche.", 3_600
                ),
                (
                    "Summarise this article",
                    "The article argues that small reading rooms in public libraries are "
                        + "used more than large ones.", 86_400 + 1_800
                ),
                (
                    "Explain mixture of experts",
                    "A mixture of experts model sends each word to a few of its many "
                        + "smaller networks, so it reads only part of itself for each word.",
                    8 * 86_400
                ),
            ]
            for (title, reply, age) in chats.reversed() {
                let at = Date().addingTimeInterval(-age)
                reviewConversation(
                    title: title, opens: false,
                    messages: [
                        Message(role: .user, text: title, createdAt: at.addingTimeInterval(-20)),
                        Message(
                            role: .assistant, text: reply, createdAt: at,
                            telemetry: reviewTelemetry()),
                    ])
                if let index = conversations.firstIndex(where: { $0.title == title }) {
                    conversations[index].updatedAt = at
                }
            }
            sortConversations()
            destination = .chats
        }

        /// The chats of a gallery, newest first in the order given, none
        /// open. `ScreensWalkUITests` opens each by its title.
        static let replyGallery: [(ReviewState, String)] = [
            (.noticeStopped, "Why is the sky blue?"),
            (.noticeInterrupted, "Plan a weekend in Vienna"),
            (.noticeDrive, "Summarise this article"),
            (.noticeReadFailed, "Explain mixture of experts"),
            (.noticeDamaged, "Write a haiku about rain"),
            (.noticeChanged, "Translate this into German"),
            (.noticeSettings, "Draft a reply to Anna"),
            (.noticeOverLimit, "What is a prime number?"),
            (.noticeTooHot, "Name three Austrian lakes"),
            (.noticeFailed, "Fix this Swift error"),
            (.chatLong, "Explain Rayleigh scattering"),
        ]

        static let blockedGallery: [(ReviewState, String)] = [
            (.noticeNotOnDevice, "Compare two cameras"),
            (.noticeNoEngine, "Outline a short talk"),
            (.noticeMinimum, "Why is the sky blue?"),
            (.noticeDeviceLimit, "Plan a weekend in Vienna"),
            (.noticePromptMemory, "Summarise this article"),
            (.noticeLength, "Explain mixture of experts"),
            (.noticeReadAhead, "Write a haiku about rain"),
            (.noticeStartFailed, "Translate this into German"),
        ]

        private func reviewGallery(_ gallery: [(ReviewState, String)]) {
            for (state, title) in gallery {
                applyReviewState(state, title: title, opens: false)
            }
            for (offset, item) in gallery.enumerated() {
                if let index = conversations.firstIndex(where: { $0.title == item.1 }) {
                    conversations[index].updatedAt = Date().addingTimeInterval(
                        -Double(60 * (offset + 1)))
                }
            }
            sortConversations()
            destination = .chats
        }

        private func reviewTelemetry() -> MessageTelemetry {
            let budget = defaultBudgetPlan(for: .qwen4_35BA3B)?.budgetBytes ?? 3_480_000_000
            return MessageTelemetry(
                model: .qwen4_35BA3B, wallSeconds: 14.2, tokensPerSecond: 1.7,
                bytesPerToken: 566_000_000, peakFootprintBytes: 2_230_000_000,
                declaredBudgetBytes: budget, budgetRespected: true,
                logitsDigest: "afb7ac5e0c1d92b4e8f3a6d7c5b2e1f0a9d8c7b6e5f4a3b2c1d0e9f8a7bc3a0d")
        }

        /// Qwen4's past runs for All Runs in a launched review: four replies
        /// over the last two days, one of them over its limit.
        static func reviewHistory(now: Date) -> [RunRecord] {
            let digest = "afb7ac5e0c1d92b4e8f3a6d7c5b2e1f0a9d8c7b6e5f4a3b2c1d0e9f8a7bc3a0d"
            let runs: [(TimeInterval, UInt64, Double, ThermalStateName, Bool)] = [
                (-600, 2_230_000_000, 1.7, .nominal, true),
                (-3_600 * 3, 2_310_000_000, 1.6, .fair, true),
                (-3_600 * 26, 3_590_000_000, 1.2, .serious, false),
                (-3_600 * 49, 2_190_000_000, 1.8, .nominal, true),
            ]
            return runs.map { offset, peak, rate, thermal, respected in
                RunRecord(
                    model: .qwen4_35BA3B, at: now.addingTimeInterval(offset),
                    declaredBudgetBytes: 3_480_000_000, peakFootprintBytes: peak,
                    tokensPerSecond: rate, thermalState: thermal, readAheadDepth: 1,
                    tokenID: 13, tokenText: ".", logitsDigest: digest, budgetRespected: respected)
            }
        }

        /// A run record for every reply the state put in a chat with its
        /// figures, named by a start between its question and itself, as the
        /// recorder names a real one. A reply that has one already keeps it.
        func reviewRecordEarlierReplies() {
            guard let directory = reviewRunTraceDirectory else { return }
            for conversation in conversations {
                let messages = conversation.messages
                for (index, reply) in messages.enumerated()
                where reply.role == .assistant && reply.telemetry != nil {
                    guard
                        RunTraceRecorder.trace(
                            forReply: reply.id, in: messages, directory: directory,
                            conversationID: conversation.id) == nil,
                        let asked = messages[..<index].last(where: { $0.role == .user })
                    else { continue }
                    let start = asked.createdAt.addingTimeInterval(1)
                    let url = directory.appendingPathComponent(
                        RunTraceRecorder.filename(conversationID: conversation.id, startedAt: start))
                    let model = reply.telemetry?.model?.rawValue ?? "unknown"
                    let line =
                        #"{"kind":"start","format":2,"containsTokenIDs":false,"model":"\#(model)"}"#
                        + "\n"
                    try? Data(line.utf8).write(to: url)
                }
            }
        }

        /// DeepSeek V4.1 Flash's download in one exact state.
        /// Two download galleries: one model in each state, four at a time.
        static let activeDownloads: [(ReviewState, ModelID)] = [
            (.downloading, .deepseekV41Flash), (.paused, .deepseekV4Flash),
            (.interrupted, .kimiK3), (.checking, .minimaxH3),
        ]
        static let stoppedDownloads: [(ReviewState, ModelID)] = [
            (.downloadAgain, .deepseekV41Flash), (.downloadFailed, .deepseekV4Flash),
            (.downloadCancelled, .kimiK3), (.downloadStarting, .minimaxH3),
        ]

        static let failedDownloads: [(TransferFailureReason, ModelID)] = [
            (.refusedByServer, .deepseekV41Flash), (.fileNotOnServer, .deepseekV4Flash),
            (.notEnoughSpace(needed: 6_200_000_000), .kimiK3), (.folderGone, .minimaxH3),
        ]

        /// Qwen4's copy on the review drive with its update in `state`.
        /// What the last check of Qwen4's checked copy said, with two files
        /// recorded without a document ID: the text behind Copy Details on
        /// Technical Details.
        private func reviewCheckDetails() {
            guard let copy = installed.installations(of: .qwen4_35BA3B).first,
                copy.verification != .unverified
            else { return }
            let report = VerificationReport(
                job: DownloadJobID(), model: .qwen4_35BA3B, depth: .digestEverything,
                checkedAt: Self.reviewClock, ok: ["manifest.json"], missing: [], wrongSize: [],
                wrongDigest: [], unreadable: [:], extraneous: [],
                documentIDNotes: [
                    "layer00/layer00-gate.tile": "no document ID: the open file has no path",
                    "manifest.json": "no document ID: the open file has no path",
                ])
            installed.holdCheckDetailsForReview(
                ArtifactVerifier.sentence(report, request: .full, selected: 1), at: copy.rootPath)
        }

        private func reviewUpdate(_ state: ModelUpdateState, started: Bool = false) {
            guard let copy = installed.installations(of: .qwen4_35BA3B).first else { return }
            installed.holdUpdateForReview(state, at: copy.rootPath, started: started)
        }

        /// One model's download in one exact state.
        private func reviewDownload(
            _ state: ReviewState, of id: ModelID, failure: TransferFailureReason? = nil
        ) {
            guard let descriptor = snapshot.descriptor(id) else { return }
            let total = descriptor.totalBytes
            let files = descriptor.totalFileCount
            func progress(_ fraction: Double) -> ProgressSnapshot {
                let done = UInt64(Double(total) * fraction)
                return ProgressSnapshot(
                    totalBytes: total, verifiedBytes: done,
                    fetchedUnverifiedBytes: 0, inFlightBytes: 0,
                    filesTotal: files, filesDone: Int(Double(files) * fraction),
                    currentFilePath: "units/unit41/unit41-w3.fp8tile",
                    currentFileBytes: 8_192_016_384, currentFileOffset: 1_073_741_824,
                    bytesPerSecond: 35_000_000,
                    estimatedTimeRemaining: Double(total - done) / 35_000_000,
                    networkBytes: done, wastedBytes: 0)
            }
            let folder = "/Volumes/\(Self.reviewDrive)/\(descriptor.compactName)"
            let value: DownloadState
            switch state {
            case .downloadStarting: value = .resolvingIndex
            case .downloading: value = .active(progress(0.092))
            case .paused: value = .paused(progress(0.51))
            case .interrupted:
                value = .interrupted(progress(0.51), reason: .volumeDisappeared(Self.reviewDrive))
            case .checking:
                value = .verifying(
                    .checking(
                        filesChecked: files / 3, filesTotal: files,
                        bytesChecked: total / 3, bytesTotal: total),
                    progress(1))
            case .downloadAgain:
                value = .incomplete(missingFiles: 3, missingBytes: total / 21)
            case .downloadFailed:
                value = .failed(.posix(operation: "write", path: folder, code: 28))
            case .downloadCancelled: value = .cancelled(progress(0.51))
            default: return
            }
            prepareDownload(for: id)?
                .markStateForPreview(
                    value, destinationPath: folder, volumeName: Self.reviewDrive,
                    job: DownloadJobID(), failureReason: failure)
        }
    }
#endif

import MinirunKit
import SwiftUI
import UniformTypeIdentifiers

#if os(macOS)
    import AppKit
#endif

/// Storage: the folders Minirun keeps models in, each with the space
/// available on its drive.
///
/// A system list. A folder is added in one step through the system folder
/// picker, and removed with a swipe or from its context menu after one
/// confirmation. Removing a folder never deletes files. On the Mac a folder
/// opens its own page, with Show in Finder and the speed test.
///
/// Nothing on this page spins while it is at rest: the scan in progress is
/// one line of text, and the speed test shows a determinate bar.
struct StorageSettingsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pendingRemoval: StorageLocationRemovalRequest?

    var body: some View {
        content
            .navigationTitle(StorageCopy.title)
            .onAppear {
                model.refreshVolumes()
                model.installed.refresh()
                model.assessments.load(
                    locationPaths: model.installed.locationKeys.compactMap {
                        model.installed.recordedPath(of: $0)
                    })
            }
            .confirmationDialog(
                pendingRemoval.map { StorageCopy.removeTitle($0.displayName) } ?? "",
                isPresented: removalPresented,
                titleVisibility: .visible,
                presenting: pendingRemoval
            ) { request in
                Button(StorageCopy.remove, role: .destructive) {
                    pendingRemoval = nil
                    withAnimation(MRMotion.animation(.layout, reduceMotion: reduceMotion)) {
                        model.installed.removeLocation(request.key)
                    }
                }
                Button(StorageCopy.cancel, role: .cancel) { pendingRemoval = nil }
            } message: { _ in
                Text(StorageCopy.removeMessage)
            }
    }

    @ViewBuilder private var content: some View {
        if model.installed.hasLocation {
            StorageFolderList(pendingRemoval: $pendingRemoval)
        } else {
            #if os(macOS)
                // A form, so the page keeps the shape of the other Settings pages.
                Form {
                    MRSection(StorageCopy.folders) {
                        Text(StorageCopy.noFolders)
                            .foregroundStyle(.secondary)
                        AddFolderButton()
                        AddFolderNotice()
                    }
                }
                .mrGroupedForm()
            #else
                ContentUnavailableView {
                    Label(StorageCopy.noFolders, systemImage: "folder")
                } actions: {
                    AddFolderButton()
                    AddFolderNotice()
                }
            #endif
        }
    }

    private var removalPresented: Binding<Bool> {
        Binding(
            get: { pendingRemoval != nil },
            set: { if !$0 { pendingRemoval = nil } })
    }
}

/// The folders, then Add Folder….
struct StorageFolderList: View {
    @Binding var pendingRemoval: StorageLocationRemovalRequest?

    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Form {
            MRSection(title: StorageCopy.folders) {
                ForEach(folders) { folder in
                    row(folder)
                        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                            Button {
                                pendingRemoval = folder.removalRequest
                            } label: {
                                Label(StorageCopy.remove, systemImage: "minus.circle")
                            }
                            .tint(.red)
                        }
                        .contextMenu {
                            #if os(macOS)
                                if let path = folder.path {
                                    Button(StorageCopy.showInFinder) { StorageFinder.reveal(path) }
                                        .disabled(!folder.isConnected)
                                }
                            #endif
                            Button(role: .destructive) {
                                pendingRemoval = folder.removalRequest
                            } label: {
                                Label(StorageCopy.removeEllipsis, systemImage: "minus.circle")
                            }
                        }
                }
                AddFolderButton()
                AddFolderNotice()
            } footer: {
                if model.installed.isScanning {
                    Text(StorageCopy.lookingForModels)
                }
            }
        }
        .mrGroupedForm()
        .animation(MRMotion.animation(.layout, reduceMotion: reduceMotion), value: folderIDs)
        #if os(iOS)
            .refreshable {
                model.refreshVolumes()
                model.installed.refresh()
            }
        #endif
    }

    private var folders: [StorageFolder] {
        model.installed.locationKeys.map { StorageFolder(key: $0, model: model) }
    }

    private var folderIDs: [String] { folders.map(\.id) }

    @ViewBuilder private func row(_ folder: StorageFolder) -> some View {
        #if os(macOS)
            NavigationLink {
                StorageFolderPage(key: folder.key)
            } label: {
                StorageFolderRow(folder: folder)
            }
        #else
            StorageFolderRow(folder: folder)
        #endif
    }
}

/// One folder: where it is, and the space available there or why it cannot
/// be used now.
struct StorageFolderRow: View {
    let folder: StorageFolder

    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s1) {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: MRSpace.s1) {
                    name
                    status
                }
            } else {
                HStack(alignment: .firstTextBaseline, spacing: MRSpace.labelToControl) {
                    name
                    Spacer(minLength: 0)
                    status
                }
            }
            if folder.state == .lostAccess {
                MRNotice(StorageCopy.lostAccess)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var name: some View {
        Label {
            Text(folder.name)
        } icon: {
            Image(systemName: folder.systemImage)
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var status: some View {
        switch folder.state {
        case .available(let size, let spoken):
            let text = size == StorageCopy.full ? size : StorageCopy.available(size)
            Text(text)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .accessibilityLabel(
                    size == StorageCopy.full ? spoken : StorageCopy.available(spoken))
        case .notConnected:
            MRStatusWord(StorageCopy.notConnected)
        case .cannotOpen:
            MRStatusWord(StorageCopy.cannotOpen, state: .attention)
        case .lostAccess, .unknownSpace:
            EmptyView()
        }
    }
}

/// A registered folder as Storage shows it.
struct StorageFolder: Identifiable, Equatable {
    enum State: Equatable {
        /// Connected: the space available ("1.40 TB"), or "Full". The second
        /// value is the spoken form.
        case available(String, spoken: String)
        /// Connected, and the drive does not report its free space.
        case unknownSpace
        /// The drive is not plugged in.
        case notConnected
        /// The drive is here and the folder cannot be read.
        case cannotOpen
        /// The grant records no path, so the folder has to be added again.
        case lostAccess
    }

    let key: StorageKey
    let name: String
    let path: String?
    let state: State
    let systemImage: String

    var id: String { key.rawValue }
    var isConnected: Bool {
        switch state {
        case .available, .unknownSpace: return true
        case .notConnected, .cannotOpen, .lostAccess: return false
        }
    }

    var removalRequest: StorageLocationRemovalRequest {
        StorageLocationRemovalRequest(key: key, displayName: name)
    }

    init(key: StorageKey, name: String, path: String?, state: State, systemImage: String) {
        self.key = key
        self.name = name
        self.path = path
        self.state = state
        self.systemImage = systemImage
    }

    @MainActor
    init(key: StorageKey, model: AppModel) {
        let path = model.installed.recordedPath(of: key)
        let scan = model.installed.report.locations.first { $0.storageKey == key }
        let volume = path.flatMap { Self.volume(holding: $0, in: model.volumes) }
        let freeBytes = path.flatMap {
            model.storage.freeSpace(at: URL(fileURLWithPath: $0)).downloadBytes
        }
        let state = Self.resolve(
            hasRecordedPath: path != nil,
            isMounted: scan?.isMounted ?? false,
            driveIsPresent: volume != nil,
            availableBytes: freeBytes)
        self.init(
            key: key,
            name: scan?.displayName
                ?? path.map { URL(fileURLWithPath: $0).lastPathComponent } ?? key.rawValue,
            path: path,
            state: state,
            systemImage: Self.systemImage(
                isInternal: volume?.isInternal, device: MinirunDeviceClass.current))
    }

    /// The mounted volume a folder is on. A folder under `/Volumes` whose
    /// drive is unplugged is on no volume, though the startup disk's `/`
    /// prefixes its path.
    static func volume(holding path: String, in volumes: [VolumeDescriptor]) -> VolumeDescriptor? {
        let match = volumes
            .filter { volume in
                volume.mountPath == "/"
                    || path == volume.mountPath || path.hasPrefix(volume.mountPath + "/")
            }
            .max { $0.mountPath.count < $1.mountPath.count }
        if match?.mountPath == "/", path.hasPrefix("/Volumes/") { return nil }
        return match
    }

    /// The row's state from what the scan and the drive report. A drive
    /// that is plugged in with a folder that cannot be read is Can't Open,
    /// not Not Connected.
    static func resolve(
        hasRecordedPath: Bool, isMounted: Bool, driveIsPresent: Bool, availableBytes: Int64?
    ) -> State {
        guard hasRecordedPath else { return .lostAccess }
        guard isMounted else { return driveIsPresent ? .cannotOpen : .notConnected }
        guard let availableBytes else { return .unknownSpace }
        if availableBytes <= 0 {
            return .available(StorageCopy.full, spoken: StorageCopy.full)
        }
        let bytes = UInt64(availableBytes)
        return .available(MRFormat.size(bytes), spoken: MRFormat.spokenSize(bytes))
    }

    /// The device's own storage shows the device, as the Files app does; any
    /// other drive shows a drive.
    static func systemImage(isInternal: Bool?, device: MinirunDeviceClass) -> String {
        guard isInternal == true else { return "externaldrive" }
        switch device {
        case .phone: return "iphone"
        case .pad: return "ipad"
        case .mac: return "internaldrive"
        }
    }
}

struct StorageLocationRemovalRequest: Equatable {
    let key: StorageKey
    let displayName: String
}

// MARK: - Adding a folder

/// Add Folder…: the system folder picker, and the folder is added when one
/// is chosen. In a review build it is disabled.
struct AddFolderButton: View {
    @Environment(AppModel.self) private var model
    #if os(iOS)
        @State private var isPicking = false
    #endif

    var body: some View {
        #if os(macOS)
            Button(StorageCopy.addFolder) { choose() }
                .disabled(isReview)
        #else
            Button(StorageCopy.addFolder) { isPicking = true }
                .disabled(isReview)
                .fileImporter(isPresented: $isPicking, allowedContentTypes: [.folder]) { result in
                    switch result {
                    case .success(let url): model.installed.addLocation(url)
                    case .failure(let error):
                        model.installed.noteAddFailed((error as NSError).localizedDescription)
                    }
                }
        #endif
    }

    private var isReview: Bool { model.visualReviewNotice != nil }

    #if os(macOS)
        private func choose() {
            guard !isReview else { return }
            switch FolderChooser.run(
                startingAt: nil, prompt: StorageCopy.pickerPrompt,
                message: StorageCopy.pickerMessage)
            {
            case .chose(let url): model.installed.addLocation(url)
            case .cancelled: model.installed.noteAddCancelled()
            }
        }
    #endif
}

/// How the last Add Folder… ended, when it needs saying: the folder was
/// already added, or Minirun cannot use it. A folder that was added simply
/// appears in the list.
struct AddFolderNotice: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if let notice = StorageCopy.addNotice(
            outcome: model.installed.lastAddOutcome,
            locationError: model.installed.locationError)
        {
            MRNotice(notice.text, kind: notice.kind.mrKind, details: notice.details)
                .mrNoticeTransition()
        }
    }
}

// MARK: - A folder's page (Mac)

#if os(macOS)
    /// One folder on the Mac: the space available, Show in Finder, and the
    /// speed test.
    struct StorageFolderPage: View {
        let key: StorageKey

        @Environment(AppModel.self) private var model

        var body: some View {
            let folder = StorageFolder(key: key, model: model)
            Form {
                MRSection {
                    switch folder.state {
                    case .available(let text, let spoken):
                        MRValueRow(StorageCopy.availableLabel, value: text, spokenValue: spoken)
                    case .notConnected:
                        LabeledContent(StorageCopy.statusLabel) {
                            MRStatusWord(StorageCopy.notConnected)
                        }
                    case .cannotOpen:
                        LabeledContent(StorageCopy.statusLabel) {
                            MRStatusWord(StorageCopy.cannotOpen, state: .attention)
                        }
                    case .lostAccess:
                        MRNotice(StorageCopy.lostAccess)
                    case .unknownSpace:
                        EmptyView()
                    }
                    if let path = folder.path {
                        HStack {
                            Spacer()
                            Button(StorageCopy.showInFinder) { StorageFinder.reveal(path) }
                                .disabled(!folder.isConnected)
                        }
                    }
                }
                if let path = folder.path {
                    StorageSpeedTestSection(key: key, path: path, isConnected: folder.isConnected)
                }
            }
            .mrGroupedForm()
            .navigationTitle(folder.name)
        }
    }

    /// Test Speed, the bar while it runs, and what it measured.
    struct StorageSpeedTestSection: View {
        let key: StorageKey
        let path: String
        let isConnected: Bool

        @Environment(AppModel.self) private var model

        var body: some View {
            let assessments = model.assessments
            let report = assessments.report(forLocationPath: path)
            let result = report.map { SpeedTestResult(report: $0) }
            MRSection(StorageCopy.speedTest) {
                if assessments.inFlight == path {
                    VStack(alignment: .leading, spacing: MRSpace.lineGap) {
                        ProgressView(value: assessments.progress?.fraction ?? 0) {
                            Text(StorageCopy.testing)
                        }
                        HStack {
                            Spacer()
                            Button(StorageCopy.stop) { assessments.cancel() }
                        }
                    }
                } else {
                    if let result {
                        ForEach(result.rows, id: \.label) { row in
                            MRValueRow(row.label, value: row.value, spokenValue: row.spoken)
                        }
                        ForEach(result.notes, id: \.text) { note in
                            MRNotice(note.text, kind: note.needsAttention ? .attention : .plain)
                        }
                    }
                    if let startError = assessments.startError, assessments.inFlight == nil {
                        MRNotice(StorageCopy.speedTestFailed, details: startError)
                    }
                    HStack {
                        Spacer()
                        Button(result == nil ? StorageCopy.testSpeed : StorageCopy.testAgain) {
                            Task { await model.assess(key) }
                        }
                        .disabled(!isConnected || assessments.isRunning)
                    }
                }
            }
        }
    }

    enum StorageFinder {
        static func reveal(_ path: String) {
            NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: path)
        }
    }
#endif

/// What a speed test measured, as rows: Read speed, Random read speed,
/// Connection and Tested, and at most two lines under them.
struct SpeedTestResult: Equatable {
    struct Row: Equatable {
        let label: String
        let value: String
        var spoken: String?
    }

    struct Note: Equatable {
        let text: String
        let needsAttention: Bool
    }

    let rows: [Row]
    let notes: [Note]

    init(report: VolumeAssessmentReport, now: Date = Date()) {
        var rows: [Row] = []
        if let spot = report.spot {
            if let read = MRFormat.bytesPerSecond(spot.sequentialBytesPerSecond) {
                rows.append(Row(label: StorageCopy.readSpeed, value: read))
            }
            if let random = MRFormat.bytesPerSecond(spot.scatteredBytesPerSecond) {
                rows.append(Row(label: StorageCopy.randomReadSpeed, value: random))
            }
        }
        if let connection = StorageCopy.connection(report.classification.linkClass) {
            rows.append(Row(label: StorageCopy.connectionLabel, value: connection))
        }
        rows.append(
            Row(label: StorageCopy.tested, value: StorageCopy.ago(report.assessedAt, now: now)))
        self.rows = rows

        var notes: [Note] = []
        if let multiple = report.classification.fasterTierMultiple, multiple > 1 {
            notes.append(Note(text: StorageCopy.fasterPort(multiple: multiple), needsAttention: false))
        }
        if let spot = report.spot, spot.shortReadCount > 0 {
            notes.append(Note(text: StorageCopy.incompleteData, needsAttention: true))
        }
        self.notes = notes
    }
}

// MARK: - Words

/// The words of Storage.
enum StorageCopy {
    static let title = "Storage"
    static let folders = "Folders"
    static let noFolders = "No Folders"
    static let addFolder = "Add Folder…"
    static let lookingForModels = "Looking for models…"
    static let notConnected = "Not connected"
    static let cannotOpen = "Can't open"
    static let lostAccess = "Minirun lost access to this folder. Add it again."
    static let full = "Full"
    static let remove = "Remove"
    static let removeEllipsis = "Remove…"
    static let cancel = "Cancel"
    static let removeMessage = "Minirun stops using this folder. Its files stay where they are."
    static let alreadyAdded = "That folder is already added."
    static let cannotUse = "Minirun can't use that folder."
    static let pickerPrompt = "Add"
    static let pickerMessage = "Choose a folder for models."
    static let showInFinder = "Show in Finder"
    static let availableLabel = "Available"
    static let statusLabel = "Status"
    static let speedTest = "Speed"
    static let testSpeed = "Test Speed"
    static let testAgain = "Test Again"
    static let testing = "Testing…"
    static let stop = "Stop"
    static let speedTestFailed = "The speed test couldn't start."
    static let readSpeed = "Read speed"
    static let randomReadSpeed = "Random read speed"
    static let connectionLabel = "Connection"
    static let tested = "Tested"
    static let incompleteData = "This drive returned incomplete data. Check the cable, then test again."

    static func removeTitle(_ name: String) -> String { "Remove \(name)?" }

    static func available(_ size: String) -> String { "\(size) available" }

    /// The connection a measured rate puts the drive on. Nil when the rate
    /// sits between two known connections.
    static func connection(_ link: LinkClass) -> String? {
        switch link {
        case .internalNVMe: return "Internal"
        case .usb4OrThunderbolt: return "USB4 or Thunderbolt"
        case .usb3Gen2: return "USB 3.2 Gen 2"
        case .belowUSB3Gen2: return "Slower than USB 3.2 Gen 2"
        case .ambiguous: return nil
        }
    }

    /// "A USB4 or Thunderbolt port would be about 3 times faster." The only
    /// faster connection the classification names is USB4 or Thunderbolt.
    static func fasterPort(multiple: Double) -> String {
        let port = connection(.usb4OrThunderbolt) ?? "faster"
        let times =
            multiple < 2
            ? String(format: "%.1f", multiple)
            : String(Int(multiple.rounded()))
        return "A \(port) port would be about \(times) times faster."
    }

    /// "3 days ago", "2 hours ago".
    static func ago(_ date: Date, now: Date = Date()) -> String {
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .full
        formatter.dateTimeStyle = .named
        return formatter.localizedString(for: date, relativeTo: now)
    }

    /// What Add Folder… says after it ran (`InstalledModels.AddOutcome`'s
    /// notice): nothing for a folder that was added (the row appears) or a
    /// picker that was cancelled.
    static func addNotice(
        outcome: InstalledModels.AddOutcome?, locationError: String?
    ) -> UserNotice? {
        if let outcome {
            if let notice = outcome.notice { return notice }
            if case .added = outcome { return nil }
        }
        return locationError.map { UserNotice(cannotUse, details: $0) }
    }
}

extension UserNotice.Kind {
    /// The notice view's kind for a model-layer notice.
    var mrKind: MRNotice.Kind {
        switch self {
        case .attention: return .attention
        case .failure: return .failure
        case .plain: return .plain
        }
    }
}

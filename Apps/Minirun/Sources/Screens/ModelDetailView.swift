import MinirunKit
import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif

/// One model: get it, use it, remove it.
///
/// The mark, the name once, the publisher and the size; under them what the
/// model's state needs said and exactly one button; then a short Details
/// group and Technical Details. Everything else the state allows is in the
/// More menu.
struct ModelDetailView: View {
    let modelID: ModelID

    @Environment(AppModel.self) private var model
    @State private var showingDestination = false
    @State private var showingFiles = false
    @State private var pendingCheck: DiscoveredArtifact?
    @State private var pendingRemoval: DownloadRemovalTarget?
    @State private var showsTitle = false

    private var name: String { model.entry(modelID)?.descriptor.displayName ?? modelID.rawValue }

    var body: some View {
        ModelDetailPage(
            modelID: modelID, showingDestination: $showingDestination,
            showingFiles: $showingFiles, pendingCheck: $pendingCheck,
            pendingRemoval: $pendingRemoval
        )
        .onScrollGeometryChange(for: Bool.self) { geometry in
            geometry.contentOffset.y + geometry.contentInsets.top > ModelDetailPage.titleThreshold
        } action: { _, scrolledPastName in
            showsTitle = scrolledPastName
        }
        // The name is in the header; the bar takes it once the header has
        // scrolled away.
        .navigationTitle(showsTitle ? name : "")
        #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
        #endif
        .toolbar {
            if ModelDetailPage.hasMoreMenu(modelID: modelID, in: model) {
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        ModelPageMenuItems(
                            modelID: modelID, showingFiles: $showingFiles,
                            pendingCheck: $pendingCheck, pendingRemoval: $pendingRemoval)
                    } label: {
                        Label("More", systemImage: "ellipsis")
                    }
                    .accessibilityIdentifier("model-page-more")
                }
            }
        }
        .sheet(isPresented: $showingDestination) {
            DestinationPicker(
                modelID: modelID,
                preferredStartingDirectory: startingDirectory,
                onStarted: { showingDestination = false })
        }
        .navigationDestination(isPresented: $showingFiles) {
            DownloadFilesView(modelID: modelID)
        }
        .removeDownloadConfirmation($pendingRemoval, modelName: name)
        .checkFilesConfirmation($pendingCheck, modelName: name)
        // The update check of the copy a chat reads, asked from the page
        // itself, which is always drawn, and asked again when anything its
        // answer depends on changes (`updateCheckKey`).
        .task(id: model.installed.preferredArtifact(for: modelID).map(model.updateCheckKey(of:))) {
            if let copy = model.installed.preferredArtifact(for: modelID) {
                await model.checkForUpdate(of: copy)
            }
        }
    }

    /// Where the destination sheet opens: the download's folder, or the
    /// folder that holds an incomplete copy.
    private var startingDirectory: URL? {
        if let path = model.download(modelID)?.destinationPath {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return model.installed.installations(of: modelID).first.map {
            URL(fileURLWithPath: $0.locationPath, isDirectory: true)
        }
    }
}

/// Everything under the bar, without the toolbar and the dialogs, so a render
/// test can draw it.
struct ModelDetailPage: View {
    let modelID: ModelID
    @Binding var showingDestination: Bool
    @Binding var showingFiles: Bool
    @Binding var pendingCheck: DiscoveredArtifact?
    @Binding var pendingRemoval: DownloadRemovalTarget?

    @Environment(AppModel.self) private var model
    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var width: CGFloat = 0

    /// How far the page scrolls before the bar shows the name: about where
    /// the name in the header leaves the screen.
    static let titleThreshold: CGFloat = 100

    var body: some View {
        if let entry = model.entry(modelID) {
            page(entry)
        } else {
            ContentUnavailableView("Model not found", systemImage: "questionmark.square.dashed")
                .accessibilityIdentifier("model-page")
        }
    }

    private func page(_ entry: CatalogEntry) -> some View {
        let state = ModelPagePresentation.state(of: modelID, in: model)
        return Form {
            Section {
                details(entry)
            } header: {
                header(entry, state: state)
                    .textCase(nil)
            }
            Section {
                NavigationLink {
                    ModelTechnicalDetailsView(modelID: modelID)
                } label: {
                    Text("Technical Details")
                }
                .accessibilityIdentifier("model-page-technical")
            }
        }
        .mrGroupedForm()
        #if os(macOS)
            .contentMargins(
                .horizontal, max(0, (width - MRLayout.pageMaxWidth) / 2), for: .scrollContent)
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        #endif
        .animation(MRMotion.animation(.layout, reduceMotion: reduceMotion), value: state)
        .accessibilityIdentifier("model-page")
    }

    // MARK: - Header

    private func header(_ entry: CatalogEntry, state: ModelPageState) -> some View {
        VStack(spacing: MRSpace.s4) {
            VStack(spacing: MRSpace.s2) {
                ModelPublisherMark(
                    identity: identity(entry), fallbackSystemName: "cube",
                    fallbackColor: .secondary, size: MRLayout.pageMarkSize)
                Text(entry.descriptor.displayName)
                    .font(MRTextStyle.title.font)
                    .foregroundStyle(.primary)
                    .multilineTextAlignment(.center)
                    .accessibilityAddTraits(.isHeader)
                Text(
                    ModelPagePresentation.subtitle(
                        publisher: identity(entry).publisherName, size: size(entry),
                        architecture: entry.descriptor.architecture)
                )
                .font(MRTextStyle.secondary.font)
                .foregroundStyle(.secondary)
                .monospacedDigit()
            }
            .frame(maxWidth: .infinity)
            // A section header draws its text in the secondary colour; the name
            // and the figures are the page's primary text.
            .foregroundStyle(Color.primary)
            ModelPageStateBlock(
                modelID: modelID, state: state, pendingCheck: $pendingCheck
            )
            .foregroundStyle(Color.primary)
            // The button keeps the system's label colour: in light, primary
            // text on the accent fill was black on blue.
            ModelPagePrimaryButton(
                modelID: modelID, state: state, showingDestination: $showingDestination,
                pendingCheck: $pendingCheck)
        }
        .padding(.top, MRSpace.s2)
        .padding(.bottom, MRSpace.s3)
        .frame(maxWidth: .infinity)
    }

    private func identity(_ entry: CatalogEntry) -> ModelPublisherIdentity {
        .resolve(
            modelID: entry.id, displayName: entry.descriptor.displayName,
            repositoryID: entry.descriptor.source.repo?.repoID)
    }

    /// What the copy measured, or the published size.
    private func size(_ entry: CatalogEntry) -> UInt64 {
        described?.bytesOnDisk ?? entry.descriptor.totalBytes
    }

    // MARK: - Details

    @ViewBuilder private func details(_ entry: CatalogEntry) -> some View {
        if model.hasVerifiedRuntime(for: modelID), model.capabilities(for: modelID) != nil,
            let plan = model.defaultBudgetPlan(for: modelID)
        {
            NavigationLink {
                DefaultBudgetPage(plan: plan, entry: entry)
            } label: {
                MRValueRow(
                    "Memory for new chats", value: MRFormat.size(plan.budgetBytes),
                    spokenValue: MRFormat.spokenSize(plan.budgetBytes))
            }
            .accessibilityIdentifier("model-page-memory")
        }
        location
        if let license = ModelLicensePresentation.shortName(entry.descriptor.licenseName) {
            MRValueRow("License", value: license)
        }
        // The copy's own repository, where there is a copy: one of an earlier
        // release came from another repository than the one offered now.
        if let repo = described.flatMap({ model.installed.repository(of: $0) })
            ?? entry.descriptor.source.repo
        {
            Button {
                openURL(ModelSourceLink.url(for: repo))
            } label: {
                LabeledContent("Source") {
                    HStack(spacing: MRSpace.s1) {
                        Text("Hugging Face")
                        Image(systemName: "arrow.up.right")
                            .imageScale(.small)
                            .accessibilityHidden(true)
                    }
                    .foregroundStyle(.secondary)
                }
                .foregroundStyle(.primary)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("model-page-source")
        }
        if let checkedAt = described?.verifiedAt {
            MRValueRow("Last checked", value: MRFormat.relativeDate(checkedAt))
        }
    }

    @ViewBuilder private var location: some View {
        let installations = model.installed.installations(of: modelID)
        if installations.count > 1 {
            NavigationLink {
                ModelLocationsView(modelID: modelID)
            } label: {
                MRValueRow("Locations", value: MRFormat.grouped(installations.count))
            }
        } else if let copy = installations.first {
            MRValueRow("Location", value: placeName(copy))
        } else if model.downloadPhase(of: modelID) != nil,
            let drive = model.downloadDriveName(for: modelID)
        {
            MRValueRow("Location", value: drive)
        }
    }

    private var described: DiscoveredArtifact? { model.installed.describedCopy(of: modelID) }

    private func placeName(_ copy: DiscoveredArtifact) -> String {
        model.installed.report.locations.first { $0.rootPath == copy.locationPath }?.displayName
            ?? URL(fileURLWithPath: copy.locationPath).lastPathComponent
    }

    // MARK: - The More menu

    static func hasMoreMenu(modelID: ModelID, in model: AppModel) -> Bool {
        let items = ModelPagePresentation.menuItems(
            for: ModelPagePresentation.state(of: modelID, in: model),
            offersShowFiles: DownloadWords.offersShowFiles(model.downloadPhase(of: modelID)),
            canRemove: model.downloadRemovalTarget(for: modelID) != nil)
        return !ModelPageMenuItems.shown(items).isEmpty
    }
}

// MARK: - The block under the header

/// What the state needs said, between the header and the button: the
/// download, the update or the check in progress, or one notice.
struct ModelPageStateBlock: View {
    let modelID: ModelID
    let state: ModelPageState
    @Binding var pendingCheck: DiscoveredArtifact?

    @Environment(AppModel.self) private var model

    var body: some View {
        VStack(alignment: .leading, spacing: MRSpace.s3) {
            progress
            if let notice {
                MRNotice(notice, isActionEnabled: isEnabled(notice.action)) { action in
                    switch action {
                    case .downloadAgain:
                        guard let copy = model.installed.copyToCheck(for: modelID) else { return }
                        Task { await model.downloadAgain(copy) }
                    case .checkFiles: pendingCheck = model.installed.copyToCheck(for: modelID)
                    case .tryAgain:
                        guard case .updateCheckFailed = state,
                            let copy = model.installed.preferredArtifact(for: modelID)
                        else { return }
                        Task { await model.checkForUpdate(of: copy) }
                    default: break
                    }
                }
                .accessibilityIdentifier("model-page-notice")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .foregroundStyle(.primary)
    }

    @ViewBuilder private var progress: some View {
        switch state {
        case .downloading:
            ModelDownloadBlock(modelID: modelID)
        case .notDownloaded where showsDownloadServiceBlock:
            // The download service's own notice: it cannot open, or a saved
            // download could not be restored.
            ModelDownloadBlock(modelID: modelID)
        case .notSupported where model.downloadRecoveryIssues.contains { $0.model == modelID }:
            // A saved download of a model this version cannot chat with
            // keeps what it needs to be dealt with.
            ModelDownloadBlock(modelID: modelID)
        case .removing:
            Text("Removing…")
                .mrTextStyle(.secondary)
        case .updating(let bytes, let total):
            updateProgress(bytes: bytes, total: total, caption: "Updating")
        case .updatePaused(let bytes, let total):
            updateProgress(bytes: bytes, total: total, caption: "Paused")
        case .checking, .checkingUpdate:
            let progress = model.installed.verificationProgress
            VStack(alignment: .leading, spacing: MRSpace.s2) {
                MRLinearProgress("Checking files", fraction: progress?.fraction ?? 0)
                Text(
                    DownloadWords.caption(
                        .checking(
                            checked: progress?.filesChecked, total: progress?.filesToCheck,
                            fraction: progress?.fraction)) ?? "Checking files…"
                )
                .mrTextStyle(.secondary)
                .monospacedDigit()
            }
            .accessibilityIdentifier("model-page-check-progress")
        default:
            EmptyView()
        }
    }

    /// The update's figure, bar and one word: "Updating" while it fetches,
    /// "Paused" while it waits to continue.
    private func updateProgress(bytes: UInt64, total: UInt64, caption: String) -> some View {
        let figure = DownloadWords.runningFigure(bytes, of: total)
        return VStack(alignment: .leading, spacing: MRSpace.s2) {
            MRDisplayFigure(
                label: "Updated", value: figure.value, numericValue: Double(bytes),
                detail: figure.detail, spokenValue: figure.spoken)
            MRLinearProgress(
                "Update", fraction: total > 0 ? min(1, Double(bytes) / Double(total)) : 0)
            Text(caption)
                .mrTextStyle(.secondary)
        }
        .accessibilityIdentifier("model-page-update-progress")
    }

    private var showsDownloadServiceBlock: Bool {
        model.downloadSetupError != nil
            || model.downloadRecoveryIssues.contains { $0.model == modelID }
    }

    private func isEnabled(_ action: UserNotice.Action?) -> Bool {
        action != .downloadAgain
            || (model.copyDownloadingAgain == nil && model.downloadStartRefusal(for: modelID) == nil)
    }

    /// The state's notice, then what the last check or removal of the copy
    /// left to say.
    private var notice: UserNotice? {
        let name = model.displayName(of: modelID)
        if let notice = ModelPagePresentation.notice(for: state, model: name) { return notice }
        let copies = model.installed.installations(of: modelID)
        if let removal = copies.lazy.compactMap(model.localCopyRemovalNotice).first {
            return removal
        }
        guard let copy = model.installed.copyToCheck(for: modelID),
            let check = model.installed.verificationNotices[copy.rootPath]
        else { return nil }
        return ModelPagePresentation.checkNotice(check, for: state)
    }
}

// MARK: - The button

/// The one button the state allows.
struct ModelPagePrimaryButton: View {
    let modelID: ModelID
    let state: ModelPageState
    @Binding var showingDestination: Bool
    @Binding var pendingCheck: DiscoveredArtifact?

    @Environment(AppModel.self) private var model

    var body: some View {
        if let action = ModelPagePresentation.primary(for: state) {
            VStack(spacing: MRSpace.s3) {
                button(action)
                if let secondary = ModelPagePresentation.secondary(for: state) {
                    // The copy chats as it is; the update waits under New Chat.
                    MRActionButton(secondary.title, prominence: .secondary) { update() }
                        .disabled(copy == nil || model.installed.verificationInFlight != nil)
                        .accessibilityIdentifier("model-page-update")
                }
            }
            .animation(MRMotion.quick, value: action)
        }
    }

    private func update() {
        guard let copy else { return }
        Task { await model.update(installedModel: copy) }
    }

    @ViewBuilder private func button(_ action: ModelPagePrimaryAction) -> some View {
        switch action {
        case .download(let prominent):
            DownloadPrimaryButton(
                modelID: modelID, chooseDestination: { showingDestination = true },
                prominence: prominent ? .primary : .secondary)
        case .downloadControl:
            DownloadPrimaryButton(modelID: modelID, chooseDestination: { showingDestination = true })
        case .newChat(let isEnabled):
            MRActionButton(action.title) { _ = model.newConversation(modelID: modelID) }
                .disabled(!isEnabled || !model.modelAvailability(for: modelID).isAvailable)
                .accessibilityIdentifier("model-page-new-chat")
        case .update, .tryUpdate, .continueUpdate, .finishUpdate:
            MRActionButton(action.title) { update() }
                .disabled(copy == nil || model.installed.verificationInFlight != nil)
                .accessibilityIdentifier("model-page-update")
        case .pauseUpdate:
            MRActionButton(action.title) {
                guard let copy else { return }
                Task { await model.pauseUpdate(of: copy) }
            }
            .accessibilityIdentifier("model-page-update")
        case .stopChecking:
            MRActionButton(action.title) { model.installed.cancelVerification() }
                .accessibilityIdentifier("model-page-stop-checking")
        case .checkFiles:
            MRActionButton(action.title) { pendingCheck = copy }
                .disabled(copy == nil || model.installed.verificationInFlight != nil)
                .accessibilityIdentifier("model-page-check-files")
        case .downloadMissing:
            MRActionButton(action.title) { showingDestination = true }
                .disabled(model.downloadStartRefusal(for: modelID) != nil)
                .accessibilityIdentifier("model-page-download")
        }
    }

    private var copy: DiscoveredArtifact? { model.installed.preferredArtifact(for: modelID) }
}

// MARK: - The More menu

/// The More menu's items for the page's state.
struct ModelPageMenuItems: View {
    let modelID: ModelID
    @Binding var showingFiles: Bool
    @Binding var pendingCheck: DiscoveredArtifact?
    @Binding var pendingRemoval: DownloadRemovalTarget?

    @Environment(AppModel.self) private var model

    /// The items this platform draws.
    static func shown(_ items: [ModelPageMenuItem]) -> [ModelPageMenuItem] {
        #if os(macOS)
            items
        #else
            items.filter { $0 != .showInFinder }
        #endif
    }

    var body: some View {
        let state = ModelPagePresentation.state(of: modelID, in: model)
        if case .downloading = state {
            DownloadMenuItems(
                modelID: modelID, showFiles: { showingFiles = true },
                pendingRemoval: $pendingRemoval)
        } else {
            items(for: state)
        }
    }

    private func items(for state: ModelPageState) -> some View {
        let items = Self.shown(
            ModelPagePresentation.menuItems(
                for: state, offersShowFiles: false,
                canRemove: model.downloadRemovalTarget(for: modelID) != nil))
        return ForEach(items, id: \.self) { item in
            switch item {
            case .newChat:
                Button(item.title, systemImage: "square.and.pencil") {
                    _ = model.newConversation(modelID: modelID)
                }
                .disabled(!model.modelAvailability(for: modelID).isAvailable)
            case .checkFiles:
                Button(item.title, systemImage: "checkmark.shield") {
                    pendingCheck = model.installed.copyToCheck(for: modelID)
                }
                .disabled(model.installed.verificationInFlight != nil)
            case .showFiles:
                Button(item.title, systemImage: "doc.text.magnifyingglass") { showingFiles = true }
            case .showInFinder:
                #if os(macOS)
                    Button(item.title, systemImage: "folder") {
                        if let copy = model.installed.preferredArtifact(for: modelID) {
                            NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: copy.rootPath)
                        }
                    }
                #else
                    EmptyView()
                #endif
            case .removeDownload:
                if let target = model.downloadRemovalTarget(for: modelID) {
                    Button(item.title, systemImage: "trash", role: .destructive) {
                        pendingRemoval = target
                    }
                    .disabled(!model.canRemoveDownload(target) || model.isRemovingDownload(of: modelID))
                }
            }
        }
    }
}

// MARK: - Locations

/// Every copy of a model on this device: the drive, the release when the
/// copies hold more than one, and one word when the copy needs something.
struct ModelLocationsView: View {
    let modelID: ModelID

    @Environment(AppModel.self) private var model

    var body: some View {
        let places = ModelCatalogPresentation.places(model.installed.report)
        let copies = model.installed.installations(of: modelID)
        Form {
            ForEach(copies) { copy in
                let place = places[copy.locationPath]
                let state: ModelCopyState =
                    place?.isMounted == true
                    ? ModelCopyState.state(of: copy) : .driveAway(drive: place?.name ?? "")
                MRValueRow(
                    place?.name ?? URL(fileURLWithPath: copy.locationPath).lastPathComponent,
                    detail: Self.release(of: copy, among: copies),
                    value: state.word ?? MRFormat.size(copy.bytesOnDisk))
            }
        }
        .mrGroupedForm()
        .navigationTitle("Locations")
    }

    /// The name of the release `copy` holds, where the copies hold more than
    /// one and the drive alone would not tell them apart.
    static func release(of copy: DiscoveredArtifact, among copies: [DiscoveredArtifact]) -> String? {
        copies.contains { $0.displayName != copy.displayName } ? copy.displayName : nil
    }
}

// MARK: - Technical Details

/// The facts a person rarely needs: files, format, layers, architecture, the
/// model's page on Hugging Face and its version.
struct ModelTechnicalDetailsView: View {
    let modelID: ModelID

    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            if let entry = model.entry(modelID) {
                rows(entry)
            }
        }
        .mrGroupedForm()
        .navigationTitle("Technical Details")
        #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
        #endif
        .accessibilityIdentifier("model-technical-details")
    }

    @ViewBuilder private func rows(_ entry: CatalogEntry) -> some View {
        let descriptor = entry.descriptor
        // The copy the page describes, so Source and these rows name one copy.
        let copy = model.installed.describedCopy(of: modelID)
        let files = copy?.fileCount ?? descriptor.totalFileCount
        if files > 0 {
            MRValueRow("Files", value: MRFormat.grouped(files))
                .contextMenu {
                    // The last check's own words, among them which files were
                    // recorded without a document ID: a diagnostic, never printed.
                    if let details = copy.flatMap({ model.installed.lastCheckDetails(of: $0) }) {
                        Button("Copy Details", systemImage: "doc.on.doc") { MRPasteboard.copy(details) }
                    }
                }
                .accessibilityIdentifier("model-technical-files")
        }
        if let format = ArtifactPrecisionPresentation.sentence(for: descriptor.layout) {
            MRValueRow("Format", value: format)
        }
        if let layers = entry.index.layers {
            MRValueRow("Layers", value: MRFormat.grouped(layers))
        }
        if let architecture = ModelPagePresentation.architecture(descriptor.architecture) {
            MRValueRow("Architecture", value: architecture)
        }
        switch descriptor.source {
        case .huggingFaceRepo(let listed):
            // The copy's own repository, as Source on the page.
            let repo = copy.flatMap { model.installed.repository(of: $0) } ?? listed
            copyableRow("Hugging Face", value: repo.repoID, copied: repo.repoID)
            // The commit the copy is checked at, where there is a checked
            // copy: a copy of an earlier version holds, and runs, that one.
            let version = copy.flatMap { model.installed.verifiedRevision(of: $0) } ?? repo.revision
            copyableRow(
                "Version", value: ModelPagePresentation.shortVersion(version), copied: version)
        case .locallyBuilt(let tool):
            MRValueRow("Created with", value: tool)
        }
    }

    private func copyableRow(_ label: String, value: String, copied: String) -> some View {
        LabeledContent(label) {
            Text(value)
                // copy-scan: allow monospace
                .font(MRTextStyle.secondary.font.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .textSelection(.enabled)
        }
        .contextMenu {
            Button("Copy", systemImage: "doc.on.doc") { MRPasteboard.copy(copied) }
        }
    }
}

// MARK: - Check Files

extension View {
    /// The system confirmation before a full check of a copy's files: "Check
    /// {copy}'s files?", "This reads {size}.", and Check Files. The copy's own
    /// name says which release is read.
    func checkFilesConfirmation(
        _ pending: Binding<DiscoveredArtifact?>, modelName: String
    ) -> some View {
        modifier(CheckFilesConfirmationModifier(pending: pending, modelName: modelName))
    }
}

private struct CheckFilesConfirmationModifier: ViewModifier {
    @Binding var pending: DiscoveredArtifact?
    let modelName: String

    @Environment(AppModel.self) private var model

    private var isPresented: Binding<Bool> {
        Binding(get: { pending != nil }, set: { if !$0 { pending = nil } })
    }

    private var title: String {
        FullVerificationConfirmation.title(model: pending?.displayName ?? modelName)
    }

    func body(content: Content) -> some View {
        #if os(macOS)
            content.confirmationDialog(
                title, isPresented: isPresented,
                titleVisibility: .visible
            ) {
                actions
            } message: {
                message
            }
        #else
            content.alert(title, isPresented: isPresented) {
                actions
            } message: {
                message
            }
        #endif
    }

    @ViewBuilder private var actions: some View {
        Button(FullVerificationConfirmation.actionTitle) {
            guard let copy = pending else { return }
            pending = nil
            Task { await model.installed.verify(copy, .full) }
        }
        Button("Cancel", role: .cancel) { pending = nil }
    }

    @ViewBuilder private var message: some View {
        if let pending { Text(FullVerificationConfirmation.message(for: pending)) }
    }
}

// MARK: - Presentation

/// The model page's state, resolved once from the download, the update, the
/// check in progress and the scan, in that order.
enum ModelPageState: Equatable {
    case notDownloaded(notice: UserNotice?)
    /// Not on the device, and this version of Minirun cannot chat with it:
    /// the notice says so, and there is nothing to download.
    case notSupported(UserNotice)
    case downloading(DownloadPhase)
    case removing
    /// A later version is out and the copy cannot chat until it has it.
    case updateAvailable(bytes: UInt64)
    /// A later version is out and the copy chats as it is: New Chat, with
    /// the update offered under it.
    case readyUpdateAvailable(bytes: UInt64)
    case updating(bytes: UInt64, total: UInt64)
    /// The update's transfer waits to continue, `bytes` of `total` fetched.
    case updatePaused(bytes: UInt64, total: UInt64)
    /// The copy holds neither version whole: an update stopped part way.
    case updateUnfinished(bytes: UInt64)
    case checkingUpdate
    case updateFailed(details: String, reason: TransferFailureReason? = nil)
    /// Hugging Face did not answer the look for an update of a checked copy.
    /// `canChat` is whether the copy chats as it is.
    case updateCheckFailed(canChat: Bool)
    case checking
    case needsCheck
    case ready
    /// On the device and checked, but this device or this version cannot
    /// chat with it.
    case readyCannotChat(UserNotice)
    case driveAway(drive: String)
    case incomplete
    case unsupported
}

/// The page's one button.
enum ModelPagePrimaryAction: Equatable {
    /// Download, in the secondary style when the model cannot run here or
    /// cannot be downloaded yet.
    case download(prominent: Bool)
    /// The download's own button: Cancel, Pause, Resume, Stop Checking,
    /// Download Again, Try Again or Choose Folder….
    case downloadControl
    case update(bytes: UInt64)
    case pauseUpdate
    case continueUpdate
    case finishUpdate
    case tryUpdate
    case stopChecking
    case checkFiles
    case newChat(isEnabled: Bool)
    case downloadMissing

    var title: String {
        switch self {
        case .download: return "Download"
        case .downloadControl: return "Download"
        case .update(let bytes): return "Update, \(MRFormat.size(bytes))"
        case .pauseUpdate: return "Pause"
        case .continueUpdate: return "Continue Update"
        case .finishUpdate: return "Finish Update"
        case .tryUpdate: return "Try Again"
        case .stopChecking: return "Stop Checking"
        case .checkFiles: return FullVerificationConfirmation.actionTitle
        case .newChat: return "New Chat"
        case .downloadMissing: return "Download Missing Files"
        }
    }
}

/// An item of the page's More menu.
enum ModelPageMenuItem: Hashable {
    case newChat
    case checkFiles
    case showFiles
    case showInFinder
    case removeDownload

    var title: String {
        switch self {
        case .newChat: return "New Chat"
        case .checkFiles: return FullVerificationConfirmation.actionTitle
        case .showFiles: return "Show Files"
        case .showInFinder: return "Show in Finder"
        case .removeDownload: return RemoveDownloadConfirmation.menuTitle
        }
    }
}

enum ModelPagePresentation {
    /// What resolves the page's state, gathered so the rule can be tested
    /// without an app model.
    struct Facts: Equatable {
        var isUnsupported = false
        var phase: DownloadPhase?
        var isRemovingCopy = false
        /// The update of the copy a chat would read, when one was looked for.
        var update: ModelUpdateState?
        /// Whether an update of that copy was started by the person, so a
        /// failed look for one is not shown as a failed update.
        var updateStarted = false
        var isCheckingCopy = false
        var copy: ModelCopyState?
        /// The download finished and the scan has not found its folder yet.
        var downloadFinished = false
        /// Why this device or version cannot chat with the model, when it
        /// cannot.
        var cannotChat: UserNotice?
        /// Whether that reason is this version of Minirun, which has no
        /// engine for the model, rather than this device's memory. Only then
        /// is the model not offered for download.
        var versionCannotChat = false
        /// Why the model cannot be downloaded, when it cannot.
        var cannotDownload: UserNotice?
    }

    static func state(_ facts: Facts) -> ModelPageState {
        if facts.isUnsupported { return .unsupported }
        if facts.isRemovingCopy { return .removing }
        if let phase = facts.phase {
            return phase == .removing ? .removing : .downloading(phase)
        }
        if let update = updateState(facts) { return update }
        if facts.isCheckingCopy { return .checking }
        switch facts.copy {
        case .driveAway(let drive)?: return .driveAway(drive: drive)
        case .incomplete?: return .incomplete
        case .needsCheck?: return .needsCheck
        case .ready?:
            if let notice = facts.cannotChat { return .readyCannotChat(notice) }
            return .ready
        case nil:
            if facts.downloadFinished { return .ready }
            if facts.versionCannotChat, let notice = facts.cannotChat {
                return .notSupported(notice)
            }
            return .notDownloaded(notice: facts.cannotDownload ?? facts.cannotChat)
        }
    }

    /// The state the copy's update puts the page in, or nil when the update
    /// has nothing to say. An update in progress, paused, unfinished or
    /// failed speaks for any copy that is plugged in; an offer only for a
    /// whole copy.
    private static func updateState(_ facts: Facts) -> ModelPageState? {
        guard let copy = facts.copy else { return nil }
        if case .driveAway = copy { return nil }
        switch facts.update {
        case .updating(let bytes, let total)?: return .updating(bytes: bytes, total: total)
        case .paused(let bytes, let total)?: return .updatePaused(bytes: bytes, total: total)
        case .verifying?: return .checkingUpdate
        case .unfinished(let bytes, _)?: return .updateUnfinished(bytes: bytes)
        case .failed(let details, let reason)? where facts.updateStarted:
            return .updateFailed(details: details, reason: reason)
        case .checkFailed? where copy == .ready:
            return .updateCheckFailed(canChat: facts.cannotChat == nil)
        case .available(let bytes, _)? where copy == .ready && facts.cannotChat == nil:
            return .readyUpdateAvailable(bytes: bytes)
        case .available(let bytes, _)? where copy == .ready || copy == .needsCheck:
            return .updateAvailable(bytes: bytes)
        default:
            return nil
        }
    }

    /// The facts of one model, read from the app model.
    @MainActor
    static func facts(of id: ModelID, in model: AppModel) -> Facts {
        guard let entry = model.entry(id) else { return Facts() }
        let installations = model.installed.installations(of: id)
        let places = ModelCatalogPresentation.places(model.installed.report)
        let preferred = model.installed.preferredArtifact(for: id)
        let name = entry.descriptor.displayName
        let fitness = model.effectiveProductFitness(for: entry)
        var cannotChat: UserNotice?
        switch fitness.verdict {
        case .noRunner, .refused: cannotChat = UserNotice(fitness.reason)
        case .runnable, .runnableWithCaveats:
            if model.modelAvailability(for: id) == .runtimeFilesUnavailable {
                cannotChat = UserNotice(outOfDate(model: name))
            }
        }
        var cannotDownload: UserNotice?
        if let repo = entry.descriptor.source.repo, !repo.isPinnedCommit {
            cannotDownload = .cannotDownloadYet
        }
        return Facts(
            isUnsupported: entry.descriptor.layout == .unrecognized,
            phase: model.downloadPhase(of: id),
            isRemovingCopy: installations.contains { model.localCopyRemovalInFlight?.rootPath == $0.rootPath },
            update: preferred.flatMap { model.updateState(of: $0) },
            updateStarted: preferred.map { model.installed.updatesStarted.contains($0.rootPath) } ?? false,
            isCheckingCopy: installations.contains { model.installed.verificationInFlight == $0.rootPath },
            copy: ModelCopyState.resolve(model.installed.describedCopy(of: id), places: places),
            downloadFinished: model.state(of: id).isReady,
            cannotChat: cannotChat,
            versionCannotChat: fitness.verdict == .noRunner,
            cannotDownload: cannotDownload)
    }

    @MainActor
    static func state(of id: ModelID, in model: AppModel) -> ModelPageState {
        state(facts(of: id, in: model))
    }

    /// The notice under the header, when the state has one.
    static func notice(for state: ModelPageState, model: String) -> UserNotice? {
        switch state {
        case .notDownloaded(let notice): return notice
        case .notSupported(let notice), .readyCannotChat(let notice): return notice
        case .needsCheck: return UserNotice("Check this model's files before the first chat.")
        case .driveAway(let drive): return UserNotice("Connect \(drive) to use this model.")
        case .incomplete: return UserNotice("Some files are missing.")
        case .updateFailed(let details, let reason):
            return UserNotice(
                TransferFailureReason.sentence("Update", reason: reason), kind: .failure,
                details: details)
        case .updateUnfinished: return UserNotice(unfinishedUpdate)
        case .updateCheckFailed: return UserNotice(checkFailedSentence, action: .tryAgain)
        case .unsupported: return .cannotUse(model: model)
        case .downloading, .removing, .updateAvailable, .readyUpdateAvailable, .updating,
            .updatePaused, .checkingUpdate, .checking, .ready:
            return nil
        }
    }

    static let unfinishedUpdate = "This model's update didn't finish."

    static let checkFailedSentence = "Couldn't reach Hugging Face to check for an update."

    /// The notice of a copy this version cannot chat with until it is
    /// downloaded again.
    static func outOfDate(model: String) -> String { "This download of \(model) is out of date." }

    /// What a copy's last check left to say, without an action the page's button
    /// already is. Download Again stays: Check Files would only find the same
    /// damaged files.
    static func checkNotice(_ notice: UserNotice, for state: ModelPageState) -> UserNotice {
        var notice = notice
        if primary(for: state) == .checkFiles, notice.action != .downloadAgain {
            notice.action = nil
        }
        return notice
    }

    /// The one button, or nil when the state has none.
    static func primary(for state: ModelPageState) -> ModelPagePrimaryAction? {
        switch state {
        case .notDownloaded(let notice): return .download(prominent: notice == nil)
        case .downloading(let phase):
            return DownloadWords.action(phase) == nil ? nil : .downloadControl
        case .removing, .notSupported, .readyCannotChat, .unsupported: return nil
        case .updateAvailable(let bytes): return .update(bytes: bytes)
        case .readyUpdateAvailable: return .newChat(isEnabled: true)
        case .updating: return .pauseUpdate
        case .updatePaused: return .continueUpdate
        case .updateUnfinished: return .finishUpdate
        case .checkingUpdate, .checking: return .stopChecking
        case .updateFailed: return .tryUpdate
        // The notice's Try Again asks again.
        case .updateCheckFailed(let canChat): return canChat ? .newChat(isEnabled: true) : nil
        case .needsCheck: return .checkFiles
        case .ready: return .newChat(isEnabled: true)
        case .driveAway: return .newChat(isEnabled: false)
        case .incomplete: return .downloadMissing
        }
    }

    /// The button under the primary one, in the secondary style: the update
    /// of a copy that chats as it is. Nil for every other state.
    static func secondary(for state: ModelPageState) -> ModelPagePrimaryAction? {
        guard case .readyUpdateAvailable(let bytes) = state else { return nil }
        return .update(bytes: bytes)
    }

    /// The More menu's items, in order. `offersShowFiles` and `canRemove`
    /// say whether the download has files to show and whether there is
    /// something to remove.
    static func menuItems(
        for state: ModelPageState, offersShowFiles: Bool, canRemove: Bool
    ) -> [ModelPageMenuItem] {
        var items: [ModelPageMenuItem]
        switch state {
        case .downloading:
            items = offersShowFiles ? [.showFiles, .removeDownload] : [.removeDownload]
        case .ready, .readyCannotChat, .readyUpdateAvailable, .updateAvailable,
            .updateCheckFailed:
            items = [.checkFiles, .showInFinder, .removeDownload]
        case .needsCheck, .updateUnfinished:
            items = [.showInFinder, .removeDownload]
        case .updateFailed:
            items = [.newChat, .checkFiles, .showInFinder, .removeDownload]
        case .incomplete, .unsupported:
            items = [.removeDownload]
        case .notDownloaded, .notSupported, .removing, .updating, .updatePaused, .checkingUpdate,
            .checking, .driveAway:
            items = []
        }
        if !canRemove { items.removeAll { $0 == .removeDownload } }
        return items
    }

    /// The line under the name: "Qwen, 34.4 GB". A model that is not for
    /// chat says what it makes.
    static func subtitle(
        publisher: String?, size: UInt64, architecture: ModelArchitecture
    ) -> String {
        var parts = [publisher, MRFormat.size(size)].compactMap { $0 }
        if case .minimaxH3Video = architecture { parts.append("text to video") }
        return parts.joined(separator: ", ")
    }

    static func architecture(_ architecture: ModelArchitecture) -> String? {
        switch architecture {
        case .kimiK3MoE, .deepseekV4FlashMoE, .deepseekV41FlashMoE, .qwen4MoE, .qwen3MoE:
            return "Mixture of experts"
        case .minimaxH3Video:
            return "Diffusion transformer"
        case .unrecognized:
            return nil
        }
    }

    /// A commit hash cut to the twelve characters people compare.
    static func shortVersion(_ revision: String) -> String {
        String(revision.prefix(12))
    }
}

/// A licence as the Details row shows it: the identifier, not the licence
/// text. The catalog's tag for K3 is a whole sentence.
enum ModelLicensePresentation {
    static func shortName(_ license: String) -> String? {
        let head = license.prefix { $0 != "(" && $0 != ";" && $0 != "," }
            .trimmingCharacters(in: .whitespaces)
        guard let first = head.first else { return nil }
        return first.uppercased() + head.dropFirst()
    }
}

/// How the published layout stores the weights, in plain bit widths.
enum ArtifactPrecisionPresentation {
    static func sentence(for layout: ArtifactLayout) -> String? {
        switch layout {
        case .k3FlagshipLayerStreams:
            return "4-bit experts, 16-bit layers"
        case .v4FlashUnitBundle:
            return "4-bit experts, 8-bit layers"
        case .v41FlashUnitBundle:
            return "4-bit experts, 8-bit layers, 8-bit memory tables"
        case .v41FlashGGMLContainer:
            return "2-bit experts, 4-bit layers, 4-bit memory tables"
        case .qwen4Container:
            return "4-bit experts, 8-bit layers, 6-bit output head"
        case .qwen4GGMLContainer:
            return "3-bit experts, 4-bit layers, 8-bit memory table"
        case .h3UnitBundle, .qwenContainerSet, .unrecognized:
            return nil
        }
    }
}

/// A publication's page on Hugging Face, at its commit.
enum ModelSourceLink {
    static func url(for repo: HuggingFaceRepoRef) -> URL {
        HuggingFaceEndpoint.default
            .appendingPathComponent(repo.repoID)
            .appendingPathComponent("tree")
            .appendingPathComponent(repo.revision)
    }
}

/// The words of the Check Files confirmation.
enum FullVerificationConfirmation {
    static let actionTitle = "Check Files"

    static func title(model: String) -> String { "Check \(model)'s files?" }

    static func bytes(for artifact: DiscoveredArtifact) -> UInt64 {
        artifact.expectedBytes ?? artifact.bytesOnDisk
    }

    static func message(for artifact: DiscoveredArtifact) -> String {
        "This reads \(MRFormat.size(bytes(for: artifact)))."
    }
}

import MinirunKit
import SwiftUI

#if canImport(AppKit)
    import AppKit
#endif

/// What a row of the Models list opens.
enum ModelListDestination: Hashable {
    /// A model this build knows in full: on the device, downloading, or
    /// resolved from the published list.
    case model(ModelID)
    /// The listed release of a model whose page is opened from Available while
    /// this device holds only an earlier retained release (such as 1017 when
    /// 1214 is published).
    case listedModel(ModelID)
    /// A published model whose files have not been listed yet. Its page
    /// loads them when it opens.
    case published(PublishedModelReference)
}

/// Models: the models on this device, then the models available to download,
/// in one list with one search field.
///
/// It is a page of Settings. A row pushes the model's page in the stack that
/// holds the list: the Settings sheet's on iPhone and iPad, the Models pane's
/// on the Mac.
struct ModelCatalogView: View {
    @Environment(AppModel.self) private var model
    @State private var query = ""
    @State private var isSearchOpen = false
    @State private var isAddingFolder = false
    #if DEBUG
        @State private var reviewDetailModel: ModelID?
    #endif

    var body: some View {
        search(ModelCatalogList(query: query, addFolder: addExistingFolder))
            .navigationTitle("Models")
            .refreshable { await refresh() }
            .toolbar {
                #if os(iOS)
                    if Self.searchesFromTheTopBar, !isSearchOpen {
                        ToolbarItem(placement: .primaryAction) {
                            TopBarSearchButton(isOpen: $isSearchOpen, identifier: "models-search")
                        }
                    }
                #endif
                if !isSearchOpen {
                    ToolbarItem(placement: .primaryAction) {
                        Menu {
                            Button("Add Existing Folder…", systemImage: "folder.badge.plus") {
                                addExistingFolder()
                            }
                            .disabled(model.visualReviewNotice != nil)
                            Button("Refresh Model List", systemImage: "arrow.clockwise") {
                                Task { await refresh() }
                            }
                        } label: {
                            Label("More", systemImage: "ellipsis")
                        }
                        .accessibilityIdentifier("models-more")
                    }
                }
            }
            #if os(iOS)
                .fileImporter(isPresented: $isAddingFolder, allowedContentTypes: [.folder]) { result in
                    switch result {
                    case .success(let url): model.installed.addLocation(url)
                    case .failure(let error):
                        model.installed.noteAddFailed((error as NSError).localizedDescription)
                    }
                }
            #endif
            .task {
                model.installed.refresh()
                await model.refreshPublishedModelsIfNeeded()
                #if DEBUG
                    if model.visualReviewNotice != nil, reviewDetailModel == nil,
                        let raw = MinirunLaunchArguments.value(
                            for: "-MinirunReviewModelDetail",
                            in: ProcessInfo.processInfo.arguments)
                    {
                        reviewDetailModel = ModelID(raw)
                    }
                #endif
            }
            #if DEBUG
                .navigationDestination(item: $reviewDetailModel) { id in
                    ModelDetailView(modelID: id)
                }
            #endif
    }

    /// The iPhone searches from a magnifier in the top bar (`TopBarSearch`);
    /// the iPad's Settings sheet and the Mac keep the system's field.
    @ViewBuilder private func search(_ list: some View) -> some View {
        #if os(iOS)
            if Self.searchesFromTheTopBar {
                list.modifier(TopBarSearch(text: $query, isOpen: $isSearchOpen))
            } else {
                list.searchable(text: $query, prompt: "Search")
            }
        #else
            list.searchable(text: $query, prompt: "Search")
        #endif
    }

    #if os(iOS)
        private static var searchesFromTheTopBar: Bool {
            UIDevice.current.userInterfaceIdiom == .phone
        }
    #endif

    private func refresh() async {
        model.installed.refresh()
        await model.refreshPublishedModels()
    }

    private func addExistingFolder() {
        #if os(macOS)
            StorageLocationActionPolicy.perform(isReviewPreview: model.visualReviewNotice != nil) {
                switch FolderChooser.run(startingAt: nil) {
                case .chose(let url): model.installed.addLocation(url)
                case .cancelled: model.installed.noteAddCancelled()
                }
            }
        #else
            isAddingFolder = true
        #endif
    }
}

/// The page a row opens.
struct ModelListDestinationView: View {
    let destination: ModelListDestination

    var body: some View {
        switch destination {
        case .model(let id): ModelDetailView(modelID: id)
        case .listedModel(let id): ModelDetailView(modelID: id, showingListedRelease: true)
        case .published(let published): RemoteModelDetailLoader(published: published)
        }
    }
}

/// The list itself, without the search field and the toolbar, so a render
/// test can draw it.
struct ModelCatalogList: View {
    var query: String = ""
    var addFolder: () -> Void = {}

    @Environment(AppModel.self) private var model
    @State private var pendingRemoval: DownloadRemovalTarget?
    @State private var pendingRemovalName = ""

    var body: some View {
        List { sections }
            #if os(macOS)
                .listStyle(.inset)
            #else
                .listStyle(.insetGrouped)
            #endif
        .overlay {
            if isSearching && localEntries.isEmpty && unlisted.isEmpty && availableModels.isEmpty {
                ContentUnavailableView.search(text: query)
            }
        }
        .animation(MRMotion.layout, value: localEntries.map(\.id))
        .accessibilityIdentifier("models-list")
        .removeDownloadConfirmation($pendingRemoval, modelName: pendingRemovalName)
    }

    @ViewBuilder private var sections: some View {
        if let notice = model.artifactRegistrationNotice {
            Section {
                MRNotice(notice) { _ in addFolder() }
                    .tint(Color.accentColor)
            }
        }
        if showsAddOutcome {
            Section { AddLocationOutcomeLine().tint(Color.accentColor) }
        }
        if !localEntries.isEmpty || !unlisted.isEmpty {
            Section(ModelCatalogPresentation.localTitle(device: DownloadWords.device)) {
                ForEach(localEntries) { entry in
                    let presented = model.presentedDescriptor(for: entry.id) ?? entry.descriptor
                    row(
                        .model(entry.id), name: presented.baseName,
                        repositoryID: presented.source.repo?.repoID, line: localLine(entry))
                }
                ForEach(unlisted) { download in
                    unlistedRow(download)
                }
            }
        } else if model.installed.isScanning && !isSearching {
            Section(ModelCatalogPresentation.localTitle(device: DownloadWords.device)) {
                // Text alone: a scan of a slow drive can take minutes, and a
                // spinner that lasts that long never lets the screen settle.
                Text("Looking for models…")
                    .mrTextStyle(.secondary)
            }
        }
        if let available = availableState {
            Section {
                availableContent(available)
            } header: {
                HStack(alignment: .firstTextBaseline) {
                    Text("Available")
                    Spacer(minLength: MRSpace.s2)
                    if isOffline {
                        Text("Offline")
                            .accessibilityIdentifier("models-offline")
                    }
                }
                .textCase(nil)
            }
        }
    }

    /// What the Available section shows, or nil when it is absent.
    private enum AvailableState {
        case models([PublishedModelReference])
        case loading
        case cannotLoad
        case none
    }

    private var availableState: AvailableState? {
        let available = availableModels
        if !available.isEmpty { return .models(available) }
        if isSearching { return nil }
        if model.isAwaitingInitialCatalog
            || (model.isRefreshingPublishedModels && publishedModels.isEmpty)
        {
            return .loading
        }
        if model.catalogError != nil && publishedModels.isEmpty { return .cannotLoad }
        // Every published model is on this device already.
        if !publishedModels.isEmpty { return nil }
        return .none
    }

    /// Destination and exact-commit resolved details for an Available row.
    ///
    /// A cached descriptor at an older commit must not bypass
    /// ``RemoteModelDetailLoader`` or supply stale byte sizes for a newer
    /// published revision.
    static func availableDestination(
        for published: PublishedModelReference, in model: AppModel
    ) -> (destination: ModelListDestination, resolved: CatalogEntry?) {
        let resolved = model.resolvedEntry(for: published)
        guard resolved != nil else { return (.published(published), nil) }
        let hasEarlierCopy = !model.installed.installations(of: published.id).isEmpty
        return (hasEarlierCopy ? .listedModel(published.id) : .model(published.id), resolved)
    }

    @ViewBuilder private func availableContent(_ state: AvailableState) -> some View {
        switch state {
        case .models(let available):
            ForEach(available, id: \.self) { published in
                let target = Self.availableDestination(for: published, in: model)
                row(
                    target.destination,
                    name: target.resolved?.descriptor.baseName ?? published.baseName,
                    repositoryID: published.repository.repoID,
                    line: availableLine(
                        target.resolved,
                        precisionTag: target.resolved?.descriptor.precisionTag
                            ?? published.precisionTag))
            }
        case .loading:
            HStack {
                Spacer()
                ProgressView()
                    .accessibilityLabel("Loading")
                Spacer()
            }
        case .cannotLoad:
            VStack(alignment: .leading, spacing: MRSpace.s1) {
                Text("Can't load models")
                    .mrTextStyle(.headline)
                Text("Check your connection.")
                    .mrTextStyle(.secondary)
                Button("Try Again") { Task { await model.refreshPublishedModels() } }
                    .tint(Color.accentColor)
                    .padding(.top, MRSpace.s1)
            }
            .padding(.vertical, MRSpace.s1)
            .accessibilityIdentifier("models-cannot-load")
        case .none:
            Text("No Models")
                .mrTextStyle(.secondary)
        }
    }

    @ViewBuilder
    private func row(
        _ destination: ModelListDestination, name: String, repositoryID: String?,
        line: ModelRowLine
    ) -> some View {
        let id: ModelID = {
            switch destination {
            case .model(let id), .listedModel(let id): return id
            case .published(let published): return published.id
            }
        }()
        // A view destination, not a value: the Settings sheet's stack holds
        // its pages as a typed path, which a model's page is not part of.
        NavigationLink {
            ModelListDestinationView(destination: destination)
        } label: {
            ModelListRow(modelID: id, name: name, repositoryID: repositoryID, line: line)
        }
        .accessibilityIdentifier("model-row-\(id.rawValue)")
        #if DEBUG
            .onAppear { DownloadReviewOverride.apply(to: model) }
        #endif
    }

    /// A download whose model the catalog does not list: no page to open,
    /// so the row is a menu with Remove Download….
    private func unlistedRow(_ download: UnlistedDownload) -> some View {
        let remove = Button(
            RemoveDownloadConfirmation.menuTitle, systemImage: "trash", role: .destructive
        ) {
            pendingRemovalName = download.name
            pendingRemoval = .job(download.job)
        }
        .disabled(!model.canRemoveDownload(.job(download.job)))
        return Menu {
            remove
        } label: {
            ModelListRow(
                modelID: download.model, name: download.name,
                line: ModelRowLine(
                    text: download.state,
                    attention: ModelCatalogPresentation.unlistedAttention))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("unlisted-download-\(download.model.rawValue)")
        .contextMenu { remove }
    }

    // MARK: - What the list holds

    /// Downloads whose model the catalog does not list, by search.
    private var unlisted: [UnlistedDownload] {
        ModelCatalogPresentation.unlistedDownloads(model, query: query)
    }

    private var isSearching: Bool {
        !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var publishedModels: [PublishedModelReference] {
        model.publishedModelsForPresentation
    }

    /// Models with files on this device or a download, in catalog order.
    private var localEntries: [CatalogEntry] {
        var seen = Set<ModelID>()
        let found = model.localEntriesForPresentation
            + model.entries.filter { model.downloadPhase(of: $0.id) != nil }
        return found
            .filter { seen.insert($0.id).inserted }
            .filter { entry in
                let presented = model.presentedDescriptor(for: entry.id) ?? entry.descriptor
                let names =
                    ModelCatalogPresentation.searchFields(for: entry.descriptor)
                    + (presented == entry.descriptor
                        ? [] : ModelCatalogPresentation.searchFields(for: presented))
                return ModelCatalogPresentation.matches(query, names: names)
            }
            .sorted { ModelDescriptor.areInCatalogOrder($0.descriptor, $1.descriptor) }
    }

    /// Published models not on this device, in catalog order.
    private var availableModels: [PublishedModelReference] {
        publishedModels.filter { published in
            let details = model.resolvedEntry(for: published)
            return !model.hasInstalledOrTransferring(published)
                && ModelCatalogPresentation.matches(
                    query,
                    names: ModelCatalogPresentation.searchFields(
                        for: published, resolved: details?.descriptor))
        }
    }

    private var isOffline: Bool {
        model.catalogError != nil && !publishedModels.isEmpty
    }

    private var showsAddOutcome: Bool {
        switch model.installed.lastAddOutcome {
        case .alreadyRegistered?, .failed?: return true
        default: return false
        }
    }

    private var places: [String: ModelCopyPlace] {
        ModelCatalogPresentation.places(model.installed.report)
    }

    private func localLine(_ entry: CatalogEntry) -> ModelRowLine {
        ModelCatalogPresentation.localLine(for: entry, in: model, places: places)
    }

    private func availableLine(_ entry: CatalogEntry?, precisionTag: String?) -> ModelRowLine {
        guard let entry else {
            return ModelRowLine.resolve(size: nil, precisionTag: precisionTag, phase: nil, copy: nil)
        }
        return ModelRowLine.resolve(
            size: entry.descriptor.totalBytes,
            precisionTag: entry.descriptor.precisionTag ?? precisionTag,
            phase: nil, copy: nil, limit: limit(entry),
            device: DownloadWords.device)
    }

    private func limit(_ entry: CatalogEntry) -> String? {
        ModelRowLine.limit(
            model.effectiveProductFitness(for: entry),
            minimumBytes: model.capabilities(for: entry.id)?.minimumBudgetBytes
                ?? entry.descriptor.minimumBudgetBytes)
    }
}

/// A published model's page, once its files are listed. Listing them starts
/// when the row opens.
struct RemoteModelDetailLoader: View {
    let published: PublishedModelReference

    @Environment(AppModel.self) private var model
    @State private var failure: String?
    @State private var attempt = 0

    var body: some View {
        Group {
            if model.resolvedEntry(for: published) != nil {
                ModelDetailView(
                    modelID: published.id,
                    showingListedRelease: !model.installed.installations(of: published.id).isEmpty)
            } else if let failure {
                ContentUnavailableView {
                    Label(
                        ModelCatalogPresentation.cannotLoadTitle(published.compactName),
                        systemImage: "wifi.exclamationmark")
                } description: {
                    Text("Check your connection.")
                } actions: {
                    Button("Try Again") {
                        self.failure = nil
                        attempt += 1
                    }
                }
                .contextMenu {
                    Button("Copy Details", systemImage: "doc.on.doc") { MRPasteboard.copy(failure) }
                }
                .accessibilityIdentifier("published-model-error")
            } else {
                ProgressView()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .task(id: attempt) {
            guard model.resolvedEntry(for: published) == nil else { return }
            do {
                _ = try await model.resolvePublishedModel(published)
            } catch is CancellationError {
                return
            } catch {
                failure = String(describing: error)
            }
        }
    }
}

enum ModelCatalogPresentation {
    /// The first section's title: "On This iPhone", "On This iPad", "On This
    /// Mac".
    static func localTitle(device: String) -> String { "On This \(device)" }

    static func cannotLoadTitle(_ model: String) -> String { "Can't load \(model)" }

    /// The orange part of an unlisted download's line.
    static let unlistedAttention = "Not in the catalog"

    /// The downloads "On This …" lists for models the catalog does not list.
    @MainActor
    static func unlistedDownloads(_ model: AppModel, query: String) -> [UnlistedDownload] {
        model.unlistedDownloads.filter {
            matches(query, names: [$0.name, $0.model.rawValue])
        }
    }

    /// All searchable tokens for a resolved descriptor: base title, precision
    /// tag, compact name, model identifier, and repository identifier.
    static func searchFields(for descriptor: ModelDescriptor) -> [String] {
        [
            descriptor.baseName,
            descriptor.precisionTag ?? "",
            descriptor.compactName,
            descriptor.id.rawValue,
            descriptor.source.repo?.repoID ?? "",
        ]
    }

    /// All searchable tokens for a lightweight published reference, enriched
    /// with its resolved descriptor when available.
    static func searchFields(
        for reference: PublishedModelReference, resolved: ModelDescriptor? = nil
    ) -> [String] {
        [
            resolved?.baseName ?? reference.baseName,
            resolved?.precisionTag ?? reference.precisionTag ?? "",
            resolved?.compactName ?? reference.compactName,
            reference.id.rawValue,
            reference.repository.repoID,
        ]
    }

    /// Whether a search matches any of a model's names. An empty search
    /// matches everything.
    static func matches(_ query: String, names: [String]) -> Bool {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !needle.isEmpty else { return true }
        return names.contains { $0.localizedCaseInsensitiveContains(needle) }
    }

    /// The secondary line for an "On This …" row. When an active transfer is
    /// for a different publication than the installed copy (e.g. downloading
    /// 1214 while 1017 sits on disk), keep the transferring publication's size
    /// and omit the earlier copy's state so the two releases never mix.
    @MainActor
    static func localLine(
        for entry: CatalogEntry, in model: AppModel, places: [String: ModelCopyPlace]? = nil
    ) -> ModelRowLine {
        let places = places ?? Self.places(model.installed.report)
        let transferDiffers = model.activeDownloadDiffersFromDescribedCopy(of: entry.id)
        let copy = transferDiffers ? nil : model.installed.describedCopy(of: entry.id)
        let presented = model.presentedDescriptor(for: entry.id) ?? entry.descriptor
        let limit = ModelRowLine.limit(
            model.effectiveProductFitness(for: entry),
            minimumBytes: model.capabilities(for: entry.id)?.minimumBudgetBytes
                ?? entry.descriptor.minimumBudgetBytes)
        return ModelRowLine.resolve(
            size: copy?.bytesOnDisk ?? presented.totalBytes,
            precisionTag: presented.precisionTag,
            phase: model.downloadPhase(of: entry.id),
            copy: ModelCopyState.resolve(copy, places: places),
            update: copy.flatMap { model.updateState(of: $0) },
            updateStarted: copy.map { model.installed.updatesStarted.contains($0.rootPath) } ?? false,
            limit: limit, device: DownloadWords.device)
    }

    /// Every scanned folder by its path: what it is called and whether its
    /// drive is plugged in.
    static func places(_ report: DiscoveryReport) -> [String: ModelCopyPlace] {
        Dictionary(
            report.locations.map {
                ($0.rootPath, ModelCopyPlace(name: $0.displayName, isMounted: $0.isMounted))
            },
            uniquingKeysWith: { first, _ in first })
    }
}

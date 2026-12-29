import MinirunKit
import Observation
import SwiftUI
import UniformTypeIdentifiers

/// A user-confirmed destination with one live grant.
///
/// The picker supplies the URL and opens its security scope. The returned
/// scope is transferred to `DownloadManaging.start`; the manager mints and
/// persists the job's own bookmark before starting any transfer. The picker
/// keeps no second, global destination bookmark.
struct AuthorizedDownloadDestination {
    let directory: URL
    let scope: StorageScope
}

/// Owns the picker grant until the operator explicitly starts or leaves.
/// Replacing a selection closes the old grant; `take()` transfers ownership to
/// `DownloadController.start` without releasing it.
@Observable
@MainActor
final class DownloadDestinationSelection {
    private(set) var destination: AuthorizedDownloadDestination?

    func replace(with destination: AuthorizedDownloadDestination) {
        self.destination?.scope.release()
        self.destination = destination
    }

    func take() -> AuthorizedDownloadDestination? {
        defer { destination = nil }
        return destination
    }

    func cancel() {
        destination?.scope.release()
        destination = nil
    }
}

enum DownloadDestinationAuthorization {
    static func authorize(
        _ directory: URL, storage: any StorageManaging
    ) throws -> AuthorizedDownloadDestination {
        AuthorizedDownloadDestination(
            directory: directory, scope: try storage.scope(for: directory))
    }

    static func authorize(
        registered key: StorageKey, storage: any StorageManaging
    ) throws -> AuthorizedDownloadDestination {
        let scope = try storage.resolve(key)
        return AuthorizedDownloadDestination(directory: scope.url, scope: scope)
    }
}

/// A mounted folder already added in Storage that can accept a download
/// directly using its persisted security-scoped bookmark.
struct RegisteredDestinationCandidate: Identifiable, Equatable {
    let key: StorageKey
    let path: String
    let displayName: String

    var id: String { key.rawValue }
    var url: URL { URL(fileURLWithPath: path, isDirectory: true) }

    @MainActor
    static func mounted(installed: InstalledModels) -> [RegisteredDestinationCandidate] {
        let scansByKey = Dictionary(
            installed.report.locations.compactMap { scan in
                scan.storageKey.map { ($0, scan) }
            },
            uniquingKeysWith: { first, _ in first })
        return installed.locationKeys.compactMap { key in
            guard let scan = scansByKey[key], scan.isMounted else { return nil }
            let path = installed.recordedPath(of: key) ?? scan.rootPath
            return RegisteredDestinationCandidate(
                key: key, path: path, displayName: scan.displayName)
        }
    }
}

enum DestinationCandidateSelection {
    /// The registered folder to select when the sheet opens: the one a stopped
    /// download used, when it can still take the download, else the first
    /// that can. None when no folder fits, so Download stays disabled until
    /// the person picks a place.
    static func initialCandidate(
        from candidates: [RegisteredDestinationCandidate],
        preferredDirectory: URL? = nil,
        fits: (RegisteredDestinationCandidate) -> Bool
    ) -> RegisteredDestinationCandidate? {
        guard !candidates.isEmpty else { return nil }
        if let preferredDirectory {
            let targetPath = preferredDirectory.standardizedFileURL.path
            let parentPath = preferredDirectory.deletingLastPathComponent().standardizedFileURL.path
            if let matched = candidates.first(where: { candidate in
                let candidatePath = candidate.url.standardizedFileURL.path
                return candidatePath == targetPath || candidatePath == parentPath
            }), fits(matched) {
                return matched
            }
        }
        return candidates.first(where: fits)
    }

    @MainActor
    static func autoSelect(
        into selection: DownloadDestinationSelection,
        installed: InstalledModels,
        preferredDirectory: URL?,
        storage: any StorageManaging,
        fits: (RegisteredDestinationCandidate) -> Bool
    ) throws -> RegisteredDestinationCandidate? {
        guard selection.destination == nil else { return nil }
        guard let initial = initialCandidate(
            from: RegisteredDestinationCandidate.mounted(installed: installed),
            preferredDirectory: preferredDirectory,
            fits: fits)
        else { return nil }
        let destination = try DownloadDestinationAuthorization.authorize(
            registered: initial.key, storage: storage)
        selection.replace(with: destination)
        return initial
    }

    static func canStartDownload(
        destination: AuthorizedDownloadDestination?,
        layout: DownloadDestinationLayout?,
        options: DownloadOptions,
        verdict: SpaceVerdict
    ) -> Bool {
        guard destination != nil, layout?.state.allowsWriting == true else { return false }
        guard (try? options.validated()) != nil else { return false }
        return verdict.isFit
    }
}

/// The options a new download starts with: fixed defaults, with the two a
/// person may change in Settings, General, Advanced (decision D6), which
/// `DownloadOptionDefaults` keeps.
enum DownloadSettings {
    static func options(_ defaults: UserDefaults = .standard) -> DownloadOptions {
        DownloadOptionDefaults.options(in: defaults)
    }
}

/// The one capacity decision shared by row copy and the Continue button.
///
/// Filesystem capacity is signed while catalog and headroom sizes are unsigned;
/// keeping the arithmetic inside `StorageManaging` avoids both bit-pattern
/// conversion and unchecked addition at the view layer.
enum DownloadDestinationCapacity {
    static func verdict(
        for volume: VolumeDescriptor, requiredBytes: UInt64, headroomBytes: UInt64,
        storage: any StorageManaging
    ) -> SpaceVerdict {
        if let refusal = volume.writeRefusal {
            return .refused(
                .destinationNotWritable(path: volume.mountPath, reason: refusal))
        }
        return storage.canHold(
            bytes: requiredBytes,
            at: URL(fileURLWithPath: volume.mountPath, isDirectory: true),
            headroomBytes: headroomBytes)
    }
}

/// A chosen folder named the way Files names it, not by its container path.
///
/// On an iPhone or iPad a folder picked under "On My iPhone" resolves to
/// `/private/var/mobile/Containers/Shared/AppGroup/<uuid>/File Provider Storage/...`,
/// one in the App's own Documents to its data container, and one on a drive to
/// `.../com.apple.filesystems.userfsd/<drive>/...`. Each is shown from the
/// place Files names: "On My iPhone/Models", "On My iPhone/Minirun/Models",
/// "K3NVME/Models". A path that matches none of them is shown as it is.
enum FolderLocationPresentation {
    static func displayPath(
        for url: URL, device: String, appName: String = "Minirun",
        ownContainer: URL? = StorageManager.processContainer
    ) -> String {
        let parts = url.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        func joined(_ head: String, _ tail: ArraySlice<String>) -> String {
            ([head] + tail).joined(separator: "/")
        }
        if let index = parts.firstIndex(of: "File Provider Storage"), index >= 2,
            parts[index - 2] == "AppGroup"
        {
            return joined("On My \(device)", parts[(index + 1)...])
        }
        if let index = parts.firstIndex(of: "com.apple.filesystems.userfsd"),
            index + 1 < parts.count
        {
            return joined(parts[index + 1], parts[(index + 2)...])
        }
        if let ownContainer {
            let root = ownContainer.resolvingSymlinksInPath().standardizedFileURL
                .appendingPathComponent("Documents").pathComponents
            if parts.count >= root.count, Array(parts.prefix(root.count)) == root {
                return joined("On My \(device)/\(appName)", parts[root.count...])
            }
        }
        return url.path
    }
}

#if DEBUG
    /// Review seams for the destination sheet, so a UI test can reach the
    /// state after a folder is chosen without driving the system picker.
    ///
    /// `-MinirunReviewDestination <path>` takes `<path>` as if it had been
    /// picked; `-MinirunReviewFreeBytes <n>` decides capacity as if the folder
    /// had `<n>` bytes free, on the device's own storage, or on a drive with
    /// `-MinirunReviewDestinationIsDrive YES`. Debug only.
    enum DestinationReviewOverride {
        static var destinationPath: String? {
            MinirunLaunchArguments.value(
                for: "-MinirunReviewDestination", in: ProcessInfo.processInfo.arguments)
        }

        static var freeBytes: Int64? {
            MinirunLaunchArguments.value(
                for: "-MinirunReviewFreeBytes", in: ProcessInfo.processInfo.arguments
            ).flatMap { Int64($0) }
        }

        static var isDrive: Bool {
            MinirunLaunchArguments.value(
                for: "-MinirunReviewDestinationIsDrive", in: ProcessInfo.processInfo.arguments)
                == "YES"
        }

        static var space: FreeSpace? {
            freeBytes.map { free in
                FreeSpace(
                    optimisticBytes: free, dependableBytes: free, totalBytes: nil,
                    volumeName: nil, isReadOnly: false, isRemovable: isDrive,
                    isInternal: !isDrive)
            }
        }
    }
#endif

/// Where a model goes, chosen once.
///
/// The model and its size, then the places it can go as radio rows with the
/// space each has, then Choose Folder…. Download is the one action, in the
/// bar, enabled only when the selected place can take the download: enough
/// space counting what is kept free (2 GB on an iPhone's or iPad's own storage,
/// 8 GiB on a Mac and on any drive), writable, without other files under the
/// model's folder name, and with a free space it reports. Nothing is written
/// before Download is pressed.
struct DestinationPicker: View {
    let modelID: ModelID
    var preferredStartingDirectory: URL? = nil
    /// Called on the main actor once the manager has accepted the job. The
    /// presenter closes the sheet through its own state: `dismiss` from a
    /// task, at the root of a `NavigationStack` inside a sheet, was observed
    /// to leave the sheet standing until Escape was pressed.
    var onStarted: (() -> Void)? = nil

    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss

    @State private var selectedLocationKey: StorageKey?
    @State private var destinationSelection = DownloadDestinationSelection()
    @State private var picking = false
    /// Between Download and the manager's answer: the plan is checked against
    /// the folder, the folder is made, the job registered. The button shows a
    /// spinner for those seconds.
    @State private var isStarting = false
    @State private var problem: DestinationProblem?
    /// False once the person chose the listed release over the missing files of
    /// an earlier release's copy, whose own place can't take them.
    @State private var completesCopy = true

    private var probe: DestinationProbe {
        DestinationProbe(model: model, modelID: modelID, completesCopy: completesCopy)
    }

    var body: some View {
        NavigationStack {
            Form {
                DestinationPickerPage(
                    modelID: modelID,
                    selectedDestination: destinationSelection.destination,
                    selectedLocationKey: selectedLocationKey,
                    problem: problem,
                    completesCopy: completesCopy,
                    onSelectRegistered: { key in selectRegisteredLocation(key) },
                    onChooseFolder: {
                        beginFolderSelection(
                            startingAt: destinationSelection.destination?.directory
                                ?? preferredStartingDirectory)
                    },
                    onDownloadListed: { downloadListedRelease() })
            }
            .mrGroupedForm()
            .navigationTitle("Download")
            #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                        .disabled(isStarting)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button {
                        startDownload()
                    } label: {
                        if isStarting {
                            ProgressView().controlSize(.small)
                        } else {
                            Text("Download")
                        }
                    }
                    .accessibilityLabel("Download")
                    .accessibilityValue(isStarting ? "Starting" : "")
                    .accessibilityIdentifier("destination-download")
                    #if os(iOS)
                        .buttonStyle(.glassProminent)
                    #else
                        .buttonStyle(.borderedProminent)
                    #endif
                    .disabled(!canStartDownload || isStarting)
                }
            }
        }
        #if os(iOS)
            .fileImporter(
                isPresented: $picking, allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                handlePick(result)
            }
            .presentationDetents([.large])
            .presentationDragIndicator(.visible)
            .presentationSizing(.form)
        #else
            .frame(width: 480)
            .frame(minHeight: 320)
        #endif
        .onAppear {
            model.refreshVolumes()
            #if DEBUG
                if let path = DestinationReviewOverride.destinationPath {
                    acceptPickedFolder(URL(fileURLWithPath: path, isDirectory: true))
                    return
                }
            #endif
            autoSelectRegisteredLocation()
        }
        .task {
            // What is left is known now, and a place too small for the whole
            // release may have room for it.
            await model.planMissingFiles(of: modelID)
            if !isStarting, problem == nil { autoSelectRegisteredLocation() }
        }
        .onDisappear {
            destinationSelection.cancel()
        }
    }

    private var canStartDownload: Bool {
        guard let destination = destinationSelection.destination else { return false }
        return DestinationCandidateSelection.canStartDownload(
            destination: destination,
            layout: probe.layout(for: destination.directory),
            options: DownloadSettings.options(),
            verdict: probe.spaceVerdict(at: destination.directory)
                ?? .unknown(reason: "no free space reported"))
    }

    private func autoSelectRegisteredLocation() {
        do {
            if let initial = try DestinationCandidateSelection.autoSelect(
                into: destinationSelection,
                installed: model.installed,
                preferredDirectory: preferredStartingDirectory,
                storage: model.storage,
                fits: { place in
                    probe.candidates.contains(place)
                        && probe.verdict(at: place.url)?.canTakeDownload == true
                })
            {
                selectedLocationKey = initial.key
                problem = nil
            }
        } catch {
            problem = .folderUnusable(details: Self.details(error))
        }
    }

    /// The sheet becomes the plain download of the listed release.
    private func downloadListedRelease() {
        completesCopy = false
        destinationSelection.cancel()
        selectedLocationKey = nil
        problem = nil
        autoSelectRegisteredLocation()
    }

    private func selectRegisteredLocation(_ key: StorageKey) {
        do {
            let destination = try DownloadDestinationAuthorization.authorize(
                registered: key, storage: model.storage)
            destinationSelection.replace(with: destination)
            selectedLocationKey = key
            problem = nil
        } catch {
            problem = .folderUnusable(details: Self.details(error))
        }
    }

    private func handlePick(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let url = urls.first else { return }
            acceptPickedFolder(url)
        case .failure(let error):
            problem = .folderUnusable(details: (error as NSError).localizedDescription)
        }
    }

    private func beginFolderSelection(startingAt directory: URL?) {
        #if os(macOS)
            switch FolderChooser.run(
                startingAt: directory, prompt: "Choose", message: "Choose where to keep this model."
            ) {
            case .chose(let url): acceptPickedFolder(url)
            case .cancelled: break
            }
        #else
            _ = directory
            picking = true
        #endif
    }

    private func acceptPickedFolder(_ url: URL) {
        do {
            let destination = try DownloadDestinationAuthorization.authorize(
                url, storage: model.storage)
            destinationSelection.replace(with: destination)
            let pickedPath = destination.directory.standardizedFileURL.path
            selectedLocationKey = probe.candidates.first {
                $0.url.standardizedFileURL.path == pickedPath
            }?.key
            problem = nil
        } catch {
            problem = .folderUnusable(details: Self.details(error))
        }
    }

    private func startDownload() {
        guard canStartDownload, let destination = destinationSelection.take() else { return }
        guard let download = model.prepareDownload(for: modelID, completingCopy: completesCopy)
        else {
            destination.scope.release()
            selectedLocationKey = nil
            problem = model.entry(modelID) == nil
                ? .modelGone : .couldNotStart(details: model.downloadStartRefusal(for: modelID))
            return
        }

        // Clear the view's reference before crossing the ownership boundary.
        // From the `start` call onward the manager and controller close the
        // grant on every path; dismissing the sheet must not race it.
        problem = nil
        isStarting = true
        let options = DownloadSettings.options()
        Task { @MainActor in
            let started = await download.start(
                destination: destination.directory, scope: destination.scope,
                options: options)
            isStarting = false
            if started {
                if let onStarted { onStarted() } else { dismiss() }
            } else {
                selectedLocationKey = nil
                problem = .couldNotStart(details: download.operationError)
            }
        }
    }

    private static func details(_ error: Error) -> String {
        (error as? StorageError)?.description ?? String(describing: error)
    }
}

/// Something the sheet has to say once, under Save to, with what to do.
enum DestinationProblem: Equatable {
    case folderUnusable(details: String?)
    case couldNotStart(details: String?)
    case modelGone
    case noFolderName

    var text: String {
        switch self {
        case .folderUnusable: return "Minirun can't use that folder. Choose another."
        case .couldNotStart: return "The download couldn't start. Try another folder."
        case .modelGone: return "This model is no longer available."
        case .noFolderName: return "This model can't be downloaded yet."
        }
    }

    var details: String? {
        switch self {
        case .folderUnusable(let details), .couldNotStart(let details): return details
        case .modelGone, .noFolderName: return nil
        }
    }
}

/// The checks the sheet makes of a place, in one value so the row's line and
/// the Download button come from the same verdict.
@MainActor
struct DestinationProbe {
    let model: AppModel
    let modelID: ModelID
    /// Whether the missing files of an earlier release's copy come first.
    var completesCopy = true

    var entry: CatalogEntry? { model.entry(modelID) }
    /// The files of an earlier release this download completes.
    var continuation: DownloadContinuation? {
        model.downloadContinuation(for: modelID, completingCopy: completesCopy)
    }
    private var plan: DownloadPlan? {
        model.downloadPlanForPresentation(modelID, completingCopy: completesCopy)
    }
    /// What the download is of: the release being completed, else the listed.
    var displayName: String {
        continuation?.publication.displayName ?? entry?.descriptor.displayName ?? modelID.rawValue
    }
    var publishedBytes: UInt64 {
        continuation?.totalBytes ?? entry?.descriptor.totalBytes ?? 0
    }
    var repository: HuggingFaceRepoRef? {
        continuation?.repository ?? entry?.descriptor.source.repo
    }
    var hasFolderName: Bool {
        repository.flatMap(ArtifactFolderPolicy.subfolderName(for:)) != nil
    }

    /// Missing files go where the copy is, so its own place is the only one.
    var choosesPlace: Bool { continuation?.copy == nil }

    /// The listed release, when the copy's own place can't take its missing
    /// files: it can go to another place.
    var listedAlternative: ModelDescriptor? {
        guard !choosesPlace,
            !candidates.contains(where: { verdict(at: $0.url)?.canTakeDownload == true })
        else { return nil }
        return entry?.descriptor
    }

    /// Said under the size when the download can't be chatted with.
    var chatRefusal: String? {
        guard let entry, !model.hasVerifiedRuntime(for: entry.id) else { return nil }
        return "This version of Minirun can't chat with \(displayName) yet."
    }

    var candidates: [RegisteredDestinationCandidate] {
        if let copy = continuation?.copy { return model.place(of: copy).map { [$0] } ?? [] }
        return RegisteredDestinationCandidate.mounted(installed: model.installed)
    }

    func layout(for directory: URL?) -> DownloadDestinationLayout? {
        guard let directory, let repository else { return nil }
        if let continuation { return continuation.layout(picked: directory) }
        if let plan {
            return ArtifactFolderPolicy.resolve(picked: directory, plan: plan)
        }
        return ArtifactFolderPolicy.resolve(
            picked: directory, repository: repository, model: modelID)
    }

    /// What still has to land in `directory`: the published size less the
    /// files already there at their size and the bytes partial files hold.
    func remainingBytes(at directory: URL?) -> UInt64 {
        guard let directory, let plan else {
            // The file list of the copy's release is not here yet: what the
            // scan measured says about how much is left.
            guard let copy = continuation?.copy else { return publishedBytes }
            return publishedBytes - min(publishedBytes, copy.bytesOnDisk)
        }
        let kept = KeptFiles.measuring(plan, in: directory)
        guard case .present = kept.destination else { return publishedBytes }
        let landed = kept.bytes
        return landed >= publishedBytes ? 0 : publishedBytes - landed
    }

    /// The size, or what is left when the place already holds part of it: the
    /// selected place, or with none selected the one the missing files go to.
    func sizeLine(selected: URL?) -> String {
        let place = selected ?? continuation?.copy.map {
            URL(fileURLWithPath: $0.locationPath, isDirectory: true)
        }
        if let place {
            let left = remainingBytes(at: layout(for: place)?.directory)
            if left < publishedBytes { return "\(MRFormat.size(left)) left to download" }
        }
        return MRFormat.size(publishedBytes)
    }

    func space(at directory: URL) -> FreeSpace? {
        #if DEBUG
            if let space = DestinationReviewOverride.space { return space }
        #endif
        return model.storage.freeSpace(at: layout(for: directory)?.parent ?? directory)
    }

    func spaceVerdict(at directory: URL) -> SpaceVerdict? {
        guard let space = space(at: directory) else { return nil }
        let headroom = DownloadSettings.options().freeSpaceHeadroomBytes(for: space)
        let needed = remainingBytes(at: layout(for: directory)?.directory)
        #if DEBUG
            if DestinationReviewOverride.freeBytes != nil {
                return StorageManager.verdict(
                    bytes: needed, headroomBytes: headroom, space: space, path: directory.path)
            }
        #endif
        return model.storage.canHold(
            bytes: needed, at: layout(for: directory)?.parent ?? directory,
            headroomBytes: headroom)
    }

    func verdict(at directory: URL) -> DestinationVerdict? {
        guard hasFolderName else { return .unusable }
        return DestinationVerdict.resolve(
            spaceVerdict(at: directory), folderRefusal: layout(for: directory)?.state.refusal)
            ?? .unknownSpace
    }
}

/// The sheet's content inside its `Form`, separate so a render test can draw
/// every state.
struct DestinationPickerPage: View {
    let modelID: ModelID
    let selectedDestination: AuthorizedDownloadDestination?
    let selectedLocationKey: StorageKey?
    var problem: DestinationProblem? = nil
    var completesCopy = true
    var onSelectRegistered: (StorageKey) -> Void
    var onChooseFolder: () -> Void
    var onDownloadListed: () -> Void = {}

    @Environment(AppModel.self) private var model

    private var probe: DestinationProbe {
        DestinationProbe(model: model, modelID: modelID, completesCopy: completesCopy)
    }

    var body: some View {
        Section {
            header
        }
        MRSection("Save to") {
            ForEach(probe.candidates) { candidate in
                let isSelected = selectedLocationKey == candidate.key && selectedDestination != nil
                DestinationRow(
                    name: candidate.displayName,
                    availableBytes: probe.space(at: candidate.url)?.downloadBytes,
                    verdict: probe.verdict(at: candidate.url),
                    isSelected: isSelected,
                    select: { onSelectRegistered(candidate.key) })
                .accessibilityIdentifier("destination-place-\(candidate.key.rawValue)")
            }
            if let picked = selectedDestination, selectedLocationKey == nil {
                let verdict = probe.verdict(at: picked.directory)
                DestinationRow(
                    name: Self.placeName(picked.directory),
                    availableBytes: probe.space(at: picked.directory)?.downloadBytes,
                    verdict: verdict,
                    isSelected: verdict?.canTakeDownload == true,
                    select: {})
                .accessibilityIdentifier("destination-place-chosen")
            }
            if probe.choosesPlace {
                Button {
                    onChooseFolder()
                } label: {
                    Label("Choose Folder…", systemImage: "folder")
                }
                .accessibilityIdentifier("destination-choose-folder")
            }
            if let listed = probe.listedAlternative {
                Button {
                    onDownloadListed()
                } label: {
                    VStack(alignment: .leading, spacing: MRSpace.s0) {
                        Text("Download \(listed.displayName) Instead")
                        Text("\(MRFormat.size(listed.totalBytes)), to another place")
                            .mrTextStyle(.secondary)
                    }
                    .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityIdentifier("destination-download-listed")
            }
            if let shown = problem ?? (probe.hasFolderName ? nil : .noFolderName) {
                MRNotice(shown.text, kind: .attention, details: shown.details)
            }
        }
    }

    private var header: some View {
        HStack(alignment: .center, spacing: MRSpace.s3) {
            ModelPublisherMark(
                identity: .resolve(
                    modelID: modelID,
                    displayName: probe.displayName,
                    repositoryID: probe.repository?.repoID),
                fallbackSystemName: "cube",
                fallbackColor: .secondary,
                size: 40)
            VStack(alignment: .leading, spacing: MRSpace.s0) {
                Text(probe.displayName)
                    .mrTextStyle(.headline)
                    .fixedSize(horizontal: false, vertical: true)
                Text(probe.sizeLine(selected: selectedDestination?.directory))
                    .mrTextStyle(.secondary)
                    .monospacedDigit()
                if let refusal = probe.chatRefusal {
                    Text(refusal)
                        .mrTextStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
    }

    /// A chosen folder by the name Files and Finder give it, never a container
    /// path.
    static func placeName(_ url: URL) -> String {
        let device = MinirunDeviceClass.current.displayName
        if url.lastPathComponent == "File Provider Storage" { return "On My \(device)" }
        if let name = try? url.resourceValues(forKeys: [.localizedNameKey]).localizedName,
            !name.isEmpty, name != "File Provider Storage"
        {
            return name
        }
        let shown = FolderLocationPresentation.displayPath(for: url, device: device)
        return shown.split(separator: "/").last.map(String.init) ?? shown
    }
}

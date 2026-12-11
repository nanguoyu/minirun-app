import MinirunKit
import SwiftUI
import UniformTypeIdentifiers

#if canImport(AppKit)
    import AppKit
#endif

/// Opens the folder picker, pre-targeted where the caller asks.
///
/// `NSOpenPanel` rather than SwiftUI's `.fileImporter` on the Mac, because a
/// caller may need `directoryURL` to open the panel at a drive. The sandbox
/// still requires the person to confirm, and that confirmation is what grants
/// access to the folder.
enum FolderChooser {
    enum Outcome: Equatable {
        case chose(URL)
        case cancelled
    }

    #if os(macOS)
        @MainActor
        static func run(
            startingAt directory: URL?,
            prompt: String = "Add",
            message: String = "Choose a folder for models."
        ) -> Outcome {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.allowsMultipleSelection = false
            panel.canCreateDirectories = true
            panel.prompt = prompt
            panel.message = message
            if let directory { panel.directoryURL = directory }
            guard panel.runModal() == .OK, let url = panel.url else { return .cancelled }
            return .chose(url)
        }
    #endif
}

enum StorageLocationActionPolicy {
    /// Runs `action` unless this is a review build, which opens no real
    /// storage. Returns whether it ran.
    @discardableResult
    static func perform(
        isReviewPreview: Bool, action: () -> Void
    ) -> Bool {
        guard !isReviewPreview else { return false }
        action()
        return true
    }
}

/// Add Folder…, wherever a folder can be added. It opens the system folder
/// picker; the folder the person confirms is the one Minirun may look in. In a
/// review build it is disabled.
struct AddLocationButton: View {
    @Environment(AppModel.self) private var model

    #if os(iOS)
        @State private var isPicking = false
    #endif

    private var isReview: Bool { model.visualReviewNotice != nil }

    var body: some View {
        #if os(macOS)
            Button("Add Folder…", systemImage: "folder.badge.plus") { choose(startingAt: nil) }
                .disabled(isReview)
        #else
            Button("Add Folder…", systemImage: "folder.badge.plus") { isPicking = true }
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

    #if os(macOS)
        private func choose(startingAt directory: URL?) {
            StorageLocationActionPolicy.perform(isReviewPreview: isReview) {
                switch FolderChooser.run(startingAt: directory) {
                case .chose(let url): model.installed.addLocation(url)
                case .cancelled: model.installed.noteAddCancelled()
                }
            }
        }
    #endif
}

/// What a screen shows when no folder has been added: "No Folders" and Add
/// Folder….
struct NoStorageLocationCard: View {
    var body: some View {
        ContentUnavailableView {
            Label("No Folders", systemImage: "folder")
        } actions: {
            AddLocationButton()
                .buttonStyle(.borderedProminent)
            AddLocationOutcomeLine()
        }
    }
}

/// How the last attempt to add a folder ended, when it needs saying: a folder
/// that was already added, or one Minirun cannot use. A folder that was added
/// says so by appearing in the list.
struct AddLocationOutcomeLine: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if let outcome = model.installed.lastAddOutcome {
            switch outcome {
            case .alreadyRegistered:
                MRNotice("That folder is already added.", kind: .plain)
            case .failed(let reason):
                MRNotice("Minirun can't use that folder.", kind: .attention, details: reason)
            case .added, .cancelled:
                EmptyView()
            }
        }
    }
}

/// The one action a notice about a missing model offers: with no folder added,
/// Add Folder…; otherwise Open Models.
struct UnavailableModelAction: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if model.installed.hasLocation {
            Button("Open Models") { model.openSettings(.models) }
        } else {
            AddLocationButton()
        }
    }
}

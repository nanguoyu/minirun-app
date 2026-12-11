import Foundation
import SwiftUI

/// What the app tells a person when something needs them.
///
/// One or two short sentences that say what happened and what to do, at most
/// one action, and the raw detail behind Copy Details. The detail is the
/// diagnostic the failure path recorded (an error description, a path, byte
/// counts); it is never part of `text`, and a view never prints it.
///
/// Every failure path in the model layer produces one of these. The texts are
/// the tables of sections 3.2, 3.5, 3.6 and 3.8 of
/// `docs/design/ui-audit-2026-12.md`; `UserNoticeTests` holds them.
struct UserNotice: Equatable, Sendable {
    /// How the notice is drawn: the symbol and its colour. See ``MRNotice``.
    enum Kind: Equatable, Sendable {
        /// Needs the person. Orange.
        case attention
        /// Failed. Red.
        case failure
        /// A plain secondary footnote with no symbol, such as "Stopped".
        case plain
    }

    /// The fix, as a verb the button says. The view decides what each one
    /// does; the model layer only says which one applies.
    enum Action: Equatable, Sendable {
        case tryAgain
        case checkFiles
        case openModels
        case openModel
        /// Open the chat that is writing a reply.
        case show
        /// Set the chat's memory to this many bytes. Always a person's tap.
        case useMemory(UInt64)
        case newChat
        case useAutomaticReadAhead
        case chatSettings
        case showInInstruments
        case stop
        case resume
        case chooseFolder
        case addFolder
        case downloadAgain
        case updateDownload

        var title: String {
            switch self {
            case .tryAgain: return "Try Again"
            case .checkFiles: return "Check Files"
            case .openModels: return "Open Models"
            case .openModel: return "Open Model"
            case .show: return "Show"
            case .useMemory(let bytes): return "Use \(MRFormat.size(bytes))"
            case .newChat: return "New Chat"
            case .useAutomaticReadAhead: return "Use Automatic"
            case .chatSettings: return "Chat Settings"
            case .showInInstruments: return "Show in Instruments"
            case .stop: return "Stop"
            case .resume: return "Resume"
            case .chooseFolder: return "Choose Folder…"
            case .addFolder: return "Add Folder…"
            case .downloadAgain: return "Download Again"
            case .updateDownload: return "Update Download"
            }
        }
    }

    let text: String
    var kind: Kind
    var action: Action?
    /// The text behind Copy Details. Nil when there is nothing more to say.
    var details: String?

    init(_ text: String, kind: Kind = .attention, action: Action? = nil, details: String? = nil) {
        self.text = text
        self.kind = kind
        self.action = action
        self.details = details
    }

    /// The same notice with another detail.
    func with(details: String?) -> UserNotice {
        var copy = self
        copy.details = details
        return copy
    }
}

// MARK: - Notices shared by several surfaces

extension UserNotice {
    /// Above the composer while the model list is still loading.
    static let loadingModels = UserNotice("Loading models…", kind: .plain)

    /// A chat whose memory is below the model's minimum.
    static func chatNeedsMemory(atLeast minimum: UInt64) -> UserNotice {
        UserNotice(
            "This chat needs at least \(MRFormat.size(minimum)) of memory.",
            action: .useMemory(minimum))
    }

    /// The dial's notice for a saved value below the model's minimum.
    static func modelNeedsMemory(atLeast minimum: UInt64) -> UserNotice {
        UserNotice(
            "This model needs at least \(MRFormat.size(minimum)).",
            action: .useMemory(minimum))
    }

    /// A memory value above what this device offers.
    static func deviceHas(_ available: UInt64, device: String) -> UserNotice {
        UserNotice(
            "This \(device) has \(MRFormat.size(available)) available.",
            action: .useMemory(available))
    }

    /// A model whose minimum is more than this device offers at all.
    static func cannotRunHere(
        model: String, minimum: UInt64, available: UInt64, device: String
    ) -> UserNotice {
        UserNotice(
            "\(model) needs \(MRFormat.size(minimum)) of memory. "
                + "This \(device) has \(MRFormat.size(available)).")
    }

    /// A model this version has no engine for.
    static func cannotChatYet(model: String) -> UserNotice {
        UserNotice("This version of Minirun can't chat with \(model) yet.")
    }

    /// A model this version cannot use at all: unknown format, or gone from
    /// the published list.
    static func cannotUse(model: String) -> UserNotice {
        UserNotice("This version of Minirun can't use \(model).")
    }

    /// A model without a pinned revision or a folder name.
    static let cannotDownloadYet = UserNotice("This model can't be downloaded yet.")

    /// The download service could not be opened, or the published list could
    /// not give a plan.
    static func downloadsUnavailable(details: String?) -> UserNotice {
        UserNotice("Downloads aren't available right now.", details: details)
    }

    /// An action on a download that did not finish (pause, resume, cancel,
    /// download again).
    static func actionFailed(details: String?) -> UserNotice {
        UserNotice("That didn't work. Try again.", details: details)
    }

    /// A model that left the published list while something referred to it.
    static let modelNoLongerAvailable = UserNotice("This model is no longer available.")

    /// A saved download that could not be restored at launch.
    static func couldNotResumeDownload(details: String?) -> UserNotice {
        UserNotice("Couldn't resume this download.", action: .tryAgain, details: details)
    }

    /// The system would not keep a file check running in the background.
    static func keepOpenToFinishChecking(details: String?) -> UserNotice {
        UserNotice("Keep Minirun open to finish checking.", details: details)
    }

    /// Chats cannot be written this launch.
    static func chatsCannotBeSaved(details: String?) -> UserNotice {
        UserNotice("Chats can't be saved right now.", kind: .failure, details: details)
    }

    /// One chat could not be written.
    static func chatCouldNotBeSaved(details: String?) -> UserNotice {
        UserNotice(
            "This chat couldn't be saved.", kind: .failure, action: .tryAgain, details: details)
    }
}

// MARK: - Drawing

extension MRNotice {
    /// A model-layer notice, drawn. `perform` receives the notice's action.
    init(
        _ notice: UserNotice, isActionEnabled: Bool = true,
        perform: @escaping (UserNotice.Action) -> Void
    ) {
        let kind: Kind
        switch notice.kind {
        case .attention: kind = .attention
        case .failure: kind = .failure
        case .plain: kind = .plain
        }
        self.init(
            notice.text, kind: kind,
            action: notice.action.map { action in
                Action(action.title, isEnabled: isActionEnabled) { perform(action) }
            },
            details: notice.details)
    }
}

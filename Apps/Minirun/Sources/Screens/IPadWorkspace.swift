import SwiftUI

// MARK: - Shared policy

/// Where a conversation's chat settings and instruments appear on iOS.
///
/// The phone has always shown them as two sheets from the conversation's menu.
/// An iPad in landscape has room for the Mac's arrangement instead: the
/// transcript and one trailing panel side by side, the panel showing either
/// chat settings or instruments. Which one a window gets depends on its width,
/// not on the device, because an iPad window can be any width from a phone's
/// to the whole screen and can change while the conversation is open.
enum ConversationPanelPresentation: Equatable, Sendable {
    /// Sheets from the conversation's menu: every compact window, and a
    /// regular-width window too narrow for a third column.
    case sheets
    /// A trailing inspector beside the transcript.
    case sideBySide

    static func resolve(
        horizontalSizeClass: UserInterfaceSizeClass?, windowWidth: CGFloat
    ) -> ConversationPanelPresentation {
        guard horizontalSizeClass == .regular,
            windowWidth >= IPadWorkspaceLayout.sideBySideMinimumWindowWidth
        else { return .sheets }
        return .sideBySide
    }
}

/// The regular-width iOS workspace's geometry, declared once.
///
/// The figures are the Mac workspace's where the two mean the same thing — the
/// transcript's minimum, the inspector's minimum — and the iPad split's own
/// where they do not. The threshold is the sum of the three columns at their
/// least, so the panel opens beside the transcript only when it can do so
/// without squeezing the transcript below what the Mac allows it.
///
/// On the iPad mini (A20 Pro), 756 x 1158 points: landscape (1158) is side by
/// side, portrait (756) keeps the sheets, and so does any window narrower than
/// 1001 points.
enum IPadWorkspaceLayout {
    static let sidebarMinimumWidth: CGFloat = 280
    static let sidebarIdealWidth: CGFloat = 320
    static let sidebarMaximumWidth: CGFloat = 380
    static let sidebarDividerWidth: CGFloat = 1
    static let minimumConversationWidth: CGFloat = 380
    static let inspectorMinimumWidth: CGFloat = 300
    static let inspectorIdealWidth: CGFloat = 340
    static let inspectorMaximumWidth: CGFloat = 420
    /// The transcript's existing column. The composer takes the same measure
    /// on iOS so a full-width iPad window does not stretch the field under a
    /// centred transcript.
    static let readableColumnWidth: CGFloat = 920

    static var sideBySideMinimumWindowWidth: CGFloat {
        sidebarIdealWidth + sidebarDividerWidth + minimumConversationWidth
            + inspectorMinimumWidth
    }
}

/// The right column's show/hide control, the same symbol and words on the Mac
/// and the iPad.
enum ConversationPanelToggleStyle {
    static let symbolName = "slider.horizontal.3"
    static let showHelp = "Show chat controls and instruments (⌥⌘I)"
    static let hideHelp = "Hide chat controls and instruments (⌥⌘I)"
}

private struct ConversationPanelPresentationKey: EnvironmentKey {
    static let defaultValue = ConversationPanelPresentation.sheets
}

extension EnvironmentValues {
    /// Set by the regular-width Chats root from its window's width. Every
    /// other container leaves it at `.sheets`, which is the phone's behaviour.
    var conversationPanelPresentation: ConversationPanelPresentation {
        get { self[ConversationPanelPresentationKey.self] }
        set { self[ConversationPanelPresentationKey.self] = newValue }
    }
}

// MARK: - iOS

#if os(iOS)
    /// The iPad's inspector column: the Mac's two tabs over the same two views.
    struct IPadConversationInspector: View {
        let conversationID: UUID

        @Environment(AppModel.self) private var model

        var body: some View {
            VStack(spacing: 0) {
                Picker("Panel", selection: selection) {
                    ForEach(AppModel.ConversationPanel.allCases) { panel in
                        Text(panel.rawValue).tag(panel)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .accessibilityLabel("what this panel shows")
                .padding(.horizontal, MRSpace.s3)
                .padding(.vertical, MRSpace.s2)

                Divider()

                switch model.conversationPanel ?? .chatSettings {
                case .chatSettings:
                    ConversationSettingsView(conversationID: conversationID)
                case .instruments:
                    InstrumentPanelView(
                        snapshot: model.runSnapshot(for: conversationID),
                        runRecord: model.latestRunRecord(for: conversationID))
                }
            }
            .mrWorkspaceSurface()
            .inspectorColumnWidth(
                min: IPadWorkspaceLayout.inspectorMinimumWidth,
                ideal: IPadWorkspaceLayout.inspectorIdealWidth,
                max: IPadWorkspaceLayout.inspectorMaximumWidth)
        }

        private var selection: Binding<AppModel.ConversationPanel> {
            Binding(
                get: { model.conversationPanel ?? .chatSettings },
                set: { model.conversationPanel = $0 })
        }
    }

    /// The Mac's keyboard commands, on an iPad with a hardware keyboard.
    ///
    /// The same titles and the same shortcuts as `MinirunCommands`, minus the
    /// software updater, which the iPad build does not have. iPadOS shows
    /// them in its menu bar and in the hold-⌘ shortcut list. Send (⌘↩) and Stop
    /// (⌘.) stay on the composer's own buttons, as on the Mac.
    struct IPadCommands: Commands {
        let model: AppModel

        var body: some Commands {
            CommandGroup(replacing: .newItem) {
                Button("New Chat") { _ = model.newReadyConversation() }
                    .keyboardShortcut("n", modifiers: .command)
                    .disabled(!model.canCreateConversation)
            }
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") { model.openSettings() }
                    .keyboardShortcut(",", modifiers: .command)
            }
            CommandMenu("Chat") {
                Button(
                    model.conversationPanel == nil
                        ? "Show Conversation Information" : "Hide Conversation Information"
                ) {
                    model.conversationPanel =
                        model.conversationPanel == nil ? .chatSettings : nil
                }
                .keyboardShortcut("i", modifiers: [.option, .command])
                .disabled(!hasSelectedConversation)

                Button("Instruments Panel") { model.conversationPanel = .instruments }
                    .keyboardShortcut("i", modifiers: [.option, .shift, .command])
                    .disabled(!hasSelectedConversation)

                Divider()

                Button("Regenerate Last Turn") {
                    if case .conversation(let id) = model.destination {
                        model.regenerateLastTurn(in: id)
                    }
                }
                .keyboardShortcut("r", modifiers: [.shift, .command])
                .disabled(model.run.isRunning || !hasSelectedConversation)

                Divider()

                Button("Models") { model.openSettings(.models) }
                    .keyboardShortcut("2", modifiers: .command)

                Button("Refresh Models") {
                    Task { await model.refreshPublishedModels() }
                }
                .keyboardShortcut("r", modifiers: .command)
            }
        }

        private var hasSelectedConversation: Bool {
            if case .conversation = model.destination { return true }
            return false
        }
    }
#endif

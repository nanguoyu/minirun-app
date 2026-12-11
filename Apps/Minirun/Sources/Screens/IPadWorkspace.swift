import SwiftUI

#if os(iOS)
    import UIKit
#endif

// MARK: - Shared policy

/// Where a chat's Instruments and Chat Settings appear on iOS.
///
/// The phone shows them as sheets. An iPad window from 1,000 points wide has
/// room for the Mac's arrangement instead: the transcript and one trailing
/// inspector side by side. Which one a window gets depends on its width, not
/// on the device, because an iPad window can be any width from a phone's to
/// the whole screen and can change while the chat is open.
enum ConversationPanelPresentation: Equatable, Sendable {
    /// Sheets: every compact window, and a regular-width window narrower than
    /// 1,000 points.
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
/// On the iPad mini (A17 Pro), 744 x 1133 points: landscape (1133) is side by
/// side, portrait (744) keeps the sheets.
enum IPadWorkspaceLayout {
    static let sidebarMinimumWidth: CGFloat = 280
    static let sidebarIdealWidth: CGFloat = 320
    static let sidebarMaximumWidth: CGFloat = 380
    static let inspectorMinimumWidth: CGFloat = 300
    static let inspectorIdealWidth: CGFloat = 340
    static let inspectorMaximumWidth: CGFloat = 420
    /// The transcript's existing column. The composer takes the same measure
    /// on iOS so a full-width iPad window does not stretch the field under a
    /// centred transcript.
    static let readableColumnWidth: CGFloat = 920
    /// From this window width the chat gets a trailing inspector.
    static let sideBySideMinimumWindowWidth: CGFloat = 1_000
    /// The narrowest chat that keeps the chat list beside it: the chat's
    /// readable column, its text measure and a margin either side, as the
    /// transcript lays it out. Below it the list slides over the chat
    /// instead. With the list at its ideal width that puts the line at a
    /// 1,080-point window: the iPad mini upright (744) slides, on its side
    /// (1,133) the two sit side by side.
    static let chatMinimumWidthBesideList: CGFloat =
        MRLayout.chatColumnMaxWidth + 2 * MRSpace.screenMargin
}

/// Where the iPad's chat list goes when it is shown: beside the chat, or over
/// it. Decided by the window's width, never the device.
enum ChatListPlacement: Equatable, Sendable {
    /// The window has room for both: the list is a column beside the chat,
    /// and stays as the sidebar button last left it.
    case besideChat
    /// No room for both: the list slides in over the chat, pushing it aside,
    /// and goes away when a chat is chosen or started.
    case overChat

    /// `inspectorWidth` is the inspector's while it stands beside the chat:
    /// the chat's room is what the list and the inspector leave it.
    static func resolve(
        windowWidth: CGFloat, inspectorWidth: CGFloat = 0,
        listWidth: CGFloat = IPadWorkspaceLayout.sidebarIdealWidth
    ) -> ChatListPlacement {
        windowWidth - inspectorWidth - listWidth >= IPadWorkspaceLayout.chatMinimumWidthBesideList
            ? .besideChat : .overChat
    }

    /// Whether the list is shown after the reader chooses or starts a chat.
    func listShownAfterChoosingChat(wasShown: Bool) -> Bool {
        self == .besideChat ? wasShown : false
    }
}

/// The geometry of the list sliding in: `progress` 0 is hidden, 1 shown.
///
/// The split view is laid out wider than the window and moved left, so the
/// list waits just past the leading edge and comes in with the finger. Over
/// the chat, the chat keeps the window's width and moves aside; beside the
/// chat, the chat narrows as the list comes in.
struct ChatListSlide: Equatable, Sendable {
    var windowWidth: CGFloat
    var listWidth: CGFloat
    var placement: ChatListPlacement
    var progress: CGFloat

    var splitWidth: CGFloat {
        switch placement {
        case .overChat: windowWidth + listWidth
        case .besideChat: windowWidth + listWidth * (1 - progress)
        }
    }

    var offset: CGFloat { -listWidth * (1 - progress) }

    /// The progress a drag reaches from `start` after moving `translation`.
    static func progress(from start: CGFloat, translation: CGFloat, listWidth: CGFloat) -> CGFloat {
        guard listWidth > 0 else { return start }
        return min(max(start + translation / listWidth, 0), 1)
    }

    /// Where a released drag settles: a flick goes its way, a slow release
    /// goes to the nearer end.
    static func settlesShown(progress: CGFloat, velocity: CGFloat) -> Bool {
        if abs(velocity) >= flickVelocity { return velocity > 0 }
        return progress >= 0.5
    }

    /// Points per second from which a release counts as a flick.
    static let flickVelocity: CGFloat = 300
}

/// When a drag on the chat becomes the list's swipe.
enum ChatListSwipe {
    /// A finger held this long before moving is selecting text, not swiping.
    static let longestHoldBeforeSwipe: TimeInterval = 0.3
    /// A finger still this long before it lifts releases without a flick.
    static let restBeforeRelease: TimeInterval = 0.1

    /// A swipe is mostly sideways, starts without a hold, and goes the way
    /// the list can move: to the right while it is hidden, to the left while
    /// it is shown. Everything else is left to the transcript.
    static func begins(velocity: CGVector, isListShown: Bool, heldFor: TimeInterval) -> Bool {
        guard heldFor < longestHoldBeforeSwipe else { return false }
        guard abs(velocity.dx) > abs(velocity.dy) * 1.5 else { return false }
        return isListShown ? velocity.dx < 0 : velocity.dx > 0
    }
}

/// The inspector's show and hide control, the same symbol and words on the
/// Mac and the iPad.
enum ConversationPanelToggleStyle {
    static let symbolName = "sidebar.trailing"
    static let showHelp = "Show Inspector"
    static let hideHelp = "Hide Inspector"

    static func title(isShown: Bool) -> String { isShown ? hideHelp : showHelp }
}

/// The two-segment control at the top of the inspector: Instruments, Chat
/// Settings.
struct ConversationPanelPicker: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Picker("View", selection: selection) {
            ForEach(AppModel.ConversationPanel.allCases) { panel in
                Text(panel.rawValue).tag(panel)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .accessibilityIdentifier("inspector-picker")
    }

    private var selection: Binding<AppModel.ConversationPanel> {
        Binding(
            get: { model.conversationPanel ?? .chatSettings },
            set: { model.conversationPanel = $0 })
    }
}

/// The inspector's bar: Instruments' Share at the leading side and the two
/// segments centred. On the iPad it is the inspector's top row, since the
/// inspector there has no title bar of its own; on the Mac it is the toolbar
/// of the inspector's own title bar. No Done: the inspector button in the
/// window's toolbar closes it. The leading place is kept, empty, on Chat
/// Settings, so the segments do not move between the two.
struct ConversationPanelBar: View {
    let conversationID: UUID

    @Environment(AppModel.self) private var model

    #if os(iOS)
        private static let slot = MRLayout.minimumTouchTarget
    #else
        private static let slot: CGFloat = 28
    #endif

    var body: some View {
        HStack(spacing: MRSpace.s2) {
            Group {
                if model.conversationPanel == .instruments {
                    InstrumentShareBarButton(conversationID: conversationID)
                        .buttonStyle(.borderless)
                        #if os(macOS)
                            // In the title bar a borderless symbol is
                            // otherwise drawn white, lost on the light grey.
                            .foregroundStyle(.secondary)
                        #endif
                        #if os(iOS)
                            // As a bar's button: the symbol stops growing
                            // with the segments beside it, and a long press
                            // shows it large.
                            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
                            .accessibilityShowsLargeContentViewer()
                        #endif
                } else {
                    Color.clear
                }
            }
            .frame(width: Self.slot, height: Self.slot)
            #if os(iOS)
                // The target reaches past the row, not its height.
                .padding(.vertical, -MRSpace.s2)
            #endif
            ConversationPanelPicker()
                .frame(maxWidth: .infinity)
            Color.clear
                .frame(width: Self.slot, height: 1)
                .accessibilityHidden(true)
        }
    }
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
    /// The iPad's inspector: the Mac's two segments over the same two views.
    struct IPadConversationInspector: View {
        let conversationID: UUID

        @Environment(AppModel.self) private var model

        var body: some View {
            VStack(spacing: 0) {
                ConversationPanelBar(conversationID: conversationID)
                    .padding(.horizontal, MRSpace.s4)
                    .padding(.vertical, MRSpace.s2)

                switch model.conversationPanel ?? .chatSettings {
                case .chatSettings:
                    ConversationSettingsView(conversationID: conversationID)
                case .instruments:
                    InstrumentPanelView(snapshot: model.runSnapshot(for: conversationID))
                }
            }
            .frame(maxHeight: .infinity, alignment: .top)
            .inspectorColumnWidth(
                min: IPadWorkspaceLayout.inspectorMinimumWidth,
                ideal: IPadWorkspaceLayout.inspectorIdealWidth,
                max: IPadWorkspaceLayout.inspectorMaximumWidth)
        }
    }

    /// The iPad's sidebar button: the system's words and symbol. The App
    /// draws its own because the list moves with the finger, which the
    /// system's button knows nothing about. Its shortcut is the View menu's
    /// (`ChatListSidebarCommand`).
    struct SidebarToggleButton: View {
        let isShown: Bool
        let action: () -> Void

        var body: some View {
            Button(action: action) {
                Label(SidebarToggleStyle.title(isShown: isShown), systemImage: "sidebar.left")
            }
            .accessibilityIdentifier("sidebar-toggle")
        }
    }

    enum SidebarToggleStyle {
        static func title(isShown: Bool) -> String { isShown ? "Hide Sidebar" : "Show Sidebar" }
    }

    /// The focused window's chat list, for the View menu.
    struct ChatListToggle {
        let isShown: Bool
        let toggle: () -> Void
    }

    extension FocusedValues {
        @Entry var chatListToggle: ChatListToggle?
    }

    /// The View menu's Show Sidebar, Control-Command-S. The split's own
    /// command went with its button (`toolbar(removing: .sidebarToggle)`).
    struct ChatListSidebarCommand: View {
        @FocusedValue(\.chatListToggle) private var chatList

        var body: some View {
            Button(SidebarToggleStyle.title(isShown: chatList?.isShown == true)) {
                chatList?.toggle()
            }
            .keyboardShortcut("s", modifiers: [.control, .command])
            .disabled(chatList == nil)
        }
    }

    /// The swipe on the chat that brings the list in and takes it away.
    ///
    /// A UIKit pan, so it can turn down what belongs to someone else before
    /// it starts: a vertical drag (the transcript's scroll), a hold (text
    /// selection), a touch in a sideways scroller (a code block), a control
    /// or a text field. The system's edge gestures are decided before the
    /// App sees the touch.
    struct ChatListSwipeGesture: UIGestureRecognizerRepresentable {
        var isEnabled: Bool
        var isListShown: Bool
        var began: () -> Void
        var changed: (_ translation: CGFloat) -> Void
        var ended: (_ translation: CGFloat, _ velocity: CGFloat) -> Void
        var cancelled: () -> Void

        func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator {
            Coordinator()
        }

        func makeUIGestureRecognizer(context: Context) -> UIPanGestureRecognizer {
            let pan = UIPanGestureRecognizer()
            pan.maximumNumberOfTouches = 1
            pan.delegate = context.coordinator
            return pan
        }

        func updateUIGestureRecognizer(_ recognizer: UIPanGestureRecognizer, context: Context) {
            context.coordinator.isEnabled = isEnabled
            context.coordinator.isListShown = isListShown
        }

        func handleUIGestureRecognizerAction(
            _ recognizer: UIPanGestureRecognizer, context: Context
        ) {
            // In the window's points: the chat under the finger moves with it.
            let translation = recognizer.translation(in: nil).x
            let now = ProcessInfo.processInfo.systemUptime
            switch recognizer.state {
            case .began:
                context.coordinator.lastMove = now
                began()
            case .changed:
                if translation != context.coordinator.lastTranslation {
                    context.coordinator.lastTranslation = translation
                    context.coordinator.lastMove = now
                }
                changed(translation)
            case .ended:
                // The pan keeps the last movement's velocity when the finger
                // rests before it lifts; a rested finger is not a flick.
                let rested = now - context.coordinator.lastMove > ChatListSwipe.restBeforeRelease
                ended(translation, rested ? 0 : recognizer.velocity(in: nil).x)
            case .cancelled, .failed: cancelled()
            default: break
            }
        }

        final class Coordinator: NSObject, UIGestureRecognizerDelegate {
            var isEnabled = false
            var isListShown = false
            var lastMove: TimeInterval = 0
            var lastTranslation: CGFloat = 0
            private var touchStart: TimeInterval = 0

            func gestureRecognizer(
                _ recognizer: UIGestureRecognizer, shouldReceive touch: UITouch
            ) -> Bool {
                guard isEnabled else { return false }
                touchStart = touch.timestamp
                return !Self.belongsElsewhere(touch.view, below: recognizer.view)
            }

            func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
                guard let pan = recognizer as? UIPanGestureRecognizer else { return false }
                let velocity = pan.velocity(in: pan.view)
                return ChatListSwipe.begins(
                    velocity: CGVector(dx: velocity.x, dy: velocity.y),
                    isListShown: isListShown,
                    heldFor: ProcessInfo.processInfo.systemUptime - touchStart)
            }

            /// A control, a text field being written in, or a scroller that
            /// moves sideways keeps every touch that starts in it.
            private static func belongsElsewhere(_ view: UIView?, below root: UIView?) -> Bool {
                var view = view
                while let current = view, current !== root {
                    if current is UIControl { return true }
                    if let text = current as? UITextView, text.isEditable { return true }
                    if let scroller = current as? UIScrollView,
                        scroller.contentSize.width > scroller.bounds.width + 1
                    {
                        return true
                    }
                    view = current.superview
                }
                return false
            }
        }
    }
#endif
